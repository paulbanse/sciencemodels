"""Analysis + figure for the Darwinian v3 M2 buffer robustness sweep.

Reads the checkpointed cell CSVs of ``run_v3_m2_buffer.py`` from
``data/darwinian_v3_m2_buffer/cells/``, pairs them against the v3 M1
baseline cells (read-only, ``data/darwinian_v3_m2/cells/``), verifies
the cross-round reproducibility canary (the lambda=1 / pull=1.0 /
equal_split cells must be bit-identical to the v3 bridge's
``V3_m2lam1_visibility_*`` cells), and produces

  data/darwinian_v3_m2_buffer/analysis/final_summary.csv
      per cell: final-step seed mean/CI of every outcome
  data/darwinian_v3_m2_buffer/analysis/paired_deltas.csv
      per (landscape, arm, outcome): paired same-seed delta vs the v3
      M1 baseline, mean and 95% CI over 20 seeds
  data/darwinian_v3_m2_buffer/analysis/canary.json
      the cross-round bit-identity verdict
  output/report_notebook_v1/F_darwinian_v3_m2_bridge_buffer.{png,pdf}
      2x2 panels (outcome x landscape): paired deltas per arm as
      dot-and-whisker dose-response over pull, credit as the two
      series; passes visual_qa.py with 0 failures; + _data.csv

Every number is recomputed from the cell CSVs on each call.

Run:  MPLBACKEND=Agg python3 scripts/darwinian_curiosity/analyse_plot_v3_m2_buffer.py
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RN = REPO / "scripts" / "report_notebook"
for p in (str(REPO), str(RN), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from diagram_templates import (  # noqa: E402
    HOUSE_STYLE,
    PALETTE,
    _cosmetics,
    write_figure_data,
)
import visual_qa  # noqa: E402

from run_v3_m2_buffer import (  # noqa: E402
    CELLS_DIR,
    CREDITS,
    OUT,
    PULLS,
    REQUIRED_COLUMNS,
    V3_CELLS,
    cell_list,
    cell_tag,
)

ANALYSIS = OUT / "analysis"
ANALYSIS.mkdir(parents=True, exist_ok=True)

OUTCOMES = [c for c in REQUIRED_COLUMNS if c not in ("agent_seed", "step")]
DELTA_OUTCOMES = ["mean_curiosity", "percentage_knowledge_harvested",
                  "pct_low_curiosity", "corr_prestige_ideal_merit"]
LAND_ORDER = ["mgstd5", "noisypr5"]
CREDIT_STYLE = {"structural": (PALETTE["purple"], "o"),
                "equal_split": (PALETTE["orange"], "s")}
OUTCOME_LABEL = {
    "mean_curiosity": "$\\Delta$ final mean curiosity",
    "percentage_knowledge_harvested": "$\\Delta$ final harvested share",
}
PULL_ORDER = list(PULLS)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _mean_ci(v: np.ndarray) -> tuple[float, float, float]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    m = float(v.mean())
    ci = 1.96 * float(v.std(ddof=1)) / np.sqrt(len(v))
    return m, m - ci, m + ci


def canary() -> dict:
    """Cross-round bit-identity: the overlap cell must equal the v3
    bridge's V3_m2lam1_visibility_* cells on every trajectory column."""
    out = {}
    for land in LAND_ORDER:
        mine = pd.read_csv(CELLS_DIR / f"BUF_lam1_equal_split_pu10_{land}.csv")
        v3 = pd.read_csv(V3_CELLS / f"V3_m2lam1_visibility_{land}.csv")
        same_cols = {}
        for c in mine.columns:
            same_cols[c] = bool(np.array_equal(
                mine[c].to_numpy(float), v3[c].to_numpy(float),
                equal_nan=True))
        out[land] = {"all_columns_bit_equal": all(same_cols.values()),
                     "differing": [c for c, s in same_cols.items() if not s]}
        _require(out[land]["all_columns_bit_equal"],
                 f"cross-round canary FAILED on {land}: "
                 f"{out[land]['differing']}")
    return out


def analyse() -> None:
    can = canary()
    (ANALYSIS / "canary.json").write_text(json.dumps(can, indent=1))
    print("cross-round canary:", can)

    frames = []
    for cell in cell_list():
        path = CELLS_DIR / f"{cell_tag(cell)}.csv"
        _require(path.is_file(), f"missing cell file {path.name}")
        d = pd.read_csv(path)
        _require(len(d) == 20 * 801, f"{path.name}: {len(d)} rows")
        for k in ("arm", "fitness", "landscape", "dyadic_move_pull",
                  "credit_sharing"):
            d[k] = cell[k]
        frames.append(d)
    a = pd.concat(frames, ignore_index=True)

    t_max = int(a["step"].max())
    rows = []
    for (arm, land), g in a.groupby(["arm", "landscape"]):
        fin = g[g["step"] == t_max]
        row = dict(arm=arm, landscape=land,
                   n_seeds=int(fin["agent_seed"].nunique()))
        for metric in OUTCOMES:
            m, lo, hi = _mean_ci(fin[metric].to_numpy())
            row[f"{metric}_final"] = m
            row[f"{metric}_final_ci"] = m - lo
        rows.append(row)
    pd.DataFrame(rows).to_csv(ANALYSIS / "final_summary.csv", index=False)

    rows = []
    for land in LAND_ORDER:
        base_path = V3_CELLS / f"V3_m1_visibility_{land}.csv"
        _require(base_path.is_file(),
                 f"v3 M1 baseline missing: {base_path.name}")
        base = pd.read_csv(base_path)
        _require(len(base) == 20 * 801, f"{base_path.name}: {len(base)} rows")
        base_fin = base[base["step"] == t_max].set_index("agent_seed")
        base_tm = base.groupby("agent_seed")[
            "corr_prestige_ideal_merit"].mean()
        for (arm, _), g in a[a["landscape"] == land].groupby(
                ["arm", "credit_sharing"]):
            fin = g[g["step"] == t_max].set_index("agent_seed")
            tm = g.groupby("agent_seed")["corr_prestige_ideal_merit"].mean()
            pull = float(g["dyadic_move_pull"].iloc[0])
            credit = g["credit_sharing"].iloc[0]
            for outcome in DELTA_OUTCOMES:
                if outcome == "corr_prestige_ideal_merit":
                    dv = (tm - base_tm).dropna()
                else:
                    dv = (fin[outcome] - base_fin[outcome]).dropna()
                _require(len(dv) == 20,
                         f"{land}/{arm}/{outcome}: {len(dv)} pairs")
                m, lo, hi = _mean_ci(dv.to_numpy())
                lm, _, _ = _mean_ci((fin[outcome] if outcome != "corr_prestige_ideal_merit"
                                     else tm).to_numpy())
                rows.append(dict(landscape=land, arm=arm, pull=pull,
                                 credit_sharing=credit, outcome=outcome,
                                 delta=m, ci_lo=lo, ci_hi=hi,
                                 level=lm, n=int(len(dv))))
    deltas = pd.DataFrame(rows)
    deltas.to_csv(ANALYSIS / "paired_deltas.csv", index=False)

    print("=== paired deltas vs v3 M1 (visibility reproduction)")
    for _, r in deltas.iterrows():
        print(f"  {r['landscape']:>9} {r['arm']:>24} {r['outcome']:>33}: "
              f"{r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")


def build_figure(outdir: str = "output/report_notebook_v1") -> dict:
    FNAME = "F_darwinian_v3_m2_bridge_buffer"
    deltas = pd.read_csv(ANALYSIS / "paired_deltas.csv")
    outcomes = list(OUTCOME_LABEL)

    side = deltas.rename(columns={"delta": "value"}).assign(figure=FNAME)
    side["metric"] = side["outcome"]

    nrow, ncol = len(outcomes), len(LAND_ORDER)
    fig, axes = plt.subplots(nrow, ncol, figsize=(11.2, 6.6),
                             squeeze=False)
    letters = "AB"
    x = np.arange(len(PULL_ORDER), dtype=float)
    for i, outcome in enumerate(outcomes):
        for j, land in enumerate(LAND_ORDER):
            ax = axes[i, j]
            for k, credit in enumerate(CREDITS):
                d = side[(side["metric"] == outcome)
                         & (side["landscape"] == land)
                         & (side["credit_sharing"] == credit)]
                d = d.set_index("pull").loc[PULL_ORDER].reset_index()
                _require(len(d) == len(PULL_ORDER)
                         and d["value"].notna().all(),
                         f"{outcome}/{land}/{credit}: pull rows incomplete")
                color, mk = CREDIT_STYLE[credit]
                off = -0.045 if k == 0 else 0.045
                ax.errorbar(x + off, d["value"],
                            yerr=np.vstack([d["value"] - d["ci_lo"],
                                            d["ci_hi"] - d["value"]]),
                            color=color, marker=mk, ls="-", lw=1.0,
                            markersize=4.6, capsize=2.6, elinewidth=0.9,
                            label=f"credit: {credit}", zorder=4)
            ax.axhline(0.0, ls="--", lw=0.9, color=PALETTE["gray"], zorder=1)
            _cosmetics(ax, HOUSE_STYLE,
                       f"{letters[j]} · {OUTCOME_LABEL[outcome]}\n({land})",
                       "dyadic move pull", OUTCOME_LABEL[outcome])
            ax.set_xticks(x)
            ax.set_xticklabels([f"{p:.1f}" for p in PULL_ORDER])
            ax.set_xlim(-0.35, len(PULL_ORDER) - 0.65)
            dp = side[(side["metric"] == outcome)
                      & (side["landscape"] == land)]
            y0 = min(0.0, float(dp["ci_lo"].min()))
            y1 = max(0.0, float(dp["ci_hi"].max()))
            span = max(y1 - y0, 1e-9)
            ax.set_ylim(y0 - 0.14 * span, y1 + 0.20 * span)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8.5,
               frameon=False, bbox_to_anchor=(0.5, 0.075))
    footnote = (
        "Paired deltas vs the v3 M1 baseline (dyadic off, same seeds), "
        "mean +/- 95% CI over 20 seeds; all arms run lambda = 1 "
        "(goal-matching), logit proposals, newcomer regime. Sources: "
        "data/darwinian_v3_m2_buffer/cells/BUF_*.csv (12 cells x 20 seeds "
        "= 240 runs, H = 800, ADR-0003 clock) paired against read-only "
        "data/darwinian_v3_m2/cells/V3_m1_visibility_*.csv; aggregated in "
        "data/darwinian_v3_m2_buffer/analysis/paired_deltas.csv. The "
        "pull = 1.0 / equal_split arm replicates the v3 bridge cell "
        "bit-for-bit (canary.json). Model-internal, not calibrated."
    )
    fig.text(0.01, 0.005, "\n".join(textwrap.wrap(footnote, width=150)),
             fontsize=HOUSE_STYLE["note_size"], color=PALETTE["gray"],
             va="bottom")
    fig.subplots_adjust(left=0.07, right=0.985, top=0.90, bottom=0.20,
                        hspace=0.62, wspace=0.30)

    panels = []
    for i, outcome in enumerate(outcomes):
        for j, land in enumerate(LAND_ORDER):
            panels.append({"ax": axes[i, j], "metric": outcome,
                           "expect_lines": 2,
                           "points_per_line": len(PULL_ORDER),
                           "sidecar": side,
                           "filters": {"landscape": land}})
    visual_qa.assert_figure_clean(fig, panels)

    out = REPO / outdir
    out.mkdir(parents=True, exist_ok=True)
    png, pdf = out / f"{FNAME}.png", out / f"{FNAME}.pdf"
    fig.savefig(png, dpi=HOUSE_STYLE["dpi"])
    fig.savefig(pdf)
    plt.close(fig)
    csv_path = write_figure_data(side, png)
    return {"png": str(png), "pdf": str(pdf), "data_csv": str(csv_path)}


if __name__ == "__main__":
    analyse()
    print(build_figure())
