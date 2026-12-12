"""Analysis + figure for the Darwinian v3 M2 bridge round.

Reads the checkpointed cell CSVs of ``run_v3_m2_bridge.py`` from
``data/darwinian_v3_m2/cells/`` and produces

  data/darwinian_v3_m2/analysis/trajectories.csv
      per (arm, fitness, landscape, step, metric): seed mean and 95% CI
  data/darwinian_v3_m2/analysis/final_summary.csv
      per cell: final-step seed mean/CI of every outcome
  data/darwinian_v3_m2/analysis/paired_deltas.csv
      per (fitness, landscape, arm in {m2lam0, m2lam1}, outcome): paired
      same-seed delta vs the M1 baseline, mean and 95% CI over 20 seeds

and the figure

  output/report_notebook_v1/F_darwinian_v3_m2_bridge.{png,pdf} + _data.csv
      2x2 panels (fitness x landscape), mean-curiosity trajectories of
      the three collaboration arms with the Stage-2 cliff band; passes
      scripts/report_notebook/visual_qa.py with 0 failures.

Every number is recomputed from the cell CSVs on each call.

Run:  MPLBACKEND=Agg python3 scripts/darwinian_curiosity/analyse_plot_v3_m2_bridge.py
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

from run_v3_m2_bridge import (  # noqa: E402
    ARM_LABEL,
    ARMS,
    CELLS_DIR,
    CLIFF,
    FITNESSES,
    OUT,
    REQUIRED_COLUMNS,
    cell_list,
    cell_tag,
)

ANALYSIS = OUT / "analysis"
ANALYSIS.mkdir(parents=True, exist_ok=True)

OUTCOMES = [c for c in REQUIRED_COLUMNS if c not in ("agent_seed", "step")]
ARM_ORDER = ["m1", "m2lam0", "m2lam1"]
LAND_ORDER = ["mgstd5", "noisypr5"]

ARM_STYLE = {
    "m1": (PALETTE["gray"], "-", "M1 (no dyads)"),
    "m2lam0": (PALETTE["purple"], "--", "M2 prestige-matching ($\\lambda$=0)"),
    "m2lam1": (PALETTE["orange"], "-", "M2 goal-matching ($\\lambda$=1)"),
}
LAND_LABEL = {"mgstd5": "mgstd5", "noisypr5": "noisypr5"}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _mean_ci(v: np.ndarray) -> tuple[float, float, float]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    m = float(v.mean())
    ci = 1.96 * float(v.std(ddof=1)) / np.sqrt(len(v))
    return m, m - ci, m + ci


def load_all() -> pd.DataFrame:
    frames = []
    for cell in cell_list():
        path = CELLS_DIR / f"{cell_tag(cell)}.csv"
        _require(path.is_file(), f"missing cell file {path.name}")
        d = pd.read_csv(path)
        _require(len(d) == 20 * 801, f"{path.name}: {len(d)} rows")
        for k in ("arm", "fitness", "landscape"):
            d[k] = cell[k]
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def analyse() -> None:
    a = load_all()
    rows = []
    for (arm, fit, land, step), g in a.groupby(
            ["arm", "fitness", "landscape", "step"]):
        for metric in OUTCOMES:
            m, lo, hi = _mean_ci(g[metric].to_numpy())
            rows.append(dict(arm=arm, fitness=fit, landscape=land,
                             step=int(step), metric=metric, value=m,
                             ci_lo=lo, ci_hi=hi, n=int(g["agent_seed"].nunique())))
    pd.DataFrame(rows).to_csv(ANALYSIS / "trajectories.csv", index=False)

    t_max = int(a["step"].max())
    rows = []
    for (arm, fit, land), g in a.groupby(["arm", "fitness", "landscape"]):
        fin = g[g["step"] == t_max]
        row = dict(arm=arm, fitness=fit, landscape=land,
                   n_seeds=int(fin["agent_seed"].nunique()))
        for metric in OUTCOMES:
            m, lo, hi = _mean_ci(fin[metric].to_numpy())
            row[f"{metric}_final"] = m
            row[f"{metric}_final_ci"] = m - lo
        tm = g.groupby("agent_seed")["corr_prestige_ideal_merit"].mean()
        m, lo, hi = _mean_ci(tm.to_numpy())
        row["corr_prestige_ideal_merit_tmean"] = m
        row["corr_prestige_ideal_merit_tmean_ci"] = m - lo
        rows.append(row)
    pd.DataFrame(rows).to_csv(ANALYSIS / "final_summary.csv", index=False)

    # paired deltas of the M2 arms vs M1 (same seeds)
    rows = []
    for (fit, land), g in a.groupby(["fitness", "landscape"]):
        base = g[g["arm"] == "m1"]
        base_fin = base[base["step"] == t_max].set_index("agent_seed")
        base_tm = base.groupby("agent_seed")["corr_prestige_ideal_merit"].mean()
        for arm in ("m2lam0", "m2lam1"):
            ga = g[g["arm"] == arm]
            fin = ga[ga["step"] == t_max].set_index("agent_seed")
            tm = ga.groupby("agent_seed")["corr_prestige_ideal_merit"].mean()
            for outcome in ("mean_curiosity",
                            "percentage_knowledge_harvested",
                            "corr_prestige_ideal_merit",
                            "pct_low_curiosity"):
                if outcome == "corr_prestige_ideal_merit":
                    dv = (tm - base_tm).dropna()
                else:
                    dv = (fin[outcome] - base_fin[outcome]).dropna()
                _require(len(dv) == 20,
                         f"{fit}/{land}/{arm}/{outcome}: {len(dv)} pairs")
                m, lo, hi = _mean_ci(dv.to_numpy())
                rows.append(dict(fitness=fit, landscape=land, arm=arm,
                                 outcome=outcome, delta=m, ci_lo=lo,
                                 ci_hi=hi, n=int(len(dv))))
    pd.DataFrame(rows).to_csv(ANALYSIS / "paired_deltas.csv", index=False)

    summ = pd.read_csv(ANALYSIS / "final_summary.csv")
    print("=== final mean_curiosity (t=800) by cell")
    for _, r in summ.iterrows():
        print(f"  {r['arm']:>7} {r['fitness']:>11} {r['landscape']:>9}: "
              f"c={r['mean_curiosity_final']:.3f}"
              f" +-{r['mean_curiosity_final_ci']:.3f} | "
              f"pct_low={r['pct_low_curiosity_final']:.3f} | "
              f"harvest={r['percentage_knowledge_harvested_final']:.3f} | "
              f"links={r['n_active_links_final']:.2f} | "
              f"team={r['mean_team_size_final']:.2f}")
    print("=== paired deltas vs M1")
    for _, r in pd.read_csv(ANALYSIS / "paired_deltas.csv").iterrows():
        print(f"  {r['fitness']:>11} {r['landscape']:>9} {r['arm']:>7} "
              f"{r['outcome']:>33}: {r['delta']:+.4f} "
              f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")


def build_figure(outdir: str = "output/report_notebook_v1") -> dict:
    FNAME = "F_darwinian_v3_m2_bridge"
    traj = pd.read_csv(ANALYSIS / "trajectories.csv")
    metric = "mean_curiosity"

    rows = []
    for fit in FITNESSES:
        for land in LAND_ORDER:
            for arm in ARM_ORDER:
                sel = traj[(traj["fitness"] == fit)
                           & (traj["landscape"] == land)
                           & (traj["arm"] == arm)
                           & (traj["metric"] == metric)].sort_values("step")
                _require(len(sel) == 801,
                         f"{fit}/{land}/{arm}: {len(sel)} rows")
                for _, r in sel.iterrows():
                    rows.append(dict(figure=FNAME, metric=metric,
                                     fitness=fit, landscape=land, arm=arm,
                                     step=int(r["step"]), value=r["value"],
                                     band_lo=r["ci_lo"], band_hi=r["ci_hi"],
                                     n=int(r["n"])))
    side = pd.DataFrame(rows)

    nrow, ncol = len(FITNESSES), len(LAND_ORDER)
    fig, axes = plt.subplots(nrow, ncol, figsize=(11.2, 6.4),
                             squeeze=False)
    letters = "AB"
    for i, fit in enumerate(FITNESSES):
        for j, land in enumerate(LAND_ORDER):
            ax = axes[i, j]
            for arm in ARM_ORDER:
                d = side[(side["fitness"] == fit)
                         & (side["landscape"] == land)
                         & (side["arm"] == arm)].sort_values("step")
                color, ls, label = ARM_STYLE[arm]
                ax.plot(d["step"], d["value"], color=color, ls=ls, lw=1.5,
                        label=label, zorder=4)
                ax.fill_between(d["step"], d["band_lo"], d["band_hi"],
                                color=color, alpha=0.10, linewidth=0,
                                zorder=2)
            ax.axhspan(0.0, CLIFF, color=PALETTE["orange_light"],
                       alpha=0.30, zorder=0)
            ax.axhline(CLIFF, ls="--", lw=0.9, color=PALETTE["gray"], zorder=1)
            _cosmetics(ax, HOUSE_STYLE,
                       f"{letters[j]} · {fit} fitness\n({LAND_LABEL[land]})",
                       "step $t$ (800 steps = 10 generations)",
                       "mean curiosity $\\bar{c}(t)$")
            ax.set_xlim(-8, 808)
            ax.set_xticks([0, 200, 400, 600, 800])
            ax.set_ylim(-0.04, 1.04)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    # cliff-band label in a data-free slot of each panel
    for i in range(nrow):
        for j in range(ncol):
            ax = axes[i, j]
            placed = False
            for x, y in ((0.22, 0.10), (0.45, 0.06), (0.85, 0.10),
                         (0.60, 0.16)):
                t = ax.text(x * 800, y, "Stage-2 cliff $c \\leq 0.2$",
                            fontsize=HOUSE_STYLE["tick_size"] - 1,
                            color=PALETTE["gray"], ha="center", zorder=5)
                fig.canvas.draw()
                if not visual_qa.text_hits_data(ax, t):
                    placed = True
                    break
                t.remove()
            if not placed:
                raise AssertionError(
                    f"no data-free cliff-label slot on {FITNESSES[i]}/{LAND_ORDER[j]}")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5,
               frameon=False, bbox_to_anchor=(0.5, 0.078))
    footnote = (
        "Sources: data/darwinian_v3_m2/cells/V3_*.csv (12 cells x 20 seeds "
        "= 240 runs, H = 800, ADR-0003 clock), aggregated in "
        "data/darwinian_v3_m2/analysis/trajectories.csv; lines are seed "
        "means, bands +/- 95% CI (1.96*sd/sqrt(20)). Collaboration arms: "
        "M1 (dyadic off), M2 logit with pull = 1.0 and equal-split "
        "credit, lambda = 0 (prestige-matching) vs lambda = 1 "
        "(goal-matching). Founder cohort c ~ U(0,1); sigma_c = 0.05; "
        "inheritance on. Model-internal, not calibrated."
    )
    fig.text(0.01, 0.005, "\n".join(textwrap.wrap(footnote, width=150)),
             fontsize=HOUSE_STYLE["note_size"], color=PALETTE["gray"],
             va="bottom")
    fig.subplots_adjust(left=0.065, right=0.985, top=0.90, bottom=0.215,
                        hspace=0.72, wspace=0.28)

    _qa = {"expect_lines": 3, "points_per_line": 801, "sidecar": side}
    panels = []
    for i, fit in enumerate(FITNESSES):
        for j, land in enumerate(LAND_ORDER):
            panels.append({"ax": axes[i, j], "metric": metric,
                           "filters": {"fitness": fit, "landscape": land},
                           **_qa})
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
