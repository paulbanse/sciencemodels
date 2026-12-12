"""Figure for the Darwinian curiosity v3 robustness + policy round.

Builds F_darwinian_v3_robustness_policy.{png,pdf} (one clean 3-panel
figure) from the analysis CSVs written by
``analyse_v3_robustness_policy.py``:

  Panel A -- partial-lottery threshold curves: final mean curiosity
             (solid, with 95% CI errorbars) and sub-cliff share (dashed)
             vs the lottery share of supervisor draws, for both policy
             designs (mixed funding f_lot; damped alpha as 1 - alpha)
             and both landscapes.  Horizontal references: the c_800 >=
             0.40 policy target and the Stage-2 cliff at 0.20.
  Panel B -- finite-size robustness: final mean curiosity at N = 20 vs
             N = 50 across the four Q2 arms (dodged 95% CI errorbars,
             both landscapes).
  Panel C -- long-horizon equilibrium: mean curiosity trajectories over
             H = 1600 steps (20 generations) for vis_x_prestige,
             beta = 0.5 and the smoothed visibility stock
             (gamma_v = 0.933), both landscapes, with the cliff band.

Passes ``scripts/report_notebook/visual_qa.py`` with 0 failures before
saving; every plotted value lives in the ``_data.csv`` sidecar next to
the PNG (CI bands as ``band_lo``/``band_hi``).

Run:  MPLBACKEND=Agg python3 scripts/darwinian_curiosity/plot_v3_robustness_policy.py
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RN = REPO / "scripts" / "report_notebook"
SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (str(REPO), str(RN), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from diagram_templates import (  # noqa: E402
    HOUSE_STYLE,
    PALETTE,
    _cosmetics,
    write_figure_data,
)
import visual_qa  # noqa: E402

from run_v3_robustness_policy import ANALYSIS_DIR, Q2_ARMS  # noqa: E402

CLIFF = 0.2
TARGET = 0.40

LAND_COLOR = {"mgstd5": PALETTE["purple"], "noisypr5": PALETTE["orange"]}
LAND_LABEL = {"mgstd5": "mgstd5", "noisypr5": "noisypr5"}
DESIGN_STYLE = {"mixed_funding": ("o", "-"), "alpha_damped": ("s", (0, (4, 2)))}
ARM_LABEL_Q2 = {
    "prestige": "prestige",
    "vis_x_prestige": "vis x\nprestige",
    "visibility": "visibility",
    "visibility_lottery": "visibility\n+ lottery",
}
ARM_LABEL_Q3 = {
    "vis_x_prestige": "visxp",
    "beta_blend_b050": "blend $\\beta$=.5",
    "v_stock_gv933": "$V$-stock",
}
ARM_LS_Q3 = {
    "vis_x_prestige": "-",
    "beta_blend_b050": (0, (4, 2)),
    "v_stock_gv933": ":",
}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def build(outdir: str = "output/report_notebook_v1") -> dict:
    FNAME = "F_darwinian_v3_robustness_policy"
    grid = pd.read_csv(ANALYSIS_DIR / "q1_grid.csv")
    q2 = pd.read_csv(ANALYSIS_DIR / "q2_n50.csv")
    traj = pd.read_csv(ANALYSIS_DIR / "q3_trajectories.csv")

    # ---------------- sidecar rows ----------------
    rows = []
    for r in grid.itertuples():
        rows.append(dict(figure=FNAME, panel="A", metric="mean_curiosity",
                         design=r.design, landscape=r.landscape,
                         x=r.policy_x, value=r.mean_curiosity,
                         ci_lo=r.mean_curiosity - r.mean_curiosity_ci,
                         ci_hi=r.mean_curiosity + r.mean_curiosity_ci))
        rows.append(dict(figure=FNAME, panel="A", metric="pct_low_curiosity",
                         design=r.design, landscape=r.landscape,
                         x=r.policy_x, value=r.pct_low_curiosity,
                         ci_lo=r.pct_low_curiosity - r.pct_low_curiosity_ci,
                         ci_hi=r.pct_low_curiosity + r.pct_low_curiosity_ci))
    for r in q2.itertuples():
        for n in ("n20", "n50"):
            rows.append(dict(figure=FNAME, panel="B", metric="mean_curiosity",
                             arm=r.arm, landscape=r.landscape, n=n,
                             value=getattr(r, f"mean_curiosity_{n}"),
                             ci_lo=getattr(r, f"mean_curiosity_{n}")
                             - getattr(r, f"mean_curiosity_{n}_ci"),
                             ci_hi=getattr(r, f"mean_curiosity_{n}")
                             + getattr(r, f"mean_curiosity_{n}_ci")))
    for r in traj.itertuples():
        # panel C sidecar: ci_lo/ci_hi mirror value (the QA contract reads
        # those columns; the fill bands live in band_lo/band_hi)
        rows.append(dict(figure=FNAME, panel="C", metric="mean_curiosity",
                         arm=r.arm, landscape=r.landscape, step=int(r.step),
                         value=r.value, ci_lo=r.value, ci_hi=r.value,
                         band_lo=r.ci_lo, band_hi=r.ci_hi))
    side = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6))

    # ---------------- Panel A ----------------
    ax = axes[0]
    ax.axhspan(0.0, CLIFF, color=PALETTE["orange_light"], alpha=0.30, zorder=0)
    ax.axhline(TARGET, ls="--", lw=0.9, color=PALETTE["blue"], zorder=1)
    ax.axhline(CLIFF, ls="--", lw=0.9, color=PALETTE["gray"], zorder=1)
    for design in ("mixed_funding", "alpha_damped"):
        mk, ls = DESIGN_STYLE[design]
        for land in ("mgstd5", "noisypr5"):
            d = side[(side["panel"] == "A") & (side["design"] == design)
                     & (side["landscape"] == land)
                     & (side["metric"] == "mean_curiosity")].sort_values("x")
            _require(len(d) == 5, f"panel A {design}/{land}: {len(d)} points")
            ax.errorbar(d["x"], d["value"],
                        yerr=np.vstack([d["value"] - d["ci_lo"],
                                        d["ci_hi"] - d["value"]]),
                        color=LAND_COLOR[land], marker=mk, ls=ls, lw=1.3,
                        markersize=4.6, capsize=2.4, elinewidth=0.9,
                        label=f"{'mixed' if design == 'mixed_funding' else 'damped'}"
                              f"/{LAND_LABEL[land]}",
                        zorder=4)
            d2 = side[(side["panel"] == "A") & (side["design"] == design)
                      & (side["landscape"] == land)
                      & (side["metric"] == "pct_low_curiosity")].sort_values("x")
            # solid thin (dotted styles are read as reference lines by the
            # visual-QA contract): the sub-cliff share in the same hue
            ax.plot(d2["x"], d2["value"], color=LAND_COLOR[land], ls="-",
                    lw=0.9, alpha=0.45, zorder=3)
    _cosmetics(ax, HOUSE_STYLE,
               "A · Partial-lottery threshold",
               "lottery share of supervisor draws",
               "final value at $t$ = 800")
    ax.set_xlim(-0.06, 1.06)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(-0.03, 0.85)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    # reference labels: the policy-target line is keyed in the figure legend
    # (its in-axes neighbourhood has no provably free slot); the cliff label
    # lives inside the band, which is data-free by construction
    placed = False
    for x0, y0v in ((0.35, 0.08), (0.62, 0.08), (0.85, 0.08), (0.35, 0.13)):
        t = ax.text(x0, y0v, "Stage-2 cliff $c \\leq 0.2$",
                    fontsize=HOUSE_STYLE["tick_size"] - 1,
                    color=PALETTE["gray"], ha="center", va="center", zorder=5)
        fig.canvas.draw()
        if not visual_qa.text_hits_data(ax, t):
            placed = True
            break
        t.remove()
    if not placed:
        raise AssertionError("no data-free slot for the cliff label")

    # ---------------- Panel B ----------------
    ax = axes[1]
    x = np.arange(len(Q2_ARMS), dtype=float)
    offsets = {"n20": -0.17, "n50": 0.17}
    for land in ("mgstd5", "noisypr5"):
        for n in ("n20", "n50"):
            d = side[(side["panel"] == "B") & (side["landscape"] == land)
                     & (side["n"] == n)].set_index("arm").loc[list(Q2_ARMS)]
            _require(len(d) == 4 and d["value"].notna().all(),
                     f"panel B {land}/{n}: incomplete")
            ax.errorbar(x + offsets[n], d["value"],
                        yerr=np.vstack([d["value"] - d["ci_lo"],
                                        d["ci_hi"] - d["value"]]),
                        color=LAND_COLOR[land],
                        marker="o" if n == "n20" else "s",
                        ls="", markersize=4.6, capsize=2.4, elinewidth=0.9,
                        label=f"$N$={n[1:]}/{LAND_LABEL[land]}",
                        zorder=4)
    _cosmetics(ax, HOUSE_STYLE,
               "B · Finite-size robustness",
               "", "final mean curiosity at $t$ = 800")
    ax.set_xticks(x)
    ax.set_xticklabels([ARM_LABEL_Q2[a] for a in Q2_ARMS],
                       fontsize=HOUSE_STYLE["tick_size"] - 1)
    ax.set_xlim(-0.5, len(Q2_ARMS) - 0.5)
    ax.set_ylim(-0.03, 0.85)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])

    # ---------------- Panel C ----------------
    ax = axes[2]
    ax.axhspan(0.0, CLIFF, color=PALETTE["orange_light"], alpha=0.30, zorder=0)
    ax.axhline(CLIFF, ls="--", lw=0.9, color=PALETTE["gray"], zorder=1)
    for arm, ls in ARM_LS_Q3.items():
        for land in ("mgstd5", "noisypr5"):
            d = side[(side["panel"] == "C") & (side["arm"] == arm)
                     & (side["landscape"] == land)].sort_values("step")
            _require(len(d) == 1601, f"panel C {arm}/{land}: {len(d)} rows")
            ax.plot(d["step"], d["value"], color=LAND_COLOR[land], ls=ls,
                    lw=1.3, label=f"{ARM_LABEL_Q3[arm]}, {LAND_LABEL[land]}",
                    zorder=4)
            ax.fill_between(d["step"], d["band_lo"], d["band_hi"],
                            color=LAND_COLOR[land], alpha=0.08, linewidth=0,
                            zorder=2)
    _cosmetics(ax, HOUSE_STYLE,
               "C · Long-horizon equilibrium",
               "step $t$ (1600 = 20 generations)",
               "mean curiosity $\\bar{c}(t)$")
    ax.set_xlim(-16, 1616)
    ax.set_xticks([0, 400, 800, 1200, 1600])
    ax.set_ylim(-0.03, 0.85)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])

    # shared legend below (16 keys, compact; full decoding in footnote)
    handles, labels = [], []
    for a in axes:
        h, l = a.get_legend_handles_labels()
        handles += h
        labels += l
    handles.append(Line2D([], [], color=PALETTE["gray"], ls="-", lw=0.9,
                          alpha=0.45))
    labels.append("thin: sub-cliff share")
    handles.append(Line2D([], [], color=PALETTE["blue"], ls="--", lw=0.9))
    labels.append("policy target $\\bar{c}_{800} \\geq 0.40$")
    handles.append(Line2D([], [], color=PALETTE["gray"], ls="--", lw=0.9))
    labels.append("Stage-2 cliff $c = 0.2$")
    fig.legend(handles, labels, loc="lower center", ncol=9, fontsize=7.0,
               frameon=False, bbox_to_anchor=(0.5, 0.105), columnspacing=0.6,
               handletextpad=0.4)
    footnote = (
        "Series key -- Panel A: mixed = mixed funding (x = f_lot), damped "
        "= damped roulette (x = 1 - alpha); thin solid lines are the "
        "sub-cliff share (c <= 0.2). Panel C: visxp = vis_x_prestige, "
        "blend = geometric P/V blend beta = 0.5, V-stock = smoothed "
        "visibility (gamma_v = 0.933). Sources: "
        "data/darwinian_v3_policy/cells/ (34 cells x 20 seeds = 680 runs, "
        "ADR-0003 clock, sigma_c = 0.05, founder c ~ U(0,1)); Panel B "
        "N=20 references from data/darwinian_curiosity_v1/cells/ (same "
        "protocol, read-only). Aggregates in "
        "data/darwinian_v3_policy/analysis/; points are seed means, "
        "errorbars/bands +/- 95% CI (1.96*sd/sqrt(20)). "
        "Model-internal, not calibrated."
    )
    fig.text(0.01, 0.005, "\n".join(textwrap.wrap(footnote, width=170)),
             fontsize=HOUSE_STYLE["note_size"], color=PALETTE["gray"],
             va="bottom")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.90, bottom=0.34,
                        wspace=0.26)

    panels = [
        # NOTE: visual_qa's series counter prefers errorbar containers over
        # bare lines when both exist (the 4 thin sub-cliff lines are still
        # fully covered by the min/max and value-multiset checks, which read
        # every plotted value): expect the 4 errorbar series.
        {"ax": axes[0], "metric": "mean_curiosity", "expect_lines": 4,
         "points_per_line": 5, "sidecar": side[side["panel"] == "A"]},
        {"ax": axes[1], "metric": "mean_curiosity", "expect_lines": 4,
         "points_per_line": 4, "sidecar": side[side["panel"] == "B"],
         "filters": {"metric": "mean_curiosity"}},
        {"ax": axes[2], "metric": "mean_curiosity", "expect_lines": 6,
         "points_per_line": 1601, "sidecar": side[side["panel"] == "C"],
         "filters": {"metric": "mean_curiosity"}},
    ]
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
    print(build())
