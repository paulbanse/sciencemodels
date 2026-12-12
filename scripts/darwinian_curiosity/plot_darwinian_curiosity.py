"""Figures for the Darwinian curiosity pilot (CONT8 / IE-0008).

Builds the two publication-grade figures of the pilot from the analysis
CSVs under ``data/darwinian_curiosity_v1/analysis/`` (written by
``analyse_darwinian_curiosity.py``, itself computed from the checkpointed
cell trajectories):

  F_darwinian_curiosity_drift.{png,pdf}
      Trajectories over t = 0..800 of mean_curiosity (with the Stage-2
      cliff band c <= 0.2 shaded), harvested knowledge share and
      Corr(prestige, ideal merit), across the 4 fitness metrics plus the
      non-heritable control, for mgstd5 (top row) and noisypr5 (bottom).
      Headline mutation scale sigma_c = 0.05 (sigma_c = 0.02 lives in the
      analysis CSV and the report table).

  F_darwinian_interventions.{png,pdf}
      Paired deltas (mean +/- 95% CI over 20 seeds, same-seed pairing vs
      the Part-A baseline cell) on final mean_curiosity, final harvested
      share and time-mean Corr(prestige, ideal merit) for the CONT8
      countermeasures: PhD lottery (alpha = 0.5, 0.0), sabbatical
      (p_reloc = 0.02), prestige retention (gamma = 0.5, 1.0) and the
      junior-noise variants (sigma_c = 0.15, epsilon_junior = 0.30,
      random spawn).  Rows: the Part-B fitness metrics.

Both figures pass ``scripts/report_notebook/visual_qa.py`` with 0 failures
before being saved (rendered-artist data contract + collision-free layout
contract).  Every plotted value lives in the ``_data.csv`` sidecar next to
the PNG (house rule); CI bands are carried as ``band_lo``/``band_hi``.

Run:  MPLBACKEND=Agg python3 scripts/darwinian_curiosity/plot_darwinian_curiosity.py
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RN = REPO / "scripts" / "report_notebook"
for p in (str(REPO), str(RN)):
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

from run_darwinian_curiosity import OUT, PART_B_ARMS  # noqa: E402

ANALYSIS = OUT / "analysis"
CLIFF = 0.2

#: series identity for the drift figure
FIT_STYLE = {
    "prestige": (PALETTE["gray"], "-", "prestige"),
    "prestige_visibility": (PALETTE["purple"], "-", "prestige_visibility"),
    "vis_x_prestige": (PALETTE["green"], "-", "vis x prestige"),
    "visibility": (PALETTE["orange"], "-", "visibility"),
    "control": (PALETTE["blue"], "--", "non-heritable control"),
}
LAND_LABEL = {"mgstd5": "mgstd5 (2 Gaussians)", "noisypr5": "noisypr5 (noisy)"}
METRIC_LABEL = {
    "mean_curiosity": "mean curiosity $\\bar{c}(t)$",
    "percentage_knowledge_harvested": "harvested knowledge share",
    "corr_prestige_ideal_merit": "Corr(prestige, ideal merit)",
}
METRIC_SHORT = {
    "mean_curiosity": "Mean curiosity",
    "percentage_knowledge_harvested": "Harvested knowledge share",
    "corr_prestige_ideal_merit": "Corr(prestige, ideal merit)",
}
YTICKS = {
    "mean_curiosity": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    "percentage_knowledge_harvested": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    "corr_prestige_ideal_merit": [-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
}
ARM_LABEL = {
    "lottery_a05": "lottery $\\alpha$=0.5",
    "lottery_a00": "lottery $\\alpha$=0",
    "sabbatical_p02": "sabbatical",
    "retention_g05": "retention $\\gamma$=0.5",
    "retention_g10": "retention $\\gamma$=1.0",
    "mutation_s015": "mutation $\\sigma_c$=0.15",
    "junior_eps030": "junior $\\epsilon$=0.30",
    "spawn_random": "random spawn",
}
ARM_ORDER = list(PART_B_ARMS)
OUTCOME_LABEL = {
    "mean_curiosity": "$\\Delta$ final mean curiosity",
    "percentage_knowledge_harvested": "$\\Delta$ final harvested share",
    "corr_prestige_ideal_merit": "$\\Delta$ time-mean corr",
}
OUTCOME_SHORT = {
    "mean_curiosity": "final mean curiosity",
    "percentage_knowledge_harvested": "final harvested share",
    "corr_prestige_ideal_merit": "time-mean corr",
}
LAND_STYLE = {"mgstd5": (PALETTE["purple"], "o"), "noisypr5": (PALETTE["orange"], "s")}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# ------------------------------------------------------------ figure one
def build_drift(outdir: str = "output/report_notebook_v1") -> dict:
    FNAME = "F_darwinian_curiosity_drift"
    traj = pd.read_csv(ANALYSIS / "part_a_trajectories.csv")
    metrics = list(METRIC_LABEL)
    landscapes = ["mgstd5", "noisypr5"]

    # series table: (fitness, inherit, style-key) -> selection
    series = [(f, True, f) for f in
              ("prestige", "prestige_visibility", "vis_x_prestige", "visibility")]
    series.append(("visibility", False, "control"))   # non-heritable control

    rows = []
    for land in landscapes:
        for metric in metrics:
            for fit, inh, key in series:
                sel = traj[(traj["landscape"] == land) & (traj["metric"] == metric)
                           & (traj["fitness"] == fit)
                           & (traj["inherit_curiosity"] == inh)
                           & (traj["sigma_c"] == 0.05)].sort_values("step")
                _require(len(sel) == 801,
                         f"{land}/{metric}/{fit}/inh{inh}: {len(sel)} rows")
                for _, r in sel.iterrows():
                    rows.append(dict(figure=FNAME, metric=metric, landscape=land,
                                     series=key, step=int(r["step"]),
                                     value=r["value"],
                                     band_lo=r["ci_lo"], band_hi=r["ci_hi"],
                                     n=int(r["n"])))
    side = pd.DataFrame(rows)

    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.6))
    letters = "ABC"
    for i, land in enumerate(landscapes):
        for j, metric in enumerate(metrics):
            ax = axes[i, j]
            for fit, inh, key in series:
                d = side[(side["landscape"] == land) & (side["metric"] == metric)
                         & (side["series"] == key)].sort_values("step")
                color, ls, label = FIT_STYLE[key]
                ax.plot(d["step"], d["value"], color=color, ls=ls, lw=1.4,
                        label=label, zorder=4)
                ax.fill_between(d["step"], d["band_lo"], d["band_hi"],
                                color=color, alpha=0.10, linewidth=0, zorder=2)
            if metric == "mean_curiosity":
                ax.axhspan(0.0, CLIFF, color=PALETTE["orange_light"],
                           alpha=0.30, zorder=0)
                ax.axhline(CLIFF, ls="--", lw=0.9, color=PALETTE["gray"], zorder=1)
            _cosmetics(
                ax, HOUSE_STYLE,
                f"{letters[j]} · {METRIC_SHORT[metric]}\n({land})",
                "step $t$ (800 steps = 10 generations)",
                METRIC_LABEL[metric])
            ax.set_xlim(-8, 808)
            ax.set_xticks([0, 200, 400, 600, 800])
            ax.set_yticks(YTICKS[metric])
            if metric == "mean_curiosity":
                ax.set_ylim(-0.04, 1.04)
            elif metric == "percentage_knowledge_harvested":
                ax.set_ylim(-0.04, 1.04)
            else:
                ax.set_ylim(-0.32, 1.12)

    # cliff-band label in a data-free slot of each curiosity panel
    for i, land in enumerate(landscapes):
        ax = axes[i, 0]
        placed = False
        for x, y, va in ((0.22, 0.10, "center"), (0.45, 0.06, "center"),
                         (0.85, 0.10, "center"), (0.60, 0.16, "center")):
            t = ax.text(x * 800, y, "Stage-2 cliff $c \\leq 0.2$",
                        fontsize=HOUSE_STYLE["tick_size"] - 1,
                        color=PALETTE["gray"], ha="center", va=va, zorder=5)
            fig.canvas.draw()
            if not visual_qa.text_hits_data(ax, t):
                placed = True
                break
            t.remove()
        if not placed:
            raise AssertionError(f"no data-free cliff-label slot on {land}")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, 0.078), columnspacing=0.9,
               handletextpad=0.5)
    footnote = (
        "Sources: data/darwinian_curiosity_v1/cells/A_*.csv (20 cells x 20 "
        "seeds = 400 runs, H = 800, ADR-0003 clock), aggregated in "
        "data/darwinian_curiosity_v1/analysis/part_a_trajectories.csv; "
        "lines are seed means, bands +/- 95% CI (1.96*sd/sqrt(20)). "
        "Founder cohort c ~ U(0,1) (mean 0.5); sigma_c = 0.05; control = "
        "inherit_curiosity False (fresh U(0,1) draws) under the visibility "
        "fitness. Model-internal, not calibrated."
    )
    fig.text(0.01, 0.005, "\n".join(textwrap.wrap(footnote, width=150)),
             fontsize=HOUSE_STYLE["note_size"], color=PALETTE["gray"],
             va="bottom")
    fig.subplots_adjust(left=0.065, right=0.985, top=0.90, bottom=0.215,
                        hspace=0.72, wspace=0.28)

    _qa = {"expect_lines": 5, "points_per_line": 801, "sidecar": side}
    panels = []
    for i, land in enumerate(landscapes):
        for j, metric in enumerate(metrics):
            panels.append({"ax": axes[i, j], "metric": metric,
                           "filters": {"landscape": land}, **_qa})
    visual_qa.assert_figure_clean(fig, panels)

    out = REPO / outdir
    out.mkdir(parents=True, exist_ok=True)
    png, pdf = out / f"{FNAME}.png", out / f"{FNAME}.pdf"
    fig.savefig(png, dpi=HOUSE_STYLE["dpi"])
    fig.savefig(pdf)
    plt.close(fig)
    csv_path = write_figure_data(side, png)
    return {"png": str(png), "pdf": str(pdf), "data_csv": str(csv_path)}


# ------------------------------------------------------------ figure two
def build_interventions(outdir: str = "output/report_notebook_v1") -> dict:
    return _build_interventions("F_darwinian_interventions", True, outdir)


def build_interventions_v2(outdir: str = "output/report_notebook_v1") -> dict:
    """Publication variant: dot-and-whisker, no connecting line segments
    across the categorical intervention arms (the line between unrelated
    arms implied a continuum that does not exist)."""
    return _build_interventions("F_darwinian_interventions_v2", False, outdir)


def _build_interventions(FNAME: str, connect: bool,
                         outdir: str = "output/report_notebook_v1") -> dict:
    deltas = pd.read_csv(ANALYSIS / "part_b_deltas.csv")
    outcomes = list(OUTCOME_LABEL)
    fitness_metrics = sorted(deltas["fitness"].unique().tolist())
    landscapes = ["mgstd5", "noisypr5"]

    side = deltas.rename(columns={"delta": "value"}).assign(figure=FNAME)
    side["metric"] = side["outcome"]

    nrow, ncol = len(fitness_metrics), len(outcomes)
    fig, axes = plt.subplots(nrow, ncol, figsize=(11.6, 4.2 * nrow),
                             squeeze=False)
    letters = "ABC"
    for i, fit in enumerate(fitness_metrics):
        for j, outcome in enumerate(outcomes):
            ax = axes[i, j]
            x = np.arange(len(ARM_ORDER), dtype=float)
            for k, land in enumerate(landscapes):
                d = side[(side["fitness"] == fit) & (side["metric"] == outcome)
                         & (side["landscape"] == land)]
                d = d.set_index("arm").loc[ARM_ORDER].reset_index()
                _require(len(d) == len(ARM_ORDER) and d["value"].notna().all(),
                         f"{fit}/{outcome}/{land}: arm rows incomplete")
                color, mk = LAND_STYLE[land]
                off = -0.16 if k == 0 else 0.16
                ax.errorbar(x + off, d["value"],
                            yerr=np.vstack([d["value"] - d["ci_lo"],
                                            d["ci_hi"] - d["value"]]),
                            color=color, marker=mk,
                            ls=("-" if connect else "none"),
                            lw=(1.1 if connect else 0.0),
                            markersize=(4.6 if connect else 5.4),
                            capsize=2.4, elinewidth=0.9,
                            label=LAND_LABEL[land], zorder=4)
            ax.axhline(0.0, ls="--", lw=0.9, color=PALETTE["gray"], zorder=1)
            _cosmetics(ax, HOUSE_STYLE,
                       f"{letters[j]} · $\\Delta$ {OUTCOME_SHORT[outcome]}\n({fit})",
                       "", OUTCOME_LABEL[outcome])
            ax.set_xticks(x)
            if i == nrow - 1:
                ax.set_xticklabels([ARM_LABEL[a] for a in ARM_ORDER],
                                   fontsize=HOUSE_STYLE["tick_size"] - 2,
                                   rotation=90, ha="center", va="top")
            else:
                # stacked panels: arm key lives on the bottom row only, so
                # the vertical labels cannot collide with the titles below
                ax.set_xticklabels([])
            ax.set_xlim(-0.6, len(ARM_ORDER) - 0.4)
            # headroom so the top tick never meets the two-line title
            dp = side[(side["fitness"] == fit) & (side["metric"] == outcome)]
            y0 = min(0.0, float(dp["ci_lo"].min()))
            y1 = max(0.0, float(dp["ci_hi"].max()))
            span = max(y1 - y0, 1e-9)
            ax.set_ylim(y0 - 0.12 * span, y1 + 0.18 * span)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8.5,
               frameon=False, bbox_to_anchor=(0.5, 0.115))
    footnote = (
        "Paired deltas vs the Part-A baseline (alpha = 1.0, p_reloc = 0.0, "
        "gamma = 0.933, sigma_c = 0.05): same-seed differences, mean +/- "
        "95% CI over 20 seeds. Sources: "
        "data/darwinian_curiosity_v1/cells/{A,B}_*.csv (Part A + Part B = "
        "400 + 640 runs, H = 800, ADR-0003 clock), aggregated in "
        "data/darwinian_curiosity_v1/analysis/part_b_deltas.csv. "
        "Model-internal, not calibrated."
    )
    fig.text(0.01, 0.005, "\n".join(textwrap.wrap(footnote, width=150)),
             fontsize=HOUSE_STYLE["note_size"], color=PALETTE["gray"],
             va="bottom")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.30,
                        hspace=0.45, wspace=0.34)

    panels = []
    for i, fit in enumerate(fitness_metrics):
        for j, outcome in enumerate(outcomes):
            panels.append({"ax": axes[i, j], "metric": outcome,
                           "expect_lines": 2,
                           "points_per_line": len(ARM_ORDER),
                           "sidecar": side,
                           "filters": {"fitness": fit}})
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
    print(build_drift())
    print(build_interventions())
    print(build_interventions_v2())
