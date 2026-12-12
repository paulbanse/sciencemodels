"""Publication 2x3 figure for darwinian_v2_paradigm_shock.

Saves ``output/report_notebook_v1/F_darwinian_v2_paradigm_shock.{png,pdf}``
plus its ``_data.csv`` sidecar, passing ``scripts/report_notebook/visual_qa.py``
with 0 failures.

Layout (2 rows x 3 columns):
  Row 1: mgstd5 (clean 2-Gaussian terrain)
  Row 2: noisypr5 (noisy terrain)
  Col A: post-shock cumulative harvest flow (t = 400..800), seed means +/- 95% CI
  Col B: discovery latency (steps after shock, right-censored at 400, mean +/- 95% CI)
         annotated with % of seeds discovering the new peak (Manhattan dist <= 2)
  Col C: post-shock fraction of injected 0.50 new-peak mass mined (mean +/- 95% CI)
"""
from __future__ import annotations

import os
import sys
import textwrap
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
RN = REPO / "scripts" / "report_notebook"
for _p in (str(REPO), str(SCRIPT_DIR), str(RN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from diagram_templates import (  # noqa: E402
    HOUSE_STYLE,
    PALETTE,
    _cosmetics,
    write_figure_data,
)
import visual_qa  # noqa: E402

from run_v2_paradigm_shock import (  # noqa: E402
    ANALYSIS_DIR,
    ARM_ORDER,
    LANDSCAPE_ORDER,
)

FNAME = "F_darwinian_v2_paradigm_shock"

ARM_STYLE = {
    "prestige":           (PALETTE["gray"],   "-",  "o", "prestige"),
    "non_heritable":      (PALETTE["blue"],   "--", "s", "non-heritable"),
    "vis_x_prestige":     (PALETTE["green"],  "-",  "^", "vis x prestige"),
    "visibility":         (PALETTE["orange"], "-",  "D", "visibility"),
    "visibility_lottery": (PALETTE["purple"], "-",  "v", "vis. lottery ($\\alpha$=0)"),
}

ARM_XTICK = {
    "prestige":           "prestige",
    "non_heritable":      "non-\nheritable",
    "vis_x_prestige":     "vis x\nprestige",
    "visibility":         "visibility",
    "visibility_lottery": "vis. lottery\n($\\alpha$=0)",
}

LAND_SHORT = {
    "mgstd5": "mgstd5",
    "noisypr5": "noisypr5",
}


def build_figure(outdir: str = "output/report_notebook_v1") -> dict:
    ptraj = pd.read_csv(ANALYSIS_DIR / "v2_post_shock_trajectories.csv")
    summ = pd.read_csv(ANALYSIS_DIR / "v2_arm_summary.csv")

    # Build unified sidecar matching visual_qa's exact data contract
    rows = []
    # Col A: post-shock cumulative harvest flow trajectories (t = 400..800)
    flow_traj = ptraj[ptraj["metric"] == "post_shock_cum_harvest_flow"].copy()
    for land in LANDSCAPE_ORDER:
        for arm in ARM_ORDER:
            sel = flow_traj[
                (flow_traj["landscape"] == land) & (flow_traj["arm"] == arm)
            ].sort_values("step")
            assert len(sel) == 401, f"{land}/{arm} flow rows={len(sel)}"
            for _, r in sel.iterrows():
                rows.append(dict(
                    figure=FNAME,
                    metric="post_shock_cum_harvest_flow",
                    landscape=land,
                    arm=arm,
                    step=int(r["step"]),
                    value=float(r["value"]),
                    band_lo=float(r["ci_lo"]),
                    band_hi=float(r["ci_hi"]),
                    ci_lo=np.nan,
                    ci_hi=np.nan,
                    discovery_pct=np.nan,
                    n=int(r["n"]),
                ))

    # Col B: discovery latency + % discovered
    # Col C: post-shock fraction of new peak mined (injected 0.50 mass)
    for land in LANDSCAPE_ORDER:
        for arm in ARM_ORDER:
            r = summ[(summ["landscape"] == land) & (summ["arm"] == arm)].iloc[0]
            rows.append(dict(
                figure=FNAME,
                metric="discovery_latency",
                landscape=land,
                arm=arm,
                step=800,
                value=float(r["discovery_latency_mean"]),
                band_lo=np.nan,
                band_hi=np.nan,
                ci_lo=float(r["discovery_latency_ci_lo"]),
                ci_hi=float(r["discovery_latency_ci_hi"]),
                discovery_pct=float(r["discovery_pct"]),
                n=int(r["n_seeds"]),
            ))
            rows.append(dict(
                figure=FNAME,
                metric="post_shock_injected_fraction_mined",
                landscape=land,
                arm=arm,
                step=800,
                value=float(r["post_shock_injected_fraction_mined_mean"]),
                band_lo=np.nan,
                band_hi=np.nan,
                ci_lo=float(r["post_shock_injected_fraction_mined_ci_lo"]),
                ci_hi=float(r["post_shock_injected_fraction_mined_ci_hi"]),
                discovery_pct=float(r["discovery_pct"]),
                n=int(r["n_seeds"]),
            ))

    side = pd.DataFrame(rows)

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.0))
    x_pos = np.arange(len(ARM_ORDER), dtype=float)

    for i, land in enumerate(LANDSCAPE_ORDER):
        # --- Col A: post-shock cumulative harvest flow (t = 400..800)
        ax_a = axes[i, 0]
        for arm in ARM_ORDER:
            d = side[
                (side["landscape"] == land)
                & (side["metric"] == "post_shock_cum_harvest_flow")
                & (side["arm"] == arm)
            ].sort_values("step")
            color, ls, _mk, label = ARM_STYLE[arm]
            ax_a.plot(
                d["step"], d["value"], color=color, ls=ls, lw=1.6,
                label=label, zorder=4,
            )
            ax_a.fill_between(
                d["step"], d["band_lo"], d["band_hi"],
                color=color, alpha=0.12, linewidth=0, zorder=2,
            )
        _cosmetics(
            ax_a, HOUSE_STYLE,
            f"A · Post-shock harvest flow\n({LAND_SHORT[land]})",
            "step $t$ (shock at $t = 400$)" if i == 1 else "",
            "cumulative harvest flow ($\\Sigma \\Delta k$)",
        )
        ax_a.set_xlim(396, 804)
        ax_a.set_xticks([400, 500, 600, 700, 800])
        ax_a.set_ylim(-0.03, 0.56)
        ax_a.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])

        # --- Col B: discovery latency & % discovering new peak
        ax_b = axes[i, 1]
        db = side[
            (side["landscape"] == land)
            & (side["metric"] == "discovery_latency")
        ].set_index("arm").loc[ARM_ORDER].reset_index()
        for idx, arm in enumerate(ARM_ORDER):
            r = db.iloc[idx]
            color, _ls, mk, _label = ARM_STYLE[arm]
            val = float(r["value"])
            lo = float(r["ci_lo"])
            hi = float(r["ci_hi"])
            pct = float(r["discovery_pct"])
            ax_b.errorbar(
                [x_pos[idx]], [val],
                yerr=[[val - lo], [hi - val]],
                color=color, marker=mk, ls="none",
                markersize=6.0, capsize=3.5, elinewidth=1.4,
                zorder=4,
            )
            # Clean percentage found annotation directly above the errorbar cap
            ax_b.text(
                x_pos[idx], hi + 14.0, f"{pct:.0f}%",
                ha="center", va="bottom",
                fontsize=HOUSE_STYLE["tick_size"] - 1.5,
                color=color, fontweight="bold", zorder=5,
            )
        _cosmetics(
            ax_b, HOUSE_STYLE,
            f"B · Discovery latency & % found\n({LAND_SHORT[land]})",
            "" if i == 0 else "selection arm",
            "steps to discovery (lower = faster)",
        )
        ax_b.set_xlim(-0.55, len(ARM_ORDER) - 0.45)
        ax_b.set_xticks(x_pos)
        if i == 1:
            ax_b.set_xticklabels(
                [ARM_XTICK[a] for a in ARM_ORDER],
                fontsize=HOUSE_STYLE["tick_size"] - 1.5,
            )
        else:
            ax_b.set_xticklabels([])
        ax_b.set_ylim(-15, 275)
        ax_b.set_yticks([0, 50, 100, 150, 200, 250])

        # --- Col C: post-shock fraction of new peak mined
        ax_c = axes[i, 2]
        dc = side[
            (side["landscape"] == land)
            & (side["metric"] == "post_shock_injected_fraction_mined")
        ].set_index("arm").loc[ARM_ORDER].reset_index()
        for idx, arm in enumerate(ARM_ORDER):
            r = dc.iloc[idx]
            color, _ls, mk, _label = ARM_STYLE[arm]
            val = float(r["value"])
            lo = float(r["ci_lo"])
            hi = float(r["ci_hi"])
            ax_c.errorbar(
                [x_pos[idx]], [val],
                yerr=[[val - lo], [hi - val]],
                color=color, marker=mk, ls="none",
                markersize=6.0, capsize=3.5, elinewidth=1.4,
                zorder=4,
            )
        _cosmetics(
            ax_c, HOUSE_STYLE,
            f"C · New paradigm mass mined\n({LAND_SHORT[land]})",
            "" if i == 0 else "selection arm",
            "fraction of injected 0.50 peak mined",
        )
        ax_c.set_xlim(-0.55, len(ARM_ORDER) - 0.45)
        ax_c.set_xticks(x_pos)
        if i == 1:
            ax_c.set_xticklabels(
                [ARM_XTICK[a] for a in ARM_ORDER],
                fontsize=HOUSE_STYLE["tick_size"] - 1.5,
            )
        else:
            ax_c.set_xticklabels([])
        ax_c.set_ylim(0.0, 0.78)
        ax_c.set_yticks([0.0, 0.2, 0.4, 0.6])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=5, fontsize=8.5,
        frameon=False, bbox_to_anchor=(0.5, 0.082),
        columnspacing=1.5, handletextpad=0.5,
    )
    footnote = (
        "Sources: data/darwinian_v2_shock/ (10 cells x 20 seeds = 200 runs, H = 800, "
        "ADR-0003 clock, sigma_c = 0.05). At t = 400, a 2D torus Gaussian peak "
        "(std = 3.0, mass = 0.50) is injected at the tile maximizing min Manhattan "
        "distance to all active agents. Col A: cumulative post-shock harvest flow "
        "(bands +/- 95% CI). Col B: mean +/- 95% CI steps until first agent reaches "
        "Manhattan dist <= 2 (censored at 400 if unfound); bold labels show % of 20 "
        "seeds discovering the peak. Col C: exact fraction of the 0.50 injected mass "
        "mined over t = 401..800 (mean +/- 95% CI). Model-internal, not calibrated."
    )
    fig.text(
        0.01, 0.006, "\n".join(textwrap.wrap(footnote, width=155)),
        fontsize=HOUSE_STYLE["note_size"], color=PALETTE["gray"], va="bottom",
    )
    fig.subplots_adjust(
        left=0.065, right=0.985, top=0.90, bottom=0.225,
        hspace=0.42, wspace=0.28,
    )

    # Hardened visual QA check before saving
    panels = []
    for i, land in enumerate(LANDSCAPE_ORDER):
        panels.append({
            "ax": axes[i, 0],
            "metric": "post_shock_cum_harvest_flow",
            "expect_lines": 5,
            "points_per_line": 401,
            "sidecar": side,
            "filters": {"landscape": land},
            "ci_cols": ("value", "value"),
        })
        panels.append({
            "ax": axes[i, 1],
            "metric": "discovery_latency",
            "expect_lines": 5,
            "points_per_line": 1,
            "sidecar": side,
            "filters": {"landscape": land},
            "ci_cols": ("ci_lo", "ci_hi"),
        })
        panels.append({
            "ax": axes[i, 2],
            "metric": "post_shock_injected_fraction_mined",
            "expect_lines": 5,
            "points_per_line": 1,
            "sidecar": side,
            "filters": {"landscape": land},
            "ci_cols": ("ci_lo", "ci_hi"),
        })

    qa_report = visual_qa.assert_figure_clean(fig, panels)

    out = REPO / outdir
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"{FNAME}.png"
    pdf = out / f"{FNAME}.pdf"
    fig.savefig(png, dpi=HOUSE_STYLE["dpi"])
    fig.savefig(pdf)
    plt.close(fig)
    csv_path = write_figure_data(side, png)
    return {
        "png": str(png),
        "pdf": str(pdf),
        "data_csv": str(csv_path),
        "qa_total_failures": qa_report["_total"],
        "qa_relieved": qa_report.get("_relieved", []),
    }


if __name__ == "__main__":
    print(build_figure())
