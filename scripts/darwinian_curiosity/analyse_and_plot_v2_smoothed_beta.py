"""Analysis and 2x2 publication figure for darwinian_v2_smoothed_beta.

Reads the 16 checkpointed cell CSVs under ``data/darwinian_v2_smoothed/cells/``
and writes:
  - ``data/darwinian_v2_smoothed/analysis/vstock_trajectories.csv``
  - ``data/darwinian_v2_smoothed/analysis/vstock_final_summary.csv``
  - ``data/darwinian_v2_smoothed/analysis/vstock_paired_deltas.csv``
  - ``data/darwinian_v2_smoothed/analysis/beta_final_summary.csv``
  - ``data/darwinian_v2_smoothed/analysis/beta_tipping_point.json``
  - ``output/report_notebook_v1/F_darwinian_v2_smoothed_beta.{png,pdf}``
  - ``output/report_notebook_v1/F_darwinian_v2_smoothed_beta_data.csv``

Passes ``scripts/report_notebook/visual_qa.py`` with 0 failures before saving.
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

REPO = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
RN_DIR = REPO / "scripts" / "report_notebook"
for _p in (str(REPO), str(SCRIPT_DIR), str(RN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib  # noqa: E402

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

from run_v2_smoothed_and_beta import (  # noqa: E402
    ANALYSIS_DIR,
    BETA_LEVELS,
    CELLS_DIR,
    CLIFF,
    GAMMA_V_LEVELS,
    SEEDS,
    STEPS,
    cell_list,
)

OUTCOMES = [
    "mean_curiosity",
    "std_curiosity",
    "pct_low_curiosity",
    "percentage_knowledge_harvested",
    "explored_percentage",
    "corr_prestige_ideal_merit",
    "top10pct_prestige_share",
]
LANDSCAPES = ["mgstd5", "noisypr5"]
LAND_LABEL = {
    "mgstd5": "mgstd5 (2 Gaussians)",
    "noisypr5": "noisypr5 (noisy)",
}
GV_STYLE = {
    "000": (PALETTE["orange"], "-", r"$\gamma_v = 0.0$ (instantaneous)"),
    "050": (PALETTE["blue"], "-", r"$\gamma_v = 0.5$"),
    "933": (PALETTE["purple"], "-", r"$\gamma_v = 0.933$ (5-yr half-life)"),
}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _mean_ci(v: np.ndarray) -> tuple[float, float, float]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    m = float(v.mean())
    half = 1.96 * float(v.std(ddof=1)) / np.sqrt(len(v))
    return m, m - half, m + half


def load_all_cells() -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = cell_list()
    v_frames, b_frames = [], []
    for c in cells:
        path = CELLS_DIR / f"{c['tag']}.csv"
        _require(path.is_file(), f"missing cell file {path}")
        d = pd.read_csv(path)
        _require(
            len(d) == len(SEEDS) * (STEPS + 1),
            f"{c['tag']}: expected {len(SEEDS) * (STEPS + 1)} rows, got {len(d)}",
        )
        _require(
            d["agent_seed"].nunique() == len(SEEDS),
            f"{c['tag']}: expected {len(SEEDS)} seeds, got {d['agent_seed'].nunique()}",
        )
        for k, v in c.items():
            d[k] = v
        if c["exp"] == "v_stock":
            v_frames.append(d)
        else:
            b_frames.append(d)
    return pd.concat(v_frames, ignore_index=True), pd.concat(
        b_frames, ignore_index=True
    )


def compute_vstock_outputs(vdf: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Per-step trajectories (mean_curiosity + pct_low_curiosity + harvest)
    traj_rows = []
    for (land, gv_lbl, gv_val, step), g in vdf.groupby(
        ["landscape", "gamma_v_label", "gamma_v", "step"]
    ):
        for metric in ("mean_curiosity", "pct_low_curiosity", "percentage_knowledge_harvested"):
            m, lo, hi = _mean_ci(g[metric].to_numpy())
            traj_rows.append(
                dict(
                    landscape=land,
                    gamma_v_label=gv_lbl,
                    gamma_v=float(gv_val),
                    step=int(step),
                    metric=metric,
                    value=m,
                    ci_lo=lo,
                    ci_hi=hi,
                    n=int(g["agent_seed"].nunique()),
                )
            )
    traj = pd.DataFrame(traj_rows)

    # Final summary at t = 800
    t_max = int(vdf["step"].max())
    fin_rows = []
    for (land, gv_lbl, gv_val), g in vdf.groupby(
        ["landscape", "gamma_v_label", "gamma_v"]
    ):
        fin = g[g["step"] == t_max]
        row = dict(
            landscape=land,
            gamma_v_label=gv_lbl,
            gamma_v=float(gv_val),
            n_seeds=int(fin["agent_seed"].nunique()),
        )
        for metric in OUTCOMES:
            m, lo, hi = _mean_ci(fin[metric].to_numpy())
            row[f"{metric}_final"] = m
            row[f"{metric}_final_ci"] = m - lo
        tm = g.groupby("agent_seed")["corr_prestige_ideal_merit"].mean()
        m, lo, hi = _mean_ci(tm.to_numpy())
        row["corr_prestige_ideal_merit_tmean"] = m
        row["corr_prestige_ideal_merit_tmean_ci"] = m - lo
        fin_rows.append(row)
    summary = pd.DataFrame(fin_rows).sort_values(["landscape", "gamma_v"])

    # Paired same-seed deltas vs gamma_v = 0.0
    delta_rows = []
    for land in LANDSCAPES:
        base = vdf[(vdf["landscape"] == land) & (vdf["gamma_v_label"] == "000")]
        base_fin = base[base["step"] == t_max].set_index("agent_seed")
        base_tm = base.groupby("agent_seed")["corr_prestige_ideal_merit"].mean()
        for gv_lbl, gv_val in GAMMA_V_LEVELS:
            if gv_lbl == "000":
                continue
            cur = vdf[(vdf["landscape"] == land) & (vdf["gamma_v_label"] == gv_lbl)]
            cur_fin = cur[cur["step"] == t_max].set_index("agent_seed")
            cur_tm = cur.groupby("agent_seed")["corr_prestige_ideal_merit"].mean()
            for outcome in (
                "mean_curiosity",
                "pct_low_curiosity",
                "percentage_knowledge_harvested",
                "corr_prestige_ideal_merit",
            ):
                if outcome == "corr_prestige_ideal_merit":
                    dv = (cur_tm - base_tm).dropna()
                else:
                    dv = (cur_fin[outcome] - base_fin[outcome]).dropna()
                _require(len(dv) == len(SEEDS), f"paired delta count mismatch {land}/{gv_lbl}/{outcome}")
                m, lo, hi = _mean_ci(dv.to_numpy())
                delta_rows.append(
                    dict(
                        landscape=land,
                        gamma_v_label=gv_lbl,
                        gamma_v=float(gv_val),
                        outcome=outcome,
                        delta=m,
                        ci_lo=lo,
                        ci_hi=hi,
                        n=len(dv),
                    )
                )
    deltas = pd.DataFrame(delta_rows)
    return traj, summary, deltas


def _linear_crossing(xs: np.ndarray, ys: np.ndarray, target: float = 0.5) -> float:
    """First crossing where ys moves from >= target to < target."""
    for i in range(len(xs) - 1):
        y0, y1 = float(ys[i]), float(ys[i + 1])
        if (y0 >= target >= y1) or (y0 <= target <= y1):
            if y1 == y0:
                return float(xs[i])
            frac = (target - y0) / (y1 - y0)
            return float(xs[i] + frac * (xs[i + 1] - xs[i]))
    return float("nan")


def compute_beta_outputs(bdf: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    t_max = int(bdf["step"].max())
    fin_rows = []
    for (land, b_lbl, b_val), g in bdf.groupby(["landscape", "beta_label", "beta"]):
        fin = g[g["step"] == t_max]
        row = dict(
            landscape=land,
            beta_label=b_lbl,
            beta=float(b_val),
            n_seeds=int(fin["agent_seed"].nunique()),
        )
        for metric in OUTCOMES:
            m, lo, hi = _mean_ci(fin[metric].to_numpy())
            row[f"{metric}_final"] = m
            row[f"{metric}_final_ci"] = m - lo
            row[f"{metric}_final_lo"] = lo
            row[f"{metric}_final_hi"] = hi
        tm = g.groupby("agent_seed")["corr_prestige_ideal_merit"].mean()
        m, lo, hi = _mean_ci(tm.to_numpy())
        row["corr_prestige_ideal_merit_tmean"] = m
        row["corr_prestige_ideal_merit_tmean_ci"] = m - lo
        fin_rows.append(row)
    summary = pd.DataFrame(fin_rows).sort_values(["landscape", "beta"])

    # Compute exact tipping point beta* where mean_curiosity(t=800) crosses 0.5
    tipping: dict[str, dict] = {}
    rng = np.random.default_rng(42)
    betas = np.array([b for _, b in BETA_LEVELS], dtype=float)
    n_boot = 5000

    for land in LANDSCAPES:
        sub = summary[summary["landscape"] == land].sort_values("beta")
        means = sub["mean_curiosity_final"].to_numpy(float)
        beta_star_lin = _linear_crossing(betas, means, target=0.5)

        # PCHIP cubic sensitivity check
        pchip = PchipInterpolator(betas, means)
        grid = np.linspace(0.0, 1.0, 10001)
        pvals = pchip(grid)
        beta_star_pchip = _linear_crossing(grid, pvals, target=0.5)

        # Paired seed-level bootstrap CI over 20 seeds
        # Build (20 x 5) matrix of final mean_curiosity per seed across beta
        fin_land = bdf[(bdf["landscape"] == land) & (bdf["step"] == t_max)]
        mat = np.zeros((len(SEEDS), len(betas)), dtype=float)
        for j, bval in enumerate(betas):
            col = (
                fin_land[np.isclose(fin_land["beta"], bval)]
                .sort_values("agent_seed")["mean_curiosity"]
                .to_numpy(float)
            )
            _require(len(col) == len(SEEDS), f"bootstrap matrix incomplete {land}/{bval}")
            mat[:, j] = col

        boot_stars = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(SEEDS), size=len(SEEDS))
            b_means = mat[idx].mean(axis=0)
            bs = _linear_crossing(betas, b_means, target=0.5)
            if np.isfinite(bs):
                boot_stars.append(bs)
        boot_arr = np.asarray(boot_stars, dtype=float)
        ci_lo = float(np.percentile(boot_arr, 2.5))
        ci_hi = float(np.percentile(boot_arr, 97.5))

        # Bracketing grid points
        bracket = None
        for i in range(len(betas) - 1):
            if means[i] >= 0.5 >= means[i + 1]:
                bracket = {
                    "beta_lo": float(betas[i]),
                    "mean_lo": float(means[i]),
                    "beta_hi": float(betas[i + 1]),
                    "mean_hi": float(means[i + 1]),
                }
                break

        tipping[land] = {
            "beta_star_linear": float(beta_star_lin),
            "beta_star_boot_ci95_lo": ci_lo,
            "beta_star_boot_ci95_hi": ci_hi,
            "beta_star_pchip": float(beta_star_pchip),
            "n_boot_valid": int(len(boot_arr)),
            "bracket": bracket,
        }
    return summary, tipping


def build_figure(
    traj: pd.DataFrame,
    beta_sum: pd.DataFrame,
    tipping: dict,
    outdir: str = "output/report_notebook_v1",
) -> dict:
    FNAME = "F_darwinian_v2_smoothed_beta"

    # Build unified sidecar matching visual_qa contracts
    side_rows = []
    # Col A: trajectories of mean_curiosity for gamma_v
    for land in LANDSCAPES:
        for gv_lbl, gv_val in GAMMA_V_LEVELS:
            sel = traj[
                (traj["landscape"] == land)
                & (traj["gamma_v_label"] == gv_lbl)
                & (traj["metric"] == "mean_curiosity")
            ].sort_values("step")
            _require(len(sel) == STEPS + 1, f"traj {land}/{gv_lbl}: {len(sel)} rows")
            for _, r in sel.iterrows():
                side_rows.append(
                    dict(
                        figure=FNAME,
                        panel="col_A",
                        metric="vstock_mean_curiosity",
                        landscape=land,
                        series=f"gamma_v_{gv_lbl}",
                        x=float(r["step"]),
                        value=float(r["value"]),
                        ci_lo=np.nan,
                        ci_hi=np.nan,
                        band_lo=float(r["ci_lo"]),
                        band_hi=float(r["ci_hi"]),
                        n=int(r["n"]),
                    )
                )

    # Col B: final mean_curiosity and sub-cliff share vs beta
    for land in LANDSCAPES:
        sel = beta_sum[beta_sum["landscape"] == land].sort_values("beta")
        _require(len(sel) == len(BETA_LEVELS), f"beta_sum {land}: {len(sel)} rows")
        for _, r in sel.iterrows():
            for ser, col in (
                ("mean_curiosity_final", "mean_curiosity"),
                ("pct_low_curiosity_final", "pct_low_curiosity"),
            ):
                m = float(r[f"{col}_final"])
                lo = float(r[f"{col}_final_lo"])
                hi = float(r[f"{col}_final_hi"])
                side_rows.append(
                    dict(
                        figure=FNAME,
                        panel="col_B",
                        metric="beta_final_curves",
                        landscape=land,
                        series=ser,
                        x=float(r["beta"]),
                        value=m,
                        ci_lo=lo,
                        ci_hi=hi,
                        band_lo=lo,
                        band_hi=hi,
                        n=int(r["n_seeds"]),
                    )
                )
    side = pd.DataFrame(side_rows)

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6))

    for i, land in enumerate(LANDSCAPES):
        # ---------------- Col A: smoothed visibility trajectories
        ax_a = axes[i, 0]
        for gv_lbl, _ in GAMMA_V_LEVELS:
            d = side[
                (side["panel"] == "col_A")
                & (side["landscape"] == land)
                & (side["series"] == f"gamma_v_{gv_lbl}")
            ].sort_values("x")
            color, ls, label = GV_STYLE[gv_lbl]
            ax_a.plot(
                d["x"], d["value"], color=color, ls=ls, lw=1.6, label=label, zorder=4
            )
            ax_a.fill_between(
                d["x"],
                d["band_lo"],
                d["band_hi"],
                color=color,
                alpha=0.12,
                linewidth=0,
                zorder=2,
            )
        ax_a.axhspan(0.0, CLIFF, color=PALETTE["orange_light"], alpha=0.28, zorder=0)
        ax_a.axhline(CLIFF, ls="--", lw=0.9, color=PALETTE["gray"], zorder=1)
        ax_a.axhline(0.5, ls=":", lw=0.9, color=PALETTE["gray"], zorder=1)
        _cosmetics(
            ax_a,
            HOUSE_STYLE,
            f"A{i + 1} · Smoothed visibility stock\n({LAND_LABEL[land]})",
            "step $t$ (800 steps = 10 generations)",
            r"mean curiosity $\bar{c}(t)$",
        )
        ax_a.set_xlim(-10, 810)
        ax_a.set_xticks([0, 200, 400, 600, 800])
        ax_a.set_ylim(-0.05, 1.05)
        ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

        # Place Stage-2 cliff label in a verified data-free slot
        placed_cliff = False
        for xf, yf in ((0.24, 0.08), (0.75, 0.08), (0.50, 0.06), (0.20, 0.14), (0.80, 0.88)):
            t = ax_a.text(
                xf * 800,
                yf,
                r"Stage-2 cliff $c \leq 0.2$",
                fontsize=HOUSE_STYLE["tick_size"] - 1,
                color=PALETTE["gray"],
                ha="center",
                va="center",
                zorder=5,
            )
            fig.canvas.draw()
            if not visual_qa.text_hits_data(ax_a, t):
                placed_cliff = True
                break
            t.remove()
        _require(placed_cliff, f"no data-free cliff label slot on Col A {land}")

        # ---------------- Col B: beta sweep + tipping point beta*
        ax_b = axes[i, 1]
        d_cur = side[
            (side["panel"] == "col_B")
            & (side["landscape"] == land)
            & (side["series"] == "mean_curiosity_final")
        ].sort_values("x")
        d_low = side[
            (side["panel"] == "col_B")
            & (side["landscape"] == land)
            & (side["series"] == "pct_low_curiosity_final")
        ].sort_values("x")

        ax_b.errorbar(
            d_cur["x"],
            d_cur["value"],
            yerr=np.vstack(
                [d_cur["value"] - d_cur["ci_lo"], d_cur["ci_hi"] - d_cur["value"]]
            ),
            color=PALETTE["green"],
            marker="o",
            ls="-",
            lw=1.6,
            markersize=5.2,
            capsize=3.0,
            elinewidth=1.0,
            label=r"final mean curiosity $\bar{c}_{800}$ ($\pm 95\%$ CI)",
            zorder=4,
        )
        ax_b.errorbar(
            d_low["x"],
            d_low["value"],
            yerr=np.vstack(
                [d_low["value"] - d_low["ci_lo"], d_low["ci_hi"] - d_low["value"]]
            ),
            color=PALETTE["orange"],
            marker="s",
            ls="--",
            lw=1.5,
            markersize=5.0,
            capsize=3.0,
            elinewidth=1.0,
            label=r"sub-cliff share $c \leq 0.2$ ($\pm 95\%$ CI)",
            zorder=4,
        )

        ax_b.axhspan(0.0, CLIFF, color=PALETTE["orange_light"], alpha=0.22, zorder=0)
        ax_b.axhline(0.5, ls=":", lw=1.0, color=PALETTE["gray"], zorder=1)
        ax_b.axhline(CLIFF, ls="--", lw=0.85, color=PALETTE["gray_light"], zorder=1)

        bstar = tipping[land]["beta_star_linear"]
        b_lo = tipping[land]["beta_star_boot_ci95_lo"]
        b_hi = tipping[land]["beta_star_boot_ci95_hi"]
        ax_b.axvspan(b_lo, b_hi, color=PALETTE["purple_light"], alpha=0.28, zorder=0)
        ax_b.axvline(bstar, ls="--", lw=1.25, color=PALETTE["purple"], zorder=2)

        _cosmetics(
            ax_b,
            HOUSE_STYLE,
            f"B{i + 1} · Continuous fitness blend tipping point\n({LAND_LABEL[land]})",
            r"visibility weight $\beta$  [$W_i = \tilde{P}_i^{1-\beta}\tilde{V}_i^{\beta}$]",
            r"final value at $t = 800$",
        )
        ax_b.set_xlim(-0.07, 1.07)
        ax_b.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        min_lo = float(min(d_cur["ci_lo"].min(), d_low["ci_lo"].min()))
        max_hi = float(max(d_cur["ci_hi"].max(), d_low["ci_hi"].max()))
        y_lo = min(-0.06, min_lo - 0.06)
        y_hi = max(1.06, max_hi + 0.06)
        ax_b.set_ylim(y_lo, y_hi)
        ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

        # Place beta* callout in a verified data-free slot
        b_text = f"$\\beta^* = {bstar:.2f}$\n(95% CI [{b_lo:.2f}, {b_hi:.2f}])"
        placed_b = False
        candidates = [
            (0.76, 0.86),
            (0.24, 0.88),
            (0.78, 0.88),
            (0.22, 0.34),
            (0.75, 0.14),
            (0.18, 0.90),
            (0.82, 0.74),
        ]
        for bx, by in candidates:
            t = ax_b.text(
                bx,
                by,
                b_text,
                fontsize=HOUSE_STYLE["tick_size"] - 1,
                color=PALETTE["purple"],
                ha="center",
                va="center",
                zorder=5,
            )
            fig.canvas.draw()
            if not visual_qa.text_hits_data(ax_b, t):
                placed_b = True
                break
            t.remove()
        _require(placed_b, f"no data-free beta* label slot on Col B {land}")

    # Two tidy column-aligned legends beneath the figure
    h_a, l_a = axes[0, 0].get_legend_handles_labels()
    h_b, l_b = axes[0, 1].get_legend_handles_labels()
    h_b.append(
        Line2D([0], [0], color=PALETTE["purple"], ls="--", lw=1.25)
    )
    l_b.append(r"tipping point $\beta^*$ (shaded 95% CI)")

    fig.legend(
        h_a,
        l_a,
        loc="lower center",
        ncol=3,
        fontsize=8.2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.105),
        columnspacing=1.2,
        handletextpad=0.5,
    )
    fig.legend(
        h_b,
        l_b,
        loc="lower center",
        ncol=3,
        fontsize=8.2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.068),
        columnspacing=1.2,
        handletextpad=0.5,
    )

    footnote = (
        "Sources: data/darwinian_v2_smoothed/cells/{vstock,beta}_*.csv "
        "(16 cells x 20 seeds = 320 runs, H = 800, ADR-0003 clock: N = 20, "
        "g = 0.25, fixed_span, tau_max = 80, gamma = 0.933, sigma_c = 0.05). "
        "Col A: seed means +/- 95% CI bands (1.96*sd/sqrt(20)). Col B: final "
        "means +/- 95% CI bars; beta* is the linear crossing of c_800 = 0.5 "
        "with 5,000-draw paired-seed bootstrap 95% CI. Model-internal, not calibrated."
    )
    fig.text(
        0.015,
        0.006,
        "\n".join(textwrap.wrap(footnote, width=142)),
        fontsize=HOUSE_STYLE["note_size"],
        color=PALETTE["gray"],
        va="bottom",
    )
    fig.subplots_adjust(
        left=0.075, right=0.98, top=0.905, bottom=0.225, hspace=0.52, wspace=0.28
    )

    # Visual QA contract verification
    panels = []
    for i, land in enumerate(LANDSCAPES):
        panels.append(
            {
                "ax": axes[i, 0],
                "metric": "vstock_mean_curiosity",
                "expect_lines": 3,
                "points_per_line": STEPS + 1,
                "sidecar": side,
                "filters": {"landscape": land, "panel": "col_A"},
                "ci_cols": ("__none__", "__none__"),
            }
        )
        panels.append(
            {
                "ax": axes[i, 1],
                "metric": "beta_final_curves",
                "expect_lines": 2,
                "points_per_line": len(BETA_LEVELS),
                "sidecar": side,
                "filters": {"landscape": land, "panel": "col_B"},
            }
        )
    visual_qa.assert_figure_clean(fig, panels)

    out = REPO / outdir
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"{FNAME}.png"
    pdf = out / f"{FNAME}.pdf"
    fig.savefig(png, dpi=HOUSE_STYLE["dpi"])
    fig.savefig(pdf)
    plt.close(fig)
    csv_path = write_figure_data(side, png)
    return {"png": str(png), "pdf": str(pdf), "data_csv": str(csv_path)}


def main() -> int:
    vdf, bdf = load_all_cells()
    traj, v_sum, v_deltas = compute_vstock_outputs(vdf)
    b_sum, tipping = compute_beta_outputs(bdf)

    traj.to_csv(ANALYSIS_DIR / "vstock_trajectories.csv", index=False)
    v_sum.to_csv(ANALYSIS_DIR / "vstock_final_summary.csv", index=False)
    v_deltas.to_csv(ANALYSIS_DIR / "vstock_paired_deltas.csv", index=False)
    b_sum.to_csv(ANALYSIS_DIR / "beta_final_summary.csv", index=False)
    (ANALYSIS_DIR / "beta_tipping_point.json").write_text(
        json.dumps(tipping, indent=2)
    )

    print("=== Experiment 1: Smoothed visibility stock (t = 800, 20 seeds) ===")
    for _, r in v_sum.iterrows():
        print(
            f"  {r['landscape']:>9} gamma_v={r['gamma_v']:.3f}: "
            f"c_800={r['mean_curiosity_final']:.3f} +/- {r['mean_curiosity_final_ci']:.3f} | "
            f"subcliff={r['pct_low_curiosity_final']:.3f} +/- {r['pct_low_curiosity_final_ci']:.3f} | "
            f"harvest={r['percentage_knowledge_harvested_final']:.3f} +/- {r['percentage_knowledge_harvested_final_ci']:.3f} | "
            f"corr_tm={r['corr_prestige_ideal_merit_tmean']:+.3f} | "
            f"top10={r['top10pct_prestige_share_final']:.3f}"
        )

    print("=== Experiment 1: Paired deltas vs gamma_v = 0.0 ===")
    for _, r in v_deltas.iterrows():
        print(
            f"  {r['landscape']:>9} gamma_v={r['gamma_v']:.3f} {r['outcome']:>32}: "
            f"{r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"
        )

    print("=== Experiment 2: Continuous fitness blend beta (t = 800, 20 seeds) ===")
    for _, r in b_sum.iterrows():
        print(
            f"  {r['landscape']:>9} beta={r['beta']:.2f}: "
            f"c_800={r['mean_curiosity_final']:.3f} +/- {r['mean_curiosity_final_ci']:.3f} | "
            f"subcliff={r['pct_low_curiosity_final']:.3f} +/- {r['pct_low_curiosity_final_ci']:.3f} | "
            f"harvest={r['percentage_knowledge_harvested_final']:.3f} +/- {r['percentage_knowledge_harvested_final_ci']:.3f} | "
            f"corr_tm={r['corr_prestige_ideal_merit_tmean']:+.3f} | "
            f"top10={r['top10pct_prestige_share_final']:.3f}"
        )

    print("=== Experiment 2: Tipping point beta* (c_800 = 0.5) ===")
    print(json.dumps(tipping, indent=2))

    fig_res = build_figure(traj, b_sum, tipping)
    print("=== Figure built & passed visual_qa ===", fig_res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
