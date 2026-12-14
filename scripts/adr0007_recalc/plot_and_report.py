"""Generate all recalculated figures (PNG + PDF) and markdown report for the
ADR-0006 + ADR-0007 (§A.1-A.2, P-0014, Module B B2/B3) recalculation suite
under both refill_mode="off" and refill_mode="random_cells".
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "data" / "adr0007_recalc_v1"
FIG_DIR = DATA_DIR / "figures"
REPORT_PATH = REPO / "output" / "reports" / "adr0007_recalc_v1.md"
N_AGENTS = 20
FIG_SUFFIX = ""

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 180,
})

TIER_STYLE = {
    "M0": ("#1B365D", "o", "-", "M0 (closed cohort)"),
    "M1_fixed": ("#0E6251", "s", "-", "M1 fixed (P_van)"),
    "M1_staggered": ("#2E86C1", "^", "--", "M1 staggered (P_van)"),
    "M2_l1": ("#7D3C98", "D", "-", "M2 (λ=1, B3 fix)"),
    "M2_l0": ("#C0392B", "v", ":", "M2 (λ=0, P^perc,van)"),
}

ARM_STYLE = {
    "omega0_output": ("#0E6251", "-", "ω=0 (active output)"),
    "peer_default": ("#512E5F", "-", "Peer view (default)"),
    "omega05_blend": ("#D68910", "--", "ω=0.5 (planner 50/50)"),
    "omega1_vis": ("#B03A2E", "-", "ω=1 (active visibility)"),
    "control": ("#566573", ":", "Control (non-heritable)"),
}

LS_STYLE = {
    "randominit": ("#566573", "o", "randominit"),
    "mgstd5": ("#1B365D", "s", "mgstd5 (2 peaks)"),
    "mg6": ("#0E6251", "^", "mg6 (6 peaks)"),
    "noisypr5": ("#B03A2E", "D", "noisypr5 (noisy)"),
}


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_stem = f"{stem}{FIG_SUFFIX}"
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _n_tag() -> str:
    return f"N = {N_AGENTS}, g_base = {N_AGENTS / 80.0:.3g}"


def _mean_ci95(s: pd.Series) -> tuple[float, float]:
    vals = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if vals.size == 0:
        return np.nan, np.nan
    m = float(vals.mean())
    se = float(vals.std(ddof=1) / math.sqrt(vals.size)) if vals.size > 1 else 0.0
    return m, 1.96 * se


def _ols_tilt_deg(df: pd.DataFrame, val_col: str) -> float:
    """Angle in degrees from delta-axis (0=purely vertical in xi, 90=purely horizontal in delta)."""
    sub = df[["xi", "delta", val_col]].dropna()
    X = np.column_stack([np.ones(len(sub)), sub["xi"].to_numpy(), sub["delta"].to_numpy()])
    y = sub[val_col].to_numpy()
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    b_xi, b_delta = coef[1], coef[2]
    # Tilt from vertical = atan2(|b_delta|, |b_xi|) in degrees (0 deg = perfectly vertical!)
    return float(math.degrees(math.atan2(abs(b_delta), abs(b_xi))))


def _estimate_omega_star(omegas: np.ndarray, c_means: np.ndarray, ref_c: float = 0.50) -> float:
    """First omega where mean curiosity crosses below ref_c (linear interpolation)."""
    for i in range(len(omegas) - 1):
        if c_means[i] >= ref_c and c_means[i + 1] <= ref_c:
            denom = c_means[i] - c_means[i + 1]
            if denom == 0:
                return float(omegas[i])
            frac = (c_means[i] - ref_c) / denom
            return float(omegas[i] + frac * (omegas[i + 1] - omegas[i]))
    return float("nan")


# =====================================================================
# PAPER 1 FIGURES
# =====================================================================

def plot_p1_fig1_and_fig18() -> dict[str, Any]:
    df = pd.read_csv(DATA_DIR / "p1_fig1_fig18.csv")
    summary: dict[str, Any] = {}

    # --- Fig. 1 (2x2: off/random_cells x harvest/alignment) ---
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True)
    for r, refill in enumerate(("off", "random_cells")):
        sub = df[df["refill"] == refill]
        r_lbl = "Depletable (refill = off)" if refill == "off" else "Random Refill (ADR-0005 random_cells)"
        for tname in ("M0", "M1_fixed", "M1_staggered", "M2_l1", "M2_l0"):
            col, mk, ls, lbl = TIER_STYLE[tname]
            tsub = sub[sub["tier"] == tname]
            xis = sorted(tsub["xi"].unique())
            hm, hci, cm, cci = [], [], [], []
            for xi in xis:
                g = tsub[tsub["xi"] == xi]
                m1, e1 = _mean_ci95(g["harvest_success"])
                m2, e2 = _mean_ci95(g["c_ideal_tm"])
                hm.append(m1); hci.append(e1); cm.append(m2); cci.append(e2)
            axes[r, 0].errorbar(xis, hm, yerr=hci, color=col, marker=mk, ls=ls, ms=4.5, lw=1.6, label=lbl, capsize=2)
            axes[r, 1].errorbar(xis, cm, yerr=cci, color=col, marker=mk, ls=ls, ms=4.5, lw=1.6, label=lbl, capsize=2)
            summary[f"{refill}_{tname}"] = {
                "h_01": hm[1], "h_05": hm[5], "h_09": hm[9],
                "c_01": cm[1], "c_05": cm[5], "c_09": cm[9],
            }
        axes[r, 0].set_title(f"{r_lbl} — (a) Harvest Success (Total Harvest / K₀)")
        axes[r, 1].set_title(f"{r_lbl} — (b) Time-Mean Corr(P_out, M*)")
        axes[r, 0].set_ylabel("Total harvest / initial mass")
        axes[r, 1].set_ylabel("Corr(prestige, ideal merit)")
        axes[r, 1].axhline(0.0, color="gray", lw=0.8, ls="--")
    axes[1, 0].set_xlabel("Visibility weight ξ = 1 − β")
    axes[1, 1].set_xlabel("Visibility weight ξ = 1 − β")
    axes[0, 0].legend(loc="lower left", frameon=True, framealpha=0.9)
    fig.suptitle(f"Paper 1 — Figure 1 Recalculated [{_n_tag()}] (ADR-0006 + ADR-0007)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "P1_Fig1_two_stage_scale")

    # --- Fig. 18 (2x3: off/random_cells x harvest / alignment / team size) ---
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.2), sharex=True)
    for r, refill in enumerate(("off", "random_cells")):
        sub = df[df["refill"] == refill]
        r_lbl = "Depletable (off)" if refill == "off" else "Random Refill (random_cells)"
        for tname in ("M0", "M1_fixed", "M1_staggered", "M2_l1", "M2_l0"):
            col, mk, ls, lbl = TIER_STYLE[tname]
            tsub = sub[sub["tier"] == tname]
            xis = sorted(tsub["xi"].unique())
            hm, cm, tm = [], [], []
            for xi in xis:
                g = tsub[tsub["xi"] == xi]
                hm.append(g["harvest_success"].mean())
                cm.append(g["c_ideal_tm"].mean())
                tm.append(g["team_tm"].mean())
            axes[r, 0].plot(xis, hm, color=col, marker=mk, ls=ls, ms=4, lw=1.6, label=lbl)
            axes[r, 1].plot(xis, cm, color=col, marker=mk, ls=ls, ms=4, lw=1.6, label=lbl)
            if tname != "M1_staggered":
                axes[r, 2].plot(xis, tm, color=col, marker=mk, ls=ls, ms=4, lw=1.6, label=lbl)
        axes[r, 0].set_title(f"{r_lbl} — (a) Harvest Success")
        axes[r, 1].set_title(f"{r_lbl} — (b) Corr(P_out, M*)")
        axes[r, 2].set_title(f"{r_lbl} — (c) Mean Co-Harvest Team Size")
        axes[r, 0].set_ylabel("Total harvest / K₀")
        axes[r, 1].set_ylabel("Time-mean Corr(P_out, M*)")
        axes[r, 2].set_ylabel(f"Mean team size (N={N_AGENTS} tiers)")
        axes[r, 1].axhline(0.0, color="gray", lw=0.8, ls="--")
    for c in range(3):
        axes[1, c].set_xlabel("Visibility weight ξ = 1 − β")
    axes[0, 2].legend(loc="upper left", frameon=True, framealpha=0.9)
    fig.suptitle(f"Paper 1 — Figure 18 Recalculated [{_n_tag()}] (M2 Pull=1, Active Peer Status γ=0.933, B3 Fix)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "P1_Fig18_m2_visibility_axis")
    return summary


def plot_p1_fig1b() -> dict[str, Any]:
    df = pd.read_csv(DATA_DIR / "p1_fig1b.csv")
    tilts: dict[str, float] = {}
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 6.8))
    xis = sorted(df["xi"].unique())
    deltas = sorted(df["delta"].unique())

    for r, refill in enumerate(("off", "random_cells")):
        sub = df[df["refill"] == refill]
        r_lbl = "off" if refill == "off" else "random_cells"
        specs = [
            ("M0", "harvest_success", "viridis", "M0 Harvest"),
            ("M0", "c_ideal_tm", "RdBu_r", "M0 Corr(P_out, M*)"),
            ("M1_fixed", "harvest_success", "viridis", "M1 (P_van) Harvest"),
            ("M1_fixed", "c_ideal_tm", "RdBu_r", "M1 (P_van) Corr(P_out, M*)"),
        ]
        for c_idx, (tier, col, cmap, title) in enumerate(specs):
            tsub = sub[sub["tier"] == tier]
            piv = tsub.pivot_table(index="delta", columns="xi", values=col, aggfunc="mean").loc[deltas, xis]
            tilt = _ols_tilt_deg(tsub, col)
            tilts[f"{refill}_{tier}_{col}"] = tilt
            ax = axes[r, c_idx]
            im = ax.imshow(
                piv.to_numpy(),
                origin="lower",
                aspect="auto",
                cmap=cmap,
                extent=[min(xis), max(xis), min(deltas), max(deltas)],
            )
            ax.set_title(f"{r_lbl} | {title}\n(tilt from vertical: {tilt:.1f}°)", fontsize=9.2)
            if r == 1:
                ax.set_xlabel("Visibility weight ξ = 1 − β")
            if c_idx == 0:
                ax.set_ylabel("Prestige weight δ in T")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(f"Paper 1 — Figure 1b Recalculated [{_n_tag()}] (Cobb–Douglas T = V^(1−δ)Π^δ + P_van Entry)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, "P1_Fig1b_attraction_heatmap")
    return tilts


def plot_p1_fig2() -> dict[str, Any]:
    df = pd.read_csv(DATA_DIR / "p1_fig2.csv")
    summary: dict[str, Any] = {}
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2), sharex=True)
    g_vals = sorted(df["g"].unique())
    palette = ["#2E86C1", "#0E6251", "#B03A2E"]
    mult_labels = ["0.5×", "1.0×", "2.0×"]
    for r, refill in enumerate(("off", "random_cells")):
        sub = df[df["refill"] == refill]
        r_lbl = "Depletable (off)" if refill == "off" else "Random Refill (random_cells)"
        for gi, g in enumerate(g_vals):
            col = palette[gi % len(palette)]
            mlbl = mult_labels[gi] if gi < len(mult_labels) else f"g={g}"
            for delta, ls in ((1.0, "-"), (0.0, "--")):
                gsub = sub[(sub["g"] == g) & (sub["delta"] == delta)]
                xis = sorted(gsub["xi"].unique())
                f_m, f_e, c_m, c_e = [], [], [], []
                for xi in xis:
                    xsub = gsub[gsub["xi"] == xi]
                    m1, e1 = _mean_ci95(xsub["ideal_loss_fin"])
                    m2, e2 = _mean_ci95(xsub["ideal_loss_cum"])
                    f_m.append(m1); f_e.append(e1); c_m.append(m2); c_e.append(e2)
                lbl = f"{mlbl} (g={g:g}), δ={int(delta)}"
                axes[r, 0].errorbar(xis, f_m, yerr=f_e, color=col, ls=ls, marker="o", ms=3.5, lw=1.4, label=lbl, capsize=2)
                axes[r, 1].errorbar(xis, c_m, yerr=c_e, color=col, ls=ls, marker="o", ms=3.5, lw=1.4, label=lbl, capsize=2)
                if delta == 1.0:
                    summary[f"{refill}_mult{mlbl}"] = {
                        "g": float(g),
                        "cum_loss_xi0": c_m[0], "cum_loss_xi06": c_m[3], "cum_loss_xi10": c_m[-1],
                        "cum_loss_mean": float(np.mean(c_m)),
                    }
        axes[r, 0].set_title(f"{r_lbl} — (a) Terminal 1-Step Ideal Loss")
        axes[r, 1].set_title(f"{r_lbl} — (b) Cumulative Ideal Loss (H=200)")
        axes[r, 0].set_ylabel("Terminal loss −Σ M*")
        axes[r, 1].set_ylabel("Cumulative loss −Σ_t Σ M*")
    axes[1, 0].set_xlabel("Visibility weight ξ = 1 − β")
    axes[1, 1].set_xlabel("Visibility weight ξ = 1 − β")
    axes[0, 1].legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9)
    fig.suptitle(f"Paper 1 — Figure 2 Recalculated [{_n_tag()}] (M1 Fixed-Span with Active P_van Entry)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "P1_Fig2_welfare_loss")
    return summary


def plot_p1_fig3() -> dict[str, Any]:
    with open(DATA_DIR / "p1_fig3_snapshots.json") as f:
        snaps = json.load(f)
    by_key = {(s["meta"]["refill"], s["meta"]["xi"]): s["snapshot"] for s in snaps}
    summary: dict[str, Any] = {}
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.6))
    for r, refill in enumerate(("off", "random_cells")):
        r_lbl = "off" if refill == "off" else "random_cells"
        for c_idx, xi in enumerate((0.1, 0.7, 0.9)):
            sp = by_key[(refill, xi)]
            grid = np.asarray(sp["k_grid"], dtype=np.float64)
            ax = axes[r, c_idx]
            ax.imshow(np.sqrt(np.maximum(grid, 0.0)).T, origin="lower", cmap="YlGnBu")
            counts: dict[tuple[int, int], int] = {}
            for x, y in sp["positions"]:
                counts[(x, y)] = counts.get((x, y), 0) + 1
            for (x, y), cnt in counts.items():
                ax.scatter(x, y, s=22 + 24 * cnt, color="#C0392B", edgecolors="white", lw=0.8, alpha=0.9)
            ax.set_title(
                f"{r_lbl} | ξ={xi}\n"
                f"H={sp['harvest_success']:.3f}, expl={sp['explored']:.2f}, max_cl={sp['max_cluster']}",
                fontsize=9.2,
            )
            ax.set_xticks([]); ax.set_yticks([])
            summary[f"{refill}_xi{xi}"] = {
                "harvest": sp["harvest_success"], "explored": sp["explored"], "max_cluster": sp["max_cluster"]
            }
    fig.suptitle(f"Paper 1 — Figure 3 Recalculated [N = {N_AGENTS}] (Spatial Snapshots on Noisy2, M0, t=80)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, "P1_Fig3_spatial_snapshots")
    return summary


def plot_p1_fig4() -> dict[str, Any]:
    with open(DATA_DIR / "p1_fig4_series.json") as f:
        srows = json.load(f)
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.0), sharex=True)
    xi_colors = {0.1: "#1B365D", 0.5: "#0E6251", 0.7: "#D68910", 0.9: "#B03A2E"}
    summary: dict[str, Any] = {}
    for r, refill in enumerate(("off", "random_cells")):
        r_lbl = "Depletable (off)" if refill == "off" else "Random Refill (random_cells)"
        for xi in (0.1, 0.5, 0.7, 0.9):
            matched = [s for s in srows if s["meta"]["refill"] == refill and s["meta"]["xi"] == xi]
            H_mat = np.array([m["ts_harvest"] for m in matched], dtype=np.float64)
            E_mat = np.array([m["ts_explored"] for m in matched], dtype=np.float64)
            steps = np.arange(1, H_mat.shape[1] * 2 + 1, 2)
            for c_idx, mat in enumerate((H_mat, E_mat)):
                mean = mat.mean(axis=0)
                ci = 1.96 * mat.std(axis=0, ddof=1) / math.sqrt(mat.shape[0])
                axes[r, c_idx].plot(steps, mean, color=xi_colors[xi], lw=1.7, label=f"ξ={xi}")
                axes[r, c_idx].fill_between(steps, mean - ci, mean + ci, color=xi_colors[xi], alpha=0.14)
            summary[f"{refill}_xi{xi}"] = {
                "h_200": float(H_mat[:, -1].mean()), "e_200": float(E_mat[:, -1].mean())
            }
        axes[r, 0].axhline(0.10, color="gray", ls=":", lw=1.0)
        axes[r, 0].set_title(f"{r_lbl} — (a) Harvest Success Trajectory")
        axes[r, 1].set_title(f"{r_lbl} — (b) Explored Grid Share")
        axes[r, 0].set_ylabel("Total harvest / K₀")
        axes[r, 1].set_ylabel("Explored share")
    axes[1, 0].set_xlabel("Step t"); axes[1, 1].set_xlabel("Step t")
    axes[0, 0].legend(loc="upper left", frameon=True, framealpha=0.9)
    fig.suptitle(f"Paper 1 — Figure 4 Recalculated [N = {N_AGENTS}] (M0 Temporal Trajectories on Noisy2, H=200)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "P1_Fig4_temporal_trajectories")
    return summary


def plot_p1_fig5() -> dict[str, Any]:
    df = pd.read_csv(DATA_DIR / "p1_fig5.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.0))
    lss = ["randominit", "mgstd5", "mg6", "noisypr5"]
    x = np.arange(len(lss))
    w = 0.35
    summary: dict[str, Any] = {}
    for r, refill in enumerate(("off", "random_cells")):
        sub = df[df["refill"] == refill]
        r_lbl = "Depletable (off)" if refill == "off" else "Random Refill (random_cells)"
        for c_idx, (col, ylabel, title) in enumerate([
            ("step_10pct", "Steps to 10% harvest", "(a) Discovery Speed (Steps to 10%)"),
            ("c_ideal_fin", "Final Corr(P_out, M*)", "(b) Final Merit Alignment"),
        ]):
            for offset, cohort, color, lbl in [
                (-w / 2, "mixed", "#0E6251", "Mixed c ~ U(0,1)"),
                (+w / 2, "homog_0.5", "#1B365D", "Homogeneous c = 0.5"),
            ]:
                ms, es = [], []
                for ls in lss:
                    m, e = _mean_ci95(sub[(sub["landscape"] == ls) & (sub["cohort"] == cohort)][col])
                    ms.append(m); es.append(e)
                axes[r, c_idx].bar(x + offset, ms, width=w, yerr=es, color=color, alpha=0.88, capsize=3, label=lbl)
                if col == "c_ideal_fin":
                    summary[f"{refill}_{cohort}_c_ideal"] = {ls: ms[i] for i, ls in enumerate(lss)}
                else:
                    summary[f"{refill}_{cohort}_t10"] = {ls: ms[i] for i, ls in enumerate(lss)}
            axes[r, c_idx].set_xticks(x); axes[r, c_idx].set_xticklabels(lss)
            axes[r, c_idx].set_ylabel(ylabel)
            axes[r, c_idx].set_title(f"{r_lbl} — {title}")
            if col == "c_ideal_fin":
                axes[r, c_idx].axhline(0.0, color="gray", ls="--", lw=0.8)
    axes[0, 1].legend(loc="upper right", frameon=True, framealpha=0.9)
    fig.suptitle(f"Paper 1 — Figure 5 Recalculated [N = {N_AGENTS}] (Mixed U(0,1) vs. Homogeneous c=0.5 Cohorts, M0)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "P1_Fig5_mixed_vs_homog")
    return summary


def plot_p1_fig6() -> dict[str, Any]:
    df = pd.read_csv(DATA_DIR / "p1_fig6.csv")
    with open(DATA_DIR / "p1_fig6_series.json") as f:
        srows = json.load(f)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    summary: dict[str, Any] = {}
    for r, refill in enumerate(("off", "random_cells")):
        sub = df[df["refill"] == refill]
        r_lbl = "Depletable (off)" if refill == "off" else "Random Refill (random_cells)"
        for ls in ("randominit", "mgstd5", "mg6", "noisypr5"):
            col, mk, lbl = LS_STYLE[ls]
            lsub = sub[sub["landscape"] == ls]
            cs = sorted(lsub["curiosity"].unique())
            ms, es = [], []
            for c in cs:
                m, e = _mean_ci95(lsub[lsub["curiosity"] == c]["top10_prestige"])
                ms.append(m); es.append(e)
            axes[r, 0].errorbar(cs, ms, yerr=es, color=col, marker=mk, ms=4, lw=1.6, label=lbl, capsize=2)
            # Lifecycle at c=0.6
            matched = [s for s in srows if s["meta"]["refill"] == refill and s["meta"]["landscape"] == ls]
            C_mat = np.array([m["ts_corr_ideal"] for m in matched], dtype=np.float64)
            steps = np.arange(1, C_mat.shape[1] * 5 + 1, 5)
            cm = np.nanmean(C_mat, axis=0)
            axes[r, 1].plot(steps, cm, color=col, lw=1.7, label=lbl)
            summary[f"{refill}_{ls}"] = {
                "top10_c06": ms[3], "c_ideal_t400": float(cm[-1])
            }
        axes[r, 0].axhline(0.10, color="gray", ls=":", lw=1.0, label="Exact equality (0.10)")
        axes[r, 0].set_title(f"{r_lbl} — (a) Closed-Cohort Top-10% Share")
        axes[r, 1].set_title(f"{r_lbl} — (b) 400-Step Alignment Lifecycle (c=0.6)")
        axes[r, 0].set_ylabel("Top-10% prestige share")
        axes[r, 1].set_ylabel("Corr(P_out, M*)")
        axes[r, 1].axhline(0.0, color="gray", ls="--", lw=0.8)
    axes[1, 0].set_xlabel("Curiosity β = c"); axes[1, 1].set_xlabel("Step t")
    axes[0, 0].legend(loc="upper right", frameon=True, framealpha=0.9)
    fig.suptitle(f"Paper 1 — Figure 6 Recalculated [N = {N_AGENTS}] (M0 Equality Floor & 400-Step Alignment Lifecycle)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "P1_Fig6_equality_lifecycle")
    return summary


# =====================================================================
# PAPER 2 SECTION 4 FIGURES
# =====================================================================

def plot_p2_fig3() -> dict[str, Any]:
    df = pd.read_csv(DATA_DIR / "p2_fig3.csv")
    with open(DATA_DIR / "p2_fig3_series.json") as f:
        srows = json.load(f)
    fig, axes = plt.subplots(4, 3, figsize=(13.8, 12.2), sharex=True)
    rows_spec = [
        ("mgstd5", "off", "mgstd5 | Depletable (off)"),
        ("mgstd5", "random_cells", "mgstd5 | Random Refill"),
        ("noisypr5", "off", "noisypr5 | Depletable (off)"),
        ("noisypr5", "random_cells", "noisypr5 | Random Refill"),
    ]
    summary: dict[str, Any] = {}
    for r, (ls, refill, rtitle) in enumerate(rows_spec):
        for arm in ("omega0_output", "peer_default", "omega05_blend", "omega1_vis", "control"):
            col, sty, lbl = ARM_STYLE[arm]
            matched = [s for s in srows if s["meta"]["landscape"] == ls and s["meta"]["refill"] == refill and s["meta"]["arm"] == arm]
            C_mat = np.array([m["ts_mean_c"] for m in matched], dtype=np.float64)
            H_mat = np.array([m["ts_harvest"] for m in matched], dtype=np.float64)
            R_mat = np.array([m["ts_corr_van"] for m in matched], dtype=np.float64)
            steps = np.arange(1, C_mat.shape[1] * 10 + 1, 10)
            for c_idx, mat in enumerate((C_mat, H_mat, R_mat)):
                mean = np.nanmean(mat, axis=0)
                ci = 1.96 * np.nanstd(mat, axis=0, ddof=1) / math.sqrt(mat.shape[0])
                axes[r, c_idx].plot(steps, mean, color=col, ls=sty, lw=1.7, label=lbl)
                axes[r, c_idx].fill_between(steps, mean - ci, mean + ci, color=col, alpha=0.12)
            sub = df[(df["landscape"] == ls) & (df["refill"] == refill) & (df["arm"] == arm)]
            summary[f"{ls}_{refill}_{arm}"] = {
                "c_fin": float(sub["c_fin"].mean()),
                "c_fin_sd": float(sub["c_fin"].std(ddof=1)),
                "subcliff_fin": float(sub["subcliff_fin"].mean()),
                "harvest_success": float(sub["harvest_success"].mean()),
                "c_van_tm": float(sub["c_van_tm"].mean()),
            }
        axes[r, 0].axhspan(0.0, 0.2, color="#C0392B", alpha=0.08)
        axes[r, 0].set_ylim(0, 1)
        axes[r, 0].set_ylabel(f"{rtitle}\nMean curiosity c̄")
        axes[r, 1].set_ylabel("Total harvest / K₀")
        axes[r, 2].set_ylabel("Corr(P_van, M*)")
        axes[r, 2].axhline(0.0, color="gray", ls="--", lw=0.8)
    axes[0, 0].set_title("(a) Mean Curiosity Trajectory c̄(t)")
    axes[0, 1].set_title("(b) Harvest Success (Total Harvest / K₀)")
    axes[0, 2].set_title("(c) Active Alignment Corr(P_van, M*)")
    for c_idx in range(3):
        axes[3, c_idx].set_xlabel("Step t (10 generations = 800 steps)")
    axes[0, 0].legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.5)
    fig.suptitle(f"Paper 2 Sec. 4 — Figure 3 Recalculated [{_n_tag()}] (Unified ADR-0007 §A.2 Flow-First, γ=0.933)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, "P2_Fig3_selection_bifurcation")
    return summary


def plot_p2_fig4(p2_f3_summary: dict[str, Any]) -> dict[str, Any]:
    df_a = pd.read_csv(DATA_DIR / "p2_fig4a.csv")
    df_b = pd.read_csv(DATA_DIR / "p2_fig4b.csv")
    with open(DATA_DIR / "p2_fig4a_series.json") as f:
        srows_a = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8))
    summary: dict[str, Any] = {}
    g_styles = {
        "gamma_0.0": ("#B03A2E", "-", "γ = 0.0 (instant)"),
        "gamma_0.5": ("#D68910", "--", "γ = 0.5"),
        "gamma_0.933": ("#1B365D", "-", "γ = 0.933 (5-yr)"),
    }
    ls_colors = {"mgstd5": "#0E6251", "noisypr5": "#B03A2E"}

    for r, refill in enumerate(("off", "random_cells")):
        r_lbl = "Depletable (off)" if refill == "off" else "Random Refill (random_cells)"
        # Left panel: decay sensitivity at omega = 1 (plot both terrains cleanly: mgstd5 solid/thick, noisypr5 dotted/thin)
        ax_l = axes[r, 0]
        for ls, lw_mul in (("mgstd5", 1.8), ("noisypr5", 1.2)):
            for gname, (col, sty, lbl) in g_styles.items():
                matched = [s for s in srows_a if s["meta"]["refill"] == refill and s["meta"]["landscape"] == ls and s["meta"]["gamma_label"] == gname]
                C_mat = np.array([m["ts_mean_c"] for m in matched], dtype=np.float64)
                steps = np.arange(1, C_mat.shape[1] * 10 + 1, 10)
                mean = C_mat.mean(axis=0)
                sub = df_a[(df_a["refill"] == refill) & (df_a["landscape"] == ls) & (df_a["gamma_label"] == gname)]
                summary[f"{refill}_{ls}_{gname}"] = {
                    "c_fin": float(sub["c_fin"].mean()),
                    "subcliff_fin": float(sub["subcliff_fin"].mean()),
                }
                tag = f"{lbl} ({ls})"
                ax_l.plot(steps, mean, color=col, ls=("-" if ls == "mgstd5" else ":"), lw=lw_mul, label=tag)
        ax_l.axhspan(0.0, 0.2, color="#C0392B", alpha=0.08)
        ax_l.axhline(0.5, color="gray", ls="--", lw=0.8)
        ax_l.set_ylim(0, 0.75)
        ax_l.set_ylabel("Mean curiosity c̄(t)")
        ax_l.set_title(f"{r_lbl} — (a) Decay Sensitivity at ω=1 (Pure Visibility)")

        # Right panel: continuous planner tipping point omega* at gamma=0.933
        ax_r = axes[r, 1]
        sub_b = df_b[df_b["refill"] == refill]
        for ls in ("mgstd5", "noisypr5"):
            lsub = sub_b[sub_b["landscape"] == ls]
            omegas = np.array(sorted(lsub["omega"].unique()), dtype=np.float64)
            cm, ce = [], []
            for om in omegas:
                m, e = _mean_ci95(lsub[lsub["omega"] == om]["c_fin"])
                cm.append(m); ce.append(e)
            cm_arr = np.array(cm)
            om_star = _estimate_omega_star(omegas, cm_arr, 0.50)
            summary[f"{refill}_{ls}_omega_star"] = om_star
            summary[f"{refill}_{ls}_omega_curve"] = {float(o): float(v) for o, v in zip(omegas, cm_arr)}
            ax_r.errorbar(
                omegas, cm_arr, yerr=ce, color=ls_colors[ls], marker="o", ms=4.5, lw=1.8, capsize=2.5,
                label=f"{ls} (ω* ≈ {om_star:.2f})" if np.isfinite(om_star) else f"{ls} (ω* n/a)",
            )
            # Overlay peer-view canonical default from Fig 3
            peer_c = p2_f3_summary[f"{ls}_{refill}_peer_default"]["c_fin"]
            ax_r.axhline(peer_c, color=ls_colors[ls], ls=":", lw=1.1, alpha=0.75, label=f"{ls} peer default ({peer_c:.2f})")
        ax_r.axhline(0.5, color="black", ls="--", lw=0.9, alpha=0.6)
        ax_r.axhspan(0.0, 0.2, color="#C0392B", alpha=0.08)
        ax_r.set_ylim(0, 0.85)
        ax_r.set_ylabel("Terminal mean curiosity c̄₈₀₀")
        ax_r.set_title(f"{r_lbl} — (b) Social-Planner Tipping Point ω* (γ=0.933)")
        ax_r.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)

    axes[1, 0].set_xlabel("Step t"); axes[1, 1].set_xlabel("Institutional visibility weight ω = 1 − θ")
    axes[0, 0].legend(loc="upper right", ncol=2, fontsize=7.0, frameon=True, framealpha=0.92)
    fig.suptitle(f"Paper 2 Sec. 4 — Figure 4 Recalculated [{_n_tag()}] (Unified Flow-First Decay & Tipping Point ω*)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "P2_Fig4_decay_and_tipping")
    return summary


def plot_p2_fig5() -> dict[str, Any]:
    df = pd.read_csv(DATA_DIR / "p2_fig5.csv")
    arms = [
        ("omega0_output", "ω=0\noutput"),
        ("control", "Control"),
        ("peer_default", "Peer\ndefault"),
        ("omega05_blend", "ω=0.5"),
        ("omega1_vis_g933", "ω=1\nγ=0.933"),
        ("omega1_vis_g0", "ω=1\nγ=0"),
        ("omega1_lottery", "ω=1\nlottery"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6))
    x = np.arange(len(arms))
    w = 0.36
    summary: dict[str, Any] = {}
    for r, refill in enumerate(("off", "random_cells")):
        sub = df[df["refill"] == refill]
        r_lbl = "Depletable (off)" if refill == "off" else "Random Refill (random_cells)"
        for c_idx, (col, ylabel, title) in enumerate([
            ("c_t400", "Mean curiosity at shock (c̄₄₀₀)", "(a) Pre-Shock Curiosity c̄₄₀₀"),
            ("shock_latency", "Discovery latency (steps)", "(b) Discovery Latency (max 400)"),
            ("shock_peak_mined_frac", "Fraction of 0.50 peak mined", "(c) New-Paradigm Mass Mined"),
        ]):
            for offset, ls, color in ((-w / 2, "mgstd5", "#0E6251"), (+w / 2, "noisypr5", "#B03A2E")):
                ms, es = [], []
                for ak, _ in arms:
                    g = sub[(sub["landscape"] == ls) & (sub["arm"] == ak)]
                    m, e = _mean_ci95(g[col])
                    ms.append(m); es.append(e)
                    summary.setdefault(f"{refill}_{ls}_{ak}", {})[col] = m
                axes[r, c_idx].bar(x + offset, ms, width=w, yerr=es, color=color, alpha=0.88, capsize=2.5, label=ls)
            axes[r, c_idx].set_xticks(x)
            axes[r, c_idx].set_xticklabels([a[1] for a in arms], fontsize=7.8)
            axes[r, c_idx].set_ylabel(ylabel)
            axes[r, c_idx].set_title(f"{r_lbl} — {title}")
    axes[0, 0].legend(loc="upper right", frameon=True, framealpha=0.9)
    fig.suptitle(f"Paper 2 Sec. 4 — Figure 5 Recalculated [{_n_tag()}] (Paradigm-Shift Shock +0.50 at t=400, Unified §A.2 Arms)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "P2_Fig5_paradigm_shock")
    return summary


def write_report(all_stats: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("---")
    lines.append('title: "ADR-0006 + ADR-0007 Recalculation Report: Paper 1 (Figs. 1, 1b, 2-6, 18) & Paper 2 Sec. 4 (Figs. 3-5) under Depletable and Random-Refill Regimes"')
    lines.append("version: 1.0")
    lines.append("date: 2026-12-14")
    lines.append("tags: [adr-0006, adr-0007, p-0014, recalculation, random-cells, darwinian, validation]")
    lines.append("project: sciencemodels")
    lines.append("---")
    lines.append("")
    lines.append("**Version 1.0** (December 2026)")
    lines.append("")
    lines.append("> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13). Isolated recalculation driver (`scripts/adr0007_recalc/`); zero edits to `sciencemodels/`. All numbers recomputed directly from CSVs under `data/adr0007_recalc_v1/`. Harvest success is uniformly reported as **total harvest / initial mass** (`cumulative_harvest_flow / total_initial_knowledge`) across both `refill = off` and `refill = random_cells` (`ADR-0005` mode 2, $m=1$ random cell/step, stock conservation error $\\le 10^{-14}$).")
    lines.append("")
    lines.append("# 1. Implemented Specification Summary")
    lines.append("")
    lines.append("- **`ADR-0006` Modules 1 & 2:** Two-stage Cobb--Douglas perceived tile merit $M^P_{a,t}$ with globalized-centroid visibility $V_{a,t}, \\Pi_{a,t}$ and Cobb--Douglas trendiness $T_{a,t} = V_{a,t}^{1-\\delta}\\Pi_{a,t}^\\delta$; harvested extraction $\\Delta k = h M^I$.")
    lines.append("- **`ADR-0007` §A.1:** Active recency-weighted output `prestige_vanishing` ($\\gamma = 0.5^{1/10} \\approx 0.933$) as canonical default recruitment stock (`entry_prestige_stock`) for `M1` and `M2`.")
    lines.append("- **`ADR-0007` §A.2 + Adopted `P-0014`:** Phase-2 synchronous exact contemporaneous means $\\bar{v}(t)$ and $\\bar{V}(t)$ (exact unit means $\\overline{\\tilde{v}} = \\overline{\\tilde{V}} = 1.0$ from step 1), feeding the unified Flow-First Cobb--Douglas operator $r_a(t;\\{\\theta_e\\}) = \\frac{1}{|E|}\\sum_{e\\in E} \\tilde{v}_a^{\\theta_e}\\tilde{V}_a^{1-\\theta_e}$ accumulated at canonical positive decay $\\gamma = 0.933$ (default = endogenous peer view $\\theta_{a'} = c_{a'}$; social planner = constant $\\theta \\equiv 1 - \\omega$).")
    lines.append("- **`ADR-0007` Module B (`B2` & `B3`):** Tier `M2` status stock uses the active peer-view stock at $\\gamma = 0.933$ (`prestige_visibility_vanishing`), and `current_local_merit` is refreshed for all living agents strictly *before* `metrics.dyadic_step()` runs.")
    lines.append("")

    # --- Paper 1 Fig 1 & 18 ---
    f1 = all_stats["p1_fig1"]
    lines.append("# 2. Paper 1 Recalculations (Figures 1, 1b, 2–6, and 18)")
    lines.append("")
    lines.append("## 2.1 Figures 1 & 18 — Two-Stage Proxy Failure & M2 Axis (`mgstd5`)")
    lines.append("")
    lines.append("| Refill | Tier | Harvest ($\\xi=0.1$) | Harvest ($\\xi=0.5$) | Harvest ($\\xi=0.9$) | Corr($P_{\\text{out}}, M^*$) ($\\xi=0.1$) | Corr ($\\xi=0.5$) | Corr ($\\xi=0.9$) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for refill in ("off", "random_cells"):
        for tname in ("M0", "M1_fixed", "M1_staggered", "M2_l1", "M2_l0"):
            d = f1[f"{refill}_{tname}"]
            lines.append(
                f"| `{refill}` | `{tname}` | `{d['h_01']:.3f}` | `{d['h_05']:.3f}` | `{d['h_09']:.3f}` | "
                f"`{d['c_01']:+.3f}` | `{d['c_05']:+.3f}` | `{d['c_09']:+.3f}` |"
            )
    lines.append("")
    lines.append("![P1 Fig 1](../../data/adr0007_recalc_v1/figures/P1_Fig1_two_stage_scale.png)")
    lines.append("")
    lines.append("![P1 Fig 18](../../data/adr0007_recalc_v1/figures/P1_Fig18_m2_visibility_axis.png)")
    lines.append("")

    # --- Paper 1 Fig 1b ---
    f1b = all_stats["p1_fig1b"]
    lines.append("## 2.2 Figure 1b — Attraction-Trias Heatmap (`mgstd5`, OLS Tilt from Vertical)")
    lines.append("")
    lines.append("| Refill | M0 Harvest Tilt | M0 Corr Tilt | M1 (`P_van`) Harvest Tilt | M1 (`P_van`) Corr Tilt |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for refill in ("off", "random_cells"):
        lines.append(
            f"| `{refill}` | `{f1b[f'{refill}_M0_harvest_success']:.2f}°` | `{f1b[f'{refill}_M0_c_ideal_tm']:.2f}°` | "
            f"`{f1b[f'{refill}_M1_fixed_harvest_success']:.2f}°` | `{f1b[f'{refill}_M1_fixed_c_ideal_tm']:.2f}°` |"
        )
    lines.append("")
    lines.append("![P1 Fig 1b](../../data/adr0007_recalc_v1/figures/P1_Fig1b_attraction_heatmap.png)")
    lines.append("")

    # --- Paper 1 Fig 2 ---
    f2 = all_stats["p1_fig2"]
    lines.append("## 2.3 Figure 2 — Welfare / Ideal-Merit Loss (`M1_fixed`, `P_van` entry, $\\delta=1$)")
    lines.append("")
    lines.append("| Refill | Entry rate $g$ | Cum. Loss ($\\xi=0.0$) | Cum. Loss ($\\xi=0.6$) | Cum. Loss ($\\xi=1.0$) | Mean Cum. Loss |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for refill in ("off", "random_cells"):
        for g in (0.125, 0.25, 0.5):
            d = f2[f"{refill}_g{g}"]
            lines.append(
                f"| `{refill}` | `{g}` | `{d['cum_loss_xi0']:.3f}` | `{d['cum_loss_xi06']:.3f}` | `{d['cum_loss_xi10']:.3f}` | `{d['cum_loss_mean']:.3f}` |"
            )
    lines.append("")
    lines.append("![P1 Fig 2](../../data/adr0007_recalc_v1/figures/P1_Fig2_welfare_loss.png)")
    lines.append("")

    # --- Paper 1 Figs 3-6 ---
    lines.append("## 2.4 Figures 3, 4, 5, and 6 — Closed-Cohort `M0` Benchmarks (`off` = Bit-Identical; `random_cells` Contrasted)")
    lines.append("")
    lines.append("![P1 Fig 3](../../data/adr0007_recalc_v1/figures/P1_Fig3_spatial_snapshots.png)")
    lines.append("")
    lines.append("![P1 Fig 4](../../data/adr0007_recalc_v1/figures/P1_Fig4_temporal_trajectories.png)")
    lines.append("")
    lines.append("![P1 Fig 5](../../data/adr0007_recalc_v1/figures/P1_Fig5_mixed_vs_homog.png)")
    lines.append("")
    lines.append("![P1 Fig 6](../../data/adr0007_recalc_v1/figures/P1_Fig6_equality_lifecycle.png)")
    lines.append("")

    # --- Paper 2 Sec. 4 Fig 3 ---
    p2f3 = all_stats["p2_fig3"]
    lines.append("# 3. Paper 2 Section 4 Recalculations (Unified `ADR-0007` §A.2 Evolutionary Loop, $\\gamma = 0.933$)")
    lines.append("")
    lines.append("## 3.1 Section 4, Figure 3 — Selection Bifurcation ($H = 800$, $N = 20$, $\\sigma_c = 0.05$, 15 seeds)")
    lines.append("")
    lines.append("| Landscape | Refill | Arm | $\\bar{c}_{800} \\pm$ SD | Share $c \\le 0.2$ | Harvest Success ($\\sum \\Delta k / K_0$) | Corr($P_{\\text{van}}, M^*$) |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
    for ls in ("mgstd5", "noisypr5"):
        for refill in ("off", "random_cells"):
            for arm in ("omega0_output", "peer_default", "omega05_blend", "omega1_vis", "control"):
                d = p2f3[f"{ls}_{refill}_{arm}"]
                lines.append(
                    f"| `{ls}` | `{refill}` | `{arm}` | `{d['c_fin']:.3f} ± {d['c_fin_sd']:.3f}` | "
                    f"`{d['subcliff_fin']:.3f}` | `{d['harvest_success']:.3f}` | `{d['c_van_tm']:+.3f}` |"
                )
    lines.append("")
    lines.append("![P2 Fig 3](../../data/adr0007_recalc_v1/figures/P2_Fig3_selection_bifurcation.png)")
    lines.append("")

    # --- Paper 2 Sec. 4 Fig 4 ---
    p2f4 = all_stats["p2_fig4"]
    lines.append("## 3.2 Section 4, Figure 4 — Decay Sensitivity & Social-Planner Tipping Point $\\omega^*$")
    lines.append("")
    lines.append("| Landscape | Refill | $\\bar{c}_{800}$ ($\\gamma=0.0, \\omega=1$) | $\\bar{c}_{800}$ ($\\gamma=0.5, \\omega=1$) | $\\bar{c}_{800}$ ($\\gamma=0.933, \\omega=1$) | Tipping Point $\\omega^*$ ($\\gamma=0.933$) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for ls in ("mgstd5", "noisypr5"):
        for refill in ("off", "random_cells"):
            c0 = p2f4[f"{refill}_{ls}_gamma_0.0"]["c_fin"]
            c5 = p2f4[f"{refill}_{ls}_gamma_0.5"]["c_fin"]
            c9 = p2f4[f"{refill}_{ls}_gamma_0.933"]["c_fin"]
            om = p2f4[f"{refill}_{ls}_omega_star"]
            om_s = f"`{om:.3f}`" if np.isfinite(om) else "`n/a`"
            lines.append(f"| `{ls}` | `{refill}` | `{c0:.3f}` | `{c5:.3f}` | `{c9:.3f}` | {om_s} |")
    lines.append("")
    lines.append("![P2 Fig 4](../../data/adr0007_recalc_v1/figures/P2_Fig4_decay_and_tipping.png)")
    lines.append("")

    # --- Paper 2 Sec. 4 Fig 5 ---
    p2f5 = all_stats["p2_fig5"]
    lines.append("## 3.3 Section 4, Figure 5 — Paradigm-Shift Shock (+0.50 Gaussian Peak at $t = 400$)")
    lines.append("")
    lines.append("| Landscape | Refill | Arm | Pre-Shock $\\bar{c}_{400}$ | Latency (steps) | Peak Mass Mined |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: |")
    for ls in ("mgstd5", "noisypr5"):
        for refill in ("off", "random_cells"):
            for arm in ("omega0_output", "control", "peer_default", "omega05_blend", "omega1_vis_g933", "omega1_vis_g0", "omega1_lottery"):
                d = p2f5[f"{refill}_{ls}_{arm}"]
                lines.append(
                    f"| `{ls}` | `{refill}` | `{arm}` | `{d['c_t400']:.3f}` | `{d['shock_latency']:.1f}` | `{d['shock_peak_mined_frac']:.3f}` |"
                )
    lines.append("")
    lines.append("![P2 Fig 5](../../data/adr0007_recalc_v1/figures/P2_Fig5_paradigm_shock.png)")
    lines.append("")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines))
    print(f"Wrote report to {REPORT_PATH} and figures to {FIG_DIR}", flush=True)


def run_for_cohort(n_agents: int, data_dir: Path, fig_dir: Path, suffix: str, write_md: bool = False) -> dict[str, Any]:
    global DATA_DIR, FIG_DIR, N_AGENTS, FIG_SUFFIX
    DATA_DIR = data_dir
    FIG_DIR = fig_dir
    N_AGENTS = n_agents
    FIG_SUFFIX = suffix

    stats: dict[str, Any] = {}
    stats["p1_fig1"] = plot_p1_fig1_and_fig18()
    stats["p1_fig1b"] = plot_p1_fig1b()
    stats["p1_fig2"] = plot_p1_fig2()
    stats["p1_fig3"] = plot_p1_fig3()
    stats["p1_fig4"] = plot_p1_fig4()
    stats["p1_fig5"] = plot_p1_fig5()
    stats["p1_fig6"] = plot_p1_fig6()
    stats["p2_fig3"] = plot_p2_fig3()
    stats["p2_fig4"] = plot_p2_fig4(stats["p2_fig3"])
    stats["p2_fig5"] = plot_p2_fig5()
    with open(DATA_DIR / f"summary_stats{suffix}.json", "w") as f:
        json.dump(stats, f, indent=2)
    if write_md:
        write_report(stats)
    print(f"Generated 11 figure plates for N={n_agents} (suffix='{suffix}') -> {FIG_DIR}", flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ADR-0007 recalculated figure plates.")
    parser.add_argument("--n-agents", type=int, default=20)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--fig-dir", type=str, default=str(REPO / "data" / "adr0007_recalc_v1" / "figures"))
    parser.add_argument("--suffix", type=str, default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else (
        REPO / "data" / "adr0007_recalc_v1" if args.n_agents == 20 else REPO / "data" / f"adr0007_recalc_v1_n{args.n_agents}"
    )
    suffix = args.suffix if args.suffix is not None else f"_N{args.n_agents}"
    run_for_cohort(args.n_agents, data_dir, Path(args.fig_dir), suffix, write_md=False)


if __name__ == "__main__":
    main()
