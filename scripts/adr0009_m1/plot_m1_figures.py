"""Figures for the ADR-0009 rerun of the CONT10 suite (N = 50).

Paper 1 Figs. 1, 1b, 2 and 18 are redrawn here: M1 and M2 no longer have a
curiosity axis (founders U(0, 1), heritable curiosity), so each is one
population per refill mode. It is drawn as a horizontal band (mean and 95% CI
over seeds) across the M0 xi-curve, with a marker at the population's
effective visibility weight xi_eff = 1 - c_bar (c_bar = time-mean of the
population's mean curiosity).

Paper 1 Figs. 3-6 (M0, unchanged) and Paper 2 Figs. 3-5 reuse the CONT10
plotting functions of ``scripts/adr0007_recalc/plot_and_report.py``
(read-only reuse; only their data folder, figure folder and title tag are
set here).

Also checks that the M0 runs reproduce CONT10's published N = 50 numbers.
Writes ``data/adr0009_m1_v1/summary_stats.json`` and
``data/adr0009_m1_v1/figures/*.{png,pdf}``.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.adr0007_recalc import plot_and_report as par  # noqa: E402

DATA_DIR = REPO / "data" / "adr0009_m1_v1"
FIG_DIR = DATA_DIR / "figures"
N = 50
TAG = "ADR-0009: N = 50, g = 0.625, mutation SD 0.1"

POP_STYLE = {
    "M1": ("#0E6251", "s", "-", "M1 (ADR-0009)"),
    "M2_l1": ("#7D3C98", "D", "--", "M2 λ=1 (ADR-0009)"),
    "M2_l0": ("#C0392B", "v", ":", "M2 λ=0 (ADR-0009)"),
}
M0_STYLE = ("#1B365D", "o", "-", "M0 (closed cohort, c = 1 − ξ)")
REFILL_LABEL = {"off": "Depletable (refill = off)", "random_cells": "Random refill (random_cells, standard)"}

#: CONT10 published N = 50 M0 numbers (AdmiralsLog/contributions/CONT10-updated-key-figures-v2.md,
#: §§3.1-3.7). M0 is unchanged by ADR-0009, so the rerun must reproduce them.
CONT10_N50_M0 = {
    "fig1": {
        ("off", "h"): (0.878, 0.877, 0.586), ("off", "c"): (0.204, 0.153, 0.066),
        ("random_cells", "h"): (1.264, 1.228, 0.648), ("random_cells", "c"): (0.119, 0.133, 0.077),
    },
    "fig1b_tilt": {"off_harvest_success": 1.38, "off_c_ideal_tm": 8.24,
                   "random_cells_harvest_success": 0.62, "random_cells_c_ideal_tm": 57.68},
    "fig3": {("off", 0.1): (0.271, 0.56, 2), ("off", 0.7): (0.272, 0.59, 21), ("off", 0.9): (0.173, 0.56, 47),
             ("random_cells", 0.1): (0.353, 0.54, 5), ("random_cells", 0.7): (0.350, 0.55, 5),
             ("random_cells", 0.9): (0.194, 0.57, 50)},
    "fig4": {("off", 0.1): (0.510, 0.731), ("off", 0.5): (0.505, 0.729), ("off", 0.7): (0.457, 0.700),
             ("off", 0.9): (0.247, 0.506), ("random_cells", 0.1): (0.824, 0.701),
             ("random_cells", 0.5): (0.809, 0.699), ("random_cells", 0.7): (0.743, 0.705),
             ("random_cells", 0.9): (0.285, 0.517)},
    "fig5": {("off", "randominit"): (29.2, 28.3, -0.113, 0.005), ("off", "mgstd5"): (8.7, 8.8, 0.459, 0.092),
             ("off", "mg6"): (13.6, 13.7, 0.541, 0.129), ("off", "noisypr5"): (23.9, 23.9, 0.102, -0.027),
             ("random_cells", "randominit"): (26.0, 25.7, 0.017, 0.141),
             ("random_cells", "mgstd5"): (8.6, 8.8, -0.268, -0.087),
             ("random_cells", "mg6"): (13.4, 13.1, 0.077, 0.059),
             ("random_cells", "noisypr5"): (22.0, 21.9, 0.159, 0.043)},
    "fig6": {("off", "randominit"): (0.110, 0.047), ("off", "mgstd5"): (0.117, 0.071),
             ("off", "mg6"): (0.117, 0.020), ("off", "noisypr5"): (0.129, -0.069),
             ("random_cells", "randominit"): (0.115, 0.014), ("random_cells", "mgstd5"): (0.125, 0.155),
             ("random_cells", "mg6"): (0.119, -0.065), ("random_cells", "noisypr5"): (0.117, 0.140)},
}


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _mci(vals) -> tuple[float, float]:
    return par._mean_ci95(pd.Series(vals))


def _series(name: str) -> list[dict[str, Any]]:
    with open(DATA_DIR / f"{name}_series.json") as f:
        return json.load(f)


def _pop_ceff(srows, refill: str, tier: str) -> tuple[float, float]:
    """Mean over seeds of the time-mean population curiosity c_bar, and its CI."""
    tm = [float(np.mean(s["ts_mean_c"])) for s in srows
          if s["meta"]["refill"] == refill and s["meta"]["tier"] == tier]
    return _mci(tm)


def _m0_curve(sub: pd.DataFrame, col: str) -> tuple[list[float], list[float], list[float]]:
    m0 = sub[sub["tier"] == "M0"]
    xis = sorted(m0["xi"].unique())
    ms, es = [], []
    for xi in xis:
        m, e = par._mean_ci95(m0[m0["xi"] == xi][col])
        ms.append(m); es.append(e)
    return xis, ms, es


def _draw_pop(ax, m: float, e: float, x_eff: float, x_ci: float, tier: str, with_label: bool = True) -> None:
    col, mk, ls, lbl = POP_STYLE[tier]
    ax.axhspan(m - e, m + e, color=col, alpha=0.10, lw=0)
    ax.axhline(m, color=col, ls=ls, lw=1.2)
    ax.errorbar([x_eff], [m], xerr=[x_ci], yerr=[e], color=col, marker=mk, ms=6.5, mec="white",
                capsize=2.5, ls="none", label=(f"{lbl}, ξ_eff = {x_eff:.2f}" if with_label else None))


def plot_fig1_fig18() -> dict[str, Any]:
    df = pd.read_csv(DATA_DIR / "p1_fig1_fig18.csv")
    sr = _series("p1_fig1_fig18")
    out: dict[str, Any] = {}

    for fig_id in ("fig1", "fig18"):
        fig, axes = plt.subplots(2, 3, figsize=(15.0, 7.8))
        for r, refill in enumerate(("off", "random_cells")):
            sub = df[df["refill"] == refill]
            third = ("team_tm", "Mean co-harvest team size", "(c) Mean co-harvest team size") if fig_id == "fig18" \
                else (None, "Mean curiosity c̄(t)", "(c) Population curiosity c̄(t)")
            for c_idx, (col, ylab, ttl) in enumerate([
                ("harvest_success", "Total harvest / K₀", "(a) Harvest success"),
                ("c_ideal_tm", "Time-mean Corr(P_out, M*)", "(b) Corr(prestige, ideal merit)"),
                third,
            ]):
                ax = axes[r, c_idx]
                if col is not None:
                    xis, ms, es = _m0_curve(sub, col)
                    ax.errorbar(xis, ms, yerr=es, color=M0_STYLE[0], marker=M0_STYLE[1], ls=M0_STYLE[2], ms=4,
                                lw=1.6, capsize=2, label=M0_STYLE[3])
                    if fig_id == "fig1" and col in ("harvest_success", "c_ideal_tm"):
                        key = "h" if col == "harvest_success" else "c"
                        out[f"{refill}_M0_{key}"] = {f"{xi:.1f}": m for xi, m in zip(xis, ms)}
                    for tier in POP_STYLE:
                        tsub = sub[sub["tier"] == tier]
                        m, e = par._mean_ci95(tsub[col])
                        ce, ce_ci = _pop_ceff(sr, refill, tier)
                        _draw_pop(ax, m, e, 1.0 - ce, ce_ci, tier)
                        if fig_id == "fig1":
                            d = out.setdefault(f"{refill}_{tier}", {})
                            d[f"{col}_mean"] = m; d[f"{col}_ci"] = e
                            d["c_bar_tm"] = ce; d["c_bar_tm_ci"] = ce_ci
                            d["xi_eff"] = 1.0 - ce
                            d["c_fin"] = float(tsub["c_fin"].mean())
                            d["c_fin_sd"] = float(tsub["c_fin"].std(ddof=1))
                            d["subcliff_fin"] = float(tsub["subcliff_fin"].mean())
                            d["team_tm"] = float(tsub["team_tm"].mean())
                            d["top10_prestige"] = float(tsub["top10_prestige"].mean())
                            d["n_runs"] = int(len(tsub))
                    if col == "c_ideal_tm":
                        ax.axhline(0.0, color="gray", lw=0.8, ls="--")
                    ax.set_xlabel("Visibility weight ξ = 1 − c (M0); ξ_eff = 1 − c̄ (M1, M2)")
                else:
                    for tier in POP_STYLE:
                        col_t, _, ls_t, lbl = POP_STYLE[tier]
                        mats = [s["ts_mean_c"] for s in sr if s["meta"]["refill"] == refill and s["meta"]["tier"] == tier]
                        mat = np.array(mats, dtype=np.float64)
                        steps = np.arange(1, mat.shape[1] * 5 + 1, 5)
                        mean = mat.mean(axis=0)
                        ci = 1.96 * mat.std(axis=0, ddof=1) / math.sqrt(mat.shape[0])
                        ax.plot(steps, mean, color=col_t, ls=ls_t, lw=1.7, label=lbl)
                        ax.fill_between(steps, mean - ci, mean + ci, color=col_t, alpha=0.14)
                    ax.axhspan(0.0, 0.2, color="#C0392B", alpha=0.07)
                    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
                    ax.set_ylim(0, 0.8)
                    ax.set_xlabel("Step t")
                ax.set_ylabel(ylab)
                ax.set_title(f"{REFILL_LABEL[refill]}\n{ttl}", fontsize=9.6)
        axes[0, 0].legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92)
        if fig_id == "fig1":
            axes[0, 2].legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.92)
            fig.suptitle(f"Paper 1 — Figure 1 [{TAG}] (mgstd5; M1 H=400, M0/M2 H=200)",
                         fontsize=11.5, fontweight="bold")
            stem = "P1_Fig1_two_stage_scale"
        else:
            fig.suptitle(f"Paper 1 — Figure 18 [{TAG}] (M2 pull = 1, status γ = 0.933, B3 fix)",
                         fontsize=11.5, fontweight="bold")
            stem = "P1_Fig18_m2_visibility_axis"
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        _save(fig, stem)
    return out


def plot_fig1b() -> dict[str, Any]:
    df = pd.read_csv(DATA_DIR / "p1_fig1b.csv")
    out: dict[str, Any] = {}
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 7.0))
    m0 = df[df["tier"] == "M0"]
    xis = sorted(m0["xi"].unique())
    deltas = sorted(df["delta"].unique())
    for r, refill in enumerate(("off", "random_cells")):
        sub0 = m0[m0["refill"] == refill]
        for c_idx, (col, cmap, ttl) in enumerate([("harvest_success", "viridis", "M0 harvest"),
                                                  ("c_ideal_tm", "RdBu_r", "M0 Corr(P_out, M*)")]):
            piv = sub0.pivot_table(index="delta", columns="xi", values=col, aggfunc="mean").loc[deltas, xis]
            tilt = par._ols_tilt_deg(sub0, col)
            out[f"{refill}_M0_{col}_tilt"] = tilt
            ax = axes[r, c_idx]
            im = ax.imshow(piv.to_numpy(), origin="lower", aspect="auto", cmap=cmap,
                           extent=[min(xis), max(xis), min(deltas), max(deltas)])
            ax.set_title(f"{refill} | {ttl}\n(tilt from vertical: {tilt:.1f}°)", fontsize=9.2)
            ax.set_xlabel("Visibility weight ξ = 1 − c")
            ax.set_ylabel("Prestige weight δ in T")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        sub1 = df[(df["tier"] == "M1") & (df["refill"] == refill)]
        for c_idx, (col, ylab, ttl) in enumerate([("harvest_success", "Total harvest / K₀", "M1 harvest"),
                                                  ("c_ideal_tm", "Time-mean Corr(P_out, M*)", "M1 Corr(P_out, M*)")],
                                                 start=2):
            ms, es = [], []
            for d in deltas:
                m, e = par._mean_ci95(sub1[sub1["delta"] == d][col])
                ms.append(m); es.append(e)
            X = np.column_stack([np.ones(len(sub1)), sub1["delta"].to_numpy()])
            slope = float(np.linalg.lstsq(X, sub1[col].to_numpy(), rcond=None)[0][1])
            out[f"{refill}_M1_{col}"] = {f"{d:g}": m for d, m in zip(deltas, ms)}
            out[f"{refill}_M1_{col}_slope"] = slope
            ax = axes[r, c_idx]
            ax.errorbar(deltas, ms, yerr=es, color=POP_STYLE["M1"][0], marker="s", ms=4.5, lw=1.6, capsize=2)
            if col == "c_ideal_tm":
                ax.axhline(0.0, color="gray", lw=0.8, ls="--")
            ax.set_title(f"{refill} | {ttl} (U(0,1) founders, no ξ axis)\n(OLS slope per unit δ: {slope:+.3f})",
                         fontsize=9.2)
            ax.set_xlabel("Prestige weight δ in T")
            ax.set_ylabel(ylab)
    fig.suptitle(f"Paper 1 — Figure 1b [{TAG}] (T = V^(1−δ)Π^δ; mgstd5, H=200)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, "P1_Fig1b_attraction_heatmap")
    return out


def plot_fig2() -> dict[str, Any]:
    df = pd.read_csv(DATA_DIR / "p1_fig2.csv")
    out: dict[str, Any] = {}
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4))
    mults = sorted(df["g_mult"].unique())
    x = np.arange(len(mults))
    for r, refill in enumerate(("off", "random_cells")):
        sub = df[df["refill"] == refill]
        for c_idx, (col, ylab, ttl) in enumerate([("ideal_loss_fin", "Terminal loss −Σ M*", "(a) Terminal 1-step ideal loss"),
                                                  ("ideal_loss_cum", "Cumulative loss −Σ_t Σ M*", "(b) Cumulative ideal loss (H=200)")]):
            ax = axes[r, c_idx]
            for delta, ls, off, mfc in ((1.0, "-", -0.06, None), (0.0, "--", +0.06, "white")):
                ms, es = [], []
                for gm in mults:
                    m, e = par._mean_ci95(sub[(sub["g_mult"] == gm) & (sub["delta"] == delta)][col])
                    ms.append(m); es.append(e)
                    out.setdefault(f"{refill}_g{gm:g}x_delta{int(delta)}", {})[col] = m
                ax.errorbar(x + off, ms, yerr=es, color=POP_STYLE["M1"][0], ls=ls, marker="o", ms=5, lw=1.5,
                            mfc=mfc, capsize=2.5, label=f"δ = {int(delta)}")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{gm:g}× (g = {gm * 0.625:g})" for gm in mults])
            ax.set_xlabel("Entry rate (multiple of the standard g = N/80)")
            ax.set_ylabel(ylab)
            ax.set_title(f"{REFILL_LABEL[refill]}\n{ttl}", fontsize=9.6)
    axes[0, 0].legend(loc="best", frameon=True, framealpha=0.9)
    fig.suptitle(f"Paper 1 — Figure 2 [{TAG}] (M1 welfare / ideal-merit loss, mgstd5)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, "P1_Fig2_welfare_loss")
    return out


def check_m0_reproduction(stats: dict[str, Any]) -> dict[str, Any]:
    """Compare the rerun's M0 numbers with CONT10's published N = 50 values."""
    ref = CONT10_N50_M0
    rows = []

    def add(label, mine, theirs, tol):
        rows.append({"item": label, "rerun": mine, "cont10": theirs, "abs_diff": abs(mine - theirs),
                     "tol": tol, "ok": bool(abs(mine - theirs) <= tol + 1e-12)})

    f1 = stats["p1_fig1"]
    for (refill, key), vals in ref["fig1"].items():
        for xi, v in zip(("0.1", "0.5", "0.9"), vals):
            add(f"fig1 {refill} M0 {key} xi={xi}", f1[f"{refill}_M0_{key}"][xi], v, 0.0005)
    for k, v in ref["fig1b_tilt"].items():
        refill, col = k.split("_", 1) if not k.startswith("random_cells") else ("random_cells", k[len("random_cells_"):])
        add(f"fig1b {refill} M0 {col} tilt", stats["p1_fig1b"][f"{refill}_M0_{col}_tilt"], v, 0.005)
    for (refill, xi), (h, e, cl) in ref["fig3"].items():
        d = stats["p1_fig3"][f"{refill}_xi{xi}"]
        add(f"fig3 {refill} xi={xi} H80", d["harvest"], h, 0.0005)
        add(f"fig3 {refill} xi={xi} explored", d["explored"], e, 0.005)
        add(f"fig3 {refill} xi={xi} max cluster", d["max_cluster"], cl, 0)
    for (refill, xi), (h, e) in ref["fig4"].items():
        d = stats["p1_fig4"][f"{refill}_xi{xi}"]
        add(f"fig4 {refill} xi={xi} H200", d["h_200"], h, 0.0005)
        add(f"fig4 {refill} xi={xi} explored200", d["e_200"], e, 0.0005)
    for (refill, ls), (tm, th, cm, ch) in ref["fig5"].items():
        s5 = stats["p1_fig5"]
        add(f"fig5 {refill} {ls} t10 mixed", s5[f"{refill}_mixed_t10"][ls], tm, 0.05)
        add(f"fig5 {refill} {ls} t10 homog", s5[f"{refill}_homog_0.5_t10"][ls], th, 0.05)
        add(f"fig5 {refill} {ls} corr mixed", s5[f"{refill}_mixed_c_ideal"][ls], cm, 0.0005)
        add(f"fig5 {refill} {ls} corr homog", s5[f"{refill}_homog_0.5_c_ideal"][ls], ch, 0.0005)
    for (refill, ls), (t10, c400) in ref["fig6"].items():
        d = stats["p1_fig6"][f"{refill}_{ls}"]
        add(f"fig6 {refill} {ls} top10 c=0.6", d["top10_c06"], t10, 0.0005)
        add(f"fig6 {refill} {ls} corr t400", d["c_ideal_t400"], c400, 0.0005)
    n_ok = sum(r["ok"] for r in rows)
    return {"n_checked": len(rows), "n_ok": n_ok, "all_ok": n_ok == len(rows),
            "failures": [r for r in rows if not r["ok"]], "max_abs_diff": max(r["abs_diff"] for r in rows)}


def main() -> None:
    # Reuse CONT10's M0 and Paper 2 plotters on this run's data.
    par.DATA_DIR = DATA_DIR
    par.FIG_DIR = FIG_DIR
    par.N_AGENTS = N
    par.FIG_SUFFIX = ""
    par._n_tag = lambda: TAG
    par.ARM_STYLE["peer_default"] = (par.ARM_STYLE["peer_default"][0], "-", "Peer view = M1 standard")

    stats: dict[str, Any] = {}
    stats["p1_fig1"] = plot_fig1_fig18()
    stats["p1_fig1b"] = plot_fig1b()
    stats["p1_fig2"] = plot_fig2()
    stats["p1_fig3"] = par.plot_p1_fig3()
    stats["p1_fig4"] = par.plot_p1_fig4()
    stats["p1_fig5"] = par.plot_p1_fig5()
    stats["p1_fig6"] = par.plot_p1_fig6()
    stats["p2_fig3"] = par.plot_p2_fig3()
    stats["p2_fig4"] = par.plot_p2_fig4(stats["p2_fig3"])
    stats["p2_fig5"] = par.plot_p2_fig5()
    stats["m0_reproduction_vs_cont10"] = check_m0_reproduction(stats)
    with open(DATA_DIR / "summary_stats.json", "w") as f:
        json.dump(stats, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    rep = stats["m0_reproduction_vs_cont10"]
    print(f"M0 reproduction vs CONT10 (N = 50): {rep['n_ok']}/{rep['n_checked']} within rounding, "
          f"max |diff| = {rep['max_abs_diff']:.4g}")
    print(f"Figures -> {FIG_DIR}")


if __name__ == "__main__":
    main()
