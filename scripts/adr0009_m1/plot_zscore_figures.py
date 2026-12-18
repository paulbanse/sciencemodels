"""Figures for CONT12 and CONT13: CONT11's key figures under the z-scored credit (``random_cells``).

Reads ``data/adr0009_m1_v1/`` (CONT11, standard credit; its ``random_cells``
rows) and ``data/adr0009_zscore_v1/`` (``run_zscore_suite.py``, pure log
z-scores, adopted as ``ADR-0010`` on 2026-12-18).  Two figure sets:

- **adopted** (CONT13): all eleven CONT11 figures under the z-scored credit,
  CONT11's file names and panels, one row (``random_cells``; CONT11's
  ``off`` row is not rerun, Paul 2026-12-18).  The M0 Figs. 3-6 are drawn
  from the z-scored suite's own M0 runs;
- **compare** (CONT12): the seven figures that read the credit, one row per
  credit, both under ``random_cells``; file names end in ``_vs_standard``.
  Fig. 1b is one row: its M0 heatmaps cannot change, and its M1 panels
  overlay the two credits.

Gates, written to ``summary_stats.json``:

- G-M0: every M0 run of the z-scored suite equals its CONT11 twin in every
  column except ``c_pvis_van_tm`` (the perceived stock's correlation);
- G-STD: the standard numbers recomputed here equal CONT11's
  ``summary_stats.json`` (same code path on the same rows);
- G-M0FIG: the numbers of the redrawn M0 Figs. 3-6 equal CONT11's
  ``random_cells`` entries.

Writes ``data/adr0009_zscore_v1/summary_stats.json`` and
``data/adr0009_zscore_v1/figures/*.{png,pdf}``.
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
from scripts.adr0009_m1 import plot_m1_figures as pmf  # noqa: E402

STD_DIR = REPO / "data" / "adr0009_m1_v1"
Z_DIR = REPO / "data" / "adr0009_zscore_v1"
FIG_DIR = Z_DIR / "figures"
REFILL = "random_cells"
VARIANTS = (("standard", "Standard credit (v/v̄, V/V̄)"),
            ("logz1", "Z-scored credit (log z-scores, log-SD 1)"))
VLABEL = dict(VARIANTS)
TAG = "N = 50, random_cells; standard credit vs log z-scores (log-SD 1)"
CMP = "_vs_standard"
#: the adopted set: z-scored credit only (ADR-0010)
ADOPTED = (("logz1", "Z-scored credit (ADR-0010)"),)
TAG_Z = "N = 50, random_cells, z-scored credit (ADR-0010)"
M0_BATCHES = ("p1_fig1_fig18", "p1_fig1b", "p1_fig3", "p1_fig4", "p1_fig5", "p1_fig6")


# --------------------------------------------------------------- data
def load_df(batch: str) -> pd.DataFrame:
    s = pd.read_csv(STD_DIR / f"{batch}.csv")
    s = s[s["refill"] == REFILL].copy()
    s["variant"] = "standard"
    z = pd.read_csv(Z_DIR / f"{batch}.csv")
    z["variant"] = "logz1"
    return pd.concat([s, z], ignore_index=True)


def load_series(batch: str) -> list[dict[str, Any]]:
    out = []
    for d, v in ((STD_DIR, "standard"), (Z_DIR, "logz1")):
        for s in json.load(open(d / f"{batch}_series.json")):
            if s["meta"]["refill"] == REFILL:
                s["meta"]["variant"] = v
                out.append(s)
    return out


def _save(fig, stem: str, suffix: str = "") -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}{suffix}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}{suffix}.pdf", bbox_inches="tight")
    plt.close(fig)


def _mci(vals) -> tuple[float, float]:
    return par._mean_ci95(pd.Series(vals))


def _paired(df: pd.DataFrame, keys: list[str], col: str) -> dict[str, float]:
    """Mean and SE of z-scored minus standard over runs matched on ``keys`` (seed included)."""
    a = df[df["variant"] == "standard"].set_index(keys)[col]
    b = df[df["variant"] == "logz1"].set_index(keys)[col]
    d = (b - a.reindex(b.index)).dropna()
    return {"mean_diff": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan"),
            "n": int(len(d)), "n_lower": int((d < 0).sum())}


# --------------------------------------------------------------- gates
def gate_m0() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for b in M0_BATCHES:
        s = pd.read_csv(STD_DIR / f"{b}.csv")
        s = s[s["refill"] == REFILL].reset_index(drop=True)
        z = pd.read_csv(Z_DIR / f"{b}.csv")
        if "tier" in s.columns:
            m = (s["tier"] == "M0").to_numpy()
            s, z = s[m].reset_index(drop=True), z[m].reset_index(drop=True)
        cols = [c for c in s.columns if c != "c_pvis_van_tm"]
        bad = []
        for c in cols:
            x, y = s[c], z[c]
            if pd.api.types.is_numeric_dtype(x):
                same = ((x == y) | (x.isna() & y.isna())).all()
            else:
                # pandas string dtype: missing never equals missing, so fill first
                same = (x.fillna("<NA>").astype(str) == y.fillna("<NA>").astype(str)).all()
            if not same:
                bad.append(c)
        out[b] = {"m0_runs": int(len(s)), "differing_columns": bad}
    out["all_identical"] = all(not v["differing_columns"] for k, v in out.items() if isinstance(v, dict))
    return out


# --------------------------------------------------------------- Paper 1
def plot_fig1_fig18(variants=VARIANTS, suffix: str = CMP, tag: str = TAG) -> dict[str, Any]:
    df = load_df("p1_fig1_fig18")
    sr = load_series("p1_fig1_fig18")
    out: dict[str, Any] = {}
    nr = len(variants)
    for fig_id in ("fig1", "fig18"):
        fig, axes = plt.subplots(nr, 3, figsize=(15.0, 3.9 * nr), sharey="col", squeeze=False)
        for r, (v, vlab) in enumerate(variants):
            sub = df[df["variant"] == v]
            third = ("team_tm", "Mean co-harvest team size", "(c) Mean co-harvest team size") if fig_id == "fig18" \
                else (None, "Mean curiosity c̄(t)", "(c) Population curiosity c̄(t)")
            for c_idx, (col, ylab, ttl) in enumerate([
                ("harvest_success", "Total harvest / K₀", "(a) Harvest success"),
                ("c_ideal_tm", "Time-mean Corr(P_out, M*)", "(b) Corr(prestige, ideal merit)"),
                third,
            ]):
                ax = axes[r, c_idx]
                if col is not None:
                    xis, ms, es = pmf._m0_curve(sub, col)
                    ax.errorbar(xis, ms, yerr=es, color=pmf.M0_STYLE[0], marker=pmf.M0_STYLE[1],
                                ls=pmf.M0_STYLE[2], ms=4, lw=1.6, capsize=2, label=pmf.M0_STYLE[3])
                    for tier in pmf.POP_STYLE:
                        tsub = sub[sub["tier"] == tier]
                        m, e = par._mean_ci95(tsub[col])
                        tm = [float(np.mean(s["ts_mean_c"])) for s in sr
                              if s["meta"]["variant"] == v and s["meta"]["tier"] == tier]
                        ce, ce_ci = _mci(tm)
                        pmf._draw_pop(ax, m, e, 1.0 - ce, ce_ci, tier)
                        if fig_id == "fig1":
                            d = out.setdefault(f"{v}_{tier}", {})
                            d[f"{col}_mean"] = m
                            d[f"{col}_ci"] = e
                            d["c_bar_tm"] = ce
                            d["c_bar_tm_ci"] = ce_ci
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
                    for tier in pmf.POP_STYLE:
                        col_t, _, ls_t, lbl = pmf.POP_STYLE[tier]
                        mat = np.array([s["ts_mean_c"] for s in sr
                                        if s["meta"]["variant"] == v and s["meta"]["tier"] == tier], float)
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
                ax.set_title(f"{vlab}\n{ttl}", fontsize=9.6)
        axes[0, 0].legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92)
        if fig_id == "fig1":
            axes[0, 2].legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.92)
            fig.suptitle(f"Paper 1 — Figure 1 [{tag}] (mgstd5; M1 H=400, M0/M2 H=200)",
                         fontsize=11.5, fontweight="bold")
            stem = "P1_Fig1_two_stage_scale"
        else:
            fig.suptitle(f"Paper 1 — Figure 18 [{tag}] (M2 pull = 1, status γ = 0.933, B3 fix)",
                         fontsize=11.5, fontweight="bold")
            stem = "P1_Fig18_m2_visibility_axis"
        fig.tight_layout(rect=[0, 0, 1, 0.95 if nr > 1 else 0.9])
        _save(fig, stem, suffix)
    if nr < 2:
        return out
    for tier in pmf.POP_STYLE:
        out[f"paired_c_fin_{tier}"] = _paired(df[df["tier"] == tier], ["seed"], "c_fin")
        out[f"paired_c_ideal_tm_{tier}"] = _paired(df[df["tier"] == tier], ["seed"], "c_ideal_tm")
        out[f"paired_harvest_{tier}"] = _paired(df[df["tier"] == tier], ["seed"], "harvest_success")
    return out


def plot_fig1b(variants=VARIANTS, suffix: str = CMP, tag: str = TAG) -> dict[str, Any]:
    df = load_df("p1_fig1b")
    out: dict[str, Any] = {}
    fig, axes = plt.subplots(1, 4, figsize=(16.0, 3.9))
    m0 = df[(df["tier"] == "M0") & (df["variant"] == "logz1")]
    xis = sorted(m0["xi"].unique())
    deltas = sorted(df["delta"].unique())
    for c_idx, (col, cmap, ttl) in enumerate([("harvest_success", "viridis", "M0 harvest"),
                                              ("c_ideal_tm", "RdBu_r", "M0 Corr(P_out, M*)")]):
        piv = m0.pivot_table(index="delta", columns="xi", values=col, aggfunc="mean").loc[deltas, xis]
        tilt = par._ols_tilt_deg(m0, col)
        out[f"M0_{col}_tilt"] = tilt
        ax = axes[c_idx]
        im = ax.imshow(piv.to_numpy(), origin="lower", aspect="auto", cmap=cmap,
                       extent=[min(xis), max(xis), min(deltas), max(deltas)])
        note = " (same under both credits)" if len(variants) > 1 else ""
        ax.set_title(f"{ttl}{note}\n(tilt from vertical: {tilt:.1f}°)", fontsize=9.2)
        ax.set_xlabel("Visibility weight ξ = 1 − c")
        ax.set_ylabel("Prestige weight δ in T")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    vstyle = {"standard": ("#7f8c8d", "--", "white"), "logz1": (pmf.POP_STYLE["M1"][0], "-", None)}
    for c_idx, (col, ylab, ttl) in enumerate([("harvest_success", "Total harvest / K₀", "M1 harvest"),
                                              ("c_ideal_tm", "Time-mean Corr(P_out, M*)", "M1 Corr(P_out, M*)")],
                                             start=2):
        ax = axes[c_idx]
        for v, vlab in variants:
            sub1 = df[(df["tier"] == "M1") & (df["variant"] == v)]
            ms, es = [], []
            for d in deltas:
                m, e = par._mean_ci95(sub1[sub1["delta"] == d][col])
                ms.append(m)
                es.append(e)
            X = np.column_stack([np.ones(len(sub1)), sub1["delta"].to_numpy()])
            slope = float(np.linalg.lstsq(X, sub1[col].to_numpy(), rcond=None)[0][1])
            out[f"{v}_M1_{col}"] = {f"{d:g}": m for d, m in zip(deltas, ms)}
            out[f"{v}_M1_{col}_slope"] = slope
            colr, ls, mfc = vstyle[v]
            ax.errorbar(deltas, ms, yerr=es, color=colr, ls=ls, marker="s", ms=4.5, lw=1.6, capsize=2, mfc=mfc,
                        label=f"{vlab}; slope {slope:+.3f}")
        if col == "c_ideal_tm":
            ax.axhline(0.0, color="gray", lw=0.8, ls="--")
        ax.set_title(f"{ttl} (U(0,1) founders)", fontsize=9.2)
        ax.set_xlabel("Prestige weight δ in T")
        ax.set_ylabel(ylab)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7.0, frameon=False)
    fig.suptitle(f"Paper 1 — Figure 1b [{tag}] (T = V^(1−δ)Π^δ; mgstd5, H=200)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save(fig, "P1_Fig1b_attraction_heatmap", suffix)
    return out


def plot_fig2(variants=VARIANTS, suffix: str = CMP, tag: str = TAG) -> dict[str, Any]:
    df = load_df("p1_fig2")
    out: dict[str, Any] = {}
    nr = len(variants)
    fig, axes = plt.subplots(nr, 2, figsize=(11.2, 3.7 * nr), sharey="col", squeeze=False)
    mults = sorted(df["g_mult"].unique())
    x = np.arange(len(mults))
    for r, (v, vlab) in enumerate(variants):
        sub = df[df["variant"] == v]
        for c_idx, (col, ylab, ttl) in enumerate([
                ("ideal_loss_fin", "Terminal loss −Σ M*", "(a) Terminal 1-step ideal loss"),
                ("ideal_loss_cum", "Cumulative loss −Σ_t Σ M*", "(b) Cumulative ideal loss (H=200)")]):
            ax = axes[r, c_idx]
            for delta, ls, off, mfc in ((1.0, "-", -0.06, None), (0.0, "--", +0.06, "white")):
                ms, es = [], []
                for gm in mults:
                    m, e = par._mean_ci95(sub[(sub["g_mult"] == gm) & (sub["delta"] == delta)][col])
                    ms.append(m)
                    es.append(e)
                    out.setdefault(f"{v}_g{gm:g}x_delta{int(delta)}", {})[col] = m
                ax.errorbar(x + off, ms, yerr=es, color=pmf.POP_STYLE["M1"][0], ls=ls, marker="o", ms=5, lw=1.5,
                            mfc=mfc, capsize=2.5, label=f"δ = {int(delta)}")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{gm:g}× (g = {gm * 0.625:g})" for gm in mults])
            ax.set_xlabel("Entry rate (multiple of the standard g = N/80)")
            ax.set_ylabel(ylab)
            ax.set_title(f"{vlab}\n{ttl}", fontsize=9.6)
    axes[0, 0].legend(loc="best", frameon=True, framealpha=0.9)
    fig.suptitle(f"Paper 1 — Figure 2 [{tag}] (M1 welfare / ideal-merit loss, mgstd5)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94 if nr > 1 else 0.88])
    _save(fig, "P1_Fig2_welfare_loss", suffix)
    if nr < 2:
        return out
    for gm in mults:
        for delta in (0.0, 1.0):
            s = df[(df["g_mult"] == gm) & (df["delta"] == delta)]
            out[f"paired_ideal_loss_cum_g{gm:g}x_delta{int(delta)}"] = _paired(s, ["seed"], "ideal_loss_cum")
    return out


# --------------------------------------------------------------- Paper 2
def plot_p2_fig3(variants=VARIANTS, suffix: str = CMP, tag: str = TAG) -> dict[str, Any]:
    df = load_df("p2_fig3")
    srows = load_series("p2_fig3")
    rows_spec = [(ls, v, f"{ls} | {'standard' if v == 'standard' else 'z-scored'}")
                 for ls in ("mgstd5", "noisypr5") for v, _ in variants]
    nr = len(rows_spec)
    fig, axes = plt.subplots(nr, 3, figsize=(13.8, 3.05 * nr), sharex=True, squeeze=False)
    summary: dict[str, Any] = {}
    arms = ("omega0_output", "peer_default", "omega05_blend", "omega1_vis", "control")
    for r, (ls, v, rtitle) in enumerate(rows_spec):
        for arm in arms:
            col, sty, lbl = par.ARM_STYLE[arm]
            matched = [s for s in srows if s["meta"]["landscape"] == ls and s["meta"]["variant"] == v
                       and s["meta"]["arm"] == arm]
            C_mat = np.array([m["ts_mean_c"] for m in matched], dtype=np.float64)
            H_mat = np.array([m["ts_harvest"] for m in matched], dtype=np.float64)
            R_mat = np.array([m["ts_corr_van"] for m in matched], dtype=np.float64)
            steps = np.arange(1, C_mat.shape[1] * 10 + 1, 10)
            for c_idx, mat in enumerate((C_mat, H_mat, R_mat)):
                mean = np.nanmean(mat, axis=0)
                ci = 1.96 * np.nanstd(mat, axis=0, ddof=1) / math.sqrt(mat.shape[0])
                axes[r, c_idx].plot(steps, mean, color=col, ls=sty, lw=1.7, label=lbl)
                axes[r, c_idx].fill_between(steps, mean - ci, mean + ci, color=col, alpha=0.12)
            sub = df[(df["landscape"] == ls) & (df["variant"] == v) & (df["arm"] == arm)]
            summary[f"{ls}_{v}_{arm}"] = {
                "c_fin": float(sub["c_fin"].mean()),
                "c_fin_sd": float(sub["c_fin"].std(ddof=1)),
                "subcliff_fin": float(sub["subcliff_fin"].mean()),
                "harvest_success": float(sub["harvest_success"].mean()),
                "c_van_tm": float(sub["c_van_tm"].mean()),
                "n_runs": int(len(sub)),
            }
        axes[r, 0].axhspan(0.0, 0.2, color="#C0392B", alpha=0.08)
        axes[r, 0].set_ylim(0, 1)
        axes[r, 0].set_ylabel(f"{rtitle}\nMean curiosity c̄")
        axes[r, 1].set_ylabel("Total harvest / K₀")
        axes[r, 2].set_ylabel("Corr(P_van, M*)")
        axes[r, 2].axhline(0.0, color="gray", ls="--", lw=0.8)
    axes[0, 0].set_title("(a) Mean curiosity c̄(t)")
    axes[0, 1].set_title("(b) Harvest success (total harvest / K₀)")
    axes[0, 2].set_title("(c) Alignment Corr(P_van, M*)")
    for c_idx in range(3):
        axes[nr - 1, c_idx].set_xlabel("Step t (10 generations = 800 steps)")
    axes[0, 0].legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.5)
    fig.suptitle(f"Paper 2 Sec. 4 — Figure 3 [{tag}] (selection by evaluator, γ = 0.933)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97 if nr > 2 else 0.94])
    _save(fig, "P2_Fig3_selection_bifurcation", suffix)
    if len(variants) < 2:
        return summary
    for ls in ("mgstd5", "noisypr5"):
        for arm in arms:
            s = df[(df["landscape"] == ls) & (df["arm"] == arm)]
            summary[f"paired_c_fin_{ls}_{arm}"] = _paired(s, ["seed"], "c_fin")
            summary[f"paired_harvest_{ls}_{arm}"] = _paired(s, ["seed"], "harvest_success")
    return summary


def plot_p2_fig4(f3: dict[str, Any], variants=VARIANTS, suffix: str = CMP, tag: str = TAG) -> dict[str, Any]:
    df_a = load_df("p2_fig4a")
    df_b = load_df("p2_fig4b")
    srows_a = load_series("p2_fig4a")
    nr = len(variants)
    fig, axes = plt.subplots(nr, 2, figsize=(12.2, 3.9 * nr), squeeze=False)
    summary: dict[str, Any] = {}
    g_styles = {
        "gamma_0.0": ("#B03A2E", "-", "γ = 0.0 (instant)"),
        "gamma_0.5": ("#D68910", "--", "γ = 0.5"),
        "gamma_0.933": ("#1B365D", "-", "γ = 0.933 (5-yr)"),
    }
    ls_colors = {"mgstd5": "#0E6251", "noisypr5": "#B03A2E"}
    for r, (v, vlab) in enumerate(variants):
        ax_l = axes[r, 0]
        for ls, lw_mul in (("mgstd5", 1.8), ("noisypr5", 1.2)):
            for gname, (col, _, lbl) in g_styles.items():
                matched = [s for s in srows_a if s["meta"]["variant"] == v and s["meta"]["landscape"] == ls
                           and s["meta"]["gamma_label"] == gname]
                C_mat = np.array([m["ts_mean_c"] for m in matched], dtype=np.float64)
                steps = np.arange(1, C_mat.shape[1] * 10 + 1, 10)
                sub = df_a[(df_a["variant"] == v) & (df_a["landscape"] == ls) & (df_a["gamma_label"] == gname)]
                summary[f"{v}_{ls}_{gname}"] = {"c_fin": float(sub["c_fin"].mean()),
                                                "subcliff_fin": float(sub["subcliff_fin"].mean())}
                ax_l.plot(steps, C_mat.mean(axis=0), color=col, ls=("-" if ls == "mgstd5" else ":"), lw=lw_mul,
                          label=f"{lbl} ({ls})")
        ax_l.axhspan(0.0, 0.2, color="#C0392B", alpha=0.08)
        ax_l.axhline(0.5, color="gray", ls="--", lw=0.8)
        ax_l.set_ylim(0, 0.75)
        ax_l.set_ylabel("Mean curiosity c̄(t)")
        ax_l.set_title(f"{vlab}\n(a) Decay sensitivity at ω = 1 (pure visibility)", fontsize=9.6)
        ax_r = axes[r, 1]
        sub_b = df_b[df_b["variant"] == v]
        for ls in ("mgstd5", "noisypr5"):
            lsub = sub_b[sub_b["landscape"] == ls]
            omegas = np.array(sorted(lsub["omega"].unique()), dtype=np.float64)
            cm, ce = [], []
            for om in omegas:
                m, e = par._mean_ci95(lsub[lsub["omega"] == om]["c_fin"])
                cm.append(m)
                ce.append(e)
            cm_arr = np.array(cm)
            om_star = par._estimate_omega_star(omegas, cm_arr, 0.50)
            summary[f"{v}_{ls}_omega_star"] = om_star
            summary[f"{v}_{ls}_omega_curve"] = {float(o): float(c) for o, c in zip(omegas, cm_arr)}
            ax_r.errorbar(omegas, cm_arr, yerr=ce, color=ls_colors[ls], marker="o", ms=4.5, lw=1.8, capsize=2.5,
                          label=f"{ls} (ω* ≈ {om_star:.2f})" if np.isfinite(om_star) else f"{ls} (ω* n/a)")
            peer_c = f3[f"{ls}_{v}_peer_default"]["c_fin"]
            ax_r.axhline(peer_c, color=ls_colors[ls], ls=":", lw=1.1, alpha=0.75,
                         label=f"{ls} peer view ({peer_c:.2f})")
        ax_r.axhline(0.5, color="black", ls="--", lw=0.9, alpha=0.6)
        ax_r.axhspan(0.0, 0.2, color="#C0392B", alpha=0.08)
        ax_r.set_ylim(0, 0.85)
        ax_r.set_ylabel("Terminal mean curiosity c̄₈₀₀")
        ax_r.set_title(f"{vlab}\n(b) Planner tipping point ω* (γ = 0.933)", fontsize=9.6)
        ax_r.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)
    axes[nr - 1, 0].set_xlabel("Step t")
    axes[nr - 1, 1].set_xlabel("Planner's visibility weight ω")
    axes[0, 0].legend(loc="upper right", ncol=2, fontsize=7.0, frameon=True, framealpha=0.92)
    fig.suptitle(f"Paper 2 Sec. 4 — Figure 4 [{tag}] (retention at ω = 1 and tipping point ω*)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95 if nr > 1 else 0.9])
    _save(fig, "P2_Fig4_decay_and_tipping", suffix)
    return summary


def plot_p2_fig5(variants=VARIANTS, suffix: str = CMP, tag: str = TAG) -> dict[str, Any]:
    df = load_df("p2_fig5")
    arms = [("omega0_output", "ω=0\noutput"), ("control", "Control"), ("peer_default", "Peer\nview"),
            ("omega05_blend", "ω=0.5"), ("omega1_vis_g933", "ω=1\nγ=0.933"), ("omega1_vis_g0", "ω=1\nγ=0"),
            ("omega1_lottery", "ω=1\nlottery")]
    nr = len(variants)
    fig, axes = plt.subplots(nr, 3, figsize=(14.5, 3.8 * nr), sharey="col", squeeze=False)
    x = np.arange(len(arms))
    w = 0.36
    summary: dict[str, Any] = {}
    for r, (v, vlab) in enumerate(variants):
        sub = df[df["variant"] == v]
        for c_idx, (col, ylabel, title) in enumerate([
            ("c_t400", "Mean curiosity at shock (c̄₄₀₀)", "(a) Pre-shock curiosity c̄₄₀₀"),
            ("shock_latency", "Discovery latency (steps)", "(b) Discovery latency (max 400)"),
            ("shock_peak_mined_frac", "Fraction of 0.50 peak mined", "(c) New-paradigm mass mined"),
        ]):
            for offset, ls, color in ((-w / 2, "mgstd5", "#0E6251"), (+w / 2, "noisypr5", "#B03A2E")):
                ms, es = [], []
                for ak, _ in arms:
                    g = sub[(sub["landscape"] == ls) & (sub["arm"] == ak)]
                    m, e = par._mean_ci95(g[col])
                    ms.append(m)
                    es.append(e)
                    summary.setdefault(f"{v}_{ls}_{ak}", {})[col] = m
                axes[r, c_idx].bar(x + offset, ms, width=w, yerr=es, color=color, alpha=0.88, capsize=2.5, label=ls)
            axes[r, c_idx].set_xticks(x)
            axes[r, c_idx].set_xticklabels([a[1] for a in arms], fontsize=7.8)
            axes[r, c_idx].set_ylabel(ylabel)
            axes[r, c_idx].set_title(f"{vlab}\n{title}", fontsize=9.6)
    axes[0, 0].legend(loc="upper right", frameon=True, framealpha=0.9)
    fig.suptitle(f"Paper 2 Sec. 4 — Figure 5 [{tag}] (paradigm shock +0.50 at t = 400)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95 if nr > 1 else 0.9])
    _save(fig, "P2_Fig5_paradigm_shock", suffix)
    if nr < 2:
        return summary
    for ls in ("mgstd5", "noisypr5"):
        for ak, _ in arms:
            s = df[(df["landscape"] == ls) & (df["arm"] == ak)]
            summary[f"paired_latency_{ls}_{ak}"] = _paired(s, ["seed"], "shock_latency")
            summary[f"paired_c_t400_{ls}_{ak}"] = _paired(s, ["seed"], "c_t400")
    return summary


# --------------------------------------------------------------- Paper 1, M0 Figs. 3-6 (adopted set)
# CONT10's plotters (``plot_and_report.plot_p1_fig3`` to ``_fig6``) with the
# ``random_cells`` row only, reading the z-scored suite's M0 runs.
def plot_m0_fig3() -> dict[str, Any]:
    snaps = json.load(open(Z_DIR / "p1_fig3_snapshots.json"))
    by_xi = {s["meta"]["xi"]: s["snapshot"] for s in snaps if s["meta"]["refill"] == REFILL}
    summary: dict[str, Any] = {}
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1))
    for c_idx, xi in enumerate((0.1, 0.7, 0.9)):
        sp = by_xi[xi]
        grid = np.asarray(sp["k_grid"], dtype=np.float64)
        ax = axes[c_idx]
        ax.imshow(np.sqrt(np.maximum(grid, 0.0)).T, origin="lower", cmap="YlGnBu")
        counts: dict[tuple[int, int], int] = {}
        for x, y in sp["positions"]:
            counts[(x, y)] = counts.get((x, y), 0) + 1
        for (x, y), cnt in counts.items():
            ax.scatter(x, y, s=22 + 24 * cnt, color="#C0392B", edgecolors="white", lw=0.8, alpha=0.9)
        ax.set_title(f"{REFILL} | ξ={xi}\nH={sp['harvest_success']:.3f}, expl={sp['explored']:.2f}, "
                     f"max_cl={sp['max_cluster']}", fontsize=9.2)
        ax.set_xticks([])
        ax.set_yticks([])
        summary[f"{REFILL}_xi{xi}"] = {"harvest": sp["harvest_success"], "explored": sp["explored"],
                                       "max_cluster": sp["max_cluster"]}
    fig.suptitle(f"Paper 1 — Figure 3 [{TAG_Z}] (spatial snapshots on noisypr5, M0, t=80)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    _save(fig, "P1_Fig3_spatial_snapshots")
    return summary


def plot_m0_fig4() -> dict[str, Any]:
    srows = [s for s in json.load(open(Z_DIR / "p1_fig4_series.json")) if s["meta"]["refill"] == REFILL]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9), sharex=True)
    xi_colors = {0.1: "#1B365D", 0.5: "#0E6251", 0.7: "#D68910", 0.9: "#B03A2E"}
    summary: dict[str, Any] = {}
    for xi in (0.1, 0.5, 0.7, 0.9):
        matched = [s for s in srows if s["meta"]["xi"] == xi]
        H_mat = np.array([m["ts_harvest"] for m in matched], dtype=np.float64)
        E_mat = np.array([m["ts_explored"] for m in matched], dtype=np.float64)
        steps = np.arange(1, H_mat.shape[1] * 2 + 1, 2)
        for c_idx, mat in enumerate((H_mat, E_mat)):
            mean = mat.mean(axis=0)
            ci = 1.96 * mat.std(axis=0, ddof=1) / math.sqrt(mat.shape[0])
            axes[c_idx].plot(steps, mean, color=xi_colors[xi], lw=1.7, label=f"ξ={xi}")
            axes[c_idx].fill_between(steps, mean - ci, mean + ci, color=xi_colors[xi], alpha=0.14)
        summary[f"{REFILL}_xi{xi}"] = {"h_200": float(H_mat[:, -1].mean()), "e_200": float(E_mat[:, -1].mean())}
    axes[0].axhline(0.10, color="gray", ls=":", lw=1.0)
    axes[0].set_title("Random refill (random_cells) — (a) Harvest success trajectory")
    axes[1].set_title("Random refill (random_cells) — (b) Explored grid share")
    axes[0].set_ylabel("Total harvest / K₀")
    axes[1].set_ylabel("Explored share")
    axes[0].set_xlabel("Step t")
    axes[1].set_xlabel("Step t")
    axes[0].legend(loc="upper left", frameon=True, framealpha=0.9)
    fig.suptitle(f"Paper 1 — Figure 4 [{TAG_Z}] (M0 trajectories on noisypr5, H=200)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    _save(fig, "P1_Fig4_temporal_trajectories")
    return summary


def plot_m0_fig5() -> dict[str, Any]:
    df = pd.read_csv(Z_DIR / "p1_fig5.csv")
    sub = df[df["refill"] == REFILL]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9))
    lss = ["randominit", "mgstd5", "mg6", "noisypr5"]
    x = np.arange(len(lss))
    w = 0.35
    summary: dict[str, Any] = {}
    for c_idx, (col, ylabel, title) in enumerate([
        ("step_10pct", "Steps to 10% harvest", "(a) Discovery speed (steps to 10%)"),
        ("c_ideal_fin", "Final Corr(P_out, M*)", "(b) Final merit alignment"),
    ]):
        for offset, cohort, color, lbl in [(-w / 2, "mixed", "#0E6251", "Mixed c ~ U(0,1)"),
                                           (+w / 2, "homog_0.5", "#1B365D", "Homogeneous c = 0.5")]:
            ms, es = [], []
            for ls in lss:
                m, e = par._mean_ci95(sub[(sub["landscape"] == ls) & (sub["cohort"] == cohort)][col])
                ms.append(m)
                es.append(e)
            axes[c_idx].bar(x + offset, ms, width=w, yerr=es, color=color, alpha=0.88, capsize=3, label=lbl)
            key = "c_ideal" if col == "c_ideal_fin" else "t10"
            summary[f"{REFILL}_{cohort}_{key}"] = {ls: ms[i] for i, ls in enumerate(lss)}
        axes[c_idx].set_xticks(x)
        axes[c_idx].set_xticklabels(lss)
        axes[c_idx].set_ylabel(ylabel)
        axes[c_idx].set_title(f"Random refill (random_cells) — {title}")
        if col == "c_ideal_fin":
            axes[c_idx].axhline(0.0, color="gray", ls="--", lw=0.8)
    axes[1].legend(loc="upper right", frameon=True, framealpha=0.9)
    fig.suptitle(f"Paper 1 — Figure 5 [{TAG_Z}] (mixed U(0,1) vs homogeneous c=0.5 cohorts, M0)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    _save(fig, "P1_Fig5_mixed_vs_homog")
    return summary


def plot_m0_fig6() -> dict[str, Any]:
    df = pd.read_csv(Z_DIR / "p1_fig6.csv")
    sub = df[df["refill"] == REFILL]
    srows = [s for s in json.load(open(Z_DIR / "p1_fig6_series.json")) if s["meta"]["refill"] == REFILL]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    summary: dict[str, Any] = {}
    for ls in ("randominit", "mgstd5", "mg6", "noisypr5"):
        col, mk, lbl = par.LS_STYLE[ls]
        lsub = sub[sub["landscape"] == ls]
        cs = sorted(lsub["curiosity"].unique())
        ms, es = [], []
        for c in cs:
            m, e = par._mean_ci95(lsub[lsub["curiosity"] == c]["top10_prestige"])
            ms.append(m)
            es.append(e)
        axes[0].errorbar(cs, ms, yerr=es, color=col, marker=mk, ms=4, lw=1.6, label=lbl, capsize=2)
        matched = [s for s in srows if s["meta"]["landscape"] == ls]
        C_mat = np.array([m["ts_corr_ideal"] for m in matched], dtype=np.float64)
        steps = np.arange(1, C_mat.shape[1] * 5 + 1, 5)
        cm = np.nanmean(C_mat, axis=0)
        axes[1].plot(steps, cm, color=col, lw=1.7, label=lbl)
        summary[f"{REFILL}_{ls}"] = {"top10_c06": ms[3], "c_ideal_t400": float(cm[-1])}
    axes[0].axhline(0.10, color="gray", ls=":", lw=1.0, label="Exact equality (0.10)")
    axes[0].set_title("Random refill (random_cells) — (a) Closed-cohort top-10% share")
    axes[1].set_title("Random refill (random_cells) — (b) 400-step alignment lifecycle (c=0.6)")
    axes[0].set_ylabel("Top-10% prestige share")
    axes[1].set_ylabel("Corr(P_out, M*)")
    axes[1].axhline(0.0, color="gray", ls="--", lw=0.8)
    axes[0].set_xlabel("Curiosity β = c")
    axes[1].set_xlabel("Step t")
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.9)
    fig.suptitle(f"Paper 1 — Figure 6 [{TAG_Z}] (M0 equality floor and 400-step alignment lifecycle)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    _save(fig, "P1_Fig6_equality_lifecycle")
    return summary


def gate_m0_figs(stats: dict[str, Any]) -> dict[str, Any]:
    """The redrawn M0 Figs. 3-6 against CONT11's ``random_cells`` entries (must be equal)."""
    ref = json.load(open(STD_DIR / "summary_stats.json"))
    pairs = []

    def walk(path: str, mine: Any, theirs: Any) -> None:
        if isinstance(mine, dict):
            for k in mine:
                walk(f"{path}.{k}", mine[k], theirs[k])
        else:
            pairs.append((path, mine, theirs))

    for fig_key in ("p1_fig3", "p1_fig4", "p1_fig5", "p1_fig6"):
        for k, v in stats[fig_key].items():
            walk(f"{fig_key}.{k}", v, ref[fig_key][k])
    bad = [p for p in pairs if not (p[1] == p[2] or abs(float(p[1]) - float(p[2])) <= 1e-12)]
    return {"n_checked": len(pairs), "n_ok": len(pairs) - len(bad), "failures": bad}


# --------------------------------------------------------------- gate G-STD
def gate_std(stats: dict[str, Any]) -> dict[str, Any]:
    """The standard numbers recomputed here against CONT11's summary_stats.json (random_cells)."""
    ref = json.load(open(STD_DIR / "summary_stats.json"))
    pairs = []
    for tier in pmf.POP_STYLE:
        for k in ("harvest_success_mean", "c_ideal_tm_mean", "c_fin", "c_bar_tm"):
            pairs.append((f"fig1 {tier} {k}", stats["p1_fig1"][f"standard_{tier}"][k],
                          ref["p1_fig1"][f"{REFILL}_{tier}"][k]))
    for ls in ("mgstd5", "noisypr5"):
        for arm in ("omega0_output", "peer_default", "omega05_blend", "omega1_vis", "control"):
            pairs.append((f"p2 fig3 {ls} {arm} c_fin", stats["p2_fig3"][f"{ls}_standard_{arm}"]["c_fin"],
                          ref["p2_fig3"][f"{ls}_{REFILL}_{arm}"]["c_fin"]))
        pairs.append((f"p2 fig4 {ls} omega*", stats["p2_fig4"][f"standard_{ls}_omega_star"],
                      ref["p2_fig4"][f"{REFILL}_{ls}_omega_star"]))
    bad = [p for p in pairs if not (p[1] == p[2] or abs(p[1] - p[2]) <= 1e-12)]
    return {"n_checked": len(pairs), "n_ok": len(pairs) - len(bad), "failures": bad}


def main() -> None:
    stats: dict[str, Any] = {}
    stats["gate_m0_identical"] = gate_m0()
    zero = {}
    for b in ("p1_fig1_fig18", "p1_fig1b", "p1_fig2", "p2_fig3", "p2_fig4a", "p2_fig4b", "p2_fig5"):
        z = pd.read_csv(Z_DIR / f"{b}.csv")
        zero[b] = {"runs": int(len(z)), "zero_outputs": int(z["n_zero_v"].sum()),
                   "zero_visibility": int(z["n_zero_V"].sum())}
    stats["zero_inputs"] = zero
    # compare set (CONT12): both credits; all summary numbers come from here
    stats["p1_fig1"] = plot_fig1_fig18()
    stats["p1_fig1b"] = plot_fig1b()
    stats["p1_fig2"] = plot_fig2()
    stats["p2_fig3"] = plot_p2_fig3()
    stats["p2_fig4"] = plot_p2_fig4(stats["p2_fig3"])
    stats["p2_fig5"] = plot_p2_fig5()
    stats["gate_std_equals_cont11"] = gate_std(stats)
    # adopted set (CONT13): z-scored credit only, CONT11's file names
    plot_fig1_fig18(ADOPTED, "", TAG_Z)
    plot_fig1b(ADOPTED, "", TAG_Z)
    plot_fig2(ADOPTED, "", TAG_Z)
    f3z = plot_p2_fig3(ADOPTED, "", TAG_Z)
    plot_p2_fig4(f3z, ADOPTED, "", TAG_Z)
    plot_p2_fig5(ADOPTED, "", TAG_Z)
    stats["p1_fig3"] = plot_m0_fig3()
    stats["p1_fig4"] = plot_m0_fig4()
    stats["p1_fig5"] = plot_m0_fig5()
    stats["p1_fig6"] = plot_m0_fig6()
    stats["gate_m0_figs_equal_cont11"] = gate_m0_figs(stats)
    with open(Z_DIR / "summary_stats.json", "w") as f:
        json.dump(stats, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps({k: stats[k] for k in ("gate_m0_identical", "zero_inputs", "gate_std_equals_cont11",
                                            "gate_m0_figs_equal_cont11")},
                     indent=1, default=str))
    print(f"Figures -> {FIG_DIR}")


if __name__ == "__main__":
    main()
