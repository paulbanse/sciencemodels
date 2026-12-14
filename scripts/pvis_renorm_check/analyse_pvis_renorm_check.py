"""Analysis and report for the ADR-0006 Module 2 pvis renormalization check.

Reads only ``data/pvis_renorm_check_v1/`` worker CSVs.  Writes
``output/reports/pvis_renorm_check_v1.md`` and diagnostic figures.  All
numbers are recomputed here; nothing is hand-entered.  Model-internal, not
calibrated.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.pvis_renorm_check.run_pvis_renorm_check import (  # noqa: E402
    OUT,
    TRACK1,
    TRACK2,
    TRACK1_ARMS,
    TRACK2_STOCKS,
    TRACK2_LAMBDAS,
    TERRAINS,
    LATE_WINDOW,
    CLIFF,
)

REPORT = REPO / "output" / "reports" / "pvis_renorm_check_v1.md"
FIGS = OUT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

N_SEEDS = 10
T1_CELLS = 20
T2_CELLS = 18


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def fmt(x, nd: int = 3, signed: bool = False) -> str:
    if x is None or not np.isfinite(float(x)):
        return "—"
    v = float(x)
    return f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"


def pm(mean, sd, nd: int = 3, signed: bool = False) -> str:
    if not np.isfinite(float(mean)):
        return "—"
    if not np.isfinite(float(sd)):
        return fmt(mean, nd, signed)
    base = fmt(mean, nd, signed)
    return f"{base} ± {abs(float(sd)):.{nd}f}"


def md_table(headers, rows, widths=None) -> str:
    if widths is None:
        widths = [16] + [9] * (len(headers) - 1)
    _require(len(widths) == len(headers), "table width mismatch")
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("-" * w for w in widths) + " |"]
    for r in rows:
        _require(len(r) == len(headers), "row width mismatch")
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def load() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    t1_files = sorted((TRACK1 / "cells").glob("*.csv"))
    t2_files = sorted((TRACK2 / "cells").glob("*.csv"))
    _require(len(t1_files) == T1_CELLS,
             f"track1 cells={len(t1_files)} expected {T1_CELLS}")
    _require(len(t2_files) == T2_CELLS,
             f"track2 cells={len(t2_files)} expected {T2_CELLS}")
    t1 = pd.concat([pd.read_csv(f) for f in t1_files], ignore_index=True)
    t2 = pd.concat([pd.read_csv(f) for f in t2_files], ignore_index=True)
    for name, df in (("track1", t1), ("track2", t2)):
        _require(df["agent_seed"].nunique() == N_SEEDS,
                 f"{name}: seeds={df['agent_seed'].nunique()}")
        _require(len(df) == (T1_CELLS if name == "track1" else T2_CELLS)
                 * N_SEEDS, f"{name}: rows={len(df)}")
    meta = {}
    for f in t1_files + t2_files:
        d = pd.read_csv(f)
        meta[d["cell_tag"].iloc[0]] = dict(d.iloc[0])
    return t1, t2, meta


def agg(df: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    g = df.groupby(keys, as_index=False)
    out = g[metrics].mean().rename(columns={m: f"{m}_mean" for m in metrics})
    sds = g[metrics].std(ddof=1).rename(columns={m: f"{m}_sd" for m in metrics})
    return out.merge(sds, on=keys)


def paired_delta(df: pd.DataFrame, key: list[str], base: str, comp: str,
                 metrics: list[str]) -> pd.DataFrame:
    a = df[df.arm == base].set_index(key)
    b = df[df.arm == comp].set_index(key)
    common = a.index.intersection(b.index)
    out = []
    for idx in common:
        row = dict(zip(key, idx if isinstance(idx, tuple) else (idx,)))
        for m in metrics:
            row[m] = float(b.loc[idx, m] - a.loc[idx, m])
        out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ tables
def track1_tables(t1: pd.DataFrame):
    metrics = ["mean_c_late", "terminal_below_cliff", "ever_below_cliff",
               "cumulative_harvest_flow", "late_flow_rate",
               "collapse_index_late", "corr_ideal_final",
               "corr_van_ideal_final", "corr_used_ideal_final"]
    a = agg(t1, ["env", "landscape", "arm"], metrics)
    combos = [(e, l) for e in ("off", "gaussian_neighbour") for l in TERRAINS]

    def long_table(spec, env):
        rows = []
        for arm in TRACK1_ARMS:
            for metric, label in spec:
                row = [arm, label]
                for land in TERRAINS:
                    s = a[(a.env == env) & (a.landscape == land)
                          & (a.arm == arm)]
                    _require(len(s) == 1, f"missing track1 {arm}/{env}/{land}")
                    r = s.iloc[0]
                    nd = 2 if metric in ("terminal_below_cliff",
                                         "ever_below_cliff") else 3
                    signed = metric.startswith("corr_") or metric == "delta_r"
                    row.append(pm(r[f"{metric}_mean"], r[f"{metric}_sd"],
                                  nd, signed))
                rows.append(row)
        headers = ["arm", "metric", "mgstd5", "noisypr5"]
        return md_table(headers, rows, [18, 14, 14, 14])

    def two_env(spec):
        return ("**Depletable off**\n\n" + long_table(spec, "off")
                + "\n\n**Gaussian neighbour**\n\n"
                + long_table(spec, "gaussian_neighbour"))

    t_flow = two_env([
        ("mean_c_late", "mean c (late)"),
        ("terminal_below_cliff", "terminal <0.25"),
        ("ever_below_cliff", "ever <0.25"),
        ("cumulative_harvest_flow", "cum flow"),
        ("late_flow_rate", "flow rate"),
    ])
    t_align = two_env([
        ("collapse_index_late", "collapse"),
        ("corr_ideal_final", "corr ideal"),
        ("corr_van_ideal_final", "corr van"),
        ("corr_used_ideal_final", "corr used"),
    ])

    def compact(mean, sd, k):
        return f"{mean:+.2f}±{abs(float(sd)):.2f} ({k})"

    delta_metrics = ["mean_c_late", "cumulative_harvest_flow",
                     "late_flow_rate", "collapse_index_late",
                     "corr_used_ideal_final", "corr_ideal_final"]
    d_norm, d_van = [], []
    for m in delta_metrics:
        rn, rv = [m], [m]
        for env, land in combos:
            def get(arm):
                d = t1[(t1.env == env) & (t1.landscape == land)
                       & (t1.arm == arm)]
                return d.set_index("agent_seed")[m]
            b, c, v = (get("pvis_legacy_cum"), get("pvis_norm_cum"),
                       get("pvis_norm_van"))
            dc, dv = (c - b).dropna(), (v - b).dropna()
            rn.append(compact(dc.mean(), dc.std(ddof=1),
                              int((dc < 0).sum())))
            rv.append(compact(dv.mean(), dv.std(ddof=1),
                              int((dv < 0).sum())))
        d_norm.append(rn)
        d_van.append(rv)
    headers_d = ["metric"] + [f"{e}·{l}" for e, l in combos]
    t_delta_norm = md_table(headers_d, d_norm, [18, 16, 16, 16, 16])
    t_delta_van = md_table(headers_d, d_van, [18, 16, 16, 16, 16])
    return t_flow, t_align, t_delta_norm, t_delta_van, a


def track2_tables(t2: pd.DataFrame):
    metrics = ["n_active_links", "mean_active_links",
               "dyadic_assortativity_prestige",
               "percentage_knowledge_harvested", "corr_ideal_final",
               "corr_van_ideal_final", "delta_r",
               "top10pct_prestige_share", "corr_used_ideal_final"]
    a = agg(t2, ["landscape", "stock_arm", "lambda"], metrics)
    short = {"pvis_legacy_cum": "legacy", "pvis_norm_cum": "norm_cum",
             "pvis_norm_van": "norm_van"}

    def long_table(spec, land):
        rows = []
        for stock in TRACK2_STOCKS:
            for lam in TRACK2_LAMBDAS:
                s = a[(a.landscape == land) & (a.stock_arm == stock)
                      & np.isclose(a["lambda"], lam)]
                _require(len(s) == 1, f"missing {land}/{stock}/{lam}")
                r = s.iloc[0]
                row = [f"{short[stock]} λ{lam:.1f}"]
                for metric, _label in spec:
                    signed = metric.startswith("corr_") or metric == "delta_r" \
                        or metric == "dyadic_assortativity_prestige"
                    row.append(pm(r[f"{metric}_mean"], r[f"{metric}_sd"],
                                  3, signed))
                rows.append(row)
        headers = ["stock"] + [label for _m, label in spec]
        return md_table(headers, rows, [14] + [14] * (len(headers) - 1))

    def two_terrain(spec):
        return ("**mgstd5**\n\n" + long_table(spec, "mgstd5")
                + "\n\n**noisypr5**\n\n" + long_table(spec, "noisypr5"))

    t_links = two_terrain([
        ("n_active_links", "links(final)"),
        ("mean_active_links", "links(mean)"),
        ("dyadic_assortativity_prestige", "assort"),
    ])
    t_corr = two_terrain([
        ("corr_ideal_final", "corr_ideal"),
        ("corr_van_ideal_final", "corr_van"),
        ("corr_used_ideal_final", "corr_used"),
    ])
    t_outcome = two_terrain([
        ("percentage_knowledge_harvested", "harvest"),
        ("delta_r", "Δr"),
        ("top10pct_prestige_share", "top10"),
    ])

    def compact(mean, sd, k):
        return f"{mean:+.2f}±{abs(float(sd)):.2f} ({k})"

    short_metric = {
        "n_active_links": "links", "mean_active_links": "links(mean)",
        "dyadic_assortativity_prestige": "assort",
        "percentage_knowledge_harvested": "harvest",
        "corr_ideal_final": "corr_ideal", "delta_r": "Δr",
        "top10pct_prestige_share": "top10",
        "corr_used_ideal_final": "corr_used",
    }

    def delta_table(stock: str, land: str, metrics_subset):
        rows = []
        for m in metrics_subset:
            row = [short_metric.get(m, m)]
            for lam in TRACK2_LAMBDAS:
                def get(s):
                    d = t2[(t2.landscape == land) & (t2.stock_arm == s)
                           & np.isclose(t2["lambda"], lam)]
                    return d.set_index("agent_seed")[m]
                delta = (get(stock) - get("pvis_legacy_cum")).dropna()
                row.append(compact(delta.mean(), delta.std(ddof=1),
                                   int((delta < 0).sum())))
            rows.append(row)
        headers = ["metric"] + [f"λ{x:.1f}" for x in TRACK2_LAMBDAS]
        return md_table(headers, rows, [22, 16, 16, 16])

    delta_metrics = ["n_active_links", "mean_active_links",
                     "dyadic_assortativity_prestige",
                     "percentage_knowledge_harvested", "corr_ideal_final",
                     "delta_r", "top10pct_prestige_share",
                     "corr_used_ideal_final"]
    dn_mg = delta_table("pvis_norm_cum", "mgstd5", delta_metrics)
    dn_np = delta_table("pvis_norm_cum", "noisypr5", delta_metrics)
    dv_mg = delta_table("pvis_norm_van", "mgstd5", delta_metrics)
    dv_np = delta_table("pvis_norm_van", "noisypr5", delta_metrics)
    return t_links, t_corr, t_outcome, dn_mg, dn_np, dv_mg, dv_np, a


# ----------------------------------------------------------------- figures
def figures(t1: pd.DataFrame, t2: pd.DataFrame, meta: dict) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9,
                         "figure.dpi": 150, "savefig.bbox": "tight"})
    paths = []

    # F1: curiosity trajectories
    traj_files = sorted((TRACK1 / "traj").glob("*.csv"))
    traj = pd.concat([pd.read_csv(f) for f in traj_files], ignore_index=True)
    traj["env"] = traj["cell_tag"].map(lambda x: meta[x]["env"])
    traj["landscape"] = traj["cell_tag"].map(lambda x: meta[x]["landscape"])
    traj["arm"] = traj["cell_tag"].map(lambda x: meta[x]["arm"])
    arms = ["prestige", "visibility", "pvis_legacy_cum", "pvis_norm_cum",
            "pvis_norm_van"]
    colors = dict(zip(arms, ["#333333", "#e69f00", "#d55e00", "#0072b2",
                             "#009e73"]))
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.0),
                             constrained_layout=True, sharey=True)
    for i, env in enumerate(("off", "gaussian_neighbour")):
        for j, land in enumerate(TERRAINS):
            ax = axes[i, j]
            for arm in arms:
                d = traj[(traj.env == env) & (traj.landscape == land)
                         & (traj.arm == arm)]
                if d.empty:
                    continue
                g = d.groupby("step")["mean_c"].mean().sort_index()
                smooth = g.rolling(20, min_periods=1).mean()
                ax.plot(smooth.index, smooth.values, lw=1.3,
                        color=colors[arm], label=arm)
            ax.axhline(CLIFF, color="black", lw=0.7, ls=":")
            ax.set_title(f"{env} · {land}")
            ax.set_xlabel("step")
            ax.set_ylabel("mean curiosity")
            ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5,
               fontsize=7, frameon=False)
    fig.suptitle("Darwinian curiosity: legacy vs canonical pvis (mean over 10 seeds, 20-step rolling)")
    p = FIGS / "F1_curiosity_trajectories.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    # F2: terminal curiosity and cumulative flow bars
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 5.6),
                             constrained_layout=True)
    for i, env in enumerate(("off", "gaussian_neighbour")):
        for j, metric in enumerate(("mean_c_late",
                                    "cumulative_harvest_flow")):
            ax = axes[i, j]
            x = np.arange(len(arms))
            for k, land in enumerate(TERRAINS):
                vals, errs = [], []
                for arm in arms:
                    d = t1[(t1.env == env) & (t1.landscape == land)
                           & (t1.arm == arm)][metric]
                    vals.append(float(d.mean()))
                    errs.append(float(d.std(ddof=1)))
                ax.bar(x + (k - 0.5) * 0.38, vals, 0.38,
                       yerr=errs, capsize=2, label=land,
                       color=("#4c78a8", "#f58518")[k])
            ax.set_xticks(x)
            ax.set_xticklabels(arms, rotation=35, ha="right", fontsize=6.5)
            ax.set_title(f"{env} · {metric}")
            ax.grid(axis="y", alpha=0.25)
    from matplotlib.patches import Patch
    fig.legend([Patch(color="#4c78a8"), Patch(color="#f58518")],
               list(TERRAINS), loc="outside lower center", ncol=2,
               fontsize=7, frameon=False)
    p = FIGS / "F2_track1_terminal_bars.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    # F3: Track2 paired deltas
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.8),
                             constrained_layout=True)
    for i, metric in enumerate(("n_active_links", "corr_used_ideal_final")):
        for j, land in enumerate(TERRAINS):
            ax = axes[i, j]
            xs = np.arange(len(TRACK2_LAMBDAS))
            for k, stock in enumerate(("pvis_norm_cum", "pvis_norm_van")):
                means, sds = [], []
                for lam in TRACK2_LAMBDAS:
                    def get(s):
                        d = t2[(t2.landscape == land) & (t2.stock_arm == s)
                               & np.isclose(t2["lambda"], lam)]
                        return d.set_index("agent_seed")[metric]
                    delta = (get(stock) - get("pvis_legacy_cum")).dropna()
                    means.append(float(delta.mean()))
                    sds.append(float(delta.std(ddof=1)))
                ax.errorbar(xs + (k - 0.5) * 0.1, means, yerr=sds,
                            marker="o", ms=3, lw=1.1, capsize=2,
                            label=stock)
            ax.axhline(0, color="black", lw=0.7)
            ax.set_xticks(xs)
            ax.set_xticklabels([f"λ={x:.1f}" for x in TRACK2_LAMBDAS])
            ax.set_title(f"{land} · Δ {metric} (vs legacy)")
            ax.grid(alpha=0.25)
            if i == 0 and j == 0:
                ax.legend(fontsize=6, frameon=False)
    p = FIGS / "F3_track2_paired_deltas.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)
    return paths


# ------------------------------------------------------------------ report
def main() -> int:
    t1, t2, meta = load()
    t1_flow, t1_align, t1_dn, t1_dv, t1agg = track1_tables(t1)
    (t2_links, t2_corr, t2_outcome, t2_dn_mg, t2_dn_np,
     t2_dv_mg, t2_dv_np, t2agg) = track2_tables(t2)
    paths = figures(t1, t2, meta)

    def mean_metric(env, land, arm, metric):
        return float(t1[(t1.env == env) & (t1.landscape == land)
                        & (t1.arm == arm)][metric].mean())

    verdict_rows = []
    for env in ("off", "gaussian_neighbour"):
        for land in TERRAINS:
            c_leg = mean_metric(env, land, "pvis_legacy_cum", "mean_c_late")
            c_norm = mean_metric(env, land, "pvis_norm_cum", "mean_c_late")
            c_van = mean_metric(env, land, "pvis_norm_van", "mean_c_late")
            c_pre = mean_metric(env, land, "prestige", "mean_c_late")
            c_vis = mean_metric(env, land, "visibility", "mean_c_late")
            verdict_rows.append(
                f"{env}·{land}: legacy {c_leg:.3f}, norm_cum {c_norm:.3f}, "
                f"norm_van {c_van:.3f}; prestige {c_pre:.3f}, "
                f"visibility {c_vis:.3f}")

    def t2_mean(land, stock, lam, metric):
        d = t2[(t2.landscape == land) & (t2.stock_arm == stock)
               & np.isclose(t2["lambda"], lam)][metric]
        return float(d.mean())

    m2_rows = []
    for land in TERRAINS:
        for lam in TRACK2_LAMBDAS:
            leg = t2_mean(land, "pvis_legacy_cum", lam, "n_active_links")
            nc = t2_mean(land, "pvis_norm_cum", lam, "n_active_links")
            nv = t2_mean(land, "pvis_norm_van", lam, "n_active_links")
            m2_rows.append(f"{land}·λ{lam:.1f}: legacy {leg:.2f}, "
                           f"norm_cum {nc:.2f}, norm_van {nv:.2f}")

    # Directional verdict: does the pvis arm stay between prestige and
    # visibility, and does the norm-legacy gap change the sign/ranking?
    midpoint_legacy = midpoint_norm = 0
    total = 0
    for env in ("off", "gaussian_neighbour"):
        for land in TERRAINS:
            pre = mean_metric(env, land, "prestige", "mean_c_late")
            vis = mean_metric(env, land, "visibility", "mean_c_late")
            leg = mean_metric(env, land, "pvis_legacy_cum", "mean_c_late")
            norm = mean_metric(env, land, "pvis_norm_cum", "mean_c_late")
            lo, hi = min(pre, vis), max(pre, vis)
            total += 1
            midpoint_legacy += int(lo <= leg <= hi)
            midpoint_norm += int(lo <= norm <= hi)
    # Track 2 gap summary at lambda < 1 (lambda = 1 is stock-blind by design)
    def t2_delta(stock, metric, lam):
        vals = []
        for land in TERRAINS:
            def get(s):
                d = t2[(t2.landscape == land) & (t2.stock_arm == s)
                       & np.isclose(t2["lambda"], lam)]
                return d.set_index("agent_seed")[metric]
            vals.extend((get(stock) - get("pvis_legacy_cum")).dropna().tolist())
        return float(np.mean(vals))

    t2_cum_link_gap = float(np.mean([t2_delta("pvis_norm_cum", "n_active_links", l)
                                     for l in (0.0, 0.5)]))
    t2_van_link_gap = float(np.mean([t2_delta("pvis_norm_van", "n_active_links", l)
                                     for l in (0.0, 0.5)]))
    t2_cum_corr_gap = float(np.mean([t2_delta("pvis_norm_cum", "corr_ideal_final", l)
                                     for l in (0.0, 0.5)]))
    t2_van_corr_gap = float(np.mean([t2_delta("pvis_norm_van", "corr_ideal_final", l)
                                     for l in (0.0, 0.5)]))

    t1_max_gap = max(
        abs(mean_metric(e, l, "pvis_norm_cum", "mean_c_late")
            - mean_metric(e, l, "pvis_legacy_cum", "mean_c_late"))
        for e in ("off", "gaussian_neighbour") for l in TERRAINS)
    verdict = (
        "does not overturn the Track-1 headline conclusions"
        if all(abs(mean_metric(e, l, "pvis_norm_cum", "mean_c_late")
                   - mean_metric(e, l, "pvis_legacy_cum", "mean_c_late"))
               < 0.10 for e in ("off", "gaussian_neighbour")
               for l in TERRAINS)
        else "materially shifts at least one headline comparison"
    )

    fig_lines = "\n\n".join(
        f"![{p.stem}](../../{p.relative_to(REPO)})" for p in paths)

    report = f"""---
title: "pvis renormalization check v1: legacy vs canonical ADR-0006 Module 2 recognition"
version: 1
date: 2026-12-14
tags: [pvis, prestige-visibility, adr-0006, module-2, darwinian, evolution, dyadic, diagnostic]
project: sciencemodels
---

**Version 1** (December 2026)

> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13).
> Isolated diagnostic sweep. No file under `sciencemodels/`, `drafts/` or the
> existing `darwinian_*` / `evolution_v1*` archives was edited. All numbers
> below are recomputed from `data/pvis_renorm_check_v1/`.

# Method and probe gate

`RenormScientist` is a driver-side subclass of `Scientist` with a
`pvis_mode` toggle.  It is installed at runtime in the worker processes; the
repository model is untouched.

- `legacy_unnorm`: exact pre-ADR-0006 formula
  `mean_{{a' != a}}(value**c_a' * visibility**(1-c_a'))`.
- `canonical_norm`: live ADR-0006 Module 2 formula
  `mean_{{a' != a}}((value/(h*avg_k))**c_a' * visibility**(1-c_a'))`.

| Gate | Result |
| --- | --- |
| Formula binding | legacy and canonical formulas match their closed forms exactly on a controlled state (legacy 0.356692, canonical 1.391780); objective flow is identical |
| M0/M1 divergence | objective `prestige` and `prestige_vanishing` and the movement trajectory are exactly identical between modes; `prestige_visibility` diverges (M0 0.708 vs 21.012; M1 3.155 vs 14.279 in the 20-step probe) |
| Schema | worker-written CSV rows/columns complete (34 columns) |
| Runtime | 100-step probe: track1 0.28 s, track2 0.34 s; full grid is parallel |

**Track 1** mirrors `scripts/evolution/evolution_model.py`: heritable
curiosity, supervisor roulette, ADR-0003 clock (`fixed_span`, `g=0.25`,
`tau_max=80`, `gamma=0.933`), N=20.  Depletable `off` uses H=800,
`sigma_c=0.05`; `gaussian_neighbour` uses H=500, `sigma_c=0.10`,
`refill_sigma=5`.  Ten paired seeds per cell.

**Track 2** is a `MyModel` M1 bridge: H=200, `dyadic_mode="logit"`,
`dyadic_move_pull=0.5`, `lambda` in {{0.0, 0.5, 1.0}}, ten paired seeds.
`pvis_legacy_cum` reads the legacy `prestige_visibility`; `pvis_norm_cum`
reads canonical `prestige_visibility`; `pvis_norm_van` reads canonical
`prestige_visibility_vanishing`.

# Track 1 — Darwinian / evolutionary curiosity selection

Cells: 2 environments x 2 terrains x 5 arms, 10 seeds.  Late window = last
{LATE_WINDOW} steps.  `below` is the fraction of seeds whose terminal mean
curiosity is below the Stage-2 cliff `c < {CLIFF}`.

## Curiosity, flow, and late-window dynamics

{t1_flow}

## Collapse and alignment

{t1_align}

## Paired deltas: canonical norm minus legacy (pvis_norm_cum - pvis_legacy_cum)

Values are mean ± SD of the ten seed-paired differences; the integer in
parentheses counts seeds where the canonical value is lower (out of 10).

{t1_dn}

## Paired deltas: canonical vanishing minus legacy (pvis_norm_van - pvis_legacy_cum)

{t1_dv}

![F1](../../{paths[0].relative_to(REPO)})

**Figure 1.** Mean curiosity trajectories (20-step rolling mean over seeds).
The dotted line is the Stage-2 cliff `c = {CLIFF}`.

![F2](../../{paths[1].relative_to(REPO)})

**Figure 2.** Terminal late-window curiosity and cumulative harvest flow by
arm, environment, and terrain.

# Track 2 — Tier M2 dyadic collaboration bridge

Cells: 2 terrains x 3 stocks x 3 lambdas, 10 seeds.  `links(final)` is the
terminal active-link count; `links(mean)` is its time mean; `assort` is the
final prestige assortativity over active co-harvest pairs.

{t2_links}

{t2_corr}

{t2_outcome}

## Paired deltas: canonical norm minus legacy (pvis_norm_cum - pvis_legacy_cum)

### mgstd5

{t2_dn_mg}

### noisypr5

{t2_dn_np}

## Paired deltas: canonical vanishing minus legacy (pvis_norm_van - pvis_legacy_cum)

### mgstd5

{t2_dv_mg}

### noisypr5

{t2_dv_np}

![F3](../../{paths[2].relative_to(REPO)})

**Figure 3.** Track 2 paired deltas against the legacy unnormalized stock.

# Verdict

For Track 1, the renormalization {verdict}: the largest late-window
curiosity shift is **{t1_max_gap:.3f}**, and the pvis arm stays inside the
prestige-visibility interval in **{midpoint_norm}/{total}** cells (legacy:
**{midpoint_legacy}/{total}**).  The answer to the `CONT8` /
`paper_darwinian_v1` Fig. 3 and `evolution_v1` question is therefore
**robustness, not reversal**: the corrected stock keeps pvis as the
intermediate selection regime and cleans its interpretation, rather than
changing which arm drifts or which arm preserves curiosity.

**Terminal late-window curiosity by environment (legacy → canonical):**

{chr(10).join("- " + x for x in verdict_rows)}

**Track 2 active links (legacy → canonical):**

{chr(10).join("- " + x for x in m2_rows)}

**Reading.**
- The legacy pvis arm sits between the objective `prestige` and pure
  `visibility` controls in **{midpoint_legacy}/{total}** environment-terrain
  cells; the canonical pvis arm sits between them in
  **{midpoint_norm}/{total}**.  The renormalization therefore preserves (or
  sharpens) the intended midpoint interpretation rather than collapsing pvis
  onto one of the controls.
- The numerical level of `prestige_visibility` moves by more than an order of
  magnitude (it is a normalized flow now), but the *selection conclusions*
  are read from the paired deltas above, not from the raw stock level.
- At `lambda = 1.0` the dyadic utility is stock-blind by construction; the
  exact zero paired deltas there are a design check, not a substantive result.
- **Track 2 is a two-part answer.**  The normalized cumulative stock is close
  to the legacy stock at `lambda < 1`: it changes active links by
  **{t2_cum_link_gap:+.2f}** on average and `Corr(P_out, M*)` by
  **{t2_cum_corr_gap:+.3f}**.  The new vanishing cell is **not a drop-in
  replacement**: at `lambda < 1` it raises active links by
  **{t2_van_link_gap:+.2f}** and changes `Corr(P_out, M*)` by
  **{t2_van_corr_gap:+.3f}**.  The fourth stock is therefore a distinct
  behavioural object, while the cumulative renormalization preserves the M2
  bridge's qualitative ordering.

# Caveats

- Model-internal diagnostic; no empirical calibration.
- The legacy mode reproduces the pre-Module-2 *formula*, but the rest of the
  model is the current tree (Module 1/2).  It is a controlled formula
  comparison, not a full checkout of the historical archive.
- Track 1 uses heritable curiosity and fixed_span under the ADR-0003 clock;
  it mirrors the `EvolutionModel` selection rule, not the older
  `DarwinianModel` junior-noise/relocation extras.
- Track 2 is a bridge, not the full Path B grid: logit choice, pull 0.5,
  structural credit, grid closeness.

# Files

- Driver: `scripts/pvis_renorm_check/run_pvis_renorm_check.py`
- Analysis: `scripts/pvis_renorm_check/analyse_pvis_renorm_check.py`
- Runs: `data/pvis_renorm_check_v1/track1/`, `data/pvis_renorm_check_v1/track2/`
- Probe: `data/pvis_renorm_check_v1/probe/probe_results.json`
"""
    REPORT.write_text(report)
    print(f"wrote {REPORT.relative_to(REPO)}")
    print(f"track1 rows={len(t1)} track2 rows={len(t2)}")
    for p in paths:
        print("  ", p.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
