"""Analysis of the refill screen (``run_refill_screen.py``): which variables matter.

Reads the stored runs only (``data/refill_screen_v1/runs``).

**Metrics.** Per run:

- mean curiosity and the share of researchers with c <= 0.2 at t = 800
  (Jakob's "cliff");
- the knowledge harvested, as a share of the stock:
  - per generation over the 800 steps;
  - in the last generation (the last 80 steps; ``ADR-0005`` windowed flow);
- ``explored_percentage`` at t = 800;
- ``Corr(prestige, ideal merit)``, mean over the last 80 steps;
- crowding: the share of researchers on the most crowded tile, and occupied
  tiles per researcher, both over the last 80 steps.

**Factor effects.** Balanced three-way ANOVA on the 30 main cells (refill x
N x landscape, 20 runs each):

- sums of squares of the main effects and the interactions;
- eta^2 (the share of the total variance), F and p.

The cell means and the marginal means per factor level carry 95% intervals
over runs.

**Within each N.** Refill x landscape ANOVA, and each refill against the
other four pooled (Welch t-test over runs): at N = 20 the run-to-run spread
of curiosity is about twice that at N = 50 and can hide refill effects.

**Anchor.** The two cells at Jakob's Part A baseline, against the numbers in
``output/reports/darwinian_curiosity_v1.md`` (his correlation column is a
time mean over all steps; the run files keep every 10th step).

**Outputs.**

- ``data/refill_screen_v1/analysis/summary.json``.
- ``data/refill_screen_v1/figures/screen_overview.{pdf,png}``: mean
  curiosity and harvest per generation by refill, N and landscape.
- Works on a partial sweep: it uses the runs on disk and reports their
  number.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "data" / "refill_screen_v1"
OUT = ROOT / "analysis" / "summary.json"
FIG = ROOT / "figures" / "screen_overview"
REFILLS = ["off", "random_cells", "gaussian_neighbour", "periodic_peak", "potential_landscape"]
NS = [20, 50]
LANDSCAPES = ["mgstd5", "noisypr5", "randominit"]
GEN, RECORD, STEPS = 80, 10, 800
LAST = GEN // RECORD  # records in the last generation
#: output/reports/darwinian_curiosity_v1.md, Part A table, prestige_visibility rows
#: (t = 800, sigma_c = 0.05, 20 runs).
JAKOB = {"mgstd5": {"mean_c_800": 0.462, "mean_c_800_pm": 0.103, "share_c_le_0p2": 0.172,
                    "harvest_pct": 0.921, "corr": 0.130},
         "noisypr5": {"mean_c_800": 0.460, "mean_c_800_pm": 0.124, "share_c_le_0p2": 0.262,
                      "harvest_pct": 0.618, "corr": 0.166}}
METRICS = {
    "mean_c_800": "mean curiosity at t = 800",
    "share_c_le_0p2_800": "share of researchers with c <= 0.2 at t = 800",
    "harvest_per_gen": "harvest per generation over 800 steps (share of the stock)",
    "harvest_last_gen": "harvest in the last generation (steps 721-800)",
    "explored_800": "explored share of tiles at t = 800",
    "corr_last_gen": "Corr(prestige, ideal merit), mean over the last 80 steps",
    "largest_pile_share_last_gen": "share of researchers on the most crowded tile, last 80 steps",
    "occupied_per_researcher_last_gen": "occupied tiles per researcher, last 80 steps",
}


def per_run(d: dict) -> dict:
    t = d["traj"]
    n = d["n_agents"]
    c = np.asarray(d["final_curiosity"], float)
    corr = np.asarray(t["corr_prestige_ideal_merit"][-LAST:], float)
    return {
        "mean_c_800": float(t["mean_c"][-1]),
        "share_c_le_0p2_800": float(np.mean(c <= 0.2)),
        "harvest_per_gen": d["cumulative_harvest_flow"] / (STEPS / GEN),
        "harvest_last_gen": float(np.sum(t["flow_window"][-LAST:])),
        "explored_800": float(t["explored_percentage"][-1]),
        "corr_last_gen": float(np.nanmean(corr)) if np.any(np.isfinite(corr)) else float("nan"),
        "largest_pile_share_last_gen": float(np.mean(t["largest_cluster"][-LAST:])) / n,
        "occupied_per_researcher_last_gen": float(np.mean(t["occupied_tiles"][-LAST:])) / n,
        "percentage_knowledge_harvested": d["percentage_knowledge_harvested"],
        "corr_800": float(t["corr_prestige_ideal_merit"][-1]),
        # Jakob's table averages the correlation over every step of a run; the
        # run files keep every 10th step, so this is the same mean over those
        "corr_time_mean_records": float(np.nanmean(np.asarray(t["corr_prestige_ideal_merit"], float))),
    }


def load() -> dict[str, dict[int, dict]]:
    out: dict = {}
    for p in sorted((ROOT / "runs").glob("*/seed_*.json")):
        d = json.loads(p.read_text())
        if not d["stock_check"]["pass"]:
            raise SystemExit(f"stock check failed in {p}")
        out.setdefault(d["cell"], {})[d["seed"]] = per_run(d)
    return out


def ci(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
    return {"mean": round(float(x.mean()), 4), "ci95": round(h, 4),
            "sd": round(float(x.std(ddof=1)), 4) if len(x) > 1 else 0.0, "n": int(len(x))}


def anova(data: dict, metric: str, seeds: list[int]) -> dict:
    """Balanced three-way ANOVA, factors refill (A), N (B), landscape (C)."""
    y = np.array([[[[data[f"{r}_n{n}_{land}"][s][metric] for s in seeds] for land in LANDSCAPES]
                   for n in NS] for r in REFILLS], float)  # shape A x B x C x seeds
    if not np.all(np.isfinite(y)):
        return {"skipped": "non-finite values"}
    grand = y.mean()
    a, b, c, k = y.shape
    m = {(): grand}
    axes = {"refill": 0, "N": 1, "landscape": 2}
    names = list(axes)
    for r in (1, 2, 3):
        for combo in combinations(names, r):
            keep = tuple(axes[f] for f in combo)
            drop = tuple(i for i in range(4) if i not in keep)
            m[combo] = y.mean(axis=drop, keepdims=True)
    # effects by inclusion-exclusion of the means
    eff = {}
    for r in (1, 2, 3):
        for combo in combinations(names, r):
            e = m[combo].copy()
            for rr in range(r - 1, -1, -1):
                for sub in combinations(combo, rr):
                    sign = (-1) ** (r - rr)
                    e = e + sign * (m[sub] if sub else grand)
            eff[combo] = e
    ss_total = float(((y - grand) ** 2).sum())
    cell_means = m[tuple(names)]
    ss_error = float(((y - cell_means) ** 2).sum())
    df_error = a * b * c * (k - 1)
    levels = {"refill": a, "N": b, "landscape": c}
    out = {"ss_total": ss_total, "df_error": df_error, "effects": {}}
    for combo, e in eff.items():
        ss = float((np.broadcast_to(e, y.shape) ** 2).sum())
        df = int(np.prod([levels[f] - 1 for f in combo]))
        f = (ss / df) / (ss_error / df_error) if ss_error > 0 else float("inf")
        out["effects"][" x ".join(combo)] = {
            "eta2": round(ss / ss_total, 4), "df": df, "F": round(f, 2),
            "p": float(stats.f.sf(f, df, df_error))}
    out["effects"]["residual (runs within cells)"] = {"eta2": round(ss_error / ss_total, 4),
                                                      "df": df_error}
    return out


def anova_within_n(data: dict, metric: str, seeds: list[int], n: int) -> dict:
    """Balanced two-way ANOVA (refill x landscape) within one population size,
    and each refill against the other four pooled (Welch t-test over runs)."""
    y = np.array([[[data[f"{r}_n{n}_{land}"][s][metric] for s in seeds] for land in LANDSCAPES]
                  for r in REFILLS], float)  # A x C x seeds
    grand = y.mean()
    ma = y.mean(axis=(1, 2), keepdims=True)
    mc = y.mean(axis=(0, 2), keepdims=True)
    mac = y.mean(axis=2, keepdims=True)
    a, c, k = y.shape
    ss_total = float(((y - grand) ** 2).sum())
    ss_err = float(((y - mac) ** 2).sum())
    df_err = a * c * (k - 1)
    out = {"N": n, "effects": {}}
    for name, e, df in (("refill", ma - grand, a - 1), ("landscape", mc - grand, c - 1),
                        ("refill x landscape", mac - ma - mc + grand, (a - 1) * (c - 1))):
        ss = float((np.broadcast_to(e, y.shape) ** 2).sum())
        f = (ss / df) / (ss_err / df_err)
        out["effects"][name] = {"eta2": round(ss / ss_total, 4), "df": df, "F": round(f, 2),
                                "p": float(stats.f.sf(f, df, df_err))}
    out["effects"]["residual (runs within cells)"] = {"eta2": round(ss_err / ss_total, 4), "df": df_err}
    out["each_refill_vs_others"] = {}
    for i, r in enumerate(REFILLS):
        this = y[i].ravel()
        rest = np.delete(y, i, axis=0).ravel()
        t = stats.ttest_ind(this, rest, equal_var=False)
        out["each_refill_vs_others"][r] = {"difference": round(float(this.mean() - rest.mean()), 4),
                                           "t": round(float(t.statistic), 2), "p": float(t.pvalue)}
    return out


def figure(cells: dict) -> None:
    blue, orange, grey = "#2370cd", "#f47230", "#6e6e6e"
    text, text2, grid = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({
        "font.size": 8, "axes.edgecolor": text2, "axes.labelcolor": text,
        "xtick.color": text2, "ytick.color": text2, "axes.grid": True, "grid.color": grid,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42})
    rows = [("mean_c_800", "Mean curiosity at t = 800\n(10 generations)"),
            ("harvest_per_gen", "Knowledge harvested per generation\n(share of the stock)")]
    labels = ["off", "random cells", "Gaussian neighbour", "periodic peak", "potential landscape"]
    land_titles = {"mgstd5": "Two hills (mgstd5)", "noisypr5": "Noisy hill (noisypr5)",
                   "randominit": "Noise (randominit)"}
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.0), sharey="row", sharex=True)
    x = np.arange(len(REFILLS))
    for i, (metric, ylab) in enumerate(rows):
        for j, land in enumerate(LANDSCAPES):
            ax = axs[i, j]
            if metric == "mean_c_800":
                ax.axhline(0.5, color=grey, lw=0.8, ls="--", zorder=1)
            for n, col, dx in ((20, blue, -0.12), (50, orange, 0.12)):
                st = [cells.get(f"{r}_n{n}_{land}", {}).get(metric) for r in REFILLS]
                ok = [k for k, v in enumerate(st) if v]
                ax.errorbar(x[ok] + dx, [st[k]["mean"] for k in ok], yerr=[st[k]["ci95"] for k in ok],
                            fmt="o", ms=4.5, color=col, mec="white", mew=0.8, elinewidth=1.2,
                            capsize=0, zorder=3, label=f"N = {n}")
            if i == 0:
                ax.set_title(land_titles[land], fontsize=8.5, color=text)
            if j == 0:
                ax.set_ylabel(ylab)
            ax.set_xticks(x, labels, fontsize=7, rotation=35, ha="right", rotation_mode="anchor")
            ax.grid(axis="x", visible=False)
            if metric == "mean_c_800":
                ax.set_ylim(0, 1)
    axs[0, 0].text(0.02, 0.5, "founders' mean", transform=axs[0, 0].get_yaxis_transform(),
                   fontsize=6.5, color=text2, va="bottom")
    handles, names = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=2, fontsize=7.5, handletextpad=0.3,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


def main() -> int:
    data = load()
    main_cells = [f"{r}_n{n}_{land}" for r in REFILLS for n in NS for land in LANDSCAPES]
    seeds = sorted(set.intersection(*[set(data.get(c, {})) for c in main_cells])) if all(
        c in data for c in main_cells) else []
    res: dict = {"runs_on_disk": sum(len(v) for v in data.values()),
                 "seeds_complete_in_all_main_cells": seeds, "metrics": METRICS, "cells": {},
                 "marginal_means": {}, "anova": {}, "anova_within_N": {}, "anchor": {}}
    for cell, runs in data.items():
        res["cells"][cell] = {k: ci([v[k] for v in runs.values()]) for k in next(iter(runs.values()))}
    for metric in METRICS:
        mm = {}
        for fac, levels, key in (("refill", REFILLS, lambda r, n, l: r), ("N", NS, lambda r, n, l: n),
                                 ("landscape", LANDSCAPES, lambda r, n, l: l)):
            mm[fac] = {}
            for lev in levels:
                vals = [data[f"{r}_n{n}_{land}"][s][metric]
                        for r in REFILLS for n in NS for land in LANDSCAPES
                        if key(r, n, land) == lev and f"{r}_n{n}_{land}" in data
                        for s in data[f"{r}_n{n}_{land}"]]
                if vals:
                    mm[fac][str(lev)] = ci(vals)
        res["marginal_means"][metric] = mm
        if len(seeds) >= 2:
            res["anova"][metric] = anova(data, metric, seeds)
            res["anova_within_N"][metric] = {str(n): anova_within_n(data, metric, seeds, n) for n in NS}
    for land in ("mgstd5", "noisypr5"):
        runs = data.get(f"anchor_off_n20_{land}_sd005", {})
        if runs:
            v = list(runs.values())
            res["anchor"][land] = {
                "runs": len(v),
                "mean_c_800": ci([r["mean_c_800"] for r in v]),
                "share_c_le_0p2_800": ci([r["share_c_le_0p2_800"] for r in v]),
                "percentage_knowledge_harvested": ci([r["percentage_knowledge_harvested"] for r in v]),
                "corr_800": ci([r["corr_800"] for r in v]),
                "corr_time_mean_records": ci([r["corr_time_mean_records"] for r in v]),
                "jakob_report": JAKOB[land]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    figure(res["cells"])
    print(json.dumps({"runs_on_disk": res["runs_on_disk"], "complete_seeds": len(seeds)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
