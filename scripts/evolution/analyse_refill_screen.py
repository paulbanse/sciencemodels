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

**Unexpected combinations** (``--set all``). Within each N, every
refill x landscape cell mean is compared with the additive prediction
(grand mean + refill effect + landscape effect). The residual is divided by
its standard error, sqrt(MSE / runs x (a - 1)(c - 1) / (a c)) for a refills
and c landscapes. A cell is flagged when |z| > 3.29 (two-sided p < 0.001).
Also reported, per landscape: the ranking of the refill modes, and whether
the best mode changes between landscapes.

**Outputs.**

- ``--set first3`` (default): the three landscapes run first (``mgstd5``,
  ``noisypr5``, ``randominit``), which ``output/reports/refill_screen_v1.md``
  quotes:
  - ``data/refill_screen_v1/analysis/summary.json``;
  - ``data/refill_screen_v1/figures/screen_overview.{pdf,png}``.
- ``--set all``: all five landscapes:
  - ``analysis/summary_all.json``;
  - ``figures/screen_overview_all``;
  - ``figures/heatmaps_all`` (cell means per N);
  - ``figures/interactions_all`` (residuals from the additive prediction).
- Works on a partial sweep: it uses the runs on disk and reports their
  number.
"""
from __future__ import annotations

import argparse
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
SETS = {"first3": ["mgstd5", "noisypr5", "randominit"],
        "all": ["gaussstd5", "mgstd5", "mg6std5", "noisypr5", "randominit"]}  # concentrated to flat
LANDSCAPES = SETS["first3"]  # replaced in main() by --set
LAND_TITLES = {"mgstd5": "Two hills (mgstd5)", "mg6std5": "Six hills (mg6std5)",
               "gaussstd5": "One hill (gaussstd5)", "noisypr5": "Noisy hill (noisypr5)",
               "randominit": "Noise (randominit)"}
LAND_SHORT = {"mgstd5": "two hills", "mg6std5": "six hills", "gaussstd5": "one hill",
              "noisypr5": "noisy hill", "randominit": "noise"}
REFILL_SHORT = {"off": "off", "random_cells": "random cells", "gaussian_neighbour": "Gaussian neighbour",
                "periodic_peak": "periodic peak", "potential_landscape": "potential landscape"}
Z_FLAG = 3.29  # two-sided p < 0.001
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


BLUE, ORANGE, GREY = "#2370cd", "#f47230", "#6e6e6e"
TEXT, TEXT2, GRIDC = "#191919", "#666666", "#e6e6e6"


def _style() -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRIDC,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42})


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


def figure(cells: dict, path: Path) -> None:
    _style()
    rows = [("mean_c_800", "Mean curiosity at t = 800\n(10 generations)"),
            ("harvest_per_gen", "Knowledge harvested per generation\n(share of the stock)")]
    labels = [REFILL_SHORT[r] for r in REFILLS]
    nl = len(LANDSCAPES)
    fig, axs = plt.subplots(2, nl, figsize=(2.4 * nl, 5.0), sharey="row", sharex=True)
    x = np.arange(len(REFILLS))
    for i, (metric, ylab) in enumerate(rows):
        for j, land in enumerate(LANDSCAPES):
            ax = axs[i, j]
            if metric == "mean_c_800":
                ax.axhline(0.5, color=GREY, lw=0.8, ls="--", zorder=1)
            for n, col, dx in ((20, BLUE, -0.12), (50, ORANGE, 0.12)):
                st = [cells.get(f"{r}_n{n}_{land}", {}).get(metric) for r in REFILLS]
                ok = [k for k, v in enumerate(st) if v]
                ax.errorbar(x[ok] + dx, [st[k]["mean"] for k in ok], yerr=[st[k]["ci95"] for k in ok],
                            fmt="o", ms=4.5, color=col, mec="white", mew=0.8, elinewidth=1.2,
                            capsize=0, zorder=3, label=f"N = {n}")
            if i == 0:
                ax.set_title(LAND_TITLES[land], fontsize=8.5, color=TEXT)
            if j == 0:
                ax.set_ylabel(ylab)
            ax.set_xticks(x, labels, fontsize=7, rotation=35, ha="right", rotation_mode="anchor")
            ax.grid(axis="x", visible=False)
            if metric == "mean_c_800":
                ax.set_ylim(0, 1)
    axs[0, 0].text(0.02, 0.5, "founders' mean", transform=axs[0, 0].get_yaxis_transform(),
                   fontsize=6.5, color=TEXT2, va="bottom")
    handles, names = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=2, fontsize=7.5, handletextpad=0.3,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, path)


def cell_matrix(cells: dict, metric: str, n: int) -> np.ndarray:
    """Cell means, refills (rows) x landscapes (columns)."""
    return np.array([[cells[f"{r}_n{n}_{land}"][metric]["mean"] for land in LANDSCAPES]
                     for r in REFILLS], float)


def interactions(data: dict, metric: str, seeds: list[int], n: int) -> dict:
    """Residual of each refill x landscape cell from the additive prediction, within one N."""
    y = np.array([[[data[f"{r}_n{n}_{land}"][s][metric] for s in seeds] for land in LANDSCAPES]
                  for r in REFILLS], float)
    a, c, k = y.shape
    m = y.mean(axis=2)
    grand = m.mean()
    fit = m.mean(axis=1, keepdims=True) + m.mean(axis=0, keepdims=True) - grand
    resid = m - fit
    mse = float(((y - m[..., None]) ** 2).sum() / (a * c * (k - 1)))
    se = float(np.sqrt(mse / k * (a - 1) * (c - 1) / (a * c)))
    z = resid / se
    flagged = [{"refill": REFILLS[i], "landscape": LANDSCAPES[j], "cell_mean": round(float(m[i, j]), 4),
                "additive_prediction": round(float(fit[i, j]), 4), "residual": round(float(resid[i, j]), 4),
                "z": round(float(z[i, j]), 2)}
               for i in range(a) for j in range(c) if abs(z[i, j]) > Z_FLAG]
    flagged.sort(key=lambda d: -abs(d["z"]))
    return {"N": n, "se_residual": round(se, 5), "z_flag": Z_FLAG,
            "residual": [[round(float(v), 4) for v in row] for row in resid],
            "z": [[round(float(v), 2) for v in row] for row in z], "flagged": flagged,
            "rows": REFILLS, "columns": LANDSCAPES}


def rankings(cells: dict, metric: str, n: int) -> dict:
    """Refill modes ranked per landscape (best first), and whether the best one changes."""
    mat = cell_matrix(cells, metric, n)
    order = {land: [REFILLS[i] for i in np.argsort(-mat[:, j])] for j, land in enumerate(LANDSCAPES)}
    active = {land: [r for r in o if r != "off"] for land, o in order.items()}
    return {"N": n, "order_best_first": order,
            "best_active_refill": {land: o[0] for land, o in active.items()},
            "best_changes_between_landscapes": len({o[0] for o in active.values()}) > 1}


def heatmaps(cells: dict, path: Path) -> None:
    """Cell means as annotated heatmaps: rows N = 20, 50; columns three outcomes."""
    from matplotlib.colors import LinearSegmentedColormap
    _style()
    seq = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#a9c8ee", BLUE, "#123d73"])
    cols = [("mean_c_800", "Mean curiosity, t = 800", "{:.2f}"),
            ("harvest_per_gen", "Harvest per generation", "{:.3f}"),
            ("explored_800", "Explored share of tiles, t = 800", "{:.2f}")]
    fig, axs = plt.subplots(2, 3, figsize=(10.2, 6.4))
    for i, n in enumerate(NS):
        for j, (metric, title, fmt) in enumerate(cols):
            ax = axs[i, j]
            mat = cell_matrix(cells, metric, n)
            both = np.concatenate([cell_matrix(cells, metric, nn).ravel() for nn in NS])
            lo, hi = float(both.min()), float(both.max())  # one scale per outcome, both N
            ax.imshow(mat, cmap=seq, vmin=lo, vmax=hi, aspect="auto")
            for r in range(mat.shape[0]):
                for c in range(mat.shape[1]):
                    v = mat[r, c]
                    ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=7,
                            color="white" if (v - lo) / (hi - lo + 1e-12) > 0.55 else TEXT)
            ax.set_xticks(range(len(LANDSCAPES)), [LAND_SHORT[x] for x in LANDSCAPES], fontsize=7,
                          rotation=30, ha="right", rotation_mode="anchor")
            ax.set_yticks(range(len(REFILLS)), [REFILL_SHORT[r] for r in REFILLS] if j == 0 else [],
                          fontsize=7)
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"{title}\nN = {n}", fontsize=8, color=TEXT)
    fig.tight_layout()
    _save(fig, path)


def interaction_figure(inter: dict, path: Path) -> None:
    """Residuals from the additive prediction; outlined cells have |z| > Z_FLAG."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    _style()
    div = LinearSegmentedColormap.from_list("div", [ORANGE, "#f7d5c3", "#efefef", "#c4d7f0", BLUE])
    cols = [("harvest_per_gen", "Harvest per generation", "{:+.3f}"),
            ("harvest_last_gen", "Harvest, last generation", "{:+.3f}"),
            ("explored_800", "Explored share of tiles", "{:+.2f}"),
            ("mean_c_800", "Mean curiosity", "{:+.2f}")]
    fig, axs = plt.subplots(2, len(cols), figsize=(12.4, 6.2))
    for j, (metric, title, fmt) in enumerate(cols):
        lim = max(abs(np.array(inter[metric][str(n)]["residual"])).max() for n in NS)
        for i, n in enumerate(NS):
            ax = axs[i, j]
            res = np.array(inter[metric][str(n)]["residual"])
            z = np.array(inter[metric][str(n)]["z"])
            ax.imshow(res, cmap=div, vmin=-lim, vmax=lim, aspect="auto")
            for r in range(res.shape[0]):
                for c in range(res.shape[1]):
                    ax.text(c, r, fmt.format(res[r, c]), ha="center", va="center", fontsize=6.5,
                            color="white" if abs(res[r, c]) > 0.6 * lim else TEXT)
                    if abs(z[r, c]) > Z_FLAG:
                        ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec=TEXT, lw=1.3))
            ax.set_xticks(range(len(LANDSCAPES)), [LAND_SHORT[x] for x in LANDSCAPES], fontsize=7,
                          rotation=30, ha="right", rotation_mode="anchor")
            ax.set_yticks(range(len(REFILLS)), [REFILL_SHORT[r] for r in REFILLS] if j == 0 else [],
                          fontsize=7)
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"{title}\nN = {n}", fontsize=8, color=TEXT)
    fig.text(0.5, 0.005, "Cell mean minus the additive prediction (grand mean + refill effect + "
             "landscape effect), within each N. Blue: more than predicted; orange: less. "
             f"Outlined: |z| > {Z_FLAG} (p < 0.001).", ha="center", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, path)


def landscape_profiles(seeds: list[int]) -> dict:
    """Shape of each initial landscape over the screen's seeds (rebuilt from the
    driver's own parameters; nothing is run beyond model set-up)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_refill_screen as R
    from sciencemodels.model import MyModel
    out = {}
    for land in LANDSCAPES:
        mx, top5, ac = [], [], []
        for seed in seeds:
            cell = dict(cell="profile", refill="off", n_agents=20, landscape=land, mutation_sd=0.1)
            p = {k: v for k, v in R.params_for(cell, seed, 1).items() if k not in (
                "supervisor_rule", "fitness_prestige_stock", "inherit_curiosity", "mutation_sd",
                "zero_weight_pick", "record_every")}
            k = MyModel(**p).grid.properties["knowledge"].data
            v = np.sort(k.ravel())[::-1]
            mx.append(v[0] / v.mean())
            top5.append(v[: max(1, int(round(0.05 * v.size)))].sum() / v.sum())
            # neighbour correlation on the torus: how smooth the map is
            ac.append(np.corrcoef(k.ravel(), np.roll(k, 1, axis=0).ravel())[0, 1])
        out[land] = {"seeds": len(seeds), "richest_tile_over_mean": ci(mx), "top5pct_tiles_share": ci(top5),
                     "neighbour_correlation": ci(ac)}
    return out


def main() -> int:
    global LANDSCAPES
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=tuple(SETS), default="first3")
    which = ap.parse_args().set
    LANDSCAPES = SETS[which]
    suffix = "" if which == "first3" else f"_{which}"
    out = OUT.with_name(f"summary{suffix}.json")
    data = load()
    main_cells = [f"{r}_n{n}_{land}" for r in REFILLS for n in NS for land in LANDSCAPES]
    seeds = sorted(set.intersection(*[set(data.get(c, {})) for c in main_cells])) if all(
        c in data for c in main_cells) else []
    keep = set(main_cells) | {c for c in data if c.startswith("anchor_")}
    res: dict = {"landscape_set": which, "landscapes": LANDSCAPES,
                 "runs_on_disk": sum(len(v) for c, v in data.items() if c in keep),
                 "seeds_complete_in_all_main_cells": seeds, "metrics": METRICS, "cells": {},
                 "marginal_means": {}, "anova": {}, "anova_within_N": {}, "anchor": {}}
    if which == "first3":  # the keys of the report that quotes this file stay as they were
        res.pop("landscape_set")
        res.pop("landscapes")
    for cell, runs in data.items():
        if cell in keep:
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
    if which != "first3" and len(seeds) >= 2:
        res["interactions"] = {m: {str(n): interactions(data, m, seeds, n) for n in NS} for m in METRICS}
        res["landscape_profiles"] = landscape_profiles(seeds)
        res["rankings"] = {m: {str(n): rankings(res["cells"], m, n) for n in NS}
                           for m in ("harvest_per_gen", "harvest_last_gen", "explored_800", "mean_c_800")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    figure(res["cells"], FIG.with_name(f"screen_overview{suffix}"))
    if "interactions" in res:
        heatmaps(res["cells"], FIG.with_name(f"heatmaps{suffix}"))
        interaction_figure(res["interactions"], FIG.with_name(f"interactions{suffix}"))
    print(json.dumps({"set": which, "runs_on_disk": res["runs_on_disk"], "complete_seeds": len(seeds)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
