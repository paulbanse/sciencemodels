"""Analysis of the curious-start basin test (``run_evolution_v2_basin.py``).

Reads ``data/evolution_v2/basin/cells/`` and writes under
``data/evolution_v2/basin/``:

- ``late_c_by_seed.csv``: each run's mean curiosity over generations 41-50.
- ``basin_stats.json``: per arm, how many runs stay curious (late mean c
  above 0.5), Fisher exact tests pvis vs drift and pvis vs pxv, the spread,
  the median generation at which the population first falls below 0.5, and
  the harvest flow over generations 41-50.
- ``selection_gradient.csv``: selection differential per birth against the
  population's mean curiosity (generations 11-50), as in
  ``analyse_evolution_v2_spread.py``.
- ``figures/B{1,2,3}_*.{png,pdf}``: B1 share of runs still curious by
  generation; B2 per-run trajectories; B3 selection gradient.

Plain ASCII figure text.  Every plotted value comes from the run archive.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "evolution_v2" / "basin"
CELLS = OUT / "cells"
FIGDIR = OUT / "figures"
GEN = 80
LATE = (41, 50)
GRADIENT_GENS = (11, 50)
THRESHOLD = 0.5
MIN_SEEDS = 5

ARMS = {  # arm -> (label, colour): dataviz reference slots as in the v2 figures
    "basin_pvis_hi": ("prestige_visibility stock", "#f2a600"),
    "basin_pxv_hi": ("prestige x visibility (v1 rule)", "#257de0"),
    "basin_drift_hi": ("no selection (drift)", "#4d4d4d"),
}
TEXT, TEXT2, GRID, YARD = "#191919", "#666666", "#e6e6e6", "#4d4d4d"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.6,
})


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def per_gen(t: pd.DataFrame, col: str, how: str = "mean") -> pd.DataFrame:
    gen = (t["step"] - 1) // GEN + 1
    g = t.groupby([t["seed"], gen])[col]
    return (g.sum() / GEN if how == "flow" else g.mean()).unstack()


def main() -> int:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    arms = [a for a in ARMS if (CELLS / f"{a}_traj.csv").is_file()]
    late_cols = list(range(LATE[0], LATE[1] + 1))
    gens = np.arange(1, 51)
    c_gen, flow_gen, late_rows, st = {}, {}, [], {}
    for arm in arms:
        t = pd.read_csv(CELLS / f"{arm}_traj.csv")
        c_gen[arm] = per_gen(t, "mean_c").reindex(columns=gens)
        flow_gen[arm] = per_gen(t, "flow_window", "flow").reindex(columns=gens)
        late = c_gen[arm][late_cols].mean(axis=1)
        below = c_gen[arm] < THRESHOLD
        first_below = below.idxmax(axis=1).where(below.any(axis=1))  # NaN: never below
        for seed in late.index:
            late_rows.append({"arm": arm, "seed": int(seed), "mean_c_late": float(late[seed]),
                              "first_gen_below_0p5": (float(first_below[seed])
                                                      if np.isfinite(first_below[seed]) else None)})
        x = late.to_numpy()
        st[arm] = {
            "n_runs": int(len(x)), "n_stay_curious": int((x > THRESHOLD).sum()),
            "mean_c_late": float(x.mean()), "sd": float(x.std(ddof=1)),
            "q10": float(np.quantile(x, 0.1)), "median": float(np.median(x)),
            "q90": float(np.quantile(x, 0.9)),
            "n_never_below_0p5": int((~below.any(axis=1)).sum()),
            "median_first_gen_below_0p5": float(np.nanmedian(first_below.to_numpy(dtype=float))),
            "flow_late": float(flow_gen[arm][late_cols].mean(axis=1).mean()),
        }
    pd.DataFrame(late_rows).to_csv(OUT / "late_c_by_seed.csv", index=False)

    tests = {}
    for a, b in (("basin_pvis_hi", "basin_drift_hi"), ("basin_pvis_hi", "basin_pxv_hi"),
                 ("basin_drift_hi", "basin_pxv_hi")):
        if a in st and b in st:
            table = [[st[a]["n_stay_curious"], st[a]["n_runs"] - st[a]["n_stay_curious"]],
                     [st[b]["n_stay_curious"], st[b]["n_runs"] - st[b]["n_stay_curious"]]]
            odds, p = stats.fisher_exact(table)
            la = pd.DataFrame(late_rows).query("arm == @a")["mean_c_late"]
            lb = pd.DataFrame(late_rows).query("arm == @b")["mean_c_late"]
            mw = stats.mannwhitneyu(la, lb)
            tests[f"{a}_vs_{b}"] = {"fisher_p_stay_curious": float(p),
                                    "mannwhitney_p_late_c": float(mw.pvalue)}

    # selection gradient
    edges = np.round(np.arange(0.0, 1.01, 0.1), 2)
    grad_rows = []
    for arm in arms:
        if arm == "basin_drift_hi":
            continue
        b = pd.read_csv(CELLS / f"{arm}_births.csv")
        gen = (b["step"] - 1) // GEN + 1
        b = b[(gen >= GRADIENT_GENS[0]) & (gen <= GRADIENT_GENS[1])].copy()
        b["S"] = b["c_sup"] - b["pop_mean_c"]
        b["bin"] = np.clip(np.digitize(b["pop_mean_c"], edges[1:-1]), 0, len(edges) - 2)
        per_seed = b.groupby(["bin", "seed"])["S"].mean().reset_index()
        for k, d in per_seed.groupby("bin"):
            s = d["S"].to_numpy()
            grad_rows.append({"arm": arm, "bin_lo": float(edges[k]), "bin_hi": float(edges[k + 1]),
                              "S_mean": float(s.mean()),
                              "S_ci95": float(1.96 * s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else float("nan"),
                              "n_seeds": int(len(s)), "n_births": int((b["bin"] == k).sum())})
    grad = pd.DataFrame(grad_rows)
    grad.to_csv(OUT / "selection_gradient.csv", index=False)
    (OUT / "basin_stats.json").write_text(json.dumps(
        {"threshold": THRESHOLD, "late_generations": LATE, "arms": st, "tests": tests}, indent=1))

    # B1 share of runs still curious
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for arm in arms:
        label, colour = ARMS[arm]
        share = (c_gen[arm] > THRESHOLD).mean(axis=0)
        ax.plot(gens, share * 100, color=colour, label=label)
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 102)
    ax.set_xlabel("generation (80 steps = 40 years)")
    ax.set_ylabel(f"runs whose population mean\ncuriosity is above {THRESHOLD} (%)")
    ax.set_title("N = 20, 40 runs per rule, founders' curiosity ~ U(0.7, 1)",
                 fontsize=8.5, loc="left", color=TEXT)
    ax.legend(loc="upper right", fontsize=7.5)
    save(fig, "B1_share_of_runs_still_curious")

    # B2 trajectories
    fig, axes = plt.subplots(1, len(arms), figsize=(4.3 * len(arms), 3.5), sharey=True, squeeze=False)
    for ax, arm in zip(axes[0], arms):
        label, colour = ARMS[arm]
        g = c_gen[arm]
        late = g[late_cols].mean(axis=1)
        for seed, row in g.iterrows():
            hi = late[seed] > THRESHOLD
            ax.plot(gens, row.to_numpy(), color=colour if hi else "#b3b3b3",
                    lw=1.1 if hi else 0.6, alpha=0.9 if hi else 0.6, zorder=3 if hi else 2)
        ax.plot(gens, g.mean(axis=0), color=TEXT, lw=1.8, zorder=4)
        ax.set_title(f"{label}\n{int((late > THRESHOLD).sum())}/{len(late)} runs end above "
                     f"{THRESHOLD} (coloured)", fontsize=8, loc="left", color=TEXT)
        ax.set_xlabel("generation")
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel("mean curiosity of the population\n(one line per run; black: mean)")
    save(fig, "B2_curiosity_trajectories_per_run")

    # B3 selection gradient
    if not grad.empty:
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        for arm in grad["arm"].unique():
            label, colour = ARMS[arm]
            d = grad[grad["arm"] == arm].sort_values("bin_lo")
            mid = (d["bin_lo"] + d["bin_hi"]) / 2
            solid = d["n_seeds"] >= MIN_SEEDS
            ax.fill_between(mid[solid], (d["S_mean"] - d["S_ci95"])[solid],
                            (d["S_mean"] + d["S_ci95"])[solid], color=colour, alpha=0.15, lw=0)
            ax.plot(mid[solid], d["S_mean"][solid], "o-", ms=4, color=colour, label=label)
            ax.plot(mid[~solid], d["S_mean"][~solid], "o", ms=4, mfc="white", mec=colour)
        ax.axhline(0, color=YARD, lw=0.8)
        ax.set_xlim(0, 1)
        ax.set_xlabel("mean curiosity of the population at the birth")
        ax.set_ylabel("selection differential per birth\n(supervisor c - population mean c)")
        ax.set_title(f"curious starts, generations {GRADIENT_GENS[0]}-{GRADIENT_GENS[1]}; hollow: "
                     f"fewer than {MIN_SEEDS} runs reach the bin", fontsize=8.5, loc="left", color=TEXT)
        ax.legend(loc="lower left", fontsize=7.5)
        save(fig, "B3_selection_gradient_curious_starts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
