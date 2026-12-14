"""Spread of the evolved curiosity across seeds at N = 20: one attractor or two?

Paul (2026-12-08): does the N = 20 evidence show a bifurcation between
curiosity-favouring and visibility-favouring populations?  Reads the N = 20
evolving arms (``evolution_v1``: ``evo_pxv``, ``drift_uniform``;
``evolution_v2``: ``evo_vanpxv_n20``, ``evo_vis_n20``, ``evo_pvis_n20``) and
writes under ``data/evolution_v2/spread/``:

- ``late_c_by_seed.csv``: each seed's mean curiosity over generations 41-50.
- ``spread_stats.json``: per rule, the spread (SD, quantiles), Sarle's
  bimodality coefficient (BC > 0.555 suggests two modes), the count of
  seeds ending above c = 0.5, and the Spearman correlation between the
  founders' mean curiosity (generation 1) and the late state (a population
  that remembers where it started is the signature of two basins or of drift).
- ``selection_gradient.csv``: the selection differential per birth,
  S = c_supervisor - population mean c, against the population's mean
  curiosity at the birth, generations 11-50 (flattened landscape), averaged
  within seed and then across seeds.  Two basins need S > 0 in curious
  populations and S < 0 in incurious ones (an unstable threshold between
  them); one attractor shows S falling through zero once.
- ``figures/S{1,2,3}_*.{png,pdf}``: S1 late curiosity per seed; S2 selection
  gradient; S3 per-seed curiosity trajectories.

Plain ASCII figure text.  Every plotted value comes from the run archives.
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
V1 = REPO / "data" / "evolution_v1" / "cells"
V2 = REPO / "data" / "evolution_v2" / "cells"
OUT = REPO / "data" / "evolution_v2" / "spread"
FIGDIR = OUT / "figures"
GEN = 80
LATE = (41, 50)
GRADIENT_GENS = (11, 50)
MIN_SEEDS = 5  # gradient bins drawn solid only with at least this many seeds

ARMS = {  # rule -> (cells prefix, label, colour); dataviz reference slots 1-4
    "pxv": (V1 / "evo_pxv", "prestige x visibility (v1 rule)", "#257de0"),
    "vanpxv": (V2 / "evo_vanpxv_n20", "vanishing prestige x visibility", "#f47230"),
    "vis": (V2 / "evo_vis_n20", "visibility only", "#00b894"),
    "pvis": (V2 / "evo_pvis_n20", "prestige_visibility stock", "#f2a600"),
    "drift": (V1 / "drift_uniform", "no selection (drift)", "#8c8c8c"),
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


def by_gen(prefix: Path) -> pd.DataFrame:
    t = pd.read_csv(f"{prefix}_traj.csv")
    gen = (t["step"] - 1) // GEN + 1
    return t.groupby([t["seed"], gen])["mean_c"].mean().unstack()


def bimodality_coefficient(x: np.ndarray) -> float:
    n = len(x)
    g1, g2 = stats.skew(x), stats.kurtosis(x)
    return float((g1 ** 2 + 1) / (g2 + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def main() -> int:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    traj = {rule: by_gen(p) for rule, (p, _, _) in ARMS.items()}
    late_cols = list(range(LATE[0], LATE[1] + 1))

    # ------------------------------------------------ spread per rule
    late_rows, spread = [], {}
    for rule, g in traj.items():
        late = g[late_cols].mean(axis=1)
        for seed, v in late.items():
            late_rows.append({"rule": rule, "seed": int(seed), "mean_c_gen1": float(g.loc[seed, 1]),
                              "mean_c_gen10": float(g.loc[seed, 10]), "mean_c_late": float(v)})
        x = late.to_numpy()
        r1 = stats.spearmanr(g[1], late)
        r10 = stats.spearmanr(g[10], late)
        spread[rule] = {
            "n_seeds": int(len(x)), "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
            "q10": float(np.quantile(x, 0.1)), "median": float(np.median(x)),
            "q90": float(np.quantile(x, 0.9)), "min": float(x.min()), "max": float(x.max()),
            "n_above_0p5": int((x > 0.5).sum()),
            "bimodality_coefficient": bimodality_coefficient(x),
            "spearman_gen1_late": float(r1.statistic), "spearman_gen1_late_p": float(r1.pvalue),
            "spearman_gen10_late": float(r10.statistic), "spearman_gen10_late_p": float(r10.pvalue),
        }
    late_df = pd.DataFrame(late_rows)
    late_df.to_csv(OUT / "late_c_by_seed.csv", index=False)

    # ------------------------------------------------ selection gradient
    edges = np.round(np.arange(0.0, 1.01, 0.1), 2)
    grad_rows = []
    for rule, (prefix, _, _) in ARMS.items():
        if rule == "drift":
            continue
        b = pd.read_csv(f"{prefix}_births.csv")
        gen = (b["step"] - 1) // GEN + 1
        b = b[(gen >= GRADIENT_GENS[0]) & (gen <= GRADIENT_GENS[1])].copy()
        b["S"] = b["c_sup"] - b["pop_mean_c"]
        b["bin"] = np.clip(np.digitize(b["pop_mean_c"], edges[1:-1]), 0, len(edges) - 2)
        per_seed = b.groupby(["bin", "seed"])["S"].mean().reset_index()
        for k, d in per_seed.groupby("bin"):
            s = d["S"].to_numpy()
            grad_rows.append({
                "rule": rule, "bin_lo": float(edges[k]), "bin_hi": float(edges[k + 1]),
                "S_mean": float(s.mean()),
                "S_ci95": float(1.96 * s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else float("nan"),
                "n_seeds": int(len(s)), "n_births": int((b["bin"] == k).sum()),
            })
    grad = pd.DataFrame(grad_rows)
    grad.to_csv(OUT / "selection_gradient.csv", index=False)
    (OUT / "spread_stats.json").write_text(json.dumps(
        {"late_generations": LATE, "gradient_generations": GRADIENT_GENS,
         "min_seeds_solid": MIN_SEEDS, "spread": spread}, indent=1))

    # ------------------------------------------------ S1 late c per seed
    rng = np.random.default_rng(0)  # jitter only
    order = list(ARMS)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, rule in enumerate(order):
        _, label, colour = ARMS[rule]
        y = late_df.loc[late_df["rule"] == rule, "mean_c_late"].to_numpy()
        x = i + rng.uniform(-0.18, 0.18, len(y))
        ax.plot(x, y, "o", ms=5, color=colour, mec="white", mew=0.8, alpha=0.9)
        ax.plot([i - 0.28, i + 0.28], [np.median(y)] * 2, color=TEXT, lw=1.6)
    ax.set_xticks(range(len(order)), [ARMS[r][1].replace(" (v1 rule)", "\n(v1 rule)")
                                      .replace(" x visibility", "\nx visibility")
                                      .replace(" stock", "\nstock")
                                      .replace(" (drift)", "\n(drift)") for r in order],
                  fontsize=8)
    ax.set_ylabel("mean curiosity, generations 41-50\n(one dot per run; bar = median)")
    ax.set_ylim(0, 1)
    ax.set_title("N = 20, 40 runs per rule", fontsize=9, loc="left", color=TEXT)
    save(fig, "S1_late_curiosity_per_run")

    # ------------------------------------------------ S2 selection gradient
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    for rule in ("pxv", "vanpxv", "vis", "pvis"):
        _, label, colour = ARMS[rule]
        d = grad[grad["rule"] == rule].sort_values("bin_lo")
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
    ax.set_title(f"N = 20, generations {GRADIENT_GENS[0]}-{GRADIENT_GENS[1]}; hollow: fewer than "
                 f"{MIN_SEEDS} runs reach the bin", fontsize=8.5, loc="left", color=TEXT)
    ax.legend(loc="lower left", fontsize=7.5)
    save(fig, "S2_selection_gradient")

    # ------------------------------------------------ S3 trajectories
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), sharey=True)
    gens = np.arange(1, 51)
    for ax, rule in zip(axes, ("pxv", "vis", "pvis", "drift")):
        _, label, colour = ARMS[rule]
        g = traj[rule].reindex(columns=gens)
        late = g[late_cols].mean(axis=1)
        for seed, row in g.iterrows():
            hi = late[seed] > 0.5
            hi_colour = "#4d4d4d" if rule == "drift" else colour
            ax.plot(gens, row.to_numpy(), color=hi_colour if hi else "#b3b3b3",
                    lw=1.3 if hi else 0.6, alpha=1.0 if hi else 0.6, zorder=3 if hi else 2)
        ax.plot(gens, g.mean(axis=0), color=TEXT, lw=1.8, zorder=4)
        ax.set_title(f"{label}\n{int((late > 0.5).sum())}/{len(late)} runs end above 0.5 (coloured)",
                     fontsize=8, loc="left", color=TEXT)
        ax.set_xlabel("generation")
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("mean curiosity of the population\n(grey: one run; black: mean)")
    save(fig, "S3_curiosity_trajectories_per_run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
