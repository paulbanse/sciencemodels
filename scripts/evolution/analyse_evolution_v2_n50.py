"""First 10 generations at N = 20, 50 and 80: does the pvis effect hold at N = 50?

Reads the N = 50 short runs (``data/evolution_v2/n50_short/cells/``) and the
first 800 steps of the N = 20 and N = 80 runs (``data/evolution_v2/cells/``,
and ``data/evolution_v1/cells/evo_pxv`` for the N = 20 prestige x visibility
arm).  Writes under ``data/evolution_v2/n50_short/``:

- ``crossing_table.csv``: per rule and N, the population mean curiosity at
  generations 1-10 (mean over runs), the generation of the first record
  below c = 0.3 (median and range over runs), and the share of runs whose
  generation-mean curiosity is below 0.3 at generations 3-10.
- ``loss_table.csv``: pvis harvest loss, evolved vs non-evolving population,
  seed-paired, generations 6-10.
- ``figures/N1_pvis_first_10_generations.{png,pdf}``: mean curiosity and
  share of runs below 0.3 by generation, pvis, N = 20, 50, 80.

Plain ASCII figure text.  Every plotted value comes from the run archives.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
V1 = REPO / "data" / "evolution_v1" / "cells"
V2 = REPO / "data" / "evolution_v2" / "cells"
OUT = REPO / "data" / "evolution_v2" / "n50_short"
N50 = OUT / "cells"
FIGDIR = OUT / "figures"
GEN, GENS, THRESH = 80, 10, 0.3
LOSS_GENS = (6, 10)

EVO = {  # (rule, N) -> cells prefix
    ("pvis", 20): V2 / "evo_pvis_n20", ("pvis", 50): N50 / "evo_pvis_n50", ("pvis", 80): V2 / "evo_pvis_n80",
    ("vis", 20): V2 / "evo_vis_n20", ("vis", 50): N50 / "evo_vis_n50", ("vis", 80): V2 / "evo_vis_n80",
    ("pxv", 20): V1 / "evo_pxv", ("pxv", 50): N50 / "evo_pxv_n50", ("pxv", 80): V2 / "evo_pxv_n80",
}
MIXED = {20: V2 / "mixed_pvis_n20", 50: N50 / "mixed_pvis_n50", 80: V2 / "mixed_pvis_n80"}
N_COLOUR = {20: "#84b9f3", 50: "#2370cd", 80: "#0e3d7e"}  # one-hue ramp: N is a magnitude
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.8,
})


def load_traj(prefix: Path) -> pd.DataFrame:
    t = pd.read_csv(f"{prefix}_traj.csv")
    t = t[t["step"] <= GENS * GEN].copy()
    t["gen"] = (t["step"] - 1) // GEN + 1
    return t


def main() -> int:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    rows, by_gen = [], {}
    for (rule, n), prefix in EVO.items():
        if not Path(f"{prefix}_traj.csv").is_file():
            continue
        t = load_traj(prefix)
        g = t.groupby(["seed", "gen"])["mean_c"].mean().unstack()
        by_gen[(rule, n)] = g
        first = []
        for _, d in t.groupby("seed"):
            d = d.sort_values("step")
            below = d["mean_c"].to_numpy() < THRESH
            first.append(d["step"].to_numpy()[below.argmax()] / GEN if below.any() else np.nan)
        first = np.array(first)
        r = {"rule": rule, "n_agents": n, "n_runs": len(g),
             "runs_crossing_by_gen10": int(np.isfinite(first).sum()),
             "first_crossing_gen_median": float(np.nanmedian(first)) if np.isfinite(first).any() else np.nan,
             "first_crossing_gen_min": float(np.nanmin(first)) if np.isfinite(first).any() else np.nan,
             "first_crossing_gen_max": float(np.nanmax(first)) if np.isfinite(first).any() else np.nan}
        for k in range(1, GENS + 1):
            r[f"mean_c_gen{k}"] = float(g[k].mean())
        for k in range(3, GENS + 1):
            r[f"share_below_gen{k}"] = float((g[k] < THRESH).mean())
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "crossing_table.csv", index=False)

    loss_rows = []
    cols = list(range(LOSS_GENS[0], LOSS_GENS[1] + 1))
    for n, prefix in MIXED.items():
        if not Path(f"{prefix}_traj.csv").is_file() or ("pvis", n) not in by_gen:
            continue
        fe = load_traj(EVO[("pvis", n)]).groupby(["seed", "gen"])["flow_window"].sum().unstack()
        fm = load_traj(prefix).groupby(["seed", "gen"])["flow_window"].sum().unstack()
        seeds = fe.index.intersection(fm.index)
        loss = (fe.loc[seeds, cols].mean(axis=1) / fm.loc[seeds, cols].mean(axis=1) - 1) * 100
        loss_rows.append({"n_agents": n, "n_runs": len(seeds), "loss_pct_gens6_10": float(loss.mean()),
                          "ci95": float(1.96 * loss.std(ddof=1) / np.sqrt(len(loss)))})
    pd.DataFrame(loss_rows).to_csv(OUT / "loss_table.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    gens = np.arange(1, GENS + 1)
    for n in (20, 50, 80):
        if ("pvis", n) not in by_gen:
            continue
        g = by_gen[("pvis", n)]
        m = g.mean(axis=0).reindex(gens)
        h = (1.96 * g.std(axis=0, ddof=1) / np.sqrt(len(g))).reindex(gens)
        axes[0].fill_between(gens, m - h, m + h, color=N_COLOUR[n], alpha=0.2, lw=0)
        axes[0].plot(gens, m, "o-", ms=3.5, color=N_COLOUR[n], label=f"N = {n} ({len(g)} runs)")
        axes[1].plot(gens, (g < THRESH).mean(axis=0).reindex(gens) * 100, "o-", ms=3.5,
                     color=N_COLOUR[n], label=f"N = {n}")
    axes[0].axhline(THRESH, color=TEXT2, lw=0.9, ls="--")
    axes[0].set_ylabel("mean curiosity of the population")
    axes[0].set_title("(a) mean over runs, 95% CI", fontsize=9, loc="left", color=TEXT)
    axes[0].set_ylim(0, 0.6)
    axes[0].legend(loc="lower left", fontsize=8)
    axes[1].set_ylabel(f"runs with generation-mean curiosity\nbelow {THRESH} (%)")
    axes[1].set_title(f"(b) prestige_visibility stock as fitness weight", fontsize=9,
                      loc="left", color=TEXT)
    axes[1].set_ylim(-2, 102)
    for ax in axes:
        ax.set_xlabel("generation (80 steps = 40 years)")
        ax.set_xlim(0.5, GENS + 0.5)
        ax.set_xticks(gens)
    save = FIGDIR / "N1_pvis_first_10_generations"
    for ext in ("png", "pdf"):
        fig.savefig(f"{save}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
