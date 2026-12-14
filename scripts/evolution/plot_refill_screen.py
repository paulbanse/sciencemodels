"""N = 20 against N = 50 on every landscape, for one refill mode of the refill screen.

Paul (2026-12-14) asked for a graphical comparison of N = 20 and N = 50
across all grid types, with random refill (``random_cells``), and then for
the same figure for every refill mode. ``--refill`` takes any ``ADR-0005``
mode of ``run_refill_screen.py``, or ``all`` for the five in turn.

``--set`` picks the landscapes, as in ``analyse_refill_screen.py``:

- ``first3`` (default): the three landscapes run first. Output
  ``<refill>_n20_vs_n50``, the figure in ``output/reports/refill_screen_v1.md``.
- ``all``: the five landscapes, concentrated to flat. Output
  ``<refill>_n20_vs_n50_all``. The five refill figures share their y-scales,
  so they can be compared side by side.

Reads the stored runs only (``data/refill_screen_v1/runs``, 20 runs per
cell). One column per landscape, three rows:

1. **Mean curiosity over time.** Thin lines are the single runs; the thick
   line is their mean. The thin lines show the run-to-run spread, the
   "between runs" share of the variance in the report.
2. **Harvest per generation over time.** Each 10-step record of the flow
   is scaled to a generation (x 8) and smoothed per run by a centred moving
   average over 5 records (50 steps; shorter windows at the edges). The
   line is the mean over runs, and the band its 95% interval.
3. **Curiosity distribution at t = 800**, pooled over the 20 runs: the
   share of researchers in each tenth of the curiosity range.

Output: ``data/refill_screen_v1/figures/<refill>_n20_vs_n50[_all].{pdf,png}``.
The script also prints the numbers quoted with the figure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "data" / "refill_screen_v1"
LAND_TITLES = {"gaussstd5": "One hill (gaussstd5)", "mgstd5": "Two hills (mgstd5)",
               "mg6std5": "Six hills (mg6std5)", "noisypr5": "Noisy hill (noisypr5)",
               "randominit": "Noise (randominit)"}
SETS = {"first3": ["mgstd5", "noisypr5", "randominit"],
        "all": ["gaussstd5", "mgstd5", "mg6std5", "noisypr5", "randominit"]}
REFILL_NAMES = {"off": "no refill", "random_cells": "random-cells refill",
                "gaussian_neighbour": "Gaussian-neighbour refill",
                "periodic_peak": "periodic-peak refill",
                "potential_landscape": "potential-landscape refill"}
GEN, RECORD = 80, 10
SMOOTH = 5
BLUE, ORANGE, GREY = "#2370cd", "#f47230", "#6e6e6e"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COLOURS = {20: BLUE, 50: ORANGE}


def load(cell: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((ROOT / "runs" / cell).glob("seed_*.json"))]


def smooth(x: np.ndarray, w: int = SMOOTH) -> np.ndarray:
    h = w // 2
    return np.array([x[max(0, i - h): i + h + 1].mean() for i in range(len(x))])


def cell_series(refill: str, n: int, land: str) -> dict:
    """Time axis, mean curiosity per run, smoothed harvest per run, final curiosity."""
    runs = load(f"{refill}_n{n}_{land}")
    return {"runs": runs,
            "t": np.asarray(runs[0]["traj"]["step"], float) / GEN,
            "mc": np.array([r["traj"]["mean_c"] for r in runs], float),
            "hv": np.array([smooth(np.asarray(r["traj"]["flow_window"], float) * (GEN / RECORD))
                            for r in runs]),
            "final": np.concatenate([r["final_curiosity"] for r in runs])}


def shared_limits(lands: list[str]) -> tuple[float, float]:
    """Upper y-limits of the harvest and histogram rows over every refill mode."""
    top_h, top_s = 0.0, 0.0
    for refill in REFILL_NAMES:
        for land in lands:
            for n in (20, 50):
                c = cell_series(refill, n, land)
                hv = c["hv"]
                band = hv.mean(axis=0) + 1.96 * hv.std(axis=0, ddof=1) / np.sqrt(len(hv))
                top_h = max(top_h, float(band.max()))
                top_s = max(top_s, float(np.max(np.histogram(c["final"], bins=np.linspace(0, 1, 11))[0]
                                                / len(c["final"]))))
    return 1.05 * top_h, 1.08 * top_s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refill", default="random_cells", choices=tuple(REFILL_NAMES) + ("all",))
    ap.add_argument("--set", choices=tuple(SETS), default="first3")
    args = ap.parse_args()
    lands = SETS[args.set]
    limits = shared_limits(lands) if args.set == "all" else None
    for refill in (REFILL_NAMES if args.refill == "all" else (args.refill,)):
        suffix = "" if args.set == "first3" else f"_{args.set}"
        plot(refill, lands, ROOT / "figures" / f"{refill}_n20_vs_n50{suffix}", limits)
    return 0


def plot(refill: str, lands: list[str], out: Path, limits: tuple[float, float] | None) -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42})
    width = 7.2 if len(lands) == 3 else 2.3 * len(lands)
    fig, axs = plt.subplots(3, len(lands), figsize=(width, 7.4), sharey="row")
    numbers: dict = {}
    for j, land in enumerate(lands):
        title = LAND_TITLES[land]
        for n in (20, 50):
            c = cell_series(refill, n, land)
            runs, t, mc, hv, final = c["runs"], c["t"], c["mc"], c["hv"], c["final"]
            col = COLOURS[n]
            # 1. mean curiosity, single runs and their mean
            ax = axs[0, j]
            for row in mc:
                ax.plot(t, row, color=col, lw=0.6, alpha=0.28, zorder=2)
            ax.plot(t, mc.mean(axis=0), color=col, lw=2.0, zorder=4, label=f"N = {n}")
            ax.text(t[-1] + 0.15, mc.mean(axis=0)[-1], f"{mc.mean(axis=0)[-1]:.2f}", color=TEXT,
                    fontsize=7, va="center")
            # 2. harvest per generation, mean and 95% band over runs
            ax = axs[1, j]
            m = hv.mean(axis=0)
            h = 1.96 * hv.std(axis=0, ddof=1) / np.sqrt(len(hv))
            ax.fill_between(t, m - h, m + h, color=col, alpha=0.2, lw=0, zorder=2)
            ax.plot(t, m, color=col, lw=1.8, zorder=3)
            # 3. curiosity distribution at t = 800 (share of researchers per tenth)
            ax = axs[2, j]
            share = np.histogram(final, bins=np.linspace(0, 1, 11))[0] / len(final)
            dx = -0.023 if n == 20 else 0.023
            ax.bar(np.arange(0.05, 1.0, 0.1) + dx, share, width=0.042, color=col,
                   edgecolor="white", linewidth=0.5, zorder=3)
            numbers[f"N{n}_{land}"] = {
                "runs": len(runs), "mean_c_800": round(float(mc[:, -1].mean()), 3),
                "sd_mean_c_800_between_runs": round(float(mc[:, -1].std(ddof=1)), 3),
                "min_max_mean_c_800": [round(float(mc[:, -1].min()), 3), round(float(mc[:, -1].max()), 3)],
                "harvest_per_gen_800_steps": round(float(np.mean([r["cumulative_harvest_flow"] for r in runs]))
                                                   / (800 / GEN), 3),
                "harvest_last_gen": round(float(np.mean([np.sum(r["traj"]["flow_window"][-GEN // RECORD:])
                                                         for r in runs])), 3),
                "share_c_le_0p2_800": round(float(np.mean(final <= 0.2)), 3),
                "share_c_ge_0p5_800": round(float(np.mean(final >= 0.5)), 3)}
        axs[0, j].set_title(title, fontsize=8.5, color=TEXT)
        for i in (0, 1):
            axs[i, j].set_xlim(0, 10.9)
            axs[i, j].set_xticks(range(0, 11, 2))
            axs[i, j].set_xlabel("Time (generations of 40 years)")
        axs[2, j].set_xlim(0, 1)
        axs[2, j].set_xticks(np.linspace(0, 1, 6))
        axs[2, j].set_xlabel("Curiosity at t = 800")
        axs[2, j].grid(axis="x", visible=False)
    axs[0, 0].set_ylim(0, 1)
    if limits is not None:  # one scale for the five refill figures
        axs[1, 0].set_ylim(0, limits[0])
        axs[2, 0].set_ylim(0, limits[1])
    axs[0, 0].set_ylabel("Mean curiosity\n(thin: single runs)")
    axs[1, 0].set_ylabel("Knowledge harvested per generation\n(share of the stock)")
    axs[2, 0].set_ylabel("Share of researchers")
    handles, names = axs[0, 0].get_legend_handles_labels()
    fig.text(0.5, 0.995, f"{REFILL_NAMES[refill].capitalize()}, selection on prestige-visibility, "
             "20 runs per cell", ha="center", va="top", fontsize=7.5, color=TEXT2)
    fig.legend(handles, names, loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 0.978))
    fig.tight_layout(rect=(0, 0, 1, 0.945), h_pad=1.6)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)
    print(json.dumps({"figure": out.name, **numbers}, indent=1))


if __name__ == "__main__":
    raise SystemExit(main())
