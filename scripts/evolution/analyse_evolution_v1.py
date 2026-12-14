"""Analysis and figures for evolution_v1 (P-0012 first look).

Reads only ``data/evolution_v1/cells/`` and writes:

- ``data/evolution_v1/summary_by_arm.csv``: per-arm mean and 95% CI (over
  seeds) of the per-run summary metrics.
- ``data/evolution_v1/key_numbers.json``: the numbers the report quotes.
- ``data/evolution_v1/figures/E{1..5}_*.{png,pdf}``:
  E1 mean curiosity vs generation; E2 harvest flow vs generation;
  E3 late harvest flow and herding vs curiosity (homogeneous yardsticks with
  the evolving / mixed populations placed on them); E4 curiosity
  distribution over generations; E5 selection differential per generation.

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
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "evolution_v1"
CELLS = OUT / "cells"
FIGDIR = OUT / "figures"
GEN = 80  # steps per generation (ADR-0003 tau_max)
RECORD_STEPS = 10  # steps between trajectory records (run_evolution_v1.RECORD_EVERY)
SMOOTH_RECORDS = 8  # rolling window for the flow series: 8 x 10 steps = 1 generation

# reference palette (dataviz skill), categorical slots 1-4 in fixed order
ARM_STYLE = {
    "evo_pxv": ("#257de0", "evolving, mutation SD 0.1"),
    "evo_pxv_sd0p32": ("#f47230", "evolving, mutation SD 0.32"),
    "drift_uniform": ("#00b894", "neutral: inheritance, uniform supervisor"),
    "mixed_static": ("#f2a600", "non-evolving mixed, c ~ U(0,1)"),
}
DYNAMIC_ARMS = tuple(ARM_STYLE)
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
YARD = "#4d4d4d"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"]
)

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.6,
})


def ci95(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def load(kind: str) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(CELLS.glob(f"*_{kind}.csv"))]
    return pd.concat(frames, ignore_index=True)


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def seed_mean_band(traj: pd.DataFrame, arm: str, col: str, smooth: int = 1):
    d = traj[traj["arm"] == arm].pivot(index="step", columns="seed", values=col).sort_index()
    if smooth > 1:
        d = d.rolling(smooth, min_periods=smooth).mean()
    m = d.mean(axis=1)
    h = 1.96 * d.std(axis=1, ddof=1) / np.sqrt(d.shape[1])
    return d.index.to_numpy() / GEN, m.to_numpy(), h.to_numpy(), d


def label_end(ax, x, y, text, color):
    ax.annotate(text, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8, color=TEXT)
    ax.plot([x[-1]], [y[-1]], "o", ms=3.5, color=color, zorder=5)


def main() -> int:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    summ = load("summary")
    traj = load("traj")
    births = load("births")
    homog = summ[summ["arm"].str.startswith("homog_")]
    fixed = json.loads((OUT / "design.json").read_text())["fixed"]
    # flow if every agent sat alone on an average tile of a perfectly flat landscape
    flat_flow = fixed["n_agents"] * fixed["harvest"] / fixed["grid_size"] ** 2

    # ------------------------------------------------------------ table
    metrics = ["mean_c_initial", "mean_c_late", "share_low_c_late", "flow_rate_early",
               "flow_rate_late", "largest_cluster_late", "occupied_tiles_late",
               "corr_prestige_ideal_late", "selection_diff_early", "selection_diff_late"]
    rows = []
    for arm, g in summ.groupby("arm", sort=False):
        r = {"arm": arm, "n_seeds": len(g),
             "fixed_curiosity": g["fixed_curiosity"].iloc[0]}
        for m in metrics:
            r[m] = float(g[m].mean())
            r[m + "_ci95"] = ci95(g[m])
        rows.append(r)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "summary_by_arm.csv", index=False)

    # ------------------------------------------------- E1 mean curiosity
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    ax = axes[0]
    for arm in DYNAMIC_ARMS:
        color, lab = ARM_STYLE[arm]
        x, m, h, _ = seed_mean_band(traj, arm, "mean_c")
        ax.fill_between(x, m - h, m + h, color=color, alpha=0.18, lw=0)
        ax.plot(x, m, color=color, label=lab)
    ax.set_xlabel("generation (80 steps = 40 years)")
    ax.set_ylabel("population mean curiosity")
    ax.set_title("(a) mean over 40 seeds, 95% CI", loc="left", fontsize=9, color=TEXT)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=7.5)
    ax = axes[1]
    x, m, _, d = seed_mean_band(traj, "evo_pxv", "mean_c")
    for s in d.columns:
        ax.plot(x, d[s].to_numpy(), color="#9c9c9c", lw=0.5, alpha=0.6)
    ax.plot(x, m, color=ARM_STYLE["evo_pxv"][0], lw=2.0, label="mean of 40 seeds")
    ax.set_xlabel("generation (80 steps = 40 years)")
    ax.set_title("(b) evolving arm (SD 0.1): each seed", loc="left", fontsize=9, color=TEXT)
    ax.legend(loc="upper right", fontsize=7.5)
    fig.suptitle("E1. Population mean curiosity under heritable curiosity", x=0.01,
                 ha="left", fontsize=10, color=TEXT)
    save(fig, "E1_mean_curiosity_vs_generation")

    # ---------------------------------------------------- E2 harvest flow
    xmax = traj["step"].max() / GEN
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.25]})
    for ax in axes:
        for arm in DYNAMIC_ARMS:
            color, lab = ARM_STYLE[arm]
            x, m, h, _ = seed_mean_band(traj, arm, "flow_window", smooth=SMOOTH_RECORDS)
            m, h = m / RECORD_STEPS, h / RECORD_STEPS  # per step
            ax.fill_between(x, m - h, m + h, color=color, alpha=0.18, lw=0)
            ax.plot(x, m, color=color, label=lab)
        ax.axhline(flat_flow, color=TEXT, lw=0.8, ls=":", label="flat-landscape benchmark")
        ax.set_xlim(0, xmax)
        ax.set_xlabel("generation (80 steps = 40 years)")
    axes[0].set_ylabel("knowledge harvested per step\n(share of the conserved stock, 1-gen rolling mean)")
    axes[0].set_title("(a) full run", loc="left", fontsize=9, color=TEXT)
    axes[0].legend(loc="upper right", fontsize=7)
    ax = axes[1]
    ax.set_xlim(10, xmax)
    ax.set_ylim(0.0006, 0.00108)
    for c in (0.3, 0.4, 0.5, 1.0):
        arm = f"homog_c{int(round(c * 10)):02d}"
        y = float(homog.loc[homog["arm"] == arm, "flow_rate_late"].mean())
        ax.axhline(y, color=YARD, lw=0.8, ls=(0, (3, 3)))
        ax.annotate(f"fixed c = {c:.1f}", (xmax, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=TEXT2, annotation_clip=False)
    ax.set_title("(b) generations 10-50; dashed: late level of fixed-curiosity populations",
                 loc="left", fontsize=9, color=TEXT)
    fig.suptitle("E2. Harvest flow under the evolutionary loop", x=0.01, ha="left",
                 fontsize=10, color=TEXT)
    save(fig, "E2_harvest_flow_vs_generation")

    # ------------------------------- E3 yardstick: late flow & herding vs c
    hs = table[table["arm"].str.startswith("homog_")].sort_values("fixed_curiosity")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, ylab in (
        (axes[0], "flow_rate_late", "knowledge harvested per step (last 10 generations)"),
        (axes[1], "largest_cluster_late", "largest co-located group (agents, last 10 gen.)"),
    ):
        ax.errorbar(hs["fixed_curiosity"], hs[col], yerr=hs[col + "_ci95"], color=YARD,
                    marker="o", ms=4, lw=1.2, capsize=2, label="homogeneous population at fixed c")
        for arm in DYNAMIC_ARMS:
            color, lab = ARM_STYLE[arm]
            r = table[table["arm"] == arm].iloc[0]
            ax.errorbar([r["mean_c_late"]], [r[col]], xerr=[r["mean_c_late_ci95"]],
                        yerr=[r[col + "_ci95"]], fmt="D", ms=7, color=color, mec="white",
                        mew=1.2, capsize=2, label=lab, zorder=5)
        if col == "flow_rate_late":
            ax.axhline(flat_flow, color=TEXT, lw=0.8, ls=":", label="flat-landscape benchmark")
        ax.set_xlabel("curiosity (fixed c, or late population mean)")
        ax.set_ylabel(ylab)
        ax.set_xlim(-0.03, 1.03)
    axes[0].set_title("(a) harvest flow", loc="left", fontsize=9, color=TEXT)
    axes[1].set_title("(b) herding", loc="left", fontsize=9, color=TEXT)
    axes[0].legend(loc="lower right", fontsize=7)
    fig.suptitle("E3. Where the evolved population lands on the fixed-curiosity yardstick",
                 x=0.01, ha="left", fontsize=10, color=TEXT)
    save(fig, "E3_yardstick_flow_and_herding_vs_curiosity")

    # --------------------------------------- E4 curiosity distribution
    hcols = [f"h{i}" for i in range(10)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, arm in zip(axes, ("evo_pxv", "drift_uniform", "evo_pxv_sd0p32")):
        d = traj[traj["arm"] == arm].copy()
        d["gen"] = ((d["step"] - 1) // GEN).astype(int)
        counts = d.groupby("gen")[hcols].sum()
        share = counts.div(counts.sum(axis=1), axis=0).to_numpy().T
        im = ax.imshow(share, origin="lower", aspect="auto", cmap=SEQ, vmin=0,
                       vmax=0.5, extent=(0, share.shape[1], 0, 1), interpolation="nearest")
        ax.set_title(ARM_STYLE[arm][1], loc="left", fontsize=8.5, color=TEXT)
        ax.set_xlabel("generation")
        ax.grid(False)
    axes[0].set_ylabel("curiosity")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
    cb.set_label("share of agents (pooled over seeds)")
    fig.suptitle("E4. Curiosity distribution over generations", x=0.01, ha="left",
                 fontsize=10, color=TEXT)
    save(fig, "E4_curiosity_distribution_heatmap")

    # ---------------------------------------- E5 selection differential
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for arm in DYNAMIC_ARMS:
        color, lab = ARM_STYLE[arm]
        b = births[births["arm"] == arm].copy()
        b = b[b["step"] > 0]
        b["gen"] = ((b["step"] - 1) // GEN).astype(int)
        b["sel"] = b["c_sup"] - b["pop_mean_c"]
        per_seed = b.groupby(["gen", "seed"])["sel"].mean().unstack()
        m = per_seed.mean(axis=1)
        h = 1.96 * per_seed.std(axis=1, ddof=1) / np.sqrt(per_seed.shape[1])
        x = per_seed.index.to_numpy() + 0.5
        ax.fill_between(x, m - h, m + h, color=color, alpha=0.18, lw=0)
        ax.plot(x, m, color=color, label=lab)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xlabel("generation")
    ax.set_ylabel("supervisor curiosity minus\npopulation mean (per birth)")
    ax.set_title("E5. Selection differential: negative = low-curiosity scientists get the PhDs",
                 loc="left", fontsize=10, color=TEXT)
    ax.legend(loc="lower right", fontsize=7.5)
    save(fig, "E5_selection_differential_vs_generation")

    # ------------------------------- E6 landscape flattening (diagnostic)
    diag_path = OUT / "diagnostics" / "landscape_diag.csv"
    diag_key = {}
    if diag_path.is_file():
        dg = pd.read_csv(diag_path)
        styles = {"evo_pxv": (ARM_STYLE["evo_pxv"][0], "-", "evolving, SD 0.1"),
                  "homog_c10": (YARD, "-", "fixed c = 1.0"),
                  "homog_c00": (YARD, (0, (3, 2)), "fixed c = 0.0")}
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, col, ref, ylab in (
            (axes[0], "top20_share", 20 / fixed["grid_size"] ** 2,
             "share of the stock on the 20 richest tiles"),
            (axes[1], "agent_tile_ratio", 1.0,
             "stock on agents' tiles / mean tile"),
        ):
            for arm, (color, ls, lab) in styles.items():
                d = dg[dg["arm"] == arm].pivot(index="step", columns="seed", values=col)
                x = d.index.to_numpy() / GEN
                ax.plot(x, d.mean(axis=1).to_numpy(), color=color, ls=ls, label=lab)
            ax.axhline(ref, color=TEXT, lw=0.8, ls=":",
                       label="flat landscape" if col == "top20_share" else "random placement")
            ax.set_xlabel("generation")
            ax.set_ylabel(ylab)
        axes[0].legend(loc="center right", fontsize=7.5)
        axes[0].set_title("(a) landscape concentration", loc="left", fontsize=9, color=TEXT)
        axes[1].set_title("(b) do agents sit on richer ground?", loc="left", fontsize=9, color=TEXT)
        axes[1].legend(loc="upper right", fontsize=7.5)
        n_seeds = dg["seed"].nunique()
        fig.suptitle(f"E6. The sigma = 5 refill flattens the landscape (diagnostic, {n_seeds} seeds per arm)",
                     x=0.01, ha="left", fontsize=10, color=TEXT)
        save(fig, "E6_landscape_flattening_diagnostic")
        dg["gen"] = (dg["step"] - 1) // GEN
        for arm in styles:
            d = dg[dg["arm"] == arm]
            diag_key[arm] = {
                f"gen{g}": {c: round(float(d.loc[d["gen"] == g, c].mean()), 4)
                            for c in ("top20_share", "agent_tile_ratio", "flow_rate")}
                for g in (0, 4, 9, 24, 49)
            }

    # ------------------------------------------------------ key numbers
    key = {"landscape_diagnostic": diag_key}
    for arm in DYNAMIC_ARMS:
        x, m, _, _ = seed_mean_band(traj, arm, "mean_c")
        at = {}
        for gen in (1, 2, 5, 10, 20, 30, 40, 50):
            idx = np.argmin(np.abs(x - gen))
            at[f"gen{gen}"] = round(float(m[idx]), 3)
        key[arm] = {"mean_c_at_generation": at}
    for _, r in table.iterrows():
        key.setdefault(r["arm"], {})["late"] = {
            k: round(float(r[k]), 5) for k in (
                "mean_c_late", "mean_c_late_ci95", "share_low_c_late", "flow_rate_early",
                "flow_rate_late", "flow_rate_late_ci95", "largest_cluster_late",
                "occupied_tiles_late", "corr_prestige_ideal_late",
                "selection_diff_early", "selection_diff_late", "selection_diff_late_ci95")
        }
    key["flat_landscape_flow"] = flat_flow
    (OUT / "key_numbers.json").write_text(json.dumps(key, indent=1))
    print(table[["arm", "mean_c_late", "mean_c_late_ci95", "share_low_c_late",
                 "flow_rate_early", "flow_rate_late", "flow_rate_late_ci95",
                 "largest_cluster_late", "corr_prestige_ideal_late",
                 "selection_diff_early", "selection_diff_late"]].to_string(index=False))
    print(json.dumps({a: key[a]["mean_c_at_generation"] for a in DYNAMIC_ARMS}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
