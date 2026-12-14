"""Analysis and figures for evolution_v2 (three levers on the harvest cost).

Reads ``data/evolution_v2/cells/`` and, for the N = 20 cumulative-prestige
rule and the N = 20 yardsticks, ``data/evolution_v1/cells/`` (renamed on
load: ``evo_pxv`` -> ``evo_pxv_n20``, ``mixed_static`` -> ``mixed_pxv_n20``,
``drift_uniform`` -> ``drift_n20``, ``homog_cXX`` -> ``homog_cXX_n20``).
Writes under ``data/evolution_v2/``:

- ``summary_by_arm.csv``: per-arm mean and 95% CI over seeds.
- ``loss_table.csv``: per population size and fitness rule, the evolved
  population's curiosity, herding and harvest, and its seed-paired harvest
  loss against the non-evolving population under the same rule and against
  the fully curious population (c = 1) at the same N.
- ``loss_by_generation.csv``: the seed-paired loss per generation.
- ``key_numbers.json``: the numbers the report quotes.
- ``figures/V{1..4}_*.{png,pdf}``: V1 harvest loss by lever (mid and late
  windows); V2 mean curiosity vs generation; V3 harvest loss vs generation;
  V4 yardsticks with the evolved populations placed on them.

The loss is ``evo / mixed - 1`` of the mean harvest flow per step over a
window, computed per seed and then averaged (95% CI over seeds).  Plain ASCII
figure text.  Every plotted value comes from the run archives.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "evolution_v2"
CELLS = OUT / "cells"
V1_CELLS = REPO / "data" / "evolution_v1" / "cells"
FIGDIR = OUT / "figures"
GEN = 80  # steps per generation (ADR-0003 tau_max)
N_GENS = 50
MID = (11, 30)  # generations (steps 801-2400), where the v1 loss peaked
LATE = (41, 50)  # generations (steps 3201-4000), the v1 headline window
NS = (20, 40, 80)
RULES = ("pxv", "vanpxv", "vis", "pvis")
HARVEST, GRID_SIZE = 0.02, 20

# reference palette (dataviz skill), categorical slots 1-4 in fixed order
RULE_STYLE = {
    "pxv": ("#257de0", "prestige x visibility (v1 rule)"),
    "vanpxv": ("#f47230", "vanishing prestige x visibility"),
    "vis": ("#00b894", "visibility only"),
    "pvis": ("#f2a600", "prestige_visibility stock"),
}
DRIFT = "#8c8c8c"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
YARD = "#4d4d4d"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.6,
})

V1_RENAME = {"evo_pxv": "evo_pxv_n20", "mixed_static": "mixed_pxv_n20",
             "drift_uniform": "drift_n20"}


def v1_name(arm: str) -> str | None:
    if arm in V1_RENAME:
        return V1_RENAME[arm]
    if re.fullmatch(r"homog_c\d\d", arm):
        return f"{arm}_n20"
    return None


def ci95(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def load(kind: str) -> pd.DataFrame:
    frames = []
    for p in sorted(CELLS.glob(f"*_{kind}.csv")):
        frames.append(pd.read_csv(p))
    for p in sorted(V1_CELLS.glob(f"*_{kind}.csv")):
        arm = p.name[: -len(f"_{kind}.csv")]
        new = v1_name(arm)
        if new is None:
            continue
        d = pd.read_csv(p)
        d["arm"] = new
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def arm_n(arm: str) -> int:
    return int(arm.rsplit("_n", 1)[1])


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def flow_by_gen(traj: pd.DataFrame, arm: str) -> pd.DataFrame:
    """Mean harvest flow per step in each generation: rows seed, columns gen."""
    d = traj[traj["arm"] == arm]
    if d.empty:
        return pd.DataFrame()
    gen = (d["step"] - 1) // GEN + 1
    return d.groupby([d["seed"], gen])["flow_window"].sum().unstack() / GEN


def col_by_gen(traj: pd.DataFrame, arm: str, col: str) -> pd.DataFrame:
    d = traj[traj["arm"] == arm]
    if d.empty:
        return pd.DataFrame()
    gen = (d["step"] - 1) // GEN + 1
    return d.groupby([d["seed"], gen])[col].mean().unstack()


def paired_loss(num: pd.DataFrame, den: pd.DataFrame, lo: int, hi: int) -> np.ndarray:
    """Per-seed loss (%) of window-mean flow, seeds present in both."""
    if num.empty or den.empty:
        return np.array([])
    seeds = num.index.intersection(den.index)
    cols = list(range(lo, hi + 1))
    a = num.loc[seeds, cols].mean(axis=1)
    b = den.loc[seeds, cols].mean(axis=1)
    return ((a / b - 1.0) * 100.0).to_numpy()


def main() -> int:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    summ = load("summary")
    traj = load("traj")
    arms_present = set(summ["arm"])

    # ------------------------------------------------------- per-arm table
    metrics = ["mean_c_initial", "mean_c_late", "share_low_c_late", "flow_rate_early",
               "flow_rate_late", "largest_cluster_late", "occupied_tiles_late",
               "selection_diff_early", "selection_diff_late"]
    rows = []
    for arm, g in summ.groupby("arm", sort=True):
        r = {"arm": arm, "n_agents": arm_n(arm), "n_seeds": len(g)}
        for m in metrics:
            r[m] = float(g[m].mean())
            r[m + "_ci95"] = ci95(g[m])
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "summary_by_arm.csv", index=False)

    # ------------------------------------------------ loss table per lever
    fbg = {arm: flow_by_gen(traj, arm) for arm in arms_present}
    cbg = {arm: col_by_gen(traj, arm, "mean_c") for arm in arms_present}
    hbg = {arm: col_by_gen(traj, arm, "largest_cluster") for arm in arms_present}
    loss_rows, gen_rows = [], []
    for n in NS:
        c10 = f"homog_c10_n{n}"
        for rule in RULES:
            evo, mix = f"evo_{rule}_n{n}", f"mixed_{rule}_n{n}"
            if evo not in arms_present or mix not in arms_present:
                continue
            fe, fm = fbg[evo], fbg[mix]
            r = {"n_agents": n, "rule": rule, "n_seeds": len(fe)}
            for tag, (lo, hi) in (("mid", MID), ("late", LATE)):
                cols = list(range(lo, hi + 1))
                r[f"mean_c_{tag}"] = float(cbg[evo][cols].mean(axis=1).mean())
                r[f"flow_evo_{tag}"] = float(fe[cols].mean(axis=1).mean())
                r[f"flow_mixed_{tag}"] = float(fm[cols].mean(axis=1).mean())
                lm = paired_loss(fe, fm, lo, hi)
                r[f"loss_vs_mixed_{tag}_pct"] = float(lm.mean())
                r[f"loss_vs_mixed_{tag}_ci95"] = ci95(lm)
                if c10 in arms_present:
                    lc = paired_loss(fe, fbg[c10], lo, hi)
                    r[f"loss_vs_c10_{tag}_pct"] = float(lc.mean())
                    r[f"loss_vs_c10_{tag}_ci95"] = ci95(lc)
                r[f"herd_share_evo_{tag}"] = float(hbg[evo][cols].mean(axis=1).mean()) / n
                r[f"herd_share_mixed_{tag}"] = float(hbg[mix][cols].mean(axis=1).mean()) / n
            g = summ[summ["arm"] == evo]
            r["share_low_c_late"] = float(g["share_low_c_late"].mean())
            r["mean_c_late_seed_min"] = float(g["mean_c_late"].min())
            r["mean_c_late_seed_max"] = float(g["mean_c_late"].max())
            r["flat_flow"] = n * HARVEST / GRID_SIZE ** 2
            loss_rows.append(r)
            for gen in range(1, N_GENS + 1):
                lm = paired_loss(fe, fm, gen, gen)
                gen_rows.append({"n_agents": n, "rule": rule, "gen": gen,
                                 "mean_c": float(cbg[evo][gen].mean()),
                                 "loss_vs_mixed_pct": float(lm.mean()),
                                 "loss_vs_mixed_ci95": ci95(lm)})
    loss = pd.DataFrame(loss_rows)
    loss.to_csv(OUT / "loss_table.csv", index=False)
    by_gen = pd.DataFrame(gen_rows)
    by_gen.to_csv(OUT / "loss_by_generation.csv", index=False)

    # yardsticks: late flow relative to c = 1 at the same N, per seed
    yard_rows = []
    for arm in sorted(a for a in arms_present if a.startswith("homog_")):
        n = arm_n(arm)
        c10 = f"homog_c10_n{n}"
        if c10 not in arms_present:
            continue
        c = int(arm.split("_")[1][1:]) / 10
        lc = paired_loss(fbg[arm], fbg[c10], *LATE)
        yard_rows.append({"n_agents": n, "c": c, "loss_vs_c10_late_pct": float(lc.mean()),
                          "ci95": ci95(lc),
                          "herd_share_late": float(hbg[arm][list(range(LATE[0], LATE[1] + 1))]
                                                   .mean(axis=1).mean()) / n})
    yard = pd.DataFrame(yard_rows)
    yard.to_csv(OUT / "yardsticks.csv", index=False)

    # drift arms
    drift = {}
    for n in NS:
        a = f"drift_n{n}"
        if a in arms_present:
            g = summ[summ["arm"] == a]
            drift[n] = {"mean_c_late": float(g["mean_c_late"].mean()),
                        "mean_c_late_ci95": ci95(g["mean_c_late"])}

    key = {"loss_table": loss.to_dict(orient="records"), "drift": drift,
           "yardsticks": yard.to_dict(orient="records"),
           "windows": {"mid_generations": MID, "late_generations": LATE}}
    (OUT / "key_numbers.json").write_text(json.dumps(key, indent=1))

    if loss.empty:
        return 0

    # ------------------------------------- V1 headline: loss by lever
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    offsets = {"pxv": -0.24, "vanpxv": -0.08, "vis": 0.08, "pvis": 0.24}
    for ax, tag, title in ((axes[0], "mid", "(a) generations 11-30"),
                           (axes[1], "late", "(b) generations 41-50")):
        for rule in RULES:
            d = loss[loss["rule"] == rule]
            if d.empty:
                continue
            x = np.array([NS.index(n) for n in d["n_agents"]]) + offsets[rule]
            ax.errorbar(x, d[f"loss_vs_mixed_{tag}_pct"], yerr=d[f"loss_vs_mixed_{tag}_ci95"],
                        fmt="o", ms=6, color=RULE_STYLE[rule][0], capsize=2.5, lw=1.2,
                        label=RULE_STYLE[rule][1])
        ax.axhline(0, color=YARD, lw=0.8)
        ax.set_xticks(range(len(NS)), [f"N = {n}" for n in NS])
        ax.set_xlim(-0.5, len(NS) - 0.5)
        ax.set_title(title, fontsize=9, loc="left", color=TEXT)
    axes[0].set_ylabel("harvest of evolved vs non-evolving\npopulation, same rule (%)")
    axes[1].legend(loc="lower left", fontsize=8)
    save(fig, "V1_harvest_loss_by_lever")

    # --------------------------------------- V2 mean curiosity vs generation
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    gens = np.arange(1, N_GENS + 1)
    for ax, n in zip(axes, NS):
        for rule in RULES:
            evo = f"evo_{rule}_n{n}"
            if evo not in arms_present:
                continue
            d = cbg[evo]
            m = d.mean(axis=0).reindex(gens)
            h = (1.96 * d.std(axis=0, ddof=1) / np.sqrt(len(d))).reindex(gens)
            ax.fill_between(gens, m - h, m + h, color=RULE_STYLE[rule][0], alpha=0.15, lw=0)
            ax.plot(gens, m, color=RULE_STYLE[rule][0], label=RULE_STYLE[rule][1])
        a = f"drift_n{n}"
        if a in arms_present:
            m = cbg[a].mean(axis=0).reindex(gens)
            ax.plot(gens, m, color=DRIFT, ls="--", lw=1.2, label="no selection (drift)")
        ax.set_title(f"N = {n}", fontsize=9, loc="left", color=TEXT)
        ax.set_xlabel("generation (80 steps = 40 years)")
        ax.set_xlim(0, N_GENS)
        ax.set_ylim(0, 0.65)
    axes[0].set_ylabel("mean curiosity of the population")
    axes[0].legend(loc="lower left", fontsize=7.5)
    save(fig, "V2_mean_curiosity_vs_generation")

    # --------------------------------------- V3 loss vs generation
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    for ax, n in zip(axes, NS):
        for rule in RULES:
            d = by_gen[(by_gen["n_agents"] == n) & (by_gen["rule"] == rule)]
            if d.empty:
                continue
            ax.fill_between(d["gen"], d["loss_vs_mixed_pct"] - d["loss_vs_mixed_ci95"],
                            d["loss_vs_mixed_pct"] + d["loss_vs_mixed_ci95"],
                            color=RULE_STYLE[rule][0], alpha=0.15, lw=0)
            ax.plot(d["gen"], d["loss_vs_mixed_pct"], color=RULE_STYLE[rule][0],
                    label=RULE_STYLE[rule][1])
        ax.axhline(0, color=YARD, lw=0.8)
        ax.set_title(f"N = {n}", fontsize=9, loc="left", color=TEXT)
        ax.set_xlabel("generation (80 steps = 40 years)")
        ax.set_xlim(0, N_GENS)
    axes[0].set_ylabel("harvest of evolved vs non-evolving\npopulation, same rule (%)")
    axes[0].legend(loc="lower left", fontsize=7.5)
    save(fig, "V3_harvest_loss_vs_generation")

    # --------------------------------------- V4 yardsticks
    if not yard.empty:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
        for ax, n in zip(axes, NS):
            y = yard[yard["n_agents"] == n].sort_values("c")
            if y.empty:
                ax.set_visible(False)
                continue
            ax.errorbar(y["c"], y["loss_vs_c10_late_pct"], yerr=y["ci95"], color=YARD,
                        marker="s", ms=4, lw=1.2, capsize=2,
                        label="homogeneous population at fixed c")
            d = loss[loss["n_agents"] == n]
            for _, r in d.iterrows():
                if "loss_vs_c10_late_pct" not in r or not np.isfinite(r["loss_vs_c10_late_pct"]):
                    continue
                ax.plot(r["mean_c_late"], r["loss_vs_c10_late_pct"], "o", ms=8,
                        color=RULE_STYLE[r["rule"]][0], mec="white", mew=1.5, zorder=5,
                        label=f"evolved: {RULE_STYLE[r['rule']][1]}")
            ax.axhline(0, color=YARD, lw=0.8)
            ax.set_title(f"N = {n}", fontsize=9, loc="left", color=TEXT)
            ax.set_xlabel("curiosity (fixed c, or the evolved mean)")
            ax.set_xlim(-0.03, 1.03)
        axes[0].set_ylabel("late harvest vs fully curious\npopulation, same N (%)")
        axes[0].legend(loc="lower right", fontsize=7)
        save(fig, "V4_yardsticks_with_evolved_populations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
