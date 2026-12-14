"""Figure and key numbers for the founder-range runs (``run_founder_ranges.py``).

Writes ``data/article_founder_ranges/figures/founder_ranges.{pdf,png}`` and
``data/article_founder_ranges/summary.json``.

Figure: one column per founder range (founders' curiosity drawn in 0-1,
0-0.3, 0.3-0.7, 0.7-1), three rows over 10 generations:

1. mean curiosity of the population;
2. share of researchers on the most crowded tile (``largest_cluster / N``);
3. knowledge harvested per generation (share of the stock), as in figure 3:
   the flow of each 10-step record scaled to a generation (x 8), smoothed per
   run by a centred moving average over 5 records, then averaged over runs.

Selection (supervisor drawn by the cumulative ``prestige_visibility`` stock)
in solid blue, lottery (supervisor drawn at random) in dashed grey, as in
figures 3-4.  Bands: 95% confidence interval of the mean over runs.  Each
column uses the seeds finished for both of its arms.

Summary, per arm: in generation 10 (steps 721-800) the mean curiosity, the
share on the most crowded tile and the harvest of the generation (sum of the
flow over its records); per birth, in generations 1-5 and 6-10, the selection
pull S = c_sup - mean c, the mutation step M = c_new - c_sup, the curiosity
variance (mean of the 10-step records) and S / Var(c), the pull per unit of
variance.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import plot_article_figures as F  # noqa: E402  style and helpers

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "article_founder_ranges"
RUNS = OUT / "runs"
FIGDIR = OUT / "figures"
RANGES = {"full": (0.0, 1.0), "low": (0.0, 0.3), "mid": (0.3, 0.7), "high": (0.7, 1.0)}
GEN, RECORD, STEPS = 80, 10, 800
LAST_GEN = slice((STEPS - GEN) // RECORD, STEPS // RECORD)  # records of steps 721-800
SEL_LABEL = "Selection (supervisor drawn by prestige-visibility)"
LOT_LABEL = "Lottery (supervisor drawn at random)"


def load(arm: str) -> dict[int, dict]:
    out = {}
    for p in sorted((RUNS / arm).glob("seed_*.json")):
        d = json.loads(p.read_text())
        out[d["seed"]] = d
    return out


def series(run: dict, row: str) -> np.ndarray:
    t = run["traj"]
    if row == "curiosity":
        return np.asarray(t["mean_c"], float)
    if row == "pile":
        return np.asarray(t["largest_cluster"], float) / np.asarray(t["n_agents"], float)
    return F.harvest_series(run)


def last_gen(run: dict) -> dict:
    t = run["traj"]
    assert t["step"][LAST_GEN.start] == STEPS - GEN + RECORD and t["step"][-1] == STEPS
    return {
        "mean_c": float(np.mean(np.asarray(t["mean_c"][LAST_GEN], float))),
        "pile_share": float(np.mean(np.asarray(t["largest_cluster"][LAST_GEN], float)
                                    / np.asarray(t["n_agents"][LAST_GEN], float))),
        "harvest": float(np.sum(np.asarray(t["flow_window"][LAST_GEN], float))),
    }


def birth_split(runs: list[dict], gens: tuple[int, int]) -> dict:
    s, m = [], []
    for r in runs:
        b = r["births"]
        g = np.asarray(b["step"], int) // GEN + 1
        keep = (g >= gens[0]) & (g <= gens[1])
        c_sup = np.asarray(b["c_sup"], float)[keep]
        s.append(c_sup - np.asarray(b["pop_mean_c"], float)[keep])
        m.append(np.asarray(b["c_new"], float)[keep] - c_sup)
    s, m = np.concatenate(s), np.concatenate(m)
    var = []
    for r in runs:
        step = np.asarray(r["traj"]["step"], int)
        g = (step - 1) // GEN + 1
        keep = (g >= gens[0]) & (g <= gens[1])
        var.append(np.asarray(r["traj"]["sd_c"], float)[keep] ** 2)
    v = float(np.mean(np.concatenate(var)))
    return {"births": int(s.size), "S_selection": float(s.mean()),
            "M_mutation": float(m.mean()), "S_plus_M": float(s.mean() + m.mean()),
            "var_c": v, "S_over_var": float(s.mean()) / v}


def mean_ci(vals: list[float]) -> list[float]:
    v = np.asarray(vals, float)
    return [float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(v.size))]


def main() -> None:
    rows = [("curiosity", "Mean curiosity"),
            ("pile", "Share of researchers on\nthe most crowded tile"),
            ("harvest", F.HARVEST_LABEL)]
    fig, axes = plt.subplots(len(rows), len(RANGES), figsize=(11, 7.6), sharex=True,
                             sharey="row")
    summary = {"written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "runs": str(RUNS.relative_to(REPO)), "window": "generation 10 (steps 721-800)",
               "values": "mean over runs and 95% CI half-width", "ranges": {}}
    for j, (name, (lo, hi)) in enumerate(RANGES.items()):
        runs = {kind: load(f"{kind}_{name}") for kind in ("pvis", "lottery")}
        seeds = sorted(set(runs["pvis"]) & set(runs["lottery"]))
        entry = {"founders": [lo, hi], "seeds": len(seeds)}
        for kind in ("pvis", "lottery"):
            rr = [runs[kind][s] for s in seeds]
            lg = [last_gen(r) for r in rr]
            entry[kind] = {k: mean_ci([d[k] for d in lg]) for k in lg[0]} if rr else {}
            if rr:
                entry[kind]["share_runs_mean_c_below_0p3"] = float(
                    np.mean([d["mean_c"] < 0.3 for d in lg]))
                entry[kind]["births_gen_1_5"] = birth_split(rr, (1, 5))
                entry[kind]["births_gen_6_10"] = birth_split(rr, (6, 10))
        summary["ranges"][name] = entry
        if not seeds:
            continue
        t = np.asarray(runs["pvis"][seeds[0]]["traj"]["step"], float) / GEN
        for i, (row, ylabel) in enumerate(rows):
            ax = axes[i, j]
            for kind, color, ls, label in (("lottery", F.GREY, "--", LOT_LABEL),
                                           ("pvis", F.BLUE, "-", SEL_LABEL)):
                mat = np.array([series(runs[kind][s], row) for s in seeds])
                m, h = F.mean_ci(mat)
                ax.fill_between(t, m - h, m + h, color=color, alpha=0.18, lw=0)
                ax.plot(t, m, color=color, ls=ls, label=label)
            if row == "curiosity":
                ax.axhspan(lo, hi, color=F.GRID, alpha=0.6, lw=0, zorder=0)
                ax.set_ylim(0, 1)
            if row == "pile":
                ax.set_ylim(0, 1)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == len(rows) - 1:
                ax.set_xlabel("Generation (40 years)")
        axes[0, j].set_title(f"Founders' curiosity {lo:g}-{hi:g}\n({len(seeds)} runs per arm)",
                             fontsize=9)
    for ax in axes[-1]:
        ax.set_xlim(0, STEPS / GEN)
        ax.set_xticks(range(0, 11, 2))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.03))
    fig.text(0.5, -0.01, "Shaded strip in the top row: the founders' range of curiosity. "
             "Bands: 95% confidence interval of the mean over runs. N = 50, hill landscape, "
             "Gaussian refill, mutation SD 0.1.", ha="center", fontsize=7.5, color=F.TEXT2)
    fig.tight_layout()
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"founder_ranges.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))

    print(f"{'range':6s} {'arm':8s} runs  mean_c(g10)    pile(g10)      harvest(g10)   "
          f"<0.3   S(1-5)  M(1-5)  S(6-10) M(6-10)  Var(1-5) S/Var(1-5) S/Var(6-10)")
    for name, e in summary["ranges"].items():
        for kind in ("pvis", "lottery"):
            d = e.get(kind) or {}
            if not d:
                continue
            b1, b2 = d["births_gen_1_5"], d["births_gen_6_10"]
            print(f"{name:6s} {kind:8s} {e['seeds']:4d}  "
                  f"{d['mean_c'][0]:.3f}±{d['mean_c'][1]:.3f}  "
                  f"{d['pile_share'][0]:.2f}±{d['pile_share'][1]:.2f}      "
                  f"{d['harvest'][0]:.3f}±{d['harvest'][1]:.3f}    "
                  f"{d['share_runs_mean_c_below_0p3']:.2f}  "
                  f"{b1['S_selection']:+.3f}  {b1['M_mutation']:+.3f}  "
                  f"{b2['S_selection']:+.3f}  {b2['M_mutation']:+.3f}  "
                  f"{b1['var_c']:.4f}   {b1['S_over_var']:+.2f}      {b2['S_over_var']:+.2f}")


if __name__ == "__main__":
    main()
