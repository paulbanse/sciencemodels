"""Summary and figure for ``run_m1_population_size.py`` (M1 standard at N = 50, 100, 200).

Writes ``data/m1_population_size_v1/summary.json`` and
``figures/m1_population_size.{png,pdf}``.  Gate: the N = 50 runs equal the
``m1_std`` runs of ``data/pvis_old_vs_new_v1`` (same code path, same seeds).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
D = REPO / "data" / "m1_population_size_v1"
NS = (50, 100, 200)
COLOR = {50: "#9cc3ef", 100: "#3d8ae3", 200: "#123f7e"}  # one hue, light to dark
REFILLS = ("off", "random_cells")
TITLE = {"off": "No refill", "random_cells": "Random-cells refill"}
LANDSCAPES = ("mgstd5", "noisypr5")
BAND_NAMES = ("0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1")
INK, INK2, GRID = "#1f2328", "#59636e", "#e6e8eb"


def load() -> list[dict]:
    return [d for d in map(json.loads, (D / "runs.jsonl").read_text().splitlines()) if "error" not in d]


def gen10(d: dict) -> float:
    return float(np.mean(d["ts_mean_c"][-8:]))


def series(runs: list[dict], key: str):
    ts = np.array([s["t"] for s in runs[0]["snaps"]])
    M = np.array([[np.nan if s[key] is None else s[key] for s in d["snaps"]] for d in runs], float)
    return ts, np.nanmean(M, axis=0)


def band_table(runs, key, lo, hi):
    num, den = np.zeros(5), np.zeros(5)
    for d in runs:
        for s in d["snaps"]:
            if lo <= s["t"] <= hi:
                for b in range(5):
                    v, n = s["bands"][key][b], s["bands"]["n"][b]
                    if v is not None and n:
                        num[b] += n * v
                        den[b] += n
    return [float(num[b] / den[b]) if den[b] >= 100 else None for b in range(5)]


def window(runs, key, lo, hi):
    v = [s[key] for d in runs for s in d["snaps"] if lo <= s["t"] <= hi and s[key] is not None]
    return float(np.mean(v)) if v else float("nan")


def main() -> None:
    runs = load()
    summ: dict = {"n_runs": len(runs), "gen10_mean_c": {}, "by_generation_mean_c": {}, "mechanism": {}}
    # gate against the m1_std arm of pvis_old_vs_new_v1
    ref = {(d["landscape"], d["refill"], d["seed"]): d["ts_mean_c"]
           for d in map(json.loads, (REPO / "data/pvis_old_vs_new_v1/m1_std.jsonl").read_text().splitlines())}
    n50 = [d for d in runs if d["n"] == 50]
    same = sum(ref.get((d["landscape"], d["refill"], d["seed"])) == d["ts_mean_c"] for d in n50)
    summ["gate_n50_equals_m1_std"] = {"runs": len(n50), "identical": int(same)}
    for n in NS:
        for rf in REFILLS:
            sub = [d for d in runs if d["n"] == n and d["refill"] == rf]
            if not sub:
                continue
            for ls in LANDSCAPES + ("pooled",):
                s2 = sub if ls == "pooled" else [d for d in sub if d["landscape"] == ls]
                x = np.array([gen10(d) for d in s2])
                summ["gen10_mean_c"][f"n{n}|{rf}|{ls}"] = {
                    "mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))), "n": len(x)}
            M = np.array([d["ts_mean_c"] for d in sub])  # every 10 steps from step 1
            summ["by_generation_mean_c"][f"n{n}|{rf}"] = [round(float(M[:, 8 * g:8 * g + 8].mean()), 4)
                                                          for g in range(10)]
            summ["mechanism"][f"n{n}|{rf}"] = {
                "s_exp_gen1_3": window(sub, "s_exp", 10, 240),
                "s_exp_gen8_10": window(sub, "s_exp", 561, 800),
                "c_var_gen1_3": window(sub, "c_var", 10, 240),
                "w_rel_by_band_gen1_3": band_table(sub, "w_rel", 10, 240),
                "V_rel_by_band_gen1_3": band_table(sub, "V_rel", 10, 240),
                "v_rel_by_band_gen1_3": band_table(sub, "v_rel", 10, 240),
                "s_real_by_generation": np.nanmean(np.array(
                    [[np.nan if x is None else x for x in d["births"]["s_real"]] for d in sub]), axis=0
                ).round(4).tolist(),
                "harvest_flow_mean": float(np.mean([d["harvest_flow"] for d in sub])),
                "wall_s_mean": float(np.mean([d.get("wall_s", np.nan) for d in sub])),
            }
    (D / "summary.json").write_text(json.dumps(summ, indent=1))

    FIG = D / "figures"
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelcolor": INK})
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 10), sharex="row")
    for j, rf in enumerate(REFILLS):
        ax_c, ax_s, ax_b = axes[:, j]
        ends = []
        for n in NS:
            sub = [d for d in runs if d["n"] == n and d["refill"] == rf]
            if not sub:
                continue
            ts, c = series(sub, "c_mean")
            ax_c.plot(ts / 80, c, color=COLOR[n], lw=2)
            ends.append([summ["gen10_mean_c"][f"n{n}|{rf}|pooled"]["mean"], ts[-1] / 80, n])
            ts, s = series(sub, "s_exp")
            ax_s.plot(ts / 80, np.convolve(s, np.ones(5) / 5, mode="same"), color=COLOR[n], lw=2)
        ends.sort()
        ys = [e[0] for e in ends]
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + 0.035)
        for (g10, x, n), y in zip(ends, ys):
            ax_c.annotate(f"{g10:.2f}", (x, g10), xytext=(x + 0.25, y), textcoords="data",
                          va="center", fontsize=8, color=INK)
        width = 0.8 / len(NS)
        for i, n in enumerate(NS):
            key = f"n{n}|{rf}"
            if key not in summ["mechanism"]:
                continue
            vals = [np.nan if v is None else v for v in summ["mechanism"][key]["w_rel_by_band_gen1_3"]]
            ax_b.bar(np.arange(5) - 0.4 + width * (i + 0.5), np.array(vals) - 1.0, bottom=1.0,
                     width=width * 0.9, color=COLOR[n], lw=0)
        ax_b.axhline(1.0, color=INK2, lw=0.8)
        ax_b.set_xticks(range(5), BAND_NAMES)
        ax_b.set_ylim(0.8, 1.2)
        ax_c.set_ylim(0, 0.7)
        ax_s.set_ylim(-0.04, 0.02)
        ax_s.axhline(0.0, color=INK2, lw=0.8)
        ax_c.set_title(TITLE[rf], color=INK)
        for ax in (ax_c, ax_s):
            ax.set_xlabel("Time (generations of 80 steps)")
        ax_b.set_xlabel("Curiosity band (generations 1-3)")
        for ax in (ax_c, ax_s, ax_b):
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(INK2)
            ax.tick_params(colors=INK2, labelsize=8)
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Mean curiosity")
    axes[1, 0].set_ylabel("Pull on curiosity per draw\n(supervisor's expected c minus mean c)")
    axes[2, 0].set_ylabel("Chance of supervising a newcomer\n(over the population mean)")
    handles = [plt.Line2D([], [], color=COLOR[n], lw=2.5) for n in NS]
    fig.legend(handles, [f"N = {n}" for n in NS], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.985))
    fig.suptitle("M1 standard (ADR-0009) by population size; grid 20 x 20; two landscapes pooled, "
                 "10 seeds each; end labels: mean of generation 10", y=1.005, fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"m1_population_size.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({k: summ[k] for k in ("n_runs", "gate_n50_equals_m1_std")}))
    for k, v in summ["gen10_mean_c"].items():
        print(f"{k:28s} {v['mean']:.3f} +- {v['se']:.3f}")
    for k, v in summ["by_generation_mean_c"].items():
        print(k, v)
    for k, v in summ["mechanism"].items():
        print(k, {kk: (np.round(vv, 3).tolist() if isinstance(vv, (float, list)) and None not in
                       (vv if isinstance(vv, list) else [vv]) else vv) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
