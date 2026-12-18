"""Summary and figure for ``run_pvis_old_vs_new.py`` (old code against new).

Reads ``data/pvis_old_vs_new_v1/<arm>.jsonl``; writes ``summary.json`` and
``figures/pvis_old_vs_new.{png,pdf}`` there.

- Mean curiosity in generation 10: the last 8 records (steps 730-800 for the
  evolution engine, 721-791 for ``ADR0007Model``), mean and SE over seeds.
- Output weight of the credit (the share of a researcher's credit that
  responds to their own output), for the flow each arm uses: raw for
  ``eng_old``, ``eng_new_oldflow`` and ``m1_oldflow``; normalised for
  ``eng_new`` and ``m1_std``.
- Supervisor-draw weight by curiosity band (each over the population mean),
  pooled over runs and snapshots with band counts as weights, in generations
  1-3 (steps 10-240, while every arm is still a mixed population) and in
  generation 10.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
D = REPO / "data" / "pvis_old_vs_new_v1"
FIG = D / "figures"
ARMS = ("eng_old", "eng_new", "eng_new_oldflow", "m1_std", "m1_oldflow", "eng_pxv", "m1_planner05")
#: Figure sets: (arms in fixed colour order, middle-row metric, file stem).
SETS = {
    "old_vs_new": (("eng_old", "eng_new", "m1_std", "m1_oldflow"), "ow", "pvis_old_vs_new"),
    "pxv": (("eng_new", "eng_pxv", "m1_std", "m1_planner05"), "s_exp", "pxv_vs_current"),
}
PLOT_ARMS = SETS["old_vs_new"][0]
# Colours follow the arm: the arms shared by both figures keep theirs; the
# two arms of the second figure reuse the slots of arms absent from it.
COLORS = {"eng_old": "#257de0", "eng_new": "#f47230", "m1_std": "#00b894",
          "m1_oldflow": "#f2a600", "eng_pxv": "#257de0", "m1_planner05": "#f2a600"}
RAW = {"eng_old", "eng_new_oldflow", "m1_oldflow"}
LABEL = {
    "eng_old": "Old code (2026-12-14, CONT9 screen)",
    "eng_new": "Current code, same engine and settings",
    "eng_new_oldflow": "Current code with the old credit",
    "m1_std": "M1 standard (ADR-0009)",
    "m1_oldflow": "M1 standard with the old credit",
    "eng_pxv": "Engine, drawn on (P / mean) x (V / mean)",
    "m1_planner05": "M1 with fixed equal weights",
}
STYLE = {"m1_oldflow": "--", "m1_planner05": "--"}
REFILLS = ("off", "random_cells", "gaussian_neighbour")
REFILL_TITLE = {"off": "No refill", "random_cells": "Random-cells refill",
                "gaussian_neighbour": "Gaussian-neighbour refill"}
LANDSCAPES = ("mgstd5", "noisypr5")
EARLY = (10, 240)
LATE_T = 720
BAND_NAMES = ("0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1")
INK, INK2, GRID = "#1f2328", "#59636e", "#e6e8eb"


def load() -> dict[str, list[dict]]:
    out = {}
    for arm in ARMS:
        f = D / f"{arm}.jsonl"
        out[arm] = [d for d in map(json.loads, f.read_text().splitlines()) if "error" not in d] \
            if f.exists() else []
    return out


def ow_key(arm: str) -> str:
    return "ow_raw" if arm in RAW else "ow_norm"


def gen10(d: dict) -> float:
    return float(np.mean(d["ts_mean_c"][-8:]))


def mse(x: list[float]) -> tuple[float, float, int]:
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan"), len(x)


def snap_series(runs: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    ts = np.array([s["t"] for s in runs[0]["snaps"]])
    M = np.array([[np.nan if s[key] is None else s[key] for s in d["snaps"]] for d in runs], dtype=float)
    return ts, np.nanmean(M, axis=0)


def band_table(runs: list[dict], key: str, lo: int, hi: int) -> list[float | None]:
    num = np.zeros(5)
    den = np.zeros(5)
    for d in runs:
        for s in d["snaps"]:
            if not (lo <= s["t"] <= hi):
                continue
            for b in range(5):
                v, n = s["bands"][key][b], s["bands"]["n"][b]
                if v is not None and n:
                    num[b] += n * v
                    den[b] += n
    return [float(num[b] / den[b]) if den[b] >= 100 else None for b in range(5)]


def window_mean(runs: list[dict], key: str, lo: int, hi: int) -> float:
    vals = [s[key] for d in runs for s in d["snaps"] if lo <= s["t"] <= hi and s[key] is not None]
    return float(np.mean(vals)) if vals else float("nan")


def summarise(data: dict) -> dict:
    out: dict = {"gen10_mean_c": {}, "mechanism": {}, "births": {}}
    for arm, runs in data.items():
        for rf in REFILLS:
            sub_all = [d for d in runs if d["refill"] == rf]
            if not sub_all:
                continue
            for ls in LANDSCAPES + ("pooled",):
                sub = sub_all if ls == "pooled" else [d for d in sub_all if d["landscape"] == ls]
                m, se, n = mse([gen10(d) for d in sub])
                out["gen10_mean_c"][f"{arm}|{rf}|{ls}"] = {"mean": m, "se": se, "n": n}
            k = ow_key(arm)
            out["mechanism"][f"{arm}|{rf}"] = {
                "output_weight_in_effect": k,
                "ow_early": window_mean(sub_all, k, *EARLY),
                "ow_late": window_mean(sub_all, k, LATE_T + 1, 10_000),
                "ow_raw_early": window_mean(sub_all, "ow_raw", *EARLY),
                "ow_norm_early": window_mean(sub_all, "ow_norm", *EARLY),
                "c_mean_early": window_mean(sub_all, "c_mean", *EARLY),
                "c_mean_late": window_mean(sub_all, "c_mean", LATE_T + 1, 10_000),
                "s_exp_early": window_mean(sub_all, "s_exp", *EARLY),
                "v_raw_mean_early": window_mean(sub_all, "v_raw_mean", *EARLY),
                "v_ref_early": window_mean(sub_all, "v_ref", *EARLY),
                "w_rel_by_band_early": band_table(sub_all, "w_rel", *EARLY),
                "w_rel_by_band_late": band_table(sub_all, "w_rel", LATE_T + 1, 10_000),
                "v_rel_by_band_early": band_table(sub_all, "v_rel", *EARLY),
                "V_rel_by_band_early": band_table(sub_all, "V_rel", *EARLY),
                "ow_by_band_early": band_table(sub_all, k, *EARLY),
            }
            s_real = np.array([[np.nan if x is None else x for x in d["births"]["s_real"]] for d in sub_all])
            out["births"][f"{arm}|{rf}"] = {"s_real_by_generation": np.nanmean(s_real, axis=0).round(4).tolist()}
    return out


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def figure(data: dict, summ: dict, set_name: str = "old_vs_new") -> None:
    plot_arms, metric, stem = SETS[set_name]
    COLOR = COLORS
    sty = {a: STYLE.get(a, "-") for a in plot_arms}
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelcolor": INK})
    fig, axes = plt.subplots(3, 3, figsize=(13, 10.2), sharex="row")
    for j, rf in enumerate(REFILLS):
        ax_c, ax_w, ax_b = axes[0, j], axes[1, j], axes[2, j]
        ends = []
        for arm in plot_arms:
            runs = [d for d in data[arm] if d["refill"] == rf]
            if not runs:
                continue
            ts, c = snap_series(runs, "c_mean")
            ax_c.plot(ts / 80, c, color=COLOR[arm], ls=sty[arm], lw=2)
            g10 = float(np.mean([gen10(d) for d in runs]))
            ends.append([c[-1], g10, ts[-1] / 80])
            if metric == "ow":
                ts, w = snap_series(runs, ow_key(arm))
            else:  # expected selection differential, 5-snapshot running mean
                ts, w = snap_series(runs, "s_exp")
                w = np.convolve(w, np.ones(5) / 5, mode="same")
            ax_w.plot(ts / 80, w, color=COLOR[arm], ls=sty[arm], lw=2)
        # end labels: generation-10 mean, spread apart so they never overlap
        ends.sort(key=lambda e: e[1])
        ys = [e[1] for e in ends]
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + 0.035)
        for (y0, g10, x), y in zip(ends, ys):
            ax_c.annotate(f"{g10:.2f}", (x, y0), xytext=(x + 0.25, y), textcoords="data",
                          va="center", fontsize=8, color=INK)
        # band panel: early supervisor-draw weight by curiosity band
        arms_here = [a for a in plot_arms if any(d["refill"] == rf for d in data[a])]
        width = 0.8 / len(arms_here)
        for i, arm in enumerate(arms_here):
            vals = summ["mechanism"][f"{arm}|{rf}"]["w_rel_by_band_early"]
            xs = np.arange(5) - 0.4 + width * (i + 0.5)
            y = [np.nan if v is None else v for v in vals]
            ax_b.bar(xs, np.array(y) - 1.0, bottom=1.0, width=width * 0.9,
                     color=COLOR[arm], lw=0.0)
        ax_b.axhline(1.0, color=INK2, lw=0.8)
        ax_b.set_xticks(range(5), BAND_NAMES)
        ax_b.set_ylim(0.6, 1.3)
        ax_c.set_ylim(0, 0.7)
        if metric == "ow":
            ax_w.set_ylim(0, 0.7)
        else:
            ax_w.set_ylim(-0.05, 0.02)
            ax_w.axhline(0.0, color=INK2, lw=0.8)
        ax_c.set_title(REFILL_TITLE[rf], color=INK)
        ax_c.set_xlabel("Time (generations of 80 steps)")
        ax_w.set_xlabel("Time (generations of 80 steps)")
        ax_b.set_xlabel("Curiosity band (generations 1-3)")
        for ax in (ax_c, ax_w, ax_b):
            _style(ax)
        if rf == "gaussian_neighbour":
            ax_c.text(0.02, 0.04, "M1 runs have no Gaussian-neighbour refill", transform=ax_c.transAxes,
                      fontsize=8, color=INK2)
    axes[0, 0].set_ylabel("Mean curiosity")
    axes[1, 0].set_ylabel("Output weight of the peers' credit\n(share that responds to own output)"
                          if metric == "ow" else
                          "Pull on curiosity per draw\n(supervisor's expected c minus mean c)")
    axes[2, 0].set_ylabel("Chance of supervising a newcomer\n(over the population mean)")
    handles = [plt.Line2D([], [], color=COLOR[a], ls=sty[a], lw=2.5) for a in plot_arms]
    fig.legend(handles, [LABEL[a] for a in plot_arms], loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.985), fontsize=9)
    fig.suptitle(("Old code against new" if set_name == "old_vs_new" else
                  "Selection rules under the current code") + ": N = 50, founders U(0, 1), mutation SD 0.1; two landscapes "
                 "(mgstd5, noisypr5) pooled, 10 seeds each; end labels: mean of generation 10", y=1.005, fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = load()
    summ = summarise(data)
    probe = D / "probe.json"
    summ["gates"] = json.loads(probe.read_text()) if probe.exists() else {}
    summ["n_runs"] = {a: len(v) for a, v in data.items()}
    (D / "summary.json").write_text(json.dumps(summ, indent=1))
    for name in SETS:
        if all(data[a] for a in SETS[name][0]):
            figure(data, summ, name)
    print(json.dumps(summ["n_runs"]))
    for k, v in summ["gen10_mean_c"].items():
        print(f"{k:45s} {v['mean']:.3f} +- {v['se']:.3f} (n={v['n']})")
    for k, v in summ["mechanism"].items():
        print(k, {kk: (np.round(vv, 3).tolist() if isinstance(vv, (list, float)) and not
                       (isinstance(vv, list) and None in vv) else vv) for kk, vv in v.items()})
    for k, v in summ["births"].items():
        print(k, v)


if __name__ == "__main__":
    main()
