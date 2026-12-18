"""Summary and figure for ``run_m1_lognorm.py`` (log-normalised credit inputs, N = 50).

Writes ``data/m1_lognorm_v1/summary.json`` and
``figures/m1_lognorm.{png,pdf}``.  Gate: the ``m1_lvl`` runs equal the
``m1_std`` runs of ``data/pvis_old_vs_new_v1`` (same seeds, same settings).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
D = REPO / "data" / "m1_lognorm_v1"
ARMS = ("m1_lvl", "m1_logz_eq", "m1_logz1")
LABEL = {
    "m1_lvl": "Current standard: v / v̄, V / V̄",
    "m1_logz_eq": "Log z-scores, equal ranges (total spread kept)",
    "m1_logz1": "Log z-scores, log-SD 1 (stronger selection)",
}
COLOR = {"m1_lvl": "#00b894", "m1_logz_eq": "#257de0", "m1_logz1": "#f47230"}
REFILLS = ("off", "random_cells")
TITLE = {"off": "No refill", "random_cells": "Random-cells refill"}
LANDSCAPES = ("mgstd5", "noisypr5")
BAND_NAMES = ("0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1")
INK, INK2, GRID = "#1f2328", "#59636e", "#e6e8eb"
WIN = {"gen1_3": (10, 240), "gen8_10": (561, 800)}


def load() -> list[dict]:
    return [d for d in map(json.loads, (D / "runs.jsonl").read_text().splitlines()) if "error" not in d]


def gen10(d: dict) -> float:
    return float(np.mean(d["ts_mean_c"][-8:]))


def series(runs: list[dict], key: str):
    ts = np.array([s["t"] for s in runs[0]["snaps"]])
    M = np.array([[np.nan if s.get(key) is None else s[key] for s in d["snaps"]] for d in runs], float)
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
    v = [s[key] for d in runs for s in d["snaps"] if lo <= s["t"] <= hi and s.get(key) is not None]
    return float(np.mean(v)) if v else float("nan")


def main() -> None:
    runs = load()
    summ: dict = {"n_runs": len(runs), "gen10_mean_c": {}, "by_generation_mean_c": {}, "mechanism": {}}
    ref = {(d["landscape"], d["refill"], d["seed"]): d["ts_mean_c"]
           for d in map(json.loads, (REPO / "data/pvis_old_vs_new_v1/m1_std.jsonl").read_text().splitlines())}
    lvl = [d for d in runs if d["arm"] == "m1_lvl"]
    same = sum(ref.get((d["landscape"], d["refill"], d["seed"])) == d["ts_mean_c"] for d in lvl)
    summ["gate_lvl_equals_m1_std"] = {"runs": len(lvl), "identical": int(same)}
    summ["zero_outputs_total"] = {a: int(sum(d["n_zero_v"] or 0 for d in runs if d["arm"] == a))
                                  for a in ARMS}
    for arm in ARMS:
        for rf in REFILLS:
            sub = [d for d in runs if d["arm"] == arm and d["refill"] == rf]
            if not sub:
                continue
            for ls in LANDSCAPES + ("pooled",):
                s2 = sub if ls == "pooled" else [d for d in sub if d["landscape"] == ls]
                x = np.array([gen10(d) for d in s2])
                summ["gen10_mean_c"][f"{arm}|{rf}|{ls}"] = {
                    "mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))), "n": len(x)}
            M = np.array([d["ts_mean_c"] for d in sub])  # every 10 steps from step 1
            summ["by_generation_mean_c"][f"{arm}|{rf}"] = [round(float(M[:, 8 * g:8 * g + 8].mean()), 4)
                                                           for g in range(10)]
            mech = {}
            for w, (lo, hi) in WIN.items():
                for k in ("s_exp", "c_var", "sd_lx", "sd_lX", "corr_lx_lX", "b_x", "b_X", "s",
                          "ow_norm"):
                    mech[f"{k}_{w}"] = window(sub, k, lo, hi)
                # neutral judge from the mean slopes (the snapshot mean of the ratio is unstable)
                bx, bX = mech[f"b_x_{w}"], mech[f"b_X_{w}"]
                mech[f"c_neutral_{w}"] = -bX / (bx - bX)
            for k in ("w_rel", "V_rel", "v_rel"):
                mech[f"{k}_by_band_gen1_3"] = band_table(sub, k, 10, 240)
            mech["s_real_by_generation"] = np.nanmean(np.array(
                [[np.nan if x is None else x for x in d["births"]["s_real"]] for d in sub]), axis=0
            ).round(4).tolist()
            mech["harvest_flow_mean"] = float(np.mean([d["harvest_flow"] for d in sub]))
            summ["mechanism"][f"{arm}|{rf}"] = mech
    # paired by (landscape, seed): founders and landscape are shared across arms
    summ["paired_gen10_vs_lvl"] = {}
    base = {(d["landscape"], d["refill"], d["seed"]): gen10(d) for d in lvl}
    for arm in ARMS[1:]:
        for rf in REFILLS:
            dd = np.array([gen10(d) - base[(d["landscape"], rf, d["seed"])]
                           for d in runs if d["arm"] == arm and d["refill"] == rf])
            summ["paired_gen10_vs_lvl"][f"{arm}|{rf}"] = {
                "mean_diff": float(dd.mean()), "se": float(dd.std(ddof=1) / np.sqrt(len(dd))),
                "n": len(dd), "n_below": int((dd < 0).sum())}
    (D / "summary.json").write_text(json.dumps(summ, indent=1))

    FIG = D / "figures"
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelcolor": INK})
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 10), sharex="row", sharey="row")
    s_lo, s_hi, b_lo, b_hi = 0.0, 0.0, 1.0, 1.0
    for j, rf in enumerate(REFILLS):
        ax_c, ax_s, ax_b = axes[:, j]
        ends = []
        for arm in ARMS:
            sub = [d for d in runs if d["arm"] == arm and d["refill"] == rf]
            if not sub:
                continue
            ts, c = series(sub, "c_mean")
            ax_c.plot(ts / 80, c, color=COLOR[arm], lw=2)
            ends.append([summ["gen10_mean_c"][f"{arm}|{rf}|pooled"]["mean"], ts[-1] / 80, arm])
            ts, s = series(sub, "s_exp")
            sm = np.convolve(s, np.ones(5) / 5, mode="same")
            ax_s.plot(ts / 80, sm, color=COLOR[arm], lw=2)
            s_lo, s_hi = min(s_lo, np.nanmin(sm[2:-2])), max(s_hi, np.nanmax(sm[2:-2]))
        ends.sort()
        ys = [e[0] for e in ends]
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + 0.035)
        for (g10, x, _), y in zip(ends, ys):
            ax_c.annotate(f"{g10:.2f}", (x, g10), xytext=(x + 0.25, y), textcoords="data",
                          va="center", fontsize=8, color=INK)
        width = 0.8 / len(ARMS)
        for i, arm in enumerate(ARMS):
            key = f"{arm}|{rf}"
            if key not in summ["mechanism"]:
                continue
            vals = np.array([np.nan if v is None else v
                             for v in summ["mechanism"][key]["w_rel_by_band_gen1_3"]])
            ax_b.bar(np.arange(5) - 0.4 + width * (i + 0.5), vals - 1.0, bottom=1.0,
                     width=width * 0.9, color=COLOR[arm], lw=0)
            b_lo, b_hi = min(b_lo, np.nanmin(vals)), max(b_hi, np.nanmax(vals))
        ax_b.axhline(1.0, color=INK2, lw=0.8)
        ax_b.set_xticks(range(5), BAND_NAMES)
        ax_c.set_ylim(0, 0.7)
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
    pad = 0.1 * (s_hi - s_lo)
    axes[1, 0].set_ylim(s_lo - pad, s_hi + pad)
    pad = 0.1 * (b_hi - b_lo)
    axes[2, 0].set_ylim(b_lo - pad, b_hi + pad)
    axes[0, 0].set_ylabel("Mean curiosity")
    axes[1, 0].set_ylabel("Pull on curiosity per draw\n(supervisor's expected c minus mean c)")
    axes[2, 0].set_ylabel("Chance of supervising a newcomer\n(over the population mean)")
    handles = [plt.Line2D([], [], color=COLOR[a], lw=2.5) for a in ARMS]
    fig.legend(handles, [LABEL[a] for a in ARMS], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.985), fontsize=8.5)
    fig.suptitle("M1 standard (ADR-0009), N = 50: credit inputs as now or standardised in logs; "
                 "two landscapes pooled, 10 seeds each; end labels: mean of generation 10",
                 y=1.005, fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"m1_lognorm.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({k: summ[k] for k in ("n_runs", "gate_lvl_equals_m1_std", "zero_outputs_total",
                                           "paired_gen10_vs_lvl")}, indent=1))
    for k, v in summ["gen10_mean_c"].items():
        print(f"{k:34s} {v['mean']:.3f} +- {v['se']:.3f}")
    for k, v in summ["by_generation_mean_c"].items():
        print(k, v)
    for k, v in summ["mechanism"].items():
        print(k)
        for kk, vv in v.items():
            if isinstance(vv, list):
                print(f"   {kk}: {[None if x is None else round(x, 3) for x in vv]}")
            else:
                print(f"   {kk}: {vv:.4f}")


if __name__ == "__main__":
    main()
