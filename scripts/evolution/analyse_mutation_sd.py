"""Mutation size, curiosity diversity and harvest (0-0.3 founders, selection).

Paul (2026-12-11): what should the level of mutation be for the diversity to
be too low to maintain a high harvest?

Runs of ``run_founder_ranges.py``: founders' curiosity in 0-0.3, supervisor
drawn in proportion to the cumulative ``prestige_visibility`` stock, N = 50,
800 steps, 40 seeds, mutation SD 0, 0.02, 0.05, 0.075, 0.1 (``pvis_low``),
0.15, 0.2.  Reference: ``lottery_low`` (mutation SD 0.1, supervisor drawn at
random).

Per run, generation 10 (steps 721-800, ``plot_founder_ranges.last_gen``):
mean curiosity, SD of curiosity (mean of the 10-step records), share with
c >= 0.3, share on the most crowded tile, harvest of the generation.  Per
run and generation g = 1..10: harvest of the generation.

Homogeneous reference: harvest per generation of a population where everyone
has the same curiosity (``data/article_figures/runs/homog_cXX``, c = 0 to 1
by 0.1, steps 421-500, mean over 40 seeds), linearly interpolated at the
run's generation-10 mean curiosity.  "Diversity gain" = run's harvest minus
that reference: what the spread of curiosity adds over a population of the
same mean curiosity with no spread.

Check: per arm, SD of c_new - c_sup over births where the newborn is not
clipped (should be close to the mutation SD; 0 for SD 0).

Writes ``data/article_founder_ranges/analysis/mutation_sd.json`` and
``data/article_founder_ranges/figures/mutation_sd_low.{pdf,png}``.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import plot_article_figures as F  # noqa: E402  style, homogeneous runs
import plot_founder_ranges as PF  # noqa: E402  founder-range runs

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "data" / "article_founder_ranges"
OUT_JSON = BASE / "analysis" / "mutation_sd.json"
FIG = BASE / "figures" / "mutation_sd_low"
ARMS = [(0.0, "pvis_low_sd000"), (0.02, "pvis_low_sd020"), (0.05, "pvis_low_sd050"),
        (0.075, "pvis_low_sd075"), (0.1, "pvis_low"), (0.15, "pvis_low_sd150"),
        (0.2, "pvis_low_sd200")]
LOTTERY = "lottery_low"
GEN, RECORD, STEPS = 80, 10, 800
HOMOG_WINDOW = slice(42, 50)  # records of steps 430-500 in the 500-step runs
RAMP = ["#b7d3f2", "#8fbbea", "#649fdf", "#3b82d0", "#2366b4", "#174c8c", "#0d3263"]


def homog_curve() -> tuple[np.ndarray, np.ndarray]:
    c = np.array([k / 10 for k in range(11)])
    h = []
    for arm in F.HOMOG:
        runs = F.load(arm)
        assert all(r["traj"]["step"][HOMOG_WINDOW.start] == 430 for r in runs.values())
        h.append(np.mean([F.window_value(r, "fig3", HOMOG_WINDOW) for r in runs.values()]))
    return c, np.array(h)


def per_run(run: dict) -> dict:
    t = run["traj"]
    lg = PF.last_gen(run)
    sl = PF.LAST_GEN
    flow = np.asarray(t["flow_window"], float)
    k = GEN // RECORD
    return {**lg,
            "sd_c": float(np.mean(np.asarray(t["sd_c"][sl], float))),
            "share_c_ge_0p3": float(1 - np.mean(np.asarray(t["share_c_below_0p3"][sl], float))),
            "harvest_by_generation": [float(flow[k * g:k * (g + 1)].sum()) for g in range(STEPS // GEN)]}


def mci(v) -> list[float]:
    v = np.asarray(v, float)
    return [float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(v.size))]


def mutation_check(runs: dict) -> float:
    d = []
    for r in runs.values():
        b = r["births"]
        c_new, c_sup = np.asarray(b["c_new"]), np.asarray(b["c_sup"])
        k = (c_new > 0) & (c_new < 1)
        d.append(c_new[k] - c_sup[k])
    return float(np.concatenate(d).std())


def main() -> None:
    hc, hh = homog_curve()
    out = {"written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "window": "generation 10 (steps 721-800)",
           "homogeneous_reference": {"c": hc.tolist(), "harvest_per_generation": hh.tolist(),
                                     "source": "data/article_figures/runs/homog_cXX, steps 421-500"},
           "values": "mean over runs and 95% CI half-width", "arms": {}}
    series = {}
    for sd, arm in ARMS + [(None, LOTTERY)]:
        runs = PF.load(arm)
        if not runs:
            continue
        pr = [per_run(runs[s]) for s in sorted(runs)]
        gain = [d["harvest"] - float(np.interp(d["mean_c"], hc, hh)) for d in pr]
        out["arms"][arm] = {
            "mutation_sd": 0.1 if sd is None else sd, "selection": sd is not None, "runs": len(pr),
            **{k: mci([d[k] for d in pr]) for k in ("mean_c", "sd_c", "share_c_ge_0p3",
                                                      "pile_share", "harvest")},
            "homogeneous_harvest_at_mean_c": mci([np.interp(d["mean_c"], hc, hh) for d in pr]),
            "diversity_gain": mci(gain),
            "harvest_by_generation": [mci([d["harvest_by_generation"][g] for d in pr])
                                      for g in range(STEPS // GEN)],
            "realised_mutation_sd_unclipped": mutation_check(runs),
        }
        series[arm] = np.array([F.harvest_series(runs[s]) for s in sorted(runs)])
        t = np.asarray(runs[min(runs)]["traj"]["step"], float) / GEN
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1))

    print(f"{'arm':16s} sd    runs mean_c        sd_c          c>=0.3        pile          "
          f"harvest       homog@mean_c  gain          real_sd")
    for arm, d in out["arms"].items():
        f = lambda k: f"{d[k][0]:.3f}±{d[k][1]:.3f}"  # noqa: E731
        print(f"{arm:16s} {d['mutation_sd']:<5g} {d['runs']:4d} " + " ".join(
            f(k) for k in ("mean_c", "sd_c", "share_c_ge_0p3", "pile_share", "harvest",
                           "homogeneous_harvest_at_mean_c", "diversity_gain"))
              + f" {d['realised_mutation_sd_unclipped']:.3f}")
    print("harvest by generation (mean):")
    for arm, d in out["arms"].items():
        print(f"  {arm:16s} " + " ".join(f"{g[0]:.3f}" for g in d["harvest_by_generation"]))

    # figure
    sel = [(sd, arm) for sd, arm in ARMS if arm in out["arms"]]
    if not sel:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    ax = axes[0]
    if LOTTERY in series:
        m, _ = F.mean_ci(series[LOTTERY])
        ax.plot(t, m, color=F.GREY, ls="--", label="Lottery, mutation SD 0.1")
    for k, (sd, arm) in enumerate(sel):
        m, _ = F.mean_ci(series[arm])
        ax.plot(t, m, color=RAMP[k], label=f"Selection, mutation SD {sd:g}")
    ax.set_xlabel("Generation (40 years)")
    ax.set_ylabel(F.HARVEST_LABEL)
    ax.set_xlim(0, STEPS / GEN)
    ax.set_xticks(range(0, 11, 2))
    ax.set_ylim(0.05, 0.30)
    ax.set_title("Harvest over time (mean over 40 runs)", fontsize=9)
    ax.legend(fontsize=6.3, loc="upper right", ncol=1, handlelength=1.6)

    x = np.array([sd for sd, _ in sel])
    ax = axes[1]
    h = np.array([out["arms"][a]["harvest"] for _, a in sel])
    r = np.array([out["arms"][a]["homogeneous_harvest_at_mean_c"] for _, a in sel])
    ax.errorbar(x, h[:, 0], yerr=h[:, 1], color=F.BLUE, marker="o", ms=5, capsize=2,
                label="Selection (supervisor drawn by prestige-visibility)")
    ax.plot(x, r[:, 0], color=F.TEXT2, marker="o", ms=5, mfc="white", ls=":",
            label="Everyone at the same mean curiosity (no spread)")
    if LOTTERY in out["arms"]:
        lv = out["arms"][LOTTERY]["harvest"][0]
        ax.axhline(lv, color=F.GREY, ls="--", lw=1.2)
        ax.text(0.2, lv + 0.003, "Lottery, mutation SD 0.1", ha="right", fontsize=7, color=F.TEXT2)
    ax.set_xlabel("Mutation SD")
    ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
    ax.set_ylabel(F.HARVEST_LABEL)
    ax.set_ylim(0, 0.22)
    ax.set_title("Harvest in generation 10", fontsize=9)
    ax.legend(fontsize=6.5, loc="lower right")

    ax = axes[2]
    for key, color, mk, label in (("mean_c", F.BLUE, "o", "Mean curiosity"),
                                  ("sd_c", "#174c8c", "s", "SD of curiosity (diversity)")):
        v = np.array([out["arms"][a][key] for _, a in sel])
        ax.errorbar(x, v[:, 0], yerr=v[:, 1], color=color, marker=mk, ms=5, capsize=2, label=label)
    ax.set_xlabel("Mutation SD")
    ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
    ax.set_ylabel("Curiosity")
    ax.set_ylim(0, 0.4)
    ax.set_title("Curiosity in generation 10 (selection)", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    fig.text(0.5, -0.04, "Founders' curiosity drawn in 0-0.3. N = 50, hill landscape, Gaussian "
             "refill; 40 runs per point, bars: 95% CI of the mean. Left: the first generation "
             "(harvest up to 0.8, the initial hills) is cut off.", ha="center", fontsize=7.5,
             color=F.TEXT2)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
