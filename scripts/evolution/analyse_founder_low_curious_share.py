"""Is the share of curious researchers stable in the 0-0.3 founder-range runs?

Paul (2026-12-10): would you say that the proportion of "curious" researchers
is relatively stable in the 0-0.3 simulation?

Reads the researcher records of ``run_founder_ranges_population.py``
(``data/article_founder_ranges/population/<arm>/``: every researcher every
10 steps, 40 seeds) for ``pvis_low`` and ``lottery_low``.  "Curious" means
curiosity >= 0.3, above the founders' range; >= 0.2 and >= 0.5 are reported
too.  Records of generation g: steps 80(g-1)+10 ... 80g (8 records).

1. Share over time: per run and generation, the mean share over the 8
   records; over runs, the mean, 95% CI half-width and SD.
2. Stability inside a run, generations 6-10 (records at steps 410-800, 40
   records):
   - SD of the record-level share over time in each run (median over runs),
     against the SD of a fresh binomial draw of 50 researchers at the run's
     mean share;
   - the run's 10th-90th percentile band over time;
   - lag autocorrelation of the share (10, 40, 80, 160 steps), pooled over
     runs after removing each run's mean;
   - SD over runs of the run means (between runs) against the median SD
     inside runs.
   - share of the 40 records with no curious researcher at all.
3. Persistence of run differences: correlation over runs between the mean
   share in generations 6-7 and in generations 9-10.
4. Where curious researchers come from (births, generations 6-10): share of
   newborns that are curious; of these, share whose supervisor was curious;
   share of supervisors that are curious against the population share at the
   birth (last record at or before the birth step).
5. Turnover: of the curious researchers present at step 400, share still in
   the population 40 steps (half a generation) and 80 steps later.  Careers
   last 80 steps, so the second is 0 by construction: a check that the
   curious share is rebuilt by births every generation.

Writes ``data/article_founder_ranges/analysis/curious_share.json`` and the
figure ``data/article_founder_ranges/figures/curious_share_low.{pdf,png}``.
"""
from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import plot_article_figures as F  # noqa: E402  style

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "data" / "article_founder_ranges"
POP = BASE / "population"
OUT_JSON = BASE / "analysis" / "curious_share.json"
FIG = BASE / "figures" / "curious_share_low"
ARMS = ("pvis_low", "lottery_low")
LABELS = {"pvis_low": "Selection (supervisor drawn by prestige-visibility)",
          "lottery_low": "Lottery (supervisor drawn at random)"}
THRESHOLDS = (0.2, 0.3, 0.5)
CURIOUS = 0.3
GEN, RECORD, STEPS, N = 80, 10, 800, 50
SETTLED = (6, 10)  # generations
LAGS = (10, 40, 80, 160)  # steps
EXAMPLE_SEEDS = (0, 1, 2)


def read_arm(arm: str) -> dict:
    """Per seed: record steps, curiosity and agent ids per record, births."""
    runs = {}
    for path in sorted((POP / arm).glob("seed_*_agents.csv.gz")):
        seed = int(path.name[5:7])
        with gzip.open(path, "rt") as fh:
            header = fh.readline().strip().split(",")
            data = np.loadtxt(fh, delimiter=",", usecols=[header.index(k) for k in
                                                          ("step", "agent_id", "curiosity")])
        step, aid, c = data.T
        steps = np.unique(step).astype(int)
        extra = np.load(path.with_name(f"seed_{seed:02d}_extra.npz"), allow_pickle=True)
        runs[seed] = {"steps": steps,
                      "c": [c[step == s] for s in steps],
                      "ids": [aid[step == s].astype(int) for s in steps],
                      "births": extra["births"]}  # step, c_sup, pop_mean_c, c_new, p
    return runs


def gen_slice(g: int) -> slice:
    return slice(GEN // RECORD * (g - 1) + 1, GEN // RECORD * g + 1)


def mean_ci_sd(v) -> dict:
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "ci95": float(1.96 * v.std(ddof=1) / np.sqrt(v.size)),
            "sd_over_runs": float(v.std(ddof=1))}


def autocorr(mat: np.ndarray, lag_records: int) -> float:
    """Pooled lag autocorrelation; each run's mean removed first."""
    x = mat - mat.mean(axis=1, keepdims=True)
    num = (x[:, :-lag_records] * x[:, lag_records:]).sum()
    return float(num / (x ** 2).sum())


def analyse(runs: dict) -> tuple[dict, np.ndarray]:
    seeds = sorted(runs)
    share = {th: np.array([[np.mean(c >= th) for c in runs[s]["c"]] for s in seeds])
             for th in THRESHOLDS}
    mean_c = np.array([[c.mean() for c in runs[s]["c"]] for s in seeds])
    res = {"seeds": len(seeds), "by_generation": {}}
    for g in range(1, STEPS // GEN + 1):
        sl = gen_slice(g)
        res["by_generation"][g] = {
            **{f"share_c_ge_{th:g}": mean_ci_sd(share[th][:, sl].mean(1)) for th in THRESHOLDS},
            "mean_c": mean_ci_sd(mean_c[:, sl].mean(1))}

    lo = GEN // RECORD * (SETTLED[0] - 1) + 1
    win = share[CURIOUS][:, lo:]
    run_mean = win.mean(1)
    within_sd = win.std(axis=1, ddof=1)
    binom_sd = np.sqrt(run_mean * (1 - run_mean) / N)
    p10, p90 = np.percentile(win, [10, 90], axis=1)
    early = share[CURIOUS][:, gen_slice(6).start:gen_slice(7).stop].mean(1)
    late = share[CURIOUS][:, gen_slice(9).start:gen_slice(10).stop].mean(1)
    res["settled"] = {
        "generations": list(SETTLED), "records_per_run": int(win.shape[1]),
        "threshold": CURIOUS,
        "run_mean_share": {"mean": float(run_mean.mean()), "sd_over_runs": float(run_mean.std(ddof=1)),
                           "min": float(run_mean.min()), "max": float(run_mean.max()),
                           "p10": float(np.percentile(run_mean, 10)),
                           "p90": float(np.percentile(run_mean, 90))},
        "within_run_sd": {"median": float(np.median(within_sd)), "mean": float(within_sd.mean())},
        "binomial_sd_at_run_mean": {"median": float(np.median(binom_sd))},
        "within_run_p10_p90_width": {"median": float(np.median(p90 - p10))},
        "within_run_min_max": {"median_min": float(np.median(win.min(1))),
                               "median_max": float(np.median(win.max(1)))},
        "share_records_with_no_curious": float(np.mean(win == 0)),
        "runs_with_a_record_without_curious": float(np.mean((win == 0).any(1))),
        "autocorrelation": {f"lag_{lag}": autocorr(win, lag // RECORD) for lag in LAGS},
        "corr_runs_gen6_7_vs_gen9_10": float(np.corrcoef(early, late)[0, 1]),
    }

    # births in the settled window
    b_new, b_sup, b_sup_pop = [], [], []
    for s in seeds:
        r = runs[s]
        b = r["births"]
        keep = b[:, 0] > GEN * (SETTLED[0] - 1)
        for step, c_sup, _, c_new, _ in b[keep]:
            k = np.searchsorted(r["steps"], step, side="right") - 1
            b_new.append(c_new >= CURIOUS)
            b_sup.append(c_sup >= CURIOUS)
            b_sup_pop.append(np.mean(r["c"][k] >= CURIOUS))
    b_new, b_sup, b_sup_pop = map(np.asarray, (b_new, b_sup, b_sup_pop))
    res["births_settled"] = {
        "births": int(b_new.size),
        "share_newborns_curious": float(b_new.mean()),
        "share_curious_newborns_with_curious_supervisor": float(b_sup[b_new].mean()),
        "share_newborns_with_curious_supervisor": float(b_sup.mean()),
        "population_share_curious_at_births": float(b_sup_pop.mean()),
        "supervisor_ratio": float(b_sup.mean() / b_sup_pop.mean()),
        "share_curious_supervisors_with_curious_newborn": float(b_new[b_sup].mean()),
        "share_noncurious_supervisors_with_curious_newborn": float(b_new[~b_sup].mean()),
    }

    # turnover of the curious present at step 400
    stay = {40: [], 80: []}
    for s in seeds:
        r = runs[s]
        i0 = int(np.flatnonzero(r["steps"] == 400)[0])
        cur = set(r["ids"][i0][r["c"][i0] >= CURIOUS])
        if not cur:
            continue
        for d in stay:
            i1 = int(np.flatnonzero(r["steps"] == 400 + d)[0])
            stay[d].append(len(cur & set(r["ids"][i1])) / len(cur))
    res["curious_at_400_still_present"] = {f"after_{d}_steps": float(np.mean(v))
                                           for d, v in stay.items()}
    return res, share[CURIOUS]


def figure(shares: dict, steps: np.ndarray) -> None:
    t = steps / GEN
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    ax = axes[0]
    for arm, color, ls in (("lottery_low", F.GREY, "--"), ("pvis_low", F.BLUE, "-")):
        m, h = F.mean_ci(shares[arm])
        ax.fill_between(t, m - h, m + h, color=color, alpha=0.18, lw=0)
        ax.plot(t, m, color=color, ls=ls, label=LABELS[arm])
    ax.set_title("Mean over 40 runs (band: 95% CI)", fontsize=9)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False)
    ax = axes[1]
    for k, seed in enumerate(EXAMPLE_SEEDS):
        ax.plot(t, shares["pvis_low"][seed], color=["#1d4f91", "#4a86d4", "#93b9e8"][k], lw=1.2,
                label=f"Run {seed}")
    ax.set_title("Selection: three single runs (records every 10 steps)", fontsize=9)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False, ncol=3)
    for ax in axes:
        ax.set_xlim(0, STEPS / GEN)
        ax.set_xticks(range(0, 11, 2))
        ax.set_ylim(0, 0.8)
        ax.set_xlabel("Generation (40 years)")
    axes[0].set_ylabel("Share of researchers\nwith curiosity >= 0.3")
    fig.text(0.5, -0.04, "Founders' curiosity drawn in 0-0.3. N = 50, hill landscape, Gaussian "
             "refill, mutation SD 0.1.", ha="center", fontsize=7.5, color=F.TEXT2)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out = {"written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "source": str(POP.relative_to(REPO)), "curious": f"curiosity >= {CURIOUS}",
           "arms": {}}
    shares, steps = {}, None
    for arm in ARMS:
        runs = read_arm(arm)
        out["arms"][arm], shares[arm] = analyse(runs)
        steps = runs[min(runs)]["steps"]
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1))
    figure(shares, steps)

    for arm, r in out["arms"].items():
        print(f"\n== {arm} ({r['seeds']} runs)")
        print("gen  c>=0.2          c>=0.3          c>=0.5          mean c   (mean ± SD over runs)")
        for g, d in r["by_generation"].items():
            print(f"{g:3d}  " + "  ".join(f"{d[k]['mean']:.3f}±{d[k]['sd_over_runs']:.3f}"
                                          for k in ("share_c_ge_0.2", "share_c_ge_0.3",
                                                    "share_c_ge_0.5", "mean_c")))
        print(json.dumps({k: r[k] for k in ("settled", "births_settled",
                                            "curious_at_400_still_present")}, indent=1))


if __name__ == "__main__":
    main()
