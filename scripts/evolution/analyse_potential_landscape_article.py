"""Potential-landscape refilling against the Gaussian refill, article arms
(``ADR-0005`` mode 5; ``IE-0009``, where it was called new_peak).

Reads the stored runs only:
- ``data/article_figures/runs`` (Gaussian refill, hills);
- ``data/article_figures_potential_landscape/runs`` (potential-landscape refilling, hills;
  ``data/article_figures_newpeak`` until the 2026-12-14 rename).

Same world, arms and seeds in both. For every arm in both folders, a mean
over 40 runs of:
- the harvest per generation over the 500 steps, in the first 80 and in the
  last 80 steps;
- mean curiosity in the last 80 steps;
- the share of researchers on the most crowded tile;
- the number of occupied tiles.

The two refills are also compared on:
- the selection gap: lottery minus ``pvis_van`` harvest over the last 80
  steps, paired by seed, with a 95% interval over seeds;
- the diversity gap: the heterogeneous population against the homogeneous
  ones.

For the potential-landscape runs, it also reports how many potentials were drawn and
when.

Output: ``data/article_figures_potential_landscape/analysis/comparison.json``
(results keyed ``gaussian`` and ``potential_landscape``).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DIRS = {"gaussian": REPO / "data" / "article_figures" / "runs",
        "potential_landscape": REPO / "data" / "article_figures_potential_landscape" / "runs"}
OUT = REPO / "data" / "article_figures_potential_landscape" / "analysis" / "comparison.json"
GEN, RECORD, STEPS, N = 80, 10, 500, 50
ARMS = [f"homog_c{k:02d}" for k in range(11)] + ["hetero", "lottery", "pvis_van"]


def load(refill: str, arm: str) -> dict[int, dict]:
    out = {}
    for p in sorted((DIRS[refill] / arm).glob("seed_*.json")):
        d = json.loads(p.read_text())
        out[d["seed"]] = d
    return out


def ci(x: np.ndarray) -> list[float]:
    m = float(np.mean(x))
    h = float(1.96 * np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
    return [round(m, 4), round(h, 4)]


def per_run(d: dict) -> dict:
    t = d["traj"]
    fw = np.asarray(t["flow_window"], float)
    out = {
        "harvest_per_gen_500": t["cumulative_flow"][-1] / (STEPS / GEN),
        "harvest_first_80": float(fw[:GEN // RECORD].sum()),
        "harvest_last_80": float(fw[-(GEN // RECORD):].sum()),
        "mean_c_last_80": float(np.mean(t["mean_c"][-(GEN // RECORD):])),
        "largest_pile_share_last_80": float(np.mean(t["largest_cluster"][-(GEN // RECORD):])) / N,
        "occupied_tiles_last_80": float(np.mean(t["occupied_tiles"][-(GEN // RECORD):])),
    }
    if "potential_switches" in d:
        sw = d["potential_switches"]
        out["new_potentials"] = len(sw) - 1
        out["switch_steps"] = [s[0] for s in sw[1:]]
    return out


def main() -> int:
    res: dict = {"arms": {}, "notes": {
        "harvest": "share of the knowledge stock (1, conserved); per generation = per 80 steps",
        "intervals": "[mean, 95% CI half-width] over runs",
        "new_potentials": "potentials drawn after the first one, in 500 steps"}}
    rows: dict = {}
    for arm in ARMS:
        res["arms"][arm] = {}
        for refill in DIRS:
            runs = load(refill, arm)
            if not runs:
                continue
            pr = {s: per_run(d) for s, d in runs.items()}
            rows[(refill, arm)] = pr
            keys = [k for k in next(iter(pr.values())) if k != "switch_steps"]
            entry = {"runs": len(pr), **{k: ci(np.array([v[k] for v in pr.values()], float)) for k in keys}}
            if refill == "potential_landscape":
                steps = [v["switch_steps"] for v in pr.values()]
                for i in range(max(len(s) for s in steps)):
                    at = [s[i] for s in steps if len(s) > i]
                    entry[f"potential_{i + 2}_drawn"] = {
                        "runs": len(at), "mean_step": round(float(np.mean(at)), 1),
                        "min_step": int(min(at)), "max_step": int(max(at))}
            res["arms"][arm][refill] = entry
    # selection gap, paired by seed
    res["selection_gap_last_80"] = {}
    for refill in DIRS:
        lot, sel = rows.get((refill, "lottery")), rows.get((refill, "pvis_van"))
        if not lot or not sel:
            continue
        seeds = sorted(set(lot) & set(sel))
        diff = np.array([lot[s]["harvest_last_80"] - sel[s]["harvest_last_80"] for s in seeds])
        rel = np.array([1 - sel[s]["harvest_last_80"] / lot[s]["harvest_last_80"] for s in seeds])
        res["selection_gap_last_80"][refill] = {
            "runs": len(seeds), "lottery_minus_selection": ci(diff),
            "relative_loss_of_selection": ci(rel)}
    # diversity: heterogeneous against the homogeneous curve (whole run)
    res["diversity_500_steps"] = {}
    for refill in DIRS:
        homog = {a: np.mean([v["harvest_per_gen_500"] for v in rows[(refill, a)].values()])
                 for a in ARMS[:11] if (refill, a) in rows}
        het = rows.get((refill, "hetero"))
        if not homog or not het:
            continue
        best = max(homog.values())
        plateau_c = min(int(a[-2:]) / 10 for a, v in homog.items() if v >= 0.95 * best)
        res["diversity_500_steps"][refill] = {
            "hetero": round(float(np.mean([v["harvest_per_gen_500"] for v in het.values()])), 4),
            "homog_c05": round(float(homog["homog_c05"]), 4),
            "best_homog": round(float(best), 4),
            "lowest_c_within_5pct_of_best": plateau_c}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
