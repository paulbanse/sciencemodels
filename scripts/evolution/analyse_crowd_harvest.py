"""How does a crowded population still harvest well?  Per-harvest trace.

Paul (2026-12-10): with 95% of the researchers on the most crowded tile or
next to it (0-0.3 founder runs under selection), how is the harvest still
quite good?

Re-runs seeds 0-11 of ``pvis_low`` (``run_founder_ranges.py``, 800 steps,
window steps 721-800) and of the homogeneous ``homog_c01`` (every researcher
at c = 0.1, ``run_article_figures.py``, 500 steps, window steps 421-500), and
logs every harvest: step, tile, knowledge on the tile just before.  The model
is only read (the trace wraps ``model.farm`` and calls it unchanged); each
run's trajectory is compared with the stored run.

Per step, the crowd's tile is the tile with the most harvests in that step.
Measures over the window:

- harvest per step and per generation (x 80), share taken on the crowd's
  tile, on its 8 neighbours, elsewhere;
- dwell: how many consecutive steps the crowd stays on the same tile;
- knowledge on the crowd's tile at its first harvest of the step, relative
  to the mean tile (1/400 of the stock), on the steps the crowd has just
  moved and on the steps it stayed;
- harvest per researcher-step on the crowd's tile and elsewhere.

Writes ``data/article_founder_ranges/analysis/crowd_harvest.json``.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
for _p in (REPO, SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import warnings  # noqa: E402

warnings.filterwarnings("ignore")

from joblib import Parallel, delayed  # noqa: E402

import run_article_figures as A  # noqa: E402
import run_founder_ranges as FR  # noqa: E402
from evolution_model import EvolutionModel  # noqa: E402

OUT = REPO / "data" / "article_founder_ranges" / "analysis" / "crowd_harvest.json"
SEEDS = list(range(12))
CASES = {
    "pvis_low": dict(steps=FR.STEPS, window=(721, 800)),
    "homog_c01": dict(steps=A.STEPS, window=(421, 500)),
}
GRID_N, TILES, HARVEST = 20, 400, 0.02


def _arm(case: str) -> dict:
    arms = FR.arm_list() if case == "pvis_low" else A.arm_list()
    return next(a for a in arms if a["arm"] == case)


def chebyshev(a, b) -> int:
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(min(dx, GRID_N - dx), min(dy, GRID_N - dy))


def trace(case: str, seed: int) -> dict:
    cfg, arm = CASES[case], _arm(case)
    params = (FR.params_for(arm, seed, cfg["steps"]) if case == "pvis_low"
              else A.params_for(arm, seed, cfg["steps"]))
    model = EvolutionModel(**params)
    calls: list[tuple[int, tuple[int, int], float]] = []
    original = model.farm

    def farm(pos, agent=None):
        calls.append((int(model.steps), tuple(int(v) for v in pos),
                      float(model.grid.properties["knowledge"].data[pos])))
        original(pos, agent)

    model.farm = farm
    for _ in range(cfg["steps"]):
        model.step(True)
    ref_path = FR.run_path(case, seed) if case == "pvis_low" else A.run_path(case, seed)
    ref = json.loads(ref_path.read_text())["traj"]
    matches = all([float(r[k]) for r in model.trajectory] == [float(v) for v in ref[k]]
                  for k in A.TRAJ_KEYS)

    by_step: dict[int, list] = defaultdict(list)
    for step, pos, before in calls:
        if cfg["window"][0] <= step <= cfg["window"][1]:
            by_step[step].append((pos, before))
    mean_tile = 1.0 / TILES
    rows, prev_tile, dwell, dwells = [], None, 0, []
    for step in sorted(by_step):
        hs = by_step[step]
        counts = Counter(p for p, _ in hs)
        crowd_tile, crowd_n = counts.most_common(1)[0]
        first_k = next(b for p, b in hs if p == crowd_tile)
        h_main = sum(b * HARVEST for p, b in hs if p == crowd_tile)
        h_next = sum(b * HARVEST for p, b in hs if chebyshev(p, crowd_tile) == 1)
        h_all = sum(b * HARVEST for _p, b in hs)
        n_else = sum(1 for p, _ in hs if p != crowd_tile)
        moved = crowd_tile != prev_tile
        if prev_tile is not None:
            if moved:
                dwells.append(dwell)
                dwell = 1
            else:
                dwell += 1
        else:
            dwell = 1
        prev_tile = crowd_tile
        rows.append(dict(h_all=h_all, h_main=h_main, h_next=h_next, crowd_n=crowd_n,
                         n=len(hs), n_else=n_else, moved=moved,
                         first_k_rel=first_k / mean_tile,
                         per_main=h_main / crowd_n,
                         per_else=(h_all - h_main) / n_else if n_else else np.nan))
    rows = rows[1:]  # the first step of the window has no previous crowd tile
    get = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    moved = get("moved").astype(bool)
    return {
        "case": case, "seed": seed, "matches_stored_run": matches,
        "harvest_per_generation": float(get("h_all").mean() * 80),
        "share_main": float(get("h_main").sum() / get("h_all").sum()),
        "share_next": float(get("h_next").sum() / get("h_all").sum()),
        "crowd_size": float(get("crowd_n").mean()),
        "share_steps_crowd_moved": float(moved.mean()),
        "dwell_mean_steps": float(np.mean(dwells)) if dwells else float("nan"),
        "first_k_rel_after_move": float(np.mean(get("first_k_rel")[moved])) if moved.any() else None,
        "first_k_rel_when_stayed": (float(np.mean(get("first_k_rel")[~moved]))
                                    if (~moved).any() else None),
        "per_researcher_main": float(get("per_main").mean()),
        "per_researcher_else": float(np.nanmean(get("per_else"))),
    }


def main() -> None:
    import os
    os.nice(19 - os.nice(0))
    tasks = [(c, s) for c in CASES for s in SEEDS]
    res = Parallel(n_jobs=12)(delayed(trace)(c, s) for c, s in tasks)
    out = {"written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "seeds": SEEDS, "cases": {}}
    for case in CASES:
        rr = [r for r in res if r["case"] == case]
        keys = [k for k in rr[0] if k not in ("case", "seed", "matches_stored_run")]
        out["cases"][case] = {
            "window_steps": list(CASES[case]["window"]),
            "all_match_stored_runs": all(r["matches_stored_run"] for r in rr),
            **{k: float(np.nanmean([np.nan if r[k] is None else r[k] for r in rr])) for k in keys},
            "per_seed": rr,
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    for case, d in out["cases"].items():
        print(f"== {case}  (match stored runs: {d['all_match_stored_runs']})")
        for k, v in d.items():
            if k not in ("per_seed", "window_steps", "all_match_stored_runs"):
                print(f"   {k:28s} {v:.4g}")


if __name__ == "__main__":
    main()
