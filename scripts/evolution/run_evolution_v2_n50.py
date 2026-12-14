"""evolution_v2 short check at N = 50 (10 generations).

Paul (2026-12-08): check that the effect seen at N = 80 under the
``prestige_visibility`` fitness weight (population mean curiosity crosses
0.3 within about 4-5 generations and stays below) still holds, roughly, at
N = 50; 10 generations suffice.

World: ``run_evolution_v2.params_for`` unchanged (N = 50 on the 20 x 20 grid,
g = 50 / 80 so a career stays 80 steps), H = 800 steps (10 generations),
40 seeds.  Arms: ``evo_pvis_n50`` and its non-evolving reference
``mixed_pvis_n50``; ``evo_vis_n50`` and ``evo_pxv_n50`` for comparison.

Outputs under ``data/evolution_v2/n50_short/`` with the v2 layout.  The
per-run summary windows of ``run_evolution_v2.run_one`` assume 4000 steps;
use the trajectories (``*_traj.csv``), as ``analyse_evolution_v2_n50.py`` does.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
for _p in (REPO, SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import warnings  # noqa: E402

warnings.filterwarnings("ignore")

from joblib import Parallel, delayed  # noqa: E402

import run_evolution_v1 as V1  # noqa: E402
import run_evolution_v2 as V2  # noqa: E402  read-only reuse

OUT = REPO / "data" / "evolution_v2" / "n50_short"
CELLS_DIR = OUT / "cells"
STATE_DIR = OUT / "state"
N = 50
STEPS = 10 * V2.GENERATION_STEPS  # 800 steps = 10 generations
SEEDS = list(range(40))


def arm_list() -> list[dict]:
    return [
        V2._arm("evo_pvis_n50", N, "pvis", True, "uniform"),
        V2._arm("mixed_pvis_n50", N, "pvis", False, "uniform"),
        V2._arm("evo_vis_n50", N, "vis", True, "uniform"),
        V2._arm("evo_pxv_n50", N, "pxv", True, "uniform"),
    ]


def run_one(arm: dict, seed: int):
    return V2.run_one(arm, seed, STEPS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=10)
    args = ap.parse_args()
    for d in (OUT, CELLS_DIR, STATE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "run_log.txt"

    def log(msg):
        line = f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")

    arms = arm_list()
    (OUT / "design.json").write_text(json.dumps({
        "schema": "evolution_v2_n50_short",
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "arms": arms, "seeds": len(SEEDS), "steps": STEPS, "n_agents": N,
        "agent_generation_time": N / V1.FIXED["tau_max"],
        "world": "run_evolution_v2.params_for",
        "source_sha256_16": {p.name: V1._sha(p) for p in (
            SCRIPT_DIR / "run_evolution_v2_n50.py", SCRIPT_DIR / "run_evolution_v2.py",
            SCRIPT_DIR / "evolution_model.py", REPO / "sciencemodels" / "model.py",
            REPO / "sciencemodels" / "agents.py")},
        "n_jobs": args.n_jobs,
    }, indent=1, default=str))
    t0 = time.time()
    log(f"start: arms={len(arms)} seeds={len(SEEDS)} steps={STEPS} n_jobs={args.n_jobs}")
    for arm in arms:
        tag = arm["arm"]
        state_path = STATE_DIR / f"{tag}.json"
        if state_path.is_file() and json.loads(state_path.read_text()).get("status") == "ok":
            log(f"SKIP {tag}")
            continue
        t1 = time.time()
        results = Parallel(n_jobs=args.n_jobs, return_as="list")(
            delayed(run_one)(arm, s) for s in SEEDS
        )
        summaries, trajs, births, errors = [], [], [], {}
        for seed, (status, payload) in zip(SEEDS, results):
            if status == "ok":
                summaries.append(payload[0])
                trajs.extend(payload[1])
                births.extend(payload[2])
            else:
                errors[str(seed)] = str(payload)[-2000:]
        status = "ok" if len(summaries) == len(SEEDS) else ("partial" if summaries else "crashed")
        if summaries:
            V1._write_csv(CELLS_DIR / f"{tag}_summary.csv", summaries)
            V1._write_csv(CELLS_DIR / f"{tag}_traj.csv", trajs)
            if births:
                V1._write_csv(CELLS_DIR / f"{tag}_births.csv", births)
        entry = {"arm": tag, "status": status, "seeds_ok": len(summaries), "errors": errors,
                 "wall_s": round(time.time() - t1, 1)}
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(entry, indent=1))
        tmp.replace(state_path)
        log(f"ARM {tag} -> {status} seeds_ok={len(summaries)}/{len(SEEDS)} wall={entry['wall_s']}s")
    log(f"DONE wall={time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
