"""evolution_v2 basin test -- is there a second, curious state under pvis?

Paul (2026-12-08) asked to run the test proposed after the N = 20 spread
analysis (``analyse_evolution_v2_spread.py``): under the ``prestige_visibility``
fitness weight (``pvis``) 2 of 40 runs stayed curious for 50 generations and
the selection differential flattened to zero in curious populations, which
hints at a second (curious) state.  Here every population starts curious.

World: the ``evolution_v2`` N = 20 world unchanged (``params_for`` reused
from ``run_evolution_v2``), except the founders' curiosity, drawn from
U(0.7, 1.0) instead of U(0, 1) (the same single ``rng.uniform`` draw per
founder).  Mutation SD 0.1, 40 seeds, H = 4000 steps (50 generations).

Arms:
- ``basin_pvis_hi``  supervisor drawn on the prestige_visibility stock.
- ``basin_pxv_hi``   prestige x visibility (the v1 rule): the one-attractor
                     comparison.
- ``basin_drift_hi`` uniform supervisor: how long a curious population stays
                     curious under mutation and drift alone.

Reading, fixed before the run.  A population "stays curious" if its mean
curiosity over generations 41-50 is above 0.5.
- Second (curious) state: pvis_hi stays curious clearly more often than
  drift_hi (selection actively holds curious populations up), and pxv_hi
  falls.
- Neutral plateau: pvis_hi about as often as drift_hi, both above pxv_hi
  (curious populations are not pushed down, but not held up either).
- No second state: pvis_hi falls like pxv_hi.

Outputs under ``data/evolution_v2/basin/`` with the v2 layout.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
for _p in (REPO, SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from joblib import Parallel, delayed  # noqa: E402

import run_evolution_v1 as V1  # noqa: E402
import run_evolution_v2 as V2  # noqa: E402  read-only reuse
from evolution_model import EvolutionModel  # noqa: E402

OUT = REPO / "data" / "evolution_v2" / "basin"
CELLS_DIR = OUT / "cells"
STATE_DIR = OUT / "state"
PROBE_DIR = OUT / "probe"
SEEDS = list(range(40))
FOUNDER_RANGE = (0.7, 1.0)


def founders_curious(_mu, rng, _params):
    """Founders' curiosity ~ U(0.7, 1.0): one draw, like ``landscapes.uniform``."""
    return rng.uniform(*FOUNDER_RANGE)


def arm_list() -> list[dict]:
    return [
        V2._arm("basin_pvis_hi", 20, "pvis", True, "uniform"),
        V2._arm("basin_pxv_hi", 20, "pxv", True, "uniform"),
        V2._arm("basin_drift_hi", 20, "uniform", True, "uniform", supervisor_rule="uniform"),
    ]


def curious_params(original, arm: dict, seed: int, steps: int) -> dict:
    """The v2 parameters with the founders' curiosity draw replaced."""
    p = original(arm, seed, steps)
    p["agent_generation_function"] = founders_curious
    return p


def run_one(arm: dict, seed: int, steps: int = V2.STEPS):
    """``V2.run_one`` with the founders swapped.

    ``V2.run_one`` looks ``params_for`` up in its module at call time.  The
    swap is applied inside this call (not at import) because joblib workers
    receive this function by value and never run this script's top level;
    it is undone afterwards.
    """
    original = V2.params_for

    def patched(a, s, st=V2.STEPS):
        return curious_params(original, a, s, st)

    V2.params_for = patched
    try:
        return V2.run_one(arm, seed, steps)
    finally:
        V2.params_for = original


def probe() -> dict:
    out = {}
    arm = arm_list()[0]
    p = curious_params(V2.params_for, arm, 0, 10)
    ref = V2.params_for(arm, 0, 10)
    diff = sorted(k for k in set(p) | set(ref) if p.get(k) is not ref.get(k) and p.get(k) != ref.get(k))
    assert diff == ["agent_generation_function"], diff
    model = EvolutionModel(**p)
    cs = np.array([a.curiosity for a in model._scientists])
    assert cs.min() >= FOUNDER_RANGE[0] and cs.max() <= FOUNDER_RANGE[1], (cs.min(), cs.max())
    out["param_diff"] = diff
    out["founders_c_min_max"] = [float(cs.min()), float(cs.max())]
    # the swap must also hold inside joblib workers
    res = Parallel(n_jobs=2, return_as="list")(delayed(run_one)(arm, s, 10) for s in (0, 1))
    for st, payload in res:
        assert st == "ok", payload
        assert payload[1][0]["q10_c"] >= FOUNDER_RANGE[0] - 0.05, payload[1][0]["q10_c"]
    out["worker_step10_q10_c"] = [r[1][1][0]["q10_c"] for r in res]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=10)
    args = ap.parse_args()
    for d in (OUT, CELLS_DIR, STATE_DIR, PROBE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "run_log.txt"

    def log(msg):
        line = f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")

    if args.probe:
        res = probe()
        log(f"PROBE ok: {res}")
        (PROBE_DIR / "probe_results.json").write_text(json.dumps(res, indent=1))
        return 0

    arms = arm_list()
    design = {
        "schema": "evolution_v2_basin",
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "arms": arms, "seeds": len(SEEDS), "steps": V2.STEPS,
        "founder_curiosity": f"U{FOUNDER_RANGE}", "n_agents": 20,
        "world": "run_evolution_v2.params_for (N = 20) with founders replaced",
        "source_sha256_16": {
            p.name: V1._sha(p) for p in (
                SCRIPT_DIR / "run_evolution_v2_basin.py", SCRIPT_DIR / "run_evolution_v2.py",
                SCRIPT_DIR / "evolution_model.py", SCRIPT_DIR / "run_evolution_v1.py",
                REPO / "sciencemodels" / "model.py", REPO / "sciencemodels" / "agents.py",
            )
        },
        "n_jobs": args.n_jobs,
    }
    (OUT / "design.json").write_text(json.dumps(design, indent=1, default=str))
    t0 = time.time()
    log(f"basin start: arms={len(arms)} seeds={len(SEEDS)} n_jobs={args.n_jobs}")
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
