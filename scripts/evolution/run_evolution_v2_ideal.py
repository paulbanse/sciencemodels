"""Harvest against the ideal-merit benchmark, N = 50, first 10 generations.

Paul (2026-12-08): how large is the loss measured against ideal merit?
The model's ideal-merit metric (``sciencemodels/metrics.py``,
``update_ideal_merit``) compares, every step, the knowledge the scientists
actually harvest with an oracle: the same number of scientists placed
greedily on the richest tiles of the same start-of-step map.  Per step,
``sum_i ideal_Merit_i = actual - ideal``.  The runs so far did not store it,
so this driver re-runs N = 50 for 10 generations and records, per step,

- ``actual``: the harvest computed from the start-of-step map at the
  scientists' positions (sequential depletion on shared tiles, as in the
  metric);
- ``ideal``: ``actual - sum_i ideal_Merit_i``, i.e. the metric's oracle.

The hook wraps the model's ``updateIdealMerit`` on the instance and only
reads state, so the dynamics are unchanged (the probe checks bit-identity of
the curiosity trajectory with ``data/evolution_v2/n50_short``).

Arms (``run_evolution_v2.params_for``, N = 50, ``pvis`` rule, 40 seeds,
800 steps): ``evo_pvis_n50`` (evolving), ``mixed_pvis_n50`` (non-evolving,
c ~ U(0, 1)), ``homog_c10_pvis_n50`` (every scientist fully curious).
Outputs under ``data/evolution_v2/ideal_n50/``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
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

import run_evolution_v1 as V1  # noqa: E402
import run_evolution_v2 as V2  # noqa: E402  read-only reuse
from evolution_model import EvolutionModel  # noqa: E402

OUT = REPO / "data" / "evolution_v2" / "ideal_n50"
CELLS_DIR = OUT / "cells"
STATE_DIR = OUT / "state"
N50_ARCHIVE = REPO / "data" / "evolution_v2" / "n50_short" / "cells"
N = 50
STEPS = 10 * V2.GENERATION_STEPS
SEEDS = list(range(40))
GEN = V2.GENERATION_STEPS


def arm_list() -> list[dict]:
    return [
        V2._arm("evo_pvis_n50", N, "pvis", True, "uniform"),
        V2._arm("mixed_pvis_n50", N, "pvis", False, "uniform"),
        V2._arm("homog_c10_pvis_n50", N, "pvis", False, "fixed", curiosity=1.0),
    ]


def run_one(arm: dict, seed: int, steps: int = STEPS):
    try:
        model = EvolutionModel(**V2.params_for(arm, seed, steps))
        per_step = {}
        original = model.updateIdealMerit

        def recorded():
            prev = model.grid.properties["previous_knowledge"].data
            h = model.harvest
            counts = Counter(a.pos for a in model.agents)
            # k scientists on one tile harvest prev * (1 - (1 - h)^k) in total
            actual = float(sum(prev[pos] * (1.0 - (1.0 - h) ** k) for pos, k in counts.items()))
            original()  # the metric (it also refreshes previous_knowledge)
            gap = float(sum(a.ideal_Merit for a in model.agents))
            per_step[int(model.steps)] = (actual, actual - gap)

        model.updateIdealMerit = recorded  # instance attribute: read-only hook
        flow0 = float(model.cumulative_harvest_flow)
        for _ in range(steps):
            model.step(True)
        rows = []
        mean_c = {r["step"]: r["mean_c"] for r in model.trajectory}
        for g in range(1, steps // GEN + 1):
            idx = range((g - 1) * GEN + 1, g * GEN + 1)
            act = sum(per_step[s][0] for s in idx)
            ide = sum(per_step[s][1] for s in idx)
            rows.append({"arm": arm["arm"], "seed": seed, "gen": g,
                         "actual_per_step": act / GEN, "ideal_per_step": ide / GEN,
                         "actual_over_ideal": act / ide,
                         "mean_c": float(np.mean([mean_c[s] for s in idx if s in mean_c]))})
        check = {"actual_total": sum(v[0] for v in per_step.values()),
                 "flow_total": float(model.cumulative_harvest_flow) - flow0,
                 "mean_c_traj": [r["mean_c"] for r in model.trajectory]}
        return "ok", (rows, check)
    except Exception:  # noqa: BLE001
        import traceback
        return "fail", traceback.format_exc()


def probe() -> dict:
    """Bit-identity with the archived N = 50 run (the hook changes nothing),
    and the recorded actual harvest against the model's own flow counter."""
    arm = arm_list()[0]
    st, (rows, check) = run_one(arm, 0)
    assert st == "ok"
    with open(N50_ARCHIVE / "evo_pvis_n50_traj.csv", newline="") as fh:
        ref = [float(r["mean_c"]) for r in csv.DictReader(fh) if r["seed"] == "0"]
    assert ref == check["mean_c_traj"], "hooked run differs from the archived run"
    rel = abs(check["actual_total"] / check["flow_total"] - 1.0)
    return {"bit_identical_mean_c_records": len(ref),
            "actual_vs_flow_rel_diff": rel,
            "gen1_actual_over_ideal": rows[0]["actual_over_ideal"],
            "gen10_actual_over_ideal": rows[-1]["actual_over_ideal"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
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

    if args.probe:
        res = probe()
        log(f"PROBE ok: {res}")
        (OUT / "probe_results.json").write_text(json.dumps(res, indent=1))
        return 0

    arms = arm_list()
    (OUT / "design.json").write_text(json.dumps({
        "schema": "evolution_v2_ideal_n50",
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "arms": arms, "seeds": len(SEEDS), "steps": STEPS, "n_agents": N,
        "world": "run_evolution_v2.params_for", "metric": "sciencemodels.metrics.update_ideal_merit",
        "source_sha256_16": {p.name: V1._sha(p) for p in (
            SCRIPT_DIR / "run_evolution_v2_ideal.py", SCRIPT_DIR / "run_evolution_v2.py",
            SCRIPT_DIR / "evolution_model.py", REPO / "sciencemodels" / "model.py",
            REPO / "sciencemodels" / "metrics.py", REPO / "sciencemodels" / "agents.py")},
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
        rows, checks, errors = [], [], {}
        for seed, (status, payload) in zip(SEEDS, results):
            if status == "ok":
                rows.extend(payload[0])
                checks.append(abs(payload[1]["actual_total"] / payload[1]["flow_total"] - 1.0))
            else:
                errors[str(seed)] = str(payload)[-2000:]
        n_ok = len(SEEDS) - len(errors)
        status = "ok" if not errors else ("partial" if n_ok else "crashed")
        if rows:
            V1._write_csv(CELLS_DIR / f"{tag}_ideal_by_gen.csv", rows)
        entry = {"arm": tag, "status": status, "seeds_ok": n_ok, "errors": errors,
                 "max_actual_vs_flow_rel_diff": max(checks) if checks else None,
                 "wall_s": round(time.time() - t1, 1)}
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(entry, indent=1))
        tmp.replace(state_path)
        log(f"ARM {tag} -> {status} seeds_ok={n_ok}/{len(SEEDS)} wall={entry['wall_s']}s "
            f"max|actual/flow-1|={entry['max_actual_vs_flow_rel_diff']}")
    log(f"DONE wall={time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
