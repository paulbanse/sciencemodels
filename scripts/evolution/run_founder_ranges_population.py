"""Researcher-level records of the founder-range runs (``run_founder_ranges.py``).

Paul (2026-12-10): what curiosity diversity does the 0-0.3 population have,
and why is there so little crowding?  The sweep stored population averages
only; this re-runs arms of the sweep (default ``pvis_low`` and
``lottery_low``; seeds 0-39, 800 steps, same parameters) and records every
researcher every 10 steps with the columns of ``run_article_population.py``:

    step, agent_id, curiosity, x, y, pile (researchers on the same tile,
    itself included), age, prestige, prestige_vanishing, prestige_visibility,
    visibility, tile_knowledge, prestige_visibility_vanishing (NaN here)

plus the births log.  The recorder only reads the model; each run's
trajectory is compared with the stored sweep run (``matches_sweep`` in the
metadata).

Files under ``data/article_founder_ranges/population/<arm>/``:
``seed_XX_agents.csv.gz`` (written last: a run is complete when it exists)
and ``seed_XX_extra.npz`` (``births`` columns step, c_sup, pop_mean_c, c_new,
sup_draw_prob; ``meta`` JSON string).

Stop at any time, finished runs are kept:

    python scripts/evolution/run_founder_ranges_population.py --stop

Launching again skips finished runs.  nice 19, 12 cores by default.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import sys
import time
import traceback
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

import run_article_figures as A  # noqa: E402  read-only reuse
import run_article_population as P  # noqa: E402  read-only reuse
import run_founder_ranges as FR  # noqa: E402  read-only reuse
from evolution_model import EvolutionModel  # noqa: E402

OUT = FR.OUT / "population"
PID_FILE = OUT / "driver.pid"
SCRIPT = "run_founder_ranges_population.py"
DEFAULT_ARMS = ("pvis_low", "lottery_low")


def paths(arm: str, seed: int) -> tuple[Path, Path]:
    d = OUT / arm
    return d / f"seed_{seed:02d}_agents.csv.gz", d / f"seed_{seed:02d}_extra.npz"


def run_one(arm: dict, seed: int):
    agents_path, extra_path = paths(arm["arm"], seed)
    if agents_path.is_file():
        return "skip", arm["arm"], seed, None
    try:
        t0 = time.time()
        model = EvolutionModel(**FR.params_for(arm, seed, FR.STEPS))
        rows: list = []
        P.snapshot(model, rows)
        for _ in range(FR.STEPS):
            model.step(True)
            if model.steps % P.EVERY == 0:
                P.snapshot(model, rows)
        sweep = FR.run_path(arm["arm"], seed)
        matches = None
        if sweep.is_file():
            ref = json.loads(sweep.read_text())["traj"]
            matches = all([float(r[k]) for r in model.trajectory] == [float(v) for v in ref[k]]
                          for k in A.TRAJ_KEYS)
        meta = {"arm": arm["arm"], "seed": seed, "steps": FR.STEPS, "every": P.EVERY,
                "founder_range": arm["founder_range"], "matches_sweep": matches,
                "wall_s": round(time.time() - t0, 1)}
        births = np.array([b[:5] for b in model.births], dtype=np.float64).reshape(-1, 5)
        agents_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = extra_path.with_name(extra_path.name + ".tmp.npz")
        np.savez_compressed(tmp, births=births, meta=np.array(json.dumps(meta)))
        os.replace(tmp, extra_path)
        buf = io.StringIO()
        buf.write(",".join(P.COLUMNS) + "\n")
        for r in rows:
            buf.write(",".join(repr(v) for v in r) + "\n")
        tmp = agents_path.with_name(agents_path.name + ".tmp")
        with gzip.open(tmp, "wt") as fh:
            fh.write(buf.getvalue())
        os.replace(tmp, agents_path)
        return "ok", arm["arm"], seed, matches
    except Exception:  # noqa: BLE001
        return "fail", arm["arm"], seed, traceback.format_exc()[-2000:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop", action="store_true")
    ap.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--cpus", type=int, default=12)
    args = ap.parse_args()
    if args.stop:
        return A.stop_drivers([PID_FILE], SCRIPT)
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "run_log.txt"

    def log(msg):
        line = f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")

    other = A._driver_alive(PID_FILE, SCRIPT)
    if other is not None and other != os.getpid():
        log(f"REFUSED: driver {other} is already running")
        return 1
    os.nice(19 - os.nice(0))
    cpus = sorted(os.sched_getaffinity(0))[: max(1, args.cpus)]
    os.sched_setaffinity(0, cpus)
    arms_by_name = {a["arm"]: a for a in FR.arm_list()}
    unknown = [a for a in args.arms if a not in arms_by_name]
    if unknown:
        log(f"REFUSED: unknown arms {unknown}")
        return 1
    arms = [arms_by_name[a] for a in args.arms]
    PID_FILE.write_text(str(os.getpid()))
    for tmp in OUT.glob("*/*.tmp*"):
        tmp.unlink()  # runs cut short by a stop
    tasks = [(a, s) for s in FR.SEEDS for a in arms if not paths(a["arm"], s)[0].is_file()]
    log(f"start: arms={args.arms}, {len(tasks)} runs to record, cores={cpus[0]}-{cpus[-1]}, "
        f"nice={os.nice(0)}")
    t0, done, failed, mismatched = time.time(), 0, 0, 0
    try:
        for status, name, seed, info in Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
                delayed(run_one)(a, s) for a, s in tasks):
            if status == "fail":
                failed += 1
                log(f"FAIL {name} seed {seed}: {info}")
            elif status == "ok":
                done += 1
                if info is not True:
                    mismatched += 1
                    log(f"MISMATCH {name} seed {seed}: matches_sweep={info}")
        log(f"DONE recorded={done} failed={failed} not_matching_sweep={mismatched} "
            f"wall={time.time() - t0:.0f}s")
    finally:
        if A._driver_alive(PID_FILE, SCRIPT) == os.getpid():
            PID_FILE.unlink(missing_ok=True)
    return 0 if failed == 0 and mismatched == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
