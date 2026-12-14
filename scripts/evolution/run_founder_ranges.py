"""Selection on curiosity from four founding populations, 10 generations.

Paul (2026-12-10): 50 generations of researchers is not realistic; as a first
approximation, run up to 10 generations with founders that are fully
heterogeneous (curiosity ~ U(0, 1)), or drawn in 0-0.3, 0.3-0.7 or 0.7-1.

World: the article figures' world (``run_article_figures``: N = 50,
``mgstd5`` hills, Gaussian refill sigma 5, ADR-0003 clock and ``fixed_span``
careers), 800 steps (10 generations of 80 steps), seeds 0-39.  Newborns
inherit their supervisor's curiosity plus Gaussian mutation (SD 0.1, clipped
to [0, 1]), as in figures 3-5.

Arms, for each founder range ``full`` (0, 1), ``low`` (0, 0.3), ``mid``
(0.3, 0.7), ``high`` (0.7, 1):

- ``pvis_<range>``: supervisor drawn in proportion to the cumulative
  ``prestige_visibility`` stock (arm ``pvis`` of the article figures);
- ``lottery_<range>``: supervisor drawn uniformly (reference without
  selection).

Added arm (Paul, 2026-12-10: does selection favour old and visible
supervisors in the same way with a vanishing stock?):

- ``pvis_van_low``: founders in 0-0.3, supervisor drawn in proportion to the
  ``prestige_visibility`` stock with the ADR-0003 vanishing rule (arm
  ``pvis_van`` of the article figures, 5-year half-life).

Added arms (Paul, 2026-12-11: at what mutation size is diversity too low to
keep the harvest up?):

- ``pvis_low_sdXXX``: as ``pvis_low`` with mutation SD XXX / 1000 (0, 0.02,
  0.05, 0.075, 0.15, 0.2; ``pvis_low`` itself is SD 0.1).

An existing ``design.json`` accepts added arms (recorded under
``arms_added``) as long as the world and every recorded arm are unchanged,
as in ``run_article_figures.py``.

Founders draw their curiosity with one ``rng.uniform(lo, hi)`` call, the same
single draw as ``landscapes.uniform``, so for a given seed the founders of
every range are the same uniforms rescaled to the range, and everything else
(landscape, placement, ages) is identical across ranges.  ``pvis_full`` is
``evo_pvis_n50`` of ``data/evolution_v2/n50_short`` (800 steps, seeds 0-39):
``--probe`` re-runs its seed 0 and checks the record against the archive, and
checks the rescaling of the founders; if both hold, the archive is imported
(trajectory and births) instead of re-running it.

Outputs under ``data/article_founder_ranges/``: ``runs/<arm>/seed_XX.json``
(trajectory every 10 steps and every birth: step, supervisor's curiosity,
population mean, newborn's curiosity, supervisor's draw probability),
``design.json``, ``probe.json``, ``run_log.txt``, ``driver.pid``.

Stopping and resuming as in ``run_article_figures.py``: each run is written
to its own file when it ends, ``--stop`` stops the driver and its workers,
launching again skips finished runs.  nice 19, ``--cpus`` cores (default 12).
"""
from __future__ import annotations

import argparse
import csv
import functools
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
import run_evolution_v1 as V1  # noqa: E402
import run_evolution_v2 as V2  # noqa: E402
from evolution_model import EvolutionModel  # noqa: E402
from sciencemodels import landscapes as L  # noqa: E402

OUT = REPO / "data" / "article_founder_ranges"
PID_FILE = OUT / "driver.pid"
SCRIPT = "run_founder_ranges.py"
N = A.N
STEPS = 800
SEEDS = list(range(40))
RANGES = {"full": (0.0, 1.0), "low": (0.0, 0.3), "mid": (0.3, 0.7), "high": (0.7, 1.0)}
MUTATION_SDS = (0.0, 0.02, 0.05, 0.075, 0.15, 0.2)
ARCHIVE = REPO / "data" / "evolution_v2" / "n50_short" / "cells"
ARCHIVE_ARM = "evo_pvis_n50"
BIRTH_KEYS = ("step", "c_sup", "pop_mean_c", "c_new", "sup_draw_prob")
INT_KEYS = ("step", "n_agents", "largest_cluster", "occupied_tiles")


def arm_list() -> list[dict]:
    arms = []
    for name, rng in RANGES.items():
        arms.append(dict(V2._arm(f"pvis_{name}", N, "pvis", True, "uniform"),
                         founder_range=list(rng)))
        arms.append(dict(V2._arm(f"lottery_{name}", N, "uniform", True, "uniform",
                                 supervisor_rule="uniform"), founder_range=list(rng)))
    # Paul, 2026-12-10: the vanishing stock with 0-0.3 founders (article arm pvis_van).
    arms.append(dict(V2._arm("pvis_van_low", N, "pvis_van", True, "uniform",
                             supervisor_rule="prestige", stock="prestige_visibility_vanishing"),
                     founder_range=list(RANGES["low"])))
    # Paul, 2026-12-11: mutation size, 0-0.3 founders, cumulative stock.
    for sd in MUTATION_SDS:
        arms.append(dict(V2._arm(f"pvis_low_sd{round(sd * 1000):03d}", N, "pvis", True, "uniform"),
                         founder_range=list(RANGES["low"]), mutation_sd=sd))
    return arms


def founders_in_range(lo: float, hi: float, _mu, rng, _params) -> float:
    """Founder curiosity ~ U(lo, hi): one draw, like ``landscapes.uniform``."""
    return rng.uniform(lo, hi)


def params_for(arm: dict, seed: int, steps: int = STEPS) -> dict:
    p = A.params_for(arm, seed, steps)
    lo, hi = arm["founder_range"]
    if (lo, hi) != (0.0, 1.0):
        p["agent_generation_function"] = functools.partial(founders_in_range, lo, hi)
    else:
        assert p["agent_generation_function"] is L.uniform
    return p


def run_path(arm_name: str, seed: int) -> Path:
    return OUT / "runs" / arm_name / f"seed_{seed:02d}.json"


def founder_curiosity(model) -> dict[int, float]:
    """Curiosity of the founders still present, by id.

    The model's first newborn arrives during construction (step 0) and
    replaces the oldest founder; newborns carry ``is_newcomer``.
    """
    return {a.unique_id: float(a.curiosity) for a in model._scientists if not a.is_newcomer}


def founders_of(arm: dict, seed: int) -> dict[int, float]:
    return founder_curiosity(EvolutionModel(**params_for(arm, seed, 1)))


def simulate(arm: dict, seed: int, steps: int = STEPS) -> dict:
    model = EvolutionModel(**params_for(arm, seed, steps))
    founders = list(founder_curiosity(model).values())
    for _ in range(steps):
        model.step(True)
    births = np.array(model.births, dtype=float).reshape(-1, len(BIRTH_KEYS))
    return {
        "arm": arm["arm"], "seed": seed, "steps": steps, "source": "run",
        "founder_range": arm["founder_range"],
        "founders_c_min_max": [min(founders), max(founders)],
        "n_agents_final": len(model._scientists), "n_births": len(model.births),
        "final_stock": float(np.sum(model.grid.properties["knowledge"].data)),
        "traj": {k: [r[k] for r in model.trajectory] for k in A.TRAJ_KEYS},
        "births": {k: births[:, i].tolist() for i, k in enumerate(BIRTH_KEYS)},
    }


def run_one(arm: dict, seed: int):
    path = run_path(arm["arm"], seed)
    if path.is_file():
        return "skip", arm["arm"], seed, None
    try:
        t0 = time.time()
        out = simulate(arm, seed)
        out["wall_s"] = round(time.time() - t0, 1)
        A._write_atomic(path, out)
        return "ok", arm["arm"], seed, None
    except Exception:  # noqa: BLE001
        return "fail", arm["arm"], seed, traceback.format_exc()[-2000:]


# ------------------------------------------------------------- archive reuse
def _archive(kind: str) -> dict[int, list[dict]]:
    by_seed: dict[int, list[dict]] = {}
    with open(ARCHIVE / f"{ARCHIVE_ARM}_{kind}.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            by_seed.setdefault(int(r["seed"]), []).append(r)
    for rows in by_seed.values():
        rows.sort(key=lambda r: int(r["step"]))  # stable: births keep their order
    return by_seed


def probe() -> dict:
    arms = {a["arm"]: a for a in arm_list()}
    t0 = time.time()
    out = simulate(arms["pvis_full"], 0)
    wall = time.time() - t0
    ref_t, ref_b = _archive("traj")[0], _archive("births")[0]
    traj_mismatch = [k for k in A.TRAJ_KEYS
                     if [float(v) for v in out["traj"][k]] != [float(r[k]) for r in ref_t]]
    births_mismatch = [k for k in BIRTH_KEYS
                       if [float(v) for v in out["births"][k]] != [float(r[k]) for r in ref_b]]
    full = founders_of(arms["pvis_full"], 0)
    rescale_err = {}
    for name, (lo, hi) in RANGES.items():
        f = founders_of(arms[f"pvis_{name}"], 0)
        assert f.keys() == full.keys()
        rescale_err[name] = max(abs(f[i] - (lo + (hi - lo) * full[i])) for i in full)
    return {
        "pvis_full_seed0_identical_to_archive": not traj_mismatch and not births_mismatch,
        "traj_mismatched_keys": traj_mismatch, "births_mismatched_keys": births_mismatch,
        "traj_records": len(ref_t), "births": len(ref_b),
        "pvis_full_seed0_wall_s": round(wall, 1),
        "founders_compared": len(full),
        "founders_rescaled_max_error": rescale_err,
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def import_archive(log) -> int:
    traj, births = _archive("traj"), _archive("births")
    n = 0
    for seed in SEEDS:
        path = run_path("pvis_full", seed)
        rows = traj.get(seed, [])
        if path.is_file() or len(rows) != STEPS // V2.RECORD_EVERY:
            continue
        b = births.get(seed, [])
        A._write_atomic(path, {
            "arm": "pvis_full", "seed": seed, "steps": STEPS, "founder_range": [0.0, 1.0],
            "source": f"data/evolution_v2/n50_short {ARCHIVE_ARM} (800 steps)",
            "n_births": len(b),
            "traj": {k: [int(r[k]) if k in INT_KEYS else float(r[k]) for r in rows]
                     for k in A.TRAJ_KEYS},
            "births": {k: [int(r[k]) if k == "step" else float(r[k]) for r in b]
                       for k in BIRTH_KEYS},
        })
        n += 1
    log(f"imported {n} archived runs as pvis_full ({ARCHIVE_ARM}, 800 steps)")
    return n


# ------------------------------------------------------------------ control
def stop() -> int:
    return A.stop_drivers([PID_FILE], SCRIPT)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--stop", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--cpus", type=int, default=12)
    args = ap.parse_args()
    if args.stop:
        return stop()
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

    if args.probe:
        res = probe()
        (OUT / "probe.json").write_text(json.dumps(res, indent=1))
        log(f"PROBE: {res}")
        return 0

    arms = arm_list()
    design = {
        "schema": "article_founder_ranges_v1", "n_agents": N, "steps": STEPS, "seeds": SEEDS,
        "record_every": V2.RECORD_EVERY, "generation_steps": V2.GENERATION_STEPS,
        "refill_sigma": V2.REFILL_SIGMA, "mutation_sd": V2.MUTATION_SD,
        "landscape": V1.LANDSCAPE[0], "founder_ranges": RANGES,
        "world": "run_article_figures.params_for (mgstd5) with the founders' curiosity "
                 "drawn by one rng.uniform(lo, hi) call",
        "arms": arms,
    }
    design_path = OUT / "design.json"
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sources = {p.name: V1._sha(p) for p in (
        SCRIPT_DIR / SCRIPT, SCRIPT_DIR / "run_article_figures.py",
        SCRIPT_DIR / "run_evolution_v2.py", SCRIPT_DIR / "evolution_model.py",
        REPO / "sciencemodels" / "model.py", REPO / "sciencemodels" / "agents.py")}
    if design_path.is_file():
        # The world must be unchanged and every recorded arm identical; new
        # arms may be added (recorded under arms_added with their sources).
        old = json.loads(design_path.read_text())
        new = json.loads(json.dumps(design))
        old_arms = {a["arm"]: a for a in old.get("arms", [])}
        new_arms = {a["arm"]: a for a in new["arms"]}
        if (any(old.get(k) != v for k, v in new.items() if k != "arms")
                or any(new_arms.get(name) != a for name, a in old_arms.items())):
            log("REFUSED: design.json differs from this driver's design; move it away first")
            return 1
        added = [name for name in new_arms if name not in old_arms]
        if added:
            old["arms"] = old["arms"] + [new_arms[name] for name in added]
            old.setdefault("arms_added", {}).update(
                {name: {"added_at": now, "source_sha256_16": sources} for name in added})
            design_path.write_text(json.dumps(old, indent=1))
            log(f"design: arms added {added}")
    else:
        design_path.write_text(json.dumps(dict(design, written_at=now,
                                               source_sha256_16=sources), indent=1))

    PID_FILE.write_text(str(os.getpid()))
    for tmp in (OUT / "runs").glob("*/*.json.tmp"):
        tmp.unlink()  # runs cut short by a stop
    probe_path = OUT / "probe.json"
    if probe_path.is_file() and json.loads(probe_path.read_text()).get(
            "pvis_full_seed0_identical_to_archive"):
        import_archive(log)
    tasks = [(a, s) for s in SEEDS for a in arms if not run_path(a["arm"], s).is_file()]
    total = len(SEEDS) * len(arms)
    log(f"start: {total - len(tasks)}/{total} runs on disk, {len(tasks)} to run, "
        f"n_jobs={args.n_jobs}, cores={cpus[0]}-{cpus[-1]}, nice={os.nice(0)}")
    t0, done, failed = time.time(), 0, 0
    try:
        for status, name, seed, err in Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
                delayed(run_one)(a, s) for a, s in tasks):
            if status == "fail":
                failed += 1
                log(f"FAIL {name} seed {seed}: {err}")
            elif status == "ok":
                done += 1
                if done % 40 == 0 or done == len(tasks):
                    log(f"progress {done}/{len(tasks)} runs, {time.time() - t0:.0f}s")
        log(f"DONE ran={done} failed={failed} wall={time.time() - t0:.0f}s")
    finally:
        if A._driver_alive(PID_FILE, SCRIPT) == os.getpid():
            PID_FILE.unlink(missing_ok=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
