"""Researcher-level records behind article figure 5 (and any later view of it).

Paul (2026-12-09): figure 5 should show the different behaviours inside the
population; store the population itself, because the first visualisation may
not be the final one.

Re-runs the arms ``pvis`` (selection on the prestige_visibility stock),
``lottery``, ``hetero`` and (since 2026-12-10) ``pvis_van`` (selection on
the vanishing prestige_visibility stock) of ``run_article_figures.py``
(N = 50, 500 steps, seeds 0-39, same world) and records, every 10 steps,
every researcher:

    step, agent_id, curiosity, x, y, pile (researchers on the same tile,
    itself included), age, prestige (cumulative harvest), prestige_vanishing,
    prestige_visibility, visibility (as used when it last moved),
    tile_knowledge (knowledge left on its tile after the step),
    prestige_visibility_vanishing (pvis_van only; absent from older files)

plus the knowledge map at steps 0, 50, ..., 500 and the births log.  The
recorder only reads the model: each run's population trajectory is compared
with the stored run of ``data/article_figures/runs`` (and ``matches_sweep``
is written into the run's metadata).

Files per run under ``data/article_figures/population/<arm>/``:
``seed_XX_agents.csv.gz`` (written last: a run is complete when it exists) and
``seed_XX_extra.npz`` (``grid_steps``, ``grid`` [k x 20 x 20], ``births``
columns step, c_sup, pop_mean_c, c_new, sup_draw_prob; ``meta`` JSON string).

Stop at any time, finished runs are kept:

    python scripts/evolution/run_article_population.py --stop

Launching again skips finished runs.  Lowest priority, 12 cores by default.

``--landscape noise`` (Paul, 2026-12-10) records the same three arms on the
noise landscape of ``run_article_figures.py --landscape noise`` and writes to
``data/article_figures_noise/population/`` (compared with
``data/article_figures_noise/runs``).  ``--stop`` stops either driver.

``--refill potential_landscape`` (Paul, 2026-12-14, ``IE-0009``, called new_peak
there; ``ADR-0005`` mode 5) records ``lottery``, ``hetero`` and ``pvis_van`` of
``run_article_figures.py --refill potential_landscape`` (core mode through
``evolution_model.SelectionModel``) under
``data/article_figures_potential_landscape/population/``; the run metadata also
carries ``potential_switches`` (step, cycle, cumulative harvest).  The
potentials themselves are not stored: ``sciencemodels.refill.draw_potential``
rebuilds any of them from (seed, cycle).  The stored population runs were made
by ``newpeak_model.NewPeakModel`` and renamed without rerunning
(``rename_newpeak_to_potential_landscape.py``).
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

import run_article_figures as A  # noqa: E402  read-only reuse (arms, world, process helpers)
import run_evolution_v1 as V1  # noqa: E402
from evolution_model import EvolutionModel, SelectionModel  # noqa: E402

OUT = A.OUT / "population"
PID_FILE = OUT / "driver.pid"
POP_DIRS = {k: d / "population" for k, d in A.OUT_DIRS.items()}
ARMS = ("pvis", "lottery", "hetero", "pvis_van")
EVERY = 10
GRID_EVERY = 50
# prestige_visibility_vanishing (added 2026-12-10) is filled in the pvis_van
# arm only (NaN elsewhere); files written before that date lack the column.
COLUMNS = ("step", "agent_id", "curiosity", "x", "y", "pile", "age", "prestige",
           "prestige_vanishing", "prestige_visibility", "visibility", "tile_knowledge",
           "prestige_visibility_vanishing")


def paths(arm: str, seed: int, landscape: str = "mgstd5") -> tuple[Path, Path]:
    d = POP_DIRS[landscape] / arm
    return d / f"seed_{seed:02d}_agents.csv.gz", d / f"seed_{seed:02d}_extra.npz"


def snapshot(model, rows: list) -> None:
    piles = Counter(a.pos for a in model._scientists)
    know = model.grid.properties["knowledge"].data
    step = int(model.steps)
    for a in model._scientists:
        x, y = a.pos
        rows.append((step, int(a.unique_id), float(a.curiosity), int(x), int(y), piles[a.pos],
                     float(a.age), float(a.prestige), float(a.prestige_vanishing),
                     float(a.prestige_visibility), float(a.visibility), float(know[x, y]),
                     float(getattr(a, "prestige_visibility_vanishing", np.nan))))


def run_one(arm: dict, seed: int):
    landscape = A.variant_of(arm)  # OUT_DIRS key: landscape, plus _potential_landscape under that refill
    potential = arm.get("refill") == A.POTENTIAL
    agents_path, extra_path = paths(arm["arm"], seed, landscape)
    if agents_path.is_file():
        return "skip", arm["arm"], seed, None
    try:
        t0 = time.time()
        model = (SelectionModel if potential else EvolutionModel)(**A.params_for(arm, seed, A.STEPS))
        rows: list = []
        grids, grid_steps = [model.grid.properties["knowledge"].data.copy()], [0]
        snapshot(model, rows)
        for _ in range(A.STEPS):
            model.step(True)
            if model.steps % EVERY == 0:
                snapshot(model, rows)
            if model.steps % GRID_EVERY == 0:
                grids.append(model.grid.properties["knowledge"].data.copy())
                grid_steps.append(int(model.steps))
        sweep = A.run_path(arm["arm"], seed, landscape)
        matches = None
        if sweep.is_file():
            ref = json.loads(sweep.read_text())["traj"]
            matches = all([float(r[k]) for r in model.trajectory] == [float(v) for v in ref[k]]
                          for k in A.TRAJ_KEYS)
        meta = {"arm": arm["arm"], "seed": seed, "landscape": arm.get("landscape", "mgstd5"), "steps": A.STEPS, "every": EVERY,
                "matches_sweep": matches, "wall_s": round(time.time() - t0, 1)}
        if potential:
            meta["refill"] = A.POTENTIAL
            meta["potential_switches"] = [list(x) for x in model.refill_events]
        births = np.array([b[:5] for b in model.births], dtype=np.float64).reshape(-1, 5)
        agents_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = extra_path.with_name(extra_path.name + ".tmp.npz")
        np.savez_compressed(tmp, grid_steps=np.array(grid_steps), grid=np.array(grids),
                            births=births, meta=np.array(json.dumps(meta)))
        os.replace(tmp, extra_path)
        buf = io.StringIO()
        buf.write(",".join(COLUMNS) + "\n")
        for r in rows:
            buf.write(",".join(repr(v) for v in r) + "\n")
        tmp = agents_path.with_name(agents_path.name + ".tmp")
        with gzip.open(tmp, "wt") as fh:
            fh.write(buf.getvalue())
        os.replace(tmp, agents_path)
        return "ok", arm["arm"], seed, matches
    except Exception:  # noqa: BLE001
        return "fail", arm["arm"], seed, traceback.format_exc()[-2000:]


def _driver_alive(pid_file: Path = PID_FILE) -> int | None:
    return A._driver_alive(pid_file, "run_article_population.py")


def stop() -> int:
    return A.stop_drivers([d / "driver.pid" for d in POP_DIRS.values()], "run_article_population.py")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--cpus", type=int, default=12)
    ap.add_argument("--landscape", choices=("mgstd5", "noise"), default="mgstd5")
    ap.add_argument("--refill", choices=("gaussian", A.POTENTIAL), default="gaussian")
    args = ap.parse_args()
    if args.stop:
        return stop()
    variant = args.landscape + (f"_{A.POTENTIAL}" if args.refill == A.POTENTIAL else "")
    out = POP_DIRS[variant]
    arms = {a["arm"]: a for a in A.arm_list(args.landscape, args.refill)}
    arm_names = tuple(n for n in ARMS if n in arms)
    pid_file = out / "driver.pid"
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "run_log.txt"

    def log(msg):
        line = f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")

    if _driver_alive(pid_file) not in (None, os.getpid()):
        log("REFUSED: a driver is already running")
        return 1
    os.nice(19 - os.nice(0))
    cpus = sorted(os.sched_getaffinity(0))[: max(1, args.cpus)]
    os.sched_setaffinity(0, cpus)
    pid_file.write_text(str(os.getpid()))
    for tmp in out.glob("*/*.tmp*"):
        tmp.unlink()  # runs cut short by a stop
    design = out / "design.json"
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sources = {p.name: V1._sha(p) for p in (
        SCRIPT_DIR / "run_article_population.py", SCRIPT_DIR / "run_article_figures.py",
        SCRIPT_DIR / "run_evolution_v2.py", SCRIPT_DIR / "evolution_model.py",
        REPO / "sciencemodels" / "model.py", REPO / "sciencemodels" / "refill.py",
        REPO / "sciencemodels" / "agents.py")}
    if not design.is_file():
        design.write_text(json.dumps({
            "schema": "article_population_v1", "landscape": args.landscape, "arms": list(arm_names),
            **({"refill": "potential_landscape (ADR-0005 mode 5; IE-0009 new_peak), "
                          "evolution_model.SelectionModel(refill_mode='potential_landscape')"}
               if args.refill == A.POTENTIAL else {}),
            "seeds": A.SEEDS,
            "steps": A.STEPS, "every": EVERY, "grid_every": GRID_EVERY, "columns": list(COLUMNS),
            "world": "run_article_figures.arm_list + run_article_figures.params_for",
            "written_at": now, "source_sha256_16": sources,
        }, indent=1))
    else:  # record arms and columns added since the design was written
        d = json.loads(design.read_text())
        added = [a for a in arm_names if a not in d["arms"]]
        new_cols = [c for c in COLUMNS if c not in d["columns"]]
        if added or new_cols:
            d["arms"] += added
            d["columns"] += new_cols
            d.setdefault("added", []).append({"at": now, "arms": added, "columns": new_cols,
                                              "source_sha256_16": sources})
            design.write_text(json.dumps(d, indent=1))
            log(f"design: arms added {added}, columns added {new_cols}")
    tasks = [(arms[n], s) for s in A.SEEDS for n in arm_names if not paths(n, s, variant)[0].is_file()]
    log(f"start: {len(A.SEEDS) * len(arm_names) - len(tasks)} runs on disk, {len(tasks)} to run, "
        f"n_jobs={args.n_jobs}, cores={cpus[0]}-{cpus[-1]}, nice={os.nice(0)}")
    t0, done, failed, mismatched = time.time(), 0, 0, []
    try:
        for status, name, seed, info in Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
                delayed(run_one)(a, s) for a, s in tasks):
            if status == "fail":
                failed += 1
                log(f"FAIL {name} seed {seed}: {info}")
            elif status == "ok":
                done += 1
                if info is False:
                    mismatched.append(f"{name}:{seed}")
                if done % 20 == 0 or done == len(tasks):
                    log(f"progress {done}/{len(tasks)} runs, {time.time() - t0:.0f}s")
        log(f"DONE ran={done} failed={failed} differ_from_sweep={mismatched} "
            f"wall={time.time() - t0:.0f}s")
    finally:
        if _driver_alive(pid_file) == os.getpid():
            pid_file.unlink(missing_ok=True)
    return 0 if failed == 0 and not mismatched else 1


if __name__ == "__main__":
    raise SystemExit(main())
