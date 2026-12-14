"""Runs behind article figures 1-4 (``drafts/article_latex_files/figures/``).

Paul (2026-12-09): four figures, all with a population of 50 researchers,
Gaussian refill and 500 time steps.

1. Curiosity against the knowledge harvested per generation: one point per
   homogeneous curiosity c = 0, 0.1, ..., 1 and one for a heterogeneous
   population (c ~ U(0, 1)).
2. The same runs over time.
3. With reproduction: researchers inherit their supervisor's curiosity; the
   supervisor is drawn by lottery or in proportion to the
   ``prestige_visibility`` stock.  Harvest over time.
4. The same runs, mean curiosity over time.

World: ``run_evolution_v2.params_for`` unchanged (``mgstd5`` landscape on the
20 x 20 torus, harvest-conserving Gaussian refill with sigma 5, ADR-0003
clock, ``fixed_span`` careers of 80 steps, one newcomer every 80 / 50 steps),
500 steps (6.25 generations), seeds 0-39.

Arms:

- ``homog_c00`` ... ``homog_c10``: every researcher, newborns included, has
  curiosity c; nothing is inherited.
- ``hetero``: founders and newborns draw c ~ U(0, 1); nothing is inherited.
- ``lottery``: founders c ~ U(0, 1); a newborn inherits its supervisor's
  curiosity plus Gaussian mutation (SD 0.1, clipped to [0, 1]); the
  supervisor is drawn uniformly.
- ``pvis``: as ``lottery``, with the supervisor drawn in proportion to the
  ``prestige_visibility`` stock.
- ``pvis_van`` (added 2026-12-10): as ``pvis``, on the same stock with the
  ADR-0003 vanishing rule (S = gamma S + credit each step, 5-year half-life);
  see ``evolution_model.VANISHING_COPIES``.

In the arms without inheritance the supervisor only sets where the newborn
is placed (on the supervisor's tile); it is drawn by lottery there too, so
the heterogeneous arm differs from ``lottery`` by inheritance alone.

``pvis`` is the arm ``evo_pvis_n50`` already run for 800 steps in
``data/evolution_v2/n50_short``.  ``--probe`` re-runs seed 0 for 500 steps and
checks that it reproduces the first 500 steps of the archive record for
record; if so, the archived seeds are imported (first 500 steps) instead of
being re-run.

Stopping and resuming.  Each run is written to its own file when it ends
(temporary file, then rename), so the computation can be stopped at any time
and loses only the runs in progress:

    python scripts/evolution/run_article_figures.py --stop

Launching again skips finished runs.  Runs are queued seed by seed (every arm
for seed 0, then seed 1, ...), so a stopped sweep leaves every arm with about
the same number of runs, and ``plot_article_figures.py`` works on whatever is
there.  The driver lowers its own priority (nice 19) and binds itself and its
workers to ``--cpus`` cores (default 12 of the machine's cores).

Outputs under ``data/article_figures/``: ``runs/<arm>/seed_XX.json``,
``design.json``, ``probe.json``, ``run_log.txt``, ``driver.pid``.

Noise landscape (Paul, 2026-12-10: figures 3-5 again on an initial landscape
that is just noise).  ``--landscape noise`` replaces ``mgstd5`` by the
repository's null landscape ``sciencemodels.landscapes.randominit``: every
tile draws an independent U(0, 1) value from the run's own generator (so each
seed has its own map), then the usual ``share`` normalisation scales the stock
to 1.  Everything else is unchanged.  Only the arms ``hetero``, ``lottery``,
``pvis`` and ``pvis_van`` are run, nothing is imported, and the outputs go to
``data/article_figures_noise/`` with the same layout.  ``--stop`` stops the
driver of either landscape.

Potential-landscape refilling (Paul, 2026-12-14, ``IE-0009``, called new_peak
there; ``ADR-0005`` mode 5).  ``--refill potential_landscape`` replaces the
Gaussian refill by the core mode, run through
``evolution_model.SelectionModel(refill_mode="potential_landscape")``: each harvest
is spread back over every tile in proportion to a hidden potential landscape
of total 1, and once a full stock has been harvested since that potential was
drawn, a new one is drawn with the same recipe as the initial landscape
(fresh seed, own generator per (seed, cycle), so every arm of a seed sees the
same potentials).  Rulings: spread over all tiles; fresh draws; repeat figures
1-5; selection on the vanishing stock.  Arms: ``homog_c00`` ... ``homog_c10``,
``hetero``, ``lottery``, ``pvis_van`` (each arm dict carries
``refill: potential_landscape``).  Outputs in
``data/article_figures_potential_landscape/`` (hills; ``--landscape noise``
would use ``data/article_figures_noise_potential_landscape/``), same layout;
``--probe --refill potential_landscape`` writes that folder's ``probe.json``
(stock conservation, cycle accounting, paired potentials, determinism, and a
Gaussian-refill run of the edited driver against its stored file).  The
stored runs were made on 2026-12-14 by ``newpeak_model.NewPeakModel`` under
the name new_peak, and renamed without rerunning
(``rename_newpeak_to_potential_landscape.py``); the core mode reproduces them
exactly (``check_adr0005_equivalence.py``).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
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

import run_evolution_v1 as V1  # noqa: E402
import run_evolution_v2 as V2  # noqa: E402  read-only reuse
from evolution_model import EvolutionModel, SelectionModel  # noqa: E402
from sciencemodels import landscapes as L  # noqa: E402

OUT = REPO / "data" / "article_figures"
RUNS = OUT / "runs"
PID_FILE = OUT / "driver.pid"
OUT_DIRS = {"mgstd5": OUT, "noise": REPO / "data" / "article_figures_noise",
            "mgstd5_potential_landscape": REPO / "data" / "article_figures_potential_landscape",
            "noise_potential_landscape": REPO / "data" / "article_figures_noise_potential_landscape"}
POTENTIAL = "potential_landscape"  # ADR-0005 mode 5 (IE-0009 "new_peak")
POTENTIAL_REFILL_TEXT = (
    "potential_landscape (ADR-0005 mode 5; called new_peak in IE-0009 until 2026-12-14): each "
    "harvest spread over all tiles in proportion to a hidden potential landscape of total 1; a "
    "new potential, drawn with the initial landscape's recipe, each time a full stock has been "
    "harvested since the last")
NOISE_ARMS = ("hetero", "lottery", "pvis", "pvis_van")
ARCHIVE_PVIS = REPO / "data" / "evolution_v2" / "n50_short" / "cells" / "evo_pvis_n50_traj.csv"
N = 50
STEPS = 500
SEEDS = list(range(40))
HOMOG_C = [round(0.1 * k, 1) for k in range(11)]
POTENTIAL_TRAJ_KEYS = ("potential_cycle", "potential_left")
TRAJ_KEYS = ("step", "n_agents", "mean_c", "sd_c", "share_c_below_0p3", "flow_window",
             "cumulative_flow", "largest_cluster", "occupied_tiles", "mean_visibility",
             "grid_stock")


def variant_of(arm: dict) -> str:
    """Key of ``OUT_DIRS`` for an arm: its landscape, plus ``_potential_landscape`` under that refill."""
    return arm.get("landscape", "mgstd5") + (f"_{POTENTIAL}" if arm.get("refill") == POTENTIAL else "")


def arm_list(landscape: str = "mgstd5", refill: str = "gaussian") -> list[dict]:
    arms = [V2._arm(f"homog_c{round(c * 10):02d}", N, "uniform", False, "fixed",
                    curiosity=c, supervisor_rule="uniform") for c in HOMOG_C]
    arms.append(V2._arm("hetero", N, "uniform", False, "uniform", supervisor_rule="uniform"))
    arms.append(V2._arm("lottery", N, "uniform", True, "uniform", supervisor_rule="uniform"))
    arms.append(V2._arm("pvis", N, "pvis", True, "uniform"))
    # Paul, 2026-12-10: as pvis, on the prestige_visibility stock with the
    # ADR-0003 vanishing rule (5-year half-life), see evolution_model.VANISHING_COPIES.
    arms.append(V2._arm("pvis_van", N, "pvis_van", True, "uniform", supervisor_rule="prestige",
                        stock="prestige_visibility_vanishing"))
    if refill == POTENTIAL:
        # Paul, 2026-12-14: figures 1-5 again, selection on the vanishing stock only.
        keep = [a for a in arms if a["arm"] != "pvis"]
        return [dict(a, refill=POTENTIAL, **({} if landscape == "mgstd5" else {"landscape": landscape}))
                for a in keep]
    if landscape == "mgstd5":
        return arms  # no landscape key: the arm dicts stay those of design.json
    return [dict(a, landscape=landscape) for a in arms if a["arm"] in NOISE_ARMS]


def params_for(arm: dict, seed: int, steps: int = STEPS) -> dict:
    """``run_evolution_v2.params_for``; a ``noise`` arm swaps the initial landscape,
    a ``potential_landscape`` arm drops the Gaussian refill and sets the core
    ``refill_mode`` (run with ``SelectionModel``)."""
    p = V2.params_for(arm, seed, steps)
    if arm.get("landscape", "mgstd5") == "noise":
        p["cell_init_function"] = L.randominit
        p["generation_params"] = {}
    if arm.get("refill") == POTENTIAL:
        p["refill_sigma"] = None
        p["refill_mode"] = POTENTIAL
    return p


def run_path(arm_name: str, seed: int, landscape: str = "mgstd5") -> Path:
    return OUT_DIRS[landscape] / "runs" / arm_name / f"seed_{seed:02d}.json"


def _write_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, path)


def simulate(arm: dict, seed: int, steps: int = STEPS) -> dict:
    potential = arm.get("refill") == POTENTIAL
    model = (SelectionModel if potential else EvolutionModel)(**params_for(arm, seed, steps))
    for _ in range(steps):
        model.step(True)
    out = {
        "arm": arm["arm"], "seed": seed, "steps": steps, "source": "run",
        "landscape": arm.get("landscape", "mgstd5"),
        "n_agents_final": len(model._scientists), "n_births": len(model.births),
        "final_stock": float(np.sum(model.grid.properties["knowledge"].data)),
        "traj": {k: [r[k] for r in model.trajectory]
                 for k in TRAJ_KEYS + (POTENTIAL_TRAJ_KEYS if potential else ())},
    }
    if potential:
        out["refill"] = POTENTIAL
        out["potential_switches"] = [list(s) for s in model.refill_events]
        out["cumulative_refill_added"] = float(model.cumulative_refill_added)
    return out


def run_one(arm: dict, seed: int):
    path = run_path(arm["arm"], seed, variant_of(arm))
    if path.is_file():
        return "skip", arm["arm"], seed, None
    try:
        t0 = time.time()
        out = simulate(arm, seed)
        out["wall_s"] = round(time.time() - t0, 1)
        _write_atomic(path, out)
        return "ok", arm["arm"], seed, None
    except Exception:  # noqa: BLE001
        return "fail", arm["arm"], seed, traceback.format_exc()[-2000:]


# ------------------------------------------------------------- archive reuse
def _archive_rows() -> dict[int, list[dict]]:
    by_seed: dict[int, list[dict]] = {}
    with open(ARCHIVE_PVIS, newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r["step"]) <= STEPS:
                by_seed.setdefault(int(r["seed"]), []).append(r)
    return by_seed


def probe() -> dict:
    """Seed 0 of ``pvis`` for 500 steps against the archived 800-step run."""
    arm = next(a for a in arm_list() if a["arm"] == "pvis")
    t0 = time.time()
    out = simulate(arm, 0)
    wall = time.time() - t0
    ref = sorted(_archive_rows()[0], key=lambda r: int(r["step"]))
    mismatches = []
    for k in TRAJ_KEYS:
        new = [float(v) for v in out["traj"][k]]
        old = [float(r[k]) for r in ref]
        if new != old:
            mismatches.append(k)
    homog = simulate(arm_list()[3], 0, steps=40)  # c = 0.3, short: curiosity stays fixed
    return {
        "pvis_seed0_records": len(ref),
        "pvis_identical_to_archive": not mismatches,
        "mismatched_keys": mismatches,
        "pvis_seed0_wall_s": round(wall, 1),
        "pvis_population_constant": all(n == N for n in out["traj"]["n_agents"]),
        "pvis_stock_error": abs(out["final_stock"] - 1.0),
        "homog_c03_mean_c_records": sorted(set(round(v, 12) for v in homog["traj"]["mean_c"])),
        "homog_c03_births": homog["n_births"],
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def probe_potential_landscape(landscape: str = "mgstd5") -> dict:
    """Checks before the potential-landscape sweep: seed 0 of ``pvis_van`` for 500 steps, and more."""
    arms = {a["arm"]: a for a in arm_list(landscape, POTENTIAL)}
    t0 = time.time()
    sel = simulate(arms["pvis_van"], 0)
    wall = time.time() - t0
    again = simulate(arms["pvis_van"], 0, steps=100)
    stocks = np.asarray(sel["traj"]["grid_stock"], float)
    switches = sel["potential_switches"]
    # potential n >= 2 is drawn once n - 1 stocks have been harvested; the
    # harvest that crosses the line is counted whole, hence a small overshoot
    overshoot = [s[2] - (s[1] - 1) for s in switches[1:]]
    built = {a: SelectionModel(**params_for(arms[a], 0, 1)) for a in ("pvis_van", "lottery", "homog_c03")}
    p1 = {a: m._refill_engine._potential for a, m in built.items()}
    init = built["pvis_van"].grid.properties["initial_knowledge"].data
    out = {
        "landscape": landscape,
        "pvis_van_seed0_wall_s": round(wall, 1),
        "stock_max_abs_error": float(np.max(np.abs(stocks - 1.0))),
        "final_stock_error": abs(sel["final_stock"] - 1.0),
        "refill_minus_harvest": sel["cumulative_refill_added"] - sel["traj"]["cumulative_flow"][-1],
        "potential_switches_step_cycle_flow": switches,
        "switch_overshoot_min_max": [min(overshoot), max(overshoot)] if overshoot else None,
        "population_constant": all(n == N for n in sel["traj"]["n_agents"]),
        "deterministic_first_100_steps": all(
            again["traj"][k] == sel["traj"][k][:len(again["traj"][k])] for k in again["traj"]),
        "first_potential_same_in_all_arms": all(np.array_equal(p1["pvis_van"], v) for v in p1.values()),
        "first_potential_sum": float(p1["pvis_van"].sum()),
        "corr_initial_vs_first_potential": float(np.corrcoef(init.ravel(), p1["pvis_van"].ravel())[0, 1]),
    }
    if landscape == "mgstd5":
        # the edited driver must still reproduce a stored Gaussian-refill run
        ref = json.loads(run_path("pvis_van", 3, "mgstd5").read_text())
        new = simulate(next(a for a in arm_list() if a["arm"] == "pvis_van"), 3)
        out["gaussian_pvis_van_seed3_identical_to_stored"] = all(
            new["traj"][k] == ref["traj"][k] for k in TRAJ_KEYS)
    out["written_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return out


def import_archived_pvis(log) -> int:
    by_seed = _archive_rows()
    n = 0
    for seed in SEEDS:
        path = run_path("pvis", seed)
        rows = sorted(by_seed.get(seed, []), key=lambda r: int(r["step"]))
        if path.is_file() or len(rows) != STEPS // V2.RECORD_EVERY:
            continue
        traj = {k: [int(r[k]) if k in ("step", "n_agents", "largest_cluster", "occupied_tiles")
                    else float(r[k]) for r in rows] for k in TRAJ_KEYS}
        _write_atomic(path, {"arm": "pvis", "seed": seed, "steps": STEPS,
                             "source": "data/evolution_v2/n50_short evo_pvis_n50, steps 1-500",
                             "traj": traj})
        n += 1
    log(f"imported {n} archived pvis runs (first {STEPS} steps of evo_pvis_n50)")
    return n


# ------------------------------------------------------------------ control
def _descendants(pid: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(d.name))
    out, stack = [], [pid]
    while stack:
        for c in children.get(stack.pop(), []):
            out.append(c)
            stack.append(c)
    return out


def _driver_alive(pid_file: Path = PID_FILE, script: str = "run_article_figures.py") -> int | None:
    if not pid_file.is_file():
        return None
    pid = int(pid_file.read_text().strip())
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
    except OSError:
        return None
    return pid if script in cmd else None


def stop_drivers(pid_files, script: str) -> int:
    """Stop every live driver named in ``pid_files`` (and its workers)."""
    found = False
    for pid_file in pid_files:
        pid = _driver_alive(pid_file, script)
        if pid is None:
            continue
        found = True
        procs = _descendants(pid) + [pid]
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for p in procs:
                try:
                    os.kill(p, sig)
                except ProcessLookupError:
                    pass
            time.sleep(3)
        pid_file.unlink(missing_ok=True)
        print(f"stopped driver {pid} and {len(procs) - 1} worker processes; finished runs are kept")
    if not found:
        print("no running driver found")
    return 0


def stop() -> int:
    return stop_drivers([d / "driver.pid" for d in OUT_DIRS.values()], "run_article_figures.py")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--stop", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--cpus", type=int, default=12)
    ap.add_argument("--landscape", choices=("mgstd5", "noise"), default="mgstd5")
    ap.add_argument("--refill", choices=("gaussian", POTENTIAL), default="gaussian")
    args = ap.parse_args()
    if args.stop:
        return stop()
    landscape, refill = args.landscape, args.refill
    variant = landscape + (f"_{POTENTIAL}" if refill == POTENTIAL else "")
    out = OUT_DIRS[variant]
    pid_file = out / "driver.pid"
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "run_log.txt"

    def log(msg):
        line = f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")

    other = _driver_alive(pid_file)
    if other is not None and other != os.getpid():
        log(f"REFUSED: driver {other} is already running")
        return 1
    os.nice(19 - os.nice(0))
    cpus = sorted(os.sched_getaffinity(0))[: max(1, args.cpus)]
    os.sched_setaffinity(0, cpus)

    if args.probe and refill == POTENTIAL:
        res = probe_potential_landscape(landscape)
        (out / "probe.json").write_text(json.dumps(res, indent=1))
        log(f"PROBE ({POTENTIAL}): {res}")
        return 0
    if args.probe:
        if landscape != "mgstd5":
            log("REFUSED: the probe checks the mgstd5 archive only")
            return 1
        res = probe()
        (OUT / "probe.json").write_text(json.dumps(res, indent=1))
        log(f"PROBE: {res}")
        return 0

    arms = arm_list(landscape, refill)
    design = {
        "schema": "article_figures_v1", "n_agents": N, "steps": STEPS, "seeds": SEEDS,
        "record_every": V2.RECORD_EVERY, "generation_steps": V2.GENERATION_STEPS,
        "refill_sigma": V2.REFILL_SIGMA, "mutation_sd": V2.MUTATION_SD,
        "landscape": V1.LANDSCAPE[0], "world": "run_evolution_v2.params_for", "arms": arms,
    }
    if landscape == "noise":
        design.update(landscape="randominit (i.i.d. U(0, 1) per tile, share-normalised to 1)",
                      world="run_article_figures.params_for (run_evolution_v2.params_for "
                            "with cell_init_function=landscapes.randominit)")
    if refill == POTENTIAL:
        design.update(
            refill_sigma=None,
            refill=POTENTIAL_REFILL_TEXT,
            model="evolution_model.SelectionModel(refill_mode='potential_landscape')",
            world=design["world"] + " with refill_sigma=None")
    design_path = out / "design.json"
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sources = {p.name: V1._sha(p) for p in (
        SCRIPT_DIR / "run_article_figures.py", SCRIPT_DIR / "run_evolution_v2.py",
        SCRIPT_DIR / "evolution_model.py",
        REPO / "sciencemodels" / "model.py", REPO / "sciencemodels" / "refill.py",
        REPO / "sciencemodels" / "agents.py")}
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
            design_path.write_text(json.dumps(old, indent=1, default=str))
            log(f"design: arms added {added}")
    else:
        stamp = dict(design, written_at=now, source_sha256_16=sources)
        design_path.write_text(json.dumps(stamp, indent=1, default=str))

    pid_file.write_text(str(os.getpid()))
    for tmp in (out / "runs").glob("*/*.json.tmp"):
        tmp.unlink()  # runs cut short by a stop
    probe_path = OUT / "probe.json"
    if (variant == "mgstd5" and probe_path.is_file()
            and json.loads(probe_path.read_text()).get("pvis_identical_to_archive")):
        import_archived_pvis(log)
    tasks = [(a, s) for s in SEEDS for a in arms if not run_path(a["arm"], s, variant_of(a)).is_file()]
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
                if done % 20 == 0 or done == len(tasks):
                    log(f"progress {done}/{len(tasks)} runs, {time.time() - t0:.0f}s")
        log(f"DONE ran={done} failed={failed} wall={time.time() - t0:.0f}s")
    finally:
        if _driver_alive(pid_file) == os.getpid():
            pid_file.unlink(missing_ok=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
