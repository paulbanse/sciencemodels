"""Refill screen: which variables matter for curiosity under selection (Paul, 2026-12-14).

Paul asked to integrate the two evolution lines, then to test which
variables matter, "especially refill; population size and grid type". The
refill follows ``ADR-0005``, and the refill options are still being explored.
The lottery and noisier PhDs stay out of this screen.

**Engine.** ``evolution_model.SelectionModel``: the selection loop on core
``MyModel`` with the five ``ADR-0005`` refill modes (``sciencemodels/refill.py``).
With ``zero_weight_pick="first"`` and no refill it reproduces Jakob's
``DarwinianModel`` bit for bit (``check_adr0005_equivalence.py``).

**Factors (5 x 2 x 5 = 50 cells, 20 seeds each, 1000 runs):**

- refill:
  - ``off``;
  - ``random_cells`` (m = 1);
  - ``gaussian_neighbour`` (sigma 5);
  - ``periodic_peak`` (every 100 steps, peak sigma 3, maximin placement);
  - ``potential_landscape``.
- N: 20 (Jakob's line), 50 (the article line).
- landscape, the first three run on 2026-12-14, the last two added the same
  day so the screen covers every landscape generator in
  ``sciencemodels/landscapes.py`` and every family of the bulk design
  (``sciencemodels/sweeps.BULK_SETUPS``):
  - ``mgstd5`` (two von Mises hills);
  - ``noisypr5`` (Jakob's noisy hill: U(0, 1) + 5 x one hill);
  - ``randominit`` (i.i.d. U(0, 1), our "noise");
  - ``mg6std5`` (six von Mises hills, the bulk design's ``MultG6``);
  - ``gaussstd5`` (one von Mises hill, ``landscapes.Gaussian``).
  Cells added to an existing design are recorded in ``design.json`` under
  ``cells_added``; finished runs are never touched.

**Held fixed:**

- Supervisor drawn in proportion to the cumulative ``prestige_visibility``
  stock, the arm on which the two lines disagreed (Jakob 0.46 at N = 20 with
  no refill, ours 0.19 at N = 50 with Gaussian refill).
- Curiosity inherited with mutation SD 0.1 (the article line).
- Founders U(0, 1).
- ``fixed_span`` turnover, one newcomer every 80 / N steps.
- 800 steps (10 generations).
- The ADR-0003 world of both lines.

**Anchor (2 cells, 40 runs).** Jakob's Part A baseline exactly: ``off``,
N = 20, mutation SD 0.05, on ``mgstd5`` and ``noisypr5``, seeds 0-19. His
report (``output/reports/darwinian_curiosity_v1.md``) gives mean curiosity
0.462 and 0.460 at t = 800. These cells tie the screen to his numbers. They
do not explore the mutation size.

**Stock check at every step, in every run (``ADR-0005``; Paul: "checking the
stock every step").**

- Accounting identity: ``sum K = K_tot - harvested + added``.
- Modes 2, 3 and 5: ``|sum K - K_tot| <= 1e-12`` after every step.
- Mode 4: the same at every respawn.
- ``off``: nothing added.

A failed check marks the run file and the log. ``--probe`` runs seed 0 of
every refill x landscape at N = 50 (15 runs, kept as sweep runs). The sweep
refuses to start until the probe has passed.

**Outputs** in ``data/refill_screen_v1/``:

- ``runs/<cell>/seed_XX.json``, holding:
  - ``traj``: every 10 steps, curiosity statistics and histogram, harvest
    flow (window and cumulative), crowding, ``explored_percentage``,
    ``corr_prestige_ideal_merit``, grid stock;
  - final curiosities;
  - refill events;
  - the stock check.
- ``design.json``, ``probe.json``, ``run_log.txt``.

Lowest priority, 12 cores, per-run files written atomically. ``--stop`` stops
the driver and keeps finished runs; a restart skips them.
"""
from __future__ import annotations

import argparse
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

import run_article_figures as A  # noqa: E402  process helpers only (atomic write, stop)
import run_evolution_v1 as V1  # noqa: E402  the ADR-0003 world (V1.FIXED), _sha
from evolution_model import SelectionModel  # noqa: E402
from sciencemodels import landscapes as L  # noqa: E402

OUT = REPO / "data" / "refill_screen_v1"
PID_FILE = OUT / "driver.pid"
SCRIPT = "run_refill_screen.py"
STEPS = 800
SEEDS = list(range(20))
RECORD_EVERY = 10
MUTATION_SD = 0.1
STOCK_TOL = 1e-12
REFILLS = {
    "off": {},
    "random_cells": {"refill_n_cells": 1},
    "gaussian_neighbour": {"refill_sigma": 5.0},
    "periodic_peak": {"refill_period": 100, "refill_peak_sigma": 3.0, "refill_peak_placement": "maximin"},
    "potential_landscape": {},
}
NS = (20, 50)
LANDSCAPES = {  # Jakob's two (run_darwinian_curiosity.LANDSCAPES) and the article's noise
    "mgstd5": (L.multipleGaussians, {"std": 5, "number_gaussians": 2}),
    "noisypr5": (L.noisyGaussian, {"prop_random": 5, "std": 5, "std_curiosity": 0.1}),
    "randominit": (L.randominit, {}),
    # added 2026-12-14 (Paul: all grid types)
    "mg6std5": (L.multipleGaussians, {"std": 5, "number_gaussians": 6}),
    "gaussstd5": (L.Gaussian, {"std": 5}),
}
POTENTIAL_KEYS = ("potential_cycle", "potential_left")


def cells() -> list[dict]:
    out = [dict(cell=f"{r}_n{n}_{land}", refill=r, n_agents=n, landscape=land, mutation_sd=MUTATION_SD)
           for r in REFILLS for n in NS for land in LANDSCAPES]
    out += [dict(cell=f"anchor_off_n20_{land}_sd005", refill="off", n_agents=20, landscape=land,
                 mutation_sd=0.05, anchor="Jakob Part A baseline, darwinian_curiosity_v1")
            for land in ("mgstd5", "noisypr5")]
    return out


def params_for(cell: dict, seed: int, steps: int = STEPS) -> dict:
    fn, gparams = LANDSCAPES[cell["landscape"]]
    n = cell["n_agents"]
    p = dict(V1.FIXED, n_agents=n, agent_generation_time=n / V1.FIXED["tau_max"], step_limit=steps)
    p.update(cell_init_function=fn, generation_params=dict(gparams), agent_seed=seed,
             agent_generation_function=L.uniform, initial_curiosity=0.5,
             supervisor_rule="prestige", fitness_prestige_stock="prestige_visibility",
             inherit_curiosity=True, mutation_sd=cell["mutation_sd"], zero_weight_pick="first",
             record_every=RECORD_EVERY, refill_mode=cell["refill"], **REFILLS[cell["refill"]])
    return p


def run_path(cell_name: str, seed: int) -> Path:
    return OUT / "runs" / cell_name / f"seed_{seed:02d}.json"


def simulate(cell: dict, seed: int, steps: int = STEPS) -> dict:
    m = SelectionModel(**params_for(cell, seed, steps))
    eng = m._refill_engine
    k_tot = float(eng.stock_total)
    mode = cell["refill"]
    err_identity = err_conserve = err_respawn = 0.0
    for _ in range(steps):
        m.step(True)
        s = float(np.sum(m.grid.properties["knowledge"].data))
        err_identity = max(err_identity, abs(s - (k_tot - float(eng.harvested) + float(eng.added))))
        if mode in ("random_cells", "gaussian_neighbour", "potential_landscape"):
            err_conserve = max(err_conserve, abs(s - k_tot))
        elif mode == "periodic_peak" and m.steps % eng.period == 0:
            err_respawn = max(err_respawn, abs(s - k_tot))
    check = {"k_tot": k_tot, "max_identity_error": err_identity, "tol": STOCK_TOL}
    if mode in ("random_cells", "gaussian_neighbour", "potential_landscape"):
        check["max_conservation_error_per_step"] = err_conserve
    if mode == "periodic_peak":
        check["max_conservation_error_at_respawn"] = err_respawn
    if mode == "off":
        check["refill_added"] = float(eng.added)
    check["pass"] = bool(err_identity <= STOCK_TOL and err_conserve <= STOCK_TOL
                         and err_respawn <= STOCK_TOL and (mode != "off" or eng.added == 0.0))
    keys = list(m.trajectory[0])
    traj = {k: [r[k] for r in m.trajectory] for k in keys}
    events = [[int(e[0]), [int(c) for c in e[1]] if isinstance(e[1], tuple) else int(e[1]), float(e[2])]
              for e in eng.events]
    return {
        **{k: cell[k] for k in ("cell", "refill", "n_agents", "landscape", "mutation_sd")},
        "seed": seed, "steps": steps, "source": "run",
        "n_agents_final": len(m._scientists), "n_births": len(m.births),
        "final_stock": float(np.sum(m.grid.properties["knowledge"].data)),
        "cumulative_harvest_flow": float(eng.harvested), "cumulative_refill_added": float(eng.added),
        "percentage_knowledge_harvested": float(m.percentage_knowledge_harvested),
        "top10pct_prestige_share": float(m.datacollector.model_vars["top10pct_prestige_share"][-1]),
        "final_curiosity": [float(a.curiosity) for a in m._scientists],
        "refill_events": events, "stock_check": check, "traj": traj,
    }


def run_one(cell: dict, seed: int):
    path = run_path(cell["cell"], seed)
    if path.is_file():
        return "skip", cell["cell"], seed, None
    try:
        t0 = time.time()
        out = simulate(cell, seed)
        out["wall_s"] = round(time.time() - t0, 1)
        A._write_atomic(path, out)
        if not out["stock_check"]["pass"]:
            return "stockfail", cell["cell"], seed, json.dumps(out["stock_check"])
        return "ok", cell["cell"], seed, None
    except Exception:  # noqa: BLE001
        return "fail", cell["cell"], seed, traceback.format_exc()[-2000:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--stop", action="store_true")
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

    all_cells = cells()
    design = {
        "schema": "refill_screen_v1", "steps": STEPS, "seeds": SEEDS, "record_every": RECORD_EVERY,
        "engine": "evolution_model.SelectionModel (core MyModel + ADR-0005 refill modes)",
        "selection": "supervisor_rule=prestige on prestige_visibility (cumulative), inherited "
                     "curiosity, zero_weight_pick=first, founders U(0, 1)",
        "world": "run_evolution_v1.FIXED with n_agents=N, agent_generation_time=N/80 "
                 "(ADR-0003, fixed_span), step_limit=800",
        "refills": REFILLS, "n_agents": list(NS),
        "landscapes": {k: [fn.__name__, g] for k, (fn, g) in LANDSCAPES.items()},
        "mutation_sd": MUTATION_SD, "stock_tol": STOCK_TOL, "cells": all_cells,
        "excluded": "lottery and mutation-size (noisier PhD) arms (Paul, 2026-12-14)",
    }
    design_path = OUT / "design.json"
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sources = {p.name: V1._sha(p) for p in (
        SCRIPT_DIR / SCRIPT, SCRIPT_DIR / "evolution_model.py", SCRIPT_DIR / "run_evolution_v1.py",
        REPO / "sciencemodels" / "model.py", REPO / "sciencemodels" / "refill.py",
        REPO / "sciencemodels" / "agents.py", REPO / "sciencemodels" / "landscapes.py")}
    if design_path.is_file():
        # The world must be unchanged and every recorded cell identical; new
        # cells (and the landscapes they use) may be added.
        old = json.loads(design_path.read_text())
        new = json.loads(json.dumps(design))
        grown = ("cells", "landscapes")
        new_cells = {c["cell"]: c for c in new["cells"]}
        if (any(old.get(k) != v for k, v in new.items() if k not in grown)
                or any(new_cells.get(c["cell"]) != c for c in old["cells"])
                or any(new["landscapes"].get(k) != v for k, v in old["landscapes"].items())):
            log("REFUSED: design.json differs from this driver's design; move it away first")
            return 1
        added = [name for name in new_cells if name not in {c["cell"] for c in old["cells"]}]
        if added:
            old["cells"] += [new_cells[name] for name in added]
            old["landscapes"] = new["landscapes"]
            old.setdefault("cells_added", []).append(
                {"at": now, "cells": added, "source_sha256_16": sources})
            design_path.write_text(json.dumps(old, indent=1))
            log(f"design: {len(added)} cells added")
    else:
        design_path.write_text(json.dumps(dict(design, written_at=now, source_sha256_16=sources),
                                          indent=1))
    PID_FILE.write_text(str(os.getpid()))
    for tmp in (OUT / "runs").glob("*/*.json.tmp"):
        tmp.unlink()  # runs cut short by a stop
    probe_path = OUT / "probe.json"
    try:
        if args.probe:
            probe_cells = [c for c in all_cells if c["n_agents"] == 50 and "anchor" not in c]
            t0 = time.time()
            res = Parallel(n_jobs=args.n_jobs)(delayed(run_one)(c, 0) for c in probe_cells)
            checks = {c["cell"]: json.loads(run_path(c["cell"], 0).read_text())["stock_check"]
                      for c in probe_cells if run_path(c["cell"], 0).is_file()}
            again = simulate(probe_cells[-1], 0, steps=100)  # determinism, first 100 steps
            ref = json.loads(run_path(probe_cells[-1]["cell"], 0).read_text())["traj"]
            det = all(again["traj"][k] == ref[k][:len(again["traj"][k])] for k in again["traj"])
            probe = {"cells": [c["cell"] for c in probe_cells], "seed": 0,
                     "statuses": [r[0] for r in res], "stock_checks": checks,
                     "all_stock_checks_pass": len(checks) == len(probe_cells)
                     and all(v["pass"] for v in checks.values()),
                     "deterministic_first_100_steps": det,
                     "wall_s": round(time.time() - t0, 1), "written_at": now}
            probe["pass"] = probe["all_stock_checks_pass"] and det and all(
                r[0] in ("ok", "skip") for r in res)
            probe_path.write_text(json.dumps(probe, indent=1))
            log(f"PROBE pass={probe['pass']} stock={probe['all_stock_checks_pass']} "
                f"deterministic={det} wall={probe['wall_s']}s")
            return 0 if probe["pass"] else 1
        if not (probe_path.is_file() and json.loads(probe_path.read_text()).get("pass")):
            log("REFUSED: run --probe first (ADR-0005 enforcement), and it must pass")
            return 1
        tasks = [(c, s) for s in SEEDS for c in all_cells if not run_path(c["cell"], s).is_file()]
        total = len(SEEDS) * len(all_cells)
        log(f"start: {total - len(tasks)}/{total} runs on disk, {len(tasks)} to run, "
            f"n_jobs={args.n_jobs}, cores={cpus[0]}-{cpus[-1]}, nice={os.nice(0)}")
        t0, done, failed, stockfail = time.time(), 0, 0, 0
        for status, name, seed, err in Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
                delayed(run_one)(c, s) for c, s in tasks):
            if status == "fail":
                failed += 1
                log(f"FAIL {name} seed {seed}: {err}")
            elif status == "stockfail":
                stockfail += 1
                done += 1
                log(f"STOCK CHECK FAILED {name} seed {seed}: {err}")
            elif status == "ok":
                done += 1
            if status != "skip" and (done % 40 == 0 or done + failed == len(tasks)):
                log(f"progress {done}/{len(tasks)} runs, {time.time() - t0:.0f}s")
        log(f"DONE ran={done} failed={failed} stock_check_failed={stockfail} wall={time.time() - t0:.0f}s")
        return 0 if failed == 0 and stockfail == 0 else 1
    finally:
        if A._driver_alive(PID_FILE, SCRIPT) == os.getpid():
            PID_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
