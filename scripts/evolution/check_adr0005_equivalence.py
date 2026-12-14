"""Checks for the core ``ADR-0005`` refill modes (Paul, 2026-12-14: make sure the codes do the same thing).

Every check compares stored runs record for record: all trajectory keys must
be equal as floats, with no tolerance.

1. **The refactor and the core change leave stored runs unchanged.**
   ``EvolutionModel`` (the selection loop now in a mixin; ``MyModel`` now has
   the refill hooks) against the stored Gaussian-refill runs of
   ``data/article_figures/runs``.  The first run of this script, on
   2026-12-14, also replayed ``newpeak_model.NewPeakModel`` against the
   stored new-peak runs (identical); its output is kept as
   ``data/adr0005_checks/equivalence_with_newpeak_model.json``, and the class
   was then retired (commit ``043fa2b`` has it).
2. **Core ``gaussian_neighbour`` equals the legacy Gaussian refill.**
   ``SelectionModel(refill_mode="gaussian_neighbour", refill_sigma=5)``
   against the same stored Gaussian-refill runs.
3. **Core ``potential_landscape`` equals new-peak refilling.**
   ``SelectionModel(refill_mode="potential_landscape")`` against the stored
   new-peak runs, potential draws included; and ``run_article_figures.simulate``
   (driver rewritten for the core mode) against the stored run files, every
   field but the wall time.
4. **Core ``off`` equals the selection loop without refill.**
   ``SelectionModel(refill_mode="off")`` against
   ``EvolutionModel(refill_sigma=None)``.
4b. **The two evolution lines are one model.**  Jakob's
   ``DarwinianModel`` (``scripts/darwinian_curiosity``, Part A baseline:
   ``prestige_visibility`` fitness, N = 20, no refill; sigma_c 0.05 and
   0.1, seeds 0-5, both of his landscapes: 24 runs) against
   ``SelectionModel(zero_weight_pick="first", refill_mode="off")``: the
   curiosities and the knowledge map after every one of 800 steps.  Importing
   his driver creates its empty output folders; they are removed at the end
   if they did not exist before.
5. **Stock at every step (``ADR-0005`` enforcement).**
   - Each mode runs 300 steps.
   - ``random_cells``, ``gaussian_neighbour`` and ``potential_landscape``:
     ``|sum K - K_tot| <= 1e-12`` after every step.
   - ``periodic_peak``: the stock returns to ``K_tot`` at every respawn, and
     ``sum K + accumulated = K_tot`` after every step.
   - ``off``: the stock never rises.
   - In every mode, the refill added equals the harvest (``off``: nothing
     added).

The stored new-peak runs are read from
``data/article_figures_potential_landscape`` (``data/article_figures_newpeak``
before the 2026-12-14 rename, which the script still accepts).

Output: ``data/adr0005_checks/equivalence.json``.  Lowest priority, 12 cores.
"""
from __future__ import annotations

import json
import os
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

import warnings  # noqa: E402

warnings.filterwarnings("ignore")

from joblib import Parallel, delayed  # noqa: E402

import run_article_figures as A  # noqa: E402
from evolution_model import EvolutionModel, SelectionModel  # noqa: E402

OUT = REPO / "data" / "adr0005_checks" / "equivalence.json"
GAUSS_RUNS = REPO / "data" / "article_figures" / "runs"
POT_RUNS = next((d for d in (REPO / "data" / "article_figures_potential_landscape" / "runs",
                             REPO / "data" / "article_figures_newpeak" / "runs") if d.is_dir()), None)
GAUSS_CASES = [("pvis_van", 3), ("lottery", 1), ("homog_c05", 0), ("hetero", 7)]
POT_CASES = [("pvis_van", 0), ("hetero", 2), ("homog_c03", 1), ("lottery", 5)]
DRIVER_CASES = [("pvis_van", 11), ("homog_c00", 0), ("homog_c10", 39)]
DARWIN_CASES = [(land, seed, sd) for land in ("mgstd5", "noisypr5") for seed in range(6)
                for sd in (0.05, 0.1)]
DARWIN_DIR = REPO / "scripts" / "darwinian_curiosity"
STOCK_STEPS = 300


def _arm(name: str) -> dict:
    """Arm dict of the Gaussian-refill article sweep (the new-peak arms add ``refill``)."""
    return next(a for a in A.arm_list() if a["arm"] == name)


def _traj(model, keys) -> dict:
    return {k: [r[k] for r in model.trajectory] for k in keys}


def _same(new: dict, ref: dict, keys) -> list[str]:
    return [k for k in keys if [float(v) for v in new[k]] != [float(v) for v in ref[k]]]


def run_case(kind: str, arm_name: str, seed: int) -> dict:
    t0 = time.time()
    keys = list(A.TRAJ_KEYS)
    if kind in ("legacy_gaussian", "core_gaussian"):
        ref = json.loads((GAUSS_RUNS / arm_name / f"seed_{seed:02d}.json").read_text())
        p = A.params_for(_arm(arm_name), seed)
        if kind == "legacy_gaussian":
            m = EvolutionModel(**p)
        else:
            p["refill_mode"] = "gaussian_neighbour"  # refill_sigma (5) is already in p
            m = SelectionModel(**p)
        for _ in range(A.STEPS):
            m.step(True)
        diff = _same(_traj(m, keys), ref["traj"], keys)
        extra = {}
    elif kind == "core_potential":
        ref = json.loads((POT_RUNS / arm_name / f"seed_{seed:02d}.json").read_text())
        keys = keys + ["potential_cycle", "potential_left"]
        p = A.params_for(_arm(arm_name), seed)
        p.update(refill_sigma=None, refill_mode="potential_landscape")
        m = SelectionModel(**p)
        for _ in range(A.STEPS):
            m.step(True)
        switches = [list(s) for s in m.refill_events]
        diff = _same(_traj(m, keys), ref["traj"], keys)
        extra = {"potential_switches_equal": switches == ref["potential_switches"],
                 "refill_added_equal": float(m.cumulative_refill_added) == ref["cumulative_refill_added"]}
    elif kind == "driver_potential":
        ref = json.loads((POT_RUNS / arm_name / f"seed_{seed:02d}.json").read_text())
        arm = next(a for a in A.arm_list("mgstd5", A.POTENTIAL) if a["arm"] == arm_name)
        new = json.loads(json.dumps(A.simulate(arm, seed)))
        ref.pop("wall_s", None)
        diff = sorted(k for k in set(ref) | set(new) if ref.get(k) != new.get(k))
        extra = {"compared": "every field of the stored run file but wall_s"}
    elif kind == "core_off_vs_legacy_off":
        p = A.params_for(_arm(arm_name), seed, 200)
        p["refill_sigma"] = None
        a = EvolutionModel(**p)
        p2 = dict(p, refill_mode="off")
        b = SelectionModel(**p2)
        for _ in range(200):
            a.step(True)
            b.step(True)
        diff = _same(_traj(b, keys), _traj(a, keys), keys)
        extra = {}
    else:
        raise ValueError(kind)
    return {"kind": kind, "arm": arm_name, "seed": seed, "identical": not diff,
            "differing_keys": diff, "wall_s": round(time.time() - t0, 1), **extra}


def darwin_case(landscape: str, seed: int, sigma: float, steps: int = 800) -> dict:
    """``DarwinianModel`` against ``SelectionModel`` after every step."""
    t0 = time.time()
    if str(DARWIN_DIR) not in sys.path:
        sys.path.insert(0, str(DARWIN_DIR))
    import run_darwinian_curiosity as D
    cell = dict(fitness="prestige_visibility", landscape=landscape, sigma_c=sigma,
                inherit_curiosity=True, alpha=1.0, p_reloc=0.0, gamma=float(D.GAMMA),
                epsilon_junior=None, r_spawn="exact")
    p = D.params_for(cell, seed)
    p["step_limit"] = steps
    a = D.DarwinianModel(**p)
    q = {k: v for k, v in p.items() if k not in
         ("fitness", "inherit_curiosity", "sigma_c", "alpha", "p_reloc", "epsilon_junior", "r_spawn")}
    q.update(supervisor_rule="prestige", fitness_prestige_stock="prestige_visibility",
             inherit_curiosity=True, mutation_sd=sigma, zero_weight_pick="first",
             refill_mode="off", record_every=10)
    b = SelectionModel(**q)
    first = None
    for t in range(steps):
        a.step(True)
        b.step(True)
        if ([float(x.curiosity) for x in a._scientists] != [float(x.curiosity) for x in b._scientists]
                or not np.array_equal(a.grid.properties["knowledge"].data,
                                      b.grid.properties["knowledge"].data)):
            first = t + 1
            break
    return {"kind": "darwinian_vs_selection", "arm": f"prestige_visibility_{landscape}_sd{sigma}",
            "seed": seed, "identical": first is None, "differing_keys": [] if first is None else
            [f"curiosities or knowledge map from step {first}"], "steps": steps,
            "wall_s": round(time.time() - t0, 1)}


def stock_case(mode: str, landscape: str, seed: int) -> dict:
    """Stock after every step for one mode (``pvis_van`` arm, N = 50)."""
    from sciencemodels import landscapes as L
    p = A.params_for(_arm("pvis_van"), seed, STOCK_STEPS)
    p["refill_sigma"] = 5.0 if mode == "gaussian_neighbour" else None
    p["refill_mode"] = mode
    if landscape == "noisypr5":
        p["cell_init_function"] = L.noisyGaussian
        p["generation_params"] = {"prop_random": 5, "std": 5, "std_curiosity": 0.1}
    m = SelectionModel(**p)
    eng = m._refill_engine
    k_tot = eng.stock_total
    worst, worst_respawn, rose = 0.0, 0.0, False
    last = float(np.sum(m.grid.properties["knowledge"].data))
    for _ in range(STOCK_STEPS):
        m.step(True)
        s = float(np.sum(m.grid.properties["knowledge"].data))
        if mode == "off":
            rose = rose or s > last + 1e-15
        elif mode == "periodic_peak":
            worst = max(worst, abs(s + float(eng._step_acc) - k_tot))
            if m.steps % eng.period == 0:
                worst_respawn = max(worst_respawn, abs(s - k_tot))
        else:
            worst = max(worst, abs(s - k_tot))
        last = s
    out = {"mode": mode, "landscape": landscape, "seed": seed, "steps": STOCK_STEPS,
           "k_tot": k_tot, "max_abs_error_per_step": worst,
           "refill_minus_harvest": float(eng.added - eng.harvested) if mode != "off" else None,
           "events": len(eng.events)}
    if mode == "periodic_peak":
        out["max_abs_error_at_respawn"] = worst_respawn
        out["max_abs_error_per_step_note"] = "sum K + accumulated harvest - K_tot"
        out["respawns"] = [[e[0], list(e[1]), e[2]] for e in eng.events]
    if mode == "off":
        out["stock_ever_rose"] = rose
        out["refill_added"] = float(eng.added)
    out["pass"] = ((worst <= 1e-12 and (mode != "periodic_peak" or worst_respawn <= 1e-12)
                    and (mode == "off" or abs(out["refill_minus_harvest"]) <= 1e-12))
                   if mode != "off" else (not rose and eng.added == 0.0))
    return out


def main() -> int:
    os.nice(19 - os.nice(0))
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:12])
    tasks = ([delayed(run_case)("legacy_gaussian", a, s) for a, s in GAUSS_CASES]
             + [delayed(run_case)("core_gaussian", a, s) for a, s in GAUSS_CASES]
             + [delayed(run_case)("core_off_vs_legacy_off", "pvis_van", 4)]
             + [delayed(darwin_case)(land, s, sd) for land, s, sd in DARWIN_CASES])
    if POT_RUNS is not None:
        tasks += ([delayed(run_case)("core_potential", a, s) for a, s in POT_CASES]
                  + [delayed(run_case)("driver_potential", a, s) for a, s in DRIVER_CASES])
    stock = [delayed(stock_case)(mode, land, 0)
             for mode in ("off", "random_cells", "gaussian_neighbour", "periodic_peak", "potential_landscape")
             for land in ("mgstd5", "noisypr5")]
    t0 = time.time()
    darwin_before = {p.name for p in (REPO / "data").glob("darwinian*")}
    res = Parallel(n_jobs=12)(tasks + stock)
    for d in sorted((REPO / "data").glob("darwinian*")):
        if d.name not in darwin_before:  # empty folders made by importing Jakob's driver
            for sub in sorted(d.rglob("*"), key=lambda x: -len(x.parts)) + [d]:
                if sub.is_dir() and not any(sub.iterdir()):
                    sub.rmdir()
    cases, stocks = res[:len(tasks)], res[len(tasks):]
    out = {"written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "stored_potential_runs": None if POT_RUNS is None else str(POT_RUNS.relative_to(REPO)),
           "all_identical": all(bool(c["identical"]) and c.get("potential_switches_equal", True)
                                and c.get("refill_added_equal", True) for c in cases),
           "all_stock_checks_pass": all(s["pass"] for s in stocks),
           "cases": cases, "stock": stocks, "wall_s": round(time.time() - t0, 1)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=lambda o: o.item()))  # NumPy scalars
    print(json.dumps({k: out[k] for k in ("all_identical", "all_stock_checks_pass", "wall_s")}))
    return 0 if out["all_identical"] and out["all_stock_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
