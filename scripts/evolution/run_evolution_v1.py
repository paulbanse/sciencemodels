"""evolution_v1 driver -- first look at the evolutionary curiosity loop (P-0012).

Design (Paul's rulings of 2026-12-07, recorded in P-0012)
---------------------------------------------------------
World: ``mgstd5`` landscape, N = 20, ADR-0003 clock (gamma = 0.933,
g = 0.25, tau_max = 80, ``fixed_span`` with founders' ages uniform over the
career window), harvest-conserving Gaussian refill at sigma = 5,
H = 4000 steps (50 generations of 80 steps, 2000 model-years).

Arms (40 seeds each):

- ``evo_pxv``          heritable curiosity, mutation SD 0.1, supervisor drawn
                       proportional to normalised prestige x normalised
                       visibility; founders c ~ U(0, 1).  The main loop.
- ``evo_pxv_sd0p32``   the same with mutation SD sqrt(0.1) = 0.316 (the literal
                       "variance 0.1" reading of the ruling).
- ``drift_uniform``    heritable curiosity, SD 0.1, supervisor drawn uniformly:
                       mutation + drift only, no selection (neutral reference).
- ``mixed_static``     no inheritance: founders and newcomers c ~ U(0, 1),
                       supervisor rule as in ``evo_pxv`` (the non-evolving
                       population; its births log measures the selection
                       pressure without heritability).
- ``homog_cXX``        homogeneous fixed curiosity c in {0.0, 0.1, ..., 1.0},
                       supervisor rule as in ``evo_pxv`` (yardsticks: harvest
                       of a population that sits at a given curiosity).

Outputs under ``data/evolution_v1/``: per-arm ``*_summary.csv`` (one row per
run), ``*_traj.csv`` (every 10 steps), ``*_births.csv`` (selection log, arms
with heterogeneous curiosity only), ``state/*.json`` checkpoints,
``probe/probe_results.json``, ``design.json``, ``run_log.txt``.

Run ``--probe`` first: identity (vs MyModel and vs GaussianRefillModel
sigma 6, bit-exact), stock conservation at sigma 5, constant population,
inheritance statistics, binding, timing.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
for _p in (REPO, SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from joblib import Parallel, delayed  # noqa: E402

from evolution_model import EvolutionModel, GaussianRefillModel  # noqa: E402
from sciencemodels import landscapes as L  # noqa: E402
from sciencemodels.model import (  # noqa: E402
    CANONICAL_AGENT_GENERATION_TIME,
    CANONICAL_TAU_MAX,
    CANONICAL_VANISHING_FACTOR,
    MyModel,
)

OUT = REPO / "data" / "evolution_v1"
CELLS_DIR = OUT / "cells"
STATE_DIR = OUT / "state"
PROBE_DIR = OUT / "probe"

SEEDS = list(range(40))
STEPS = 4000
RECORD_EVERY = 10
GENERATION_STEPS = CANONICAL_TAU_MAX  # 80 steps = 40 years
LATE_WINDOW = 800  # last 10 generations
EARLY_WINDOW = 80  # first generation
REFILL_SIGMA = 5.0
MUTATION_SD = 0.1
LANDSCAPE = ("mgstd5", L.multipleGaussians, {"std": 5, "number_gaussians": 2})

FIXED = {
    "n_agents": 20,
    "epsilon": 0.1,
    "harvest": 0.02,
    "grid_size": 20,
    "use_distance": True,
    "vanishing_factor_for_prestige": CANONICAL_VANISHING_FACTOR,
    "use_visibility_reward": True,
    "knowledge_normalization": "share",
    "prestige_accrual": "harvested",
    "entry_prestige_stock": "prestige",
    "dyadic_mode": "off",
    "exit_mode": "fixed_span",
    "tau_max": CANONICAL_TAU_MAX,
    "agent_generation_time": CANONICAL_AGENT_GENERATION_TIME,
    "step_limit": STEPS,
}


def arm_list() -> list[dict]:
    pxv = "prestige_x_visibility"
    arms = [
        dict(arm="evo_pxv", supervisor_rule=pxv, inherit_curiosity=True,
             mutation_sd=MUTATION_SD, founders="uniform", curiosity=None),
        dict(arm="evo_pxv_sd0p32", supervisor_rule=pxv, inherit_curiosity=True,
             mutation_sd=float(np.sqrt(0.1)), founders="uniform", curiosity=None),
        dict(arm="drift_uniform", supervisor_rule="uniform", inherit_curiosity=True,
             mutation_sd=MUTATION_SD, founders="uniform", curiosity=None),
        dict(arm="mixed_static", supervisor_rule=pxv, inherit_curiosity=False,
             mutation_sd=0.0, founders="uniform", curiosity=None),
    ]
    for c10 in range(11):
        arms.append(dict(arm=f"homog_c{c10:02d}", supervisor_rule=pxv,
                         inherit_curiosity=False, mutation_sd=0.0,
                         founders="fixed", curiosity=c10 / 10))
    return arms


def params_for(arm: dict, seed: int, steps: int = STEPS) -> dict:
    _name, fn, gparams = LANDSCAPE
    p = dict(FIXED, step_limit=steps)
    p.update(
        cell_init_function=fn,
        generation_params=dict(gparams),
        agent_seed=seed,
        refill_sigma=REFILL_SIGMA,
        supervisor_rule=arm["supervisor_rule"],
        inherit_curiosity=arm["inherit_curiosity"],
        mutation_sd=arm["mutation_sd"],
        record_every=RECORD_EVERY,
    )
    if arm["founders"] == "uniform":
        p["agent_generation_function"] = L.uniform
        p["initial_curiosity"] = 0.5  # ignored by L.uniform
    else:
        p["initial_curiosity"] = arm["curiosity"]
    return p


def window_mean(values: np.ndarray, steps: np.ndarray, lo: int, hi: int) -> float:
    mask = (steps > lo) & (steps <= hi)
    return float(np.nanmean(values[mask])) if mask.any() else float("nan")


def run_one(arm: dict, seed: int, steps: int = STEPS) -> tuple[str, object]:
    try:
        model = EvolutionModel(**params_for(arm, seed, steps))
        for _ in range(steps):
            model.step(True)
        traj = model.trajectory
        mv = model.datacollector.get_model_vars_dataframe()
        corr = mv["Corr_prestige_ideal_merit"].to_numpy()[1:]
        explored = mv["explored_percentage"].to_numpy()[1:]
        st = np.array([r["step"] for r in traj])
        mean_c = np.array([r["mean_c"] for r in traj])
        low_c = np.array([r["share_c_below_0p3"] for r in traj])
        cluster = np.array([r["largest_cluster"] for r in traj])
        tiles = np.array([r["occupied_tiles"] for r in traj])
        flow_rate = np.array([r["flow_window"] for r in traj]) / RECORD_EVERY
        all_steps = np.arange(1, steps + 1)
        late_lo = steps - LATE_WINDOW
        for r in traj:  # attach the per-step reporters at the recorded steps
            r["corr_prestige_ideal"] = float(corr[r["step"] - 1])
            r["explored_share"] = float(explored[r["step"] - 1])
            r["arm"] = arm["arm"]
            r["seed"] = seed
        births = [
            dict(arm=arm["arm"], seed=seed, step=b[0], c_sup=b[1],
                 pop_mean_c=b[2], c_new=b[3], sup_draw_prob=b[4])
            for b in model.births
        ]
        sel = np.array([b["c_sup"] - b["pop_mean_c"] for b in births]) if births else np.array([])
        bsteps = np.array([b["step"] for b in births]) if births else np.array([])
        summary = {
            "arm": arm["arm"], "seed": seed, "steps": steps,
            "supervisor_rule": arm["supervisor_rule"],
            "inherit_curiosity": arm["inherit_curiosity"],
            "mutation_sd": arm["mutation_sd"],
            "fixed_curiosity": arm["curiosity"] if arm["curiosity"] is not None else float("nan"),
            "refill_sigma": REFILL_SIGMA,
            "mean_c_initial": traj[0]["mean_c"],
            "mean_c_late": window_mean(mean_c, st, late_lo, steps),
            "mean_c_final": float(mean_c[-1]),
            "share_low_c_late": window_mean(low_c, st, late_lo, steps),
            "flow_rate_early": window_mean(flow_rate, st, 0, EARLY_WINDOW),
            "flow_rate_late": window_mean(flow_rate, st, late_lo, steps),
            "cumulative_flow": float(model.cumulative_harvest_flow),
            "largest_cluster_late": window_mean(cluster, st, late_lo, steps),
            "occupied_tiles_late": window_mean(tiles, st, late_lo, steps),
            "corr_prestige_ideal_late": window_mean(corr, all_steps, late_lo, steps),
            "corr_prestige_ideal_mean": float(np.nanmean(corr)),
            "selection_diff_early": float(np.mean(sel[bsteps <= 4 * GENERATION_STEPS])) if sel.size else float("nan"),
            "selection_diff_late": float(np.mean(sel[bsteps > late_lo])) if sel.size else float("nan"),
            "final_stock": float(np.sum(model.grid.properties["knowledge"].data)),
            "n_agents_final": len(model._scientists),
            "n_births": len(model.births),
        }
        keep_births = arm["founders"] == "uniform"
        return "ok", (summary, traj, births if keep_births else [])
    except Exception:  # noqa: BLE001
        return "fail", traceback.format_exc()


# ------------------------------------------------------------------ proofs
def _row_diffs(a: dict, b: dict, skip=("sigma", "refill_mode")) -> list[str]:
    out = []
    for k in sorted(set(a) & set(b)):
        if k in skip:
            continue
        va, vb = a[k], b[k]
        if isinstance(va, (int, float, np.floating, np.integer)):
            if not (va == vb or (np.isnan(va) and np.isnan(vb))):
                out.append(k)
        elif va != vb:
            out.append(k)
    return out


def proof_identity() -> dict:
    """Defaults reproduce MyModel; refill_sigma=6 reproduces gaussian_s6."""
    out = {}
    base_arm = dict(supervisor_rule="prestige", inherit_curiosity=False,
                    mutation_sd=0.0, founders="fixed", curiosity=0.5)
    for seed in (0, 1):
        p = params_for(base_arm, seed, steps=200)
        for k in ("refill_sigma", "supervisor_rule", "inherit_curiosity",
                  "mutation_sd", "record_every"):
            p.pop(k)
        plain = MyModel(**p).run_mode_for_bulk()
        mine = EvolutionModel(**p).run_mode_for_bulk()
        d1 = _row_diffs(plain, mine)
        ref = GaussianRefillModel(refill_mode="gaussian_s6", **p).run_mode_for_bulk()
        mine6 = EvolutionModel(refill_sigma=6.0, **p).run_mode_for_bulk()
        d2 = _row_diffs(ref, mine6)
        assert not d1, f"seed {seed}: default EvolutionModel != MyModel on {d1[:6]}"
        assert not d2, f"seed {seed}: refill_sigma=6 != gaussian_s6 on {d2[:6]}"
        out[seed] = {"vs_MyModel_keys": len(set(plain) & set(mine)),
                     "vs_gaussian_s6_keys": len(set(ref) & set(mine6))}
    return out


def proof_mechanics() -> dict:
    """Conservation, constant N, inheritance statistics on the main arm."""
    arm = arm_list()[0]
    model = EvolutionModel(**params_for(arm, 0, steps=800))
    for _ in range(800):
        model.step(True)
    stock_err = abs(float(np.sum(model.grid.properties["knowledge"].data)) - 1.0)
    flow_err = abs(float(model.cumulative_refill_added - model.cumulative_harvest_flow))
    assert stock_err < 1e-9 and flow_err < 1e-9, (stock_err, flow_err)
    n_set = {r["n_agents"] for r in model.trajectory}
    assert n_set == {20}, f"population not constant: {n_set}"
    b = np.array([(x[1], x[3]) for x in model.births])
    assert np.all((b[:, 1] >= 0.0) & (b[:, 1] <= 1.0))
    interior = (b[:, 0] > 0.35) & (b[:, 0] < 0.65)
    delta = b[interior, 1] - b[:, 0][interior]
    assert interior.sum() >= 20, f"too few interior births ({interior.sum()})"
    assert 0.06 < delta.std() < 0.14 and abs(delta.mean()) < 0.05, (delta.mean(), delta.std())
    return {"stock_err": stock_err, "flow_err": flow_err, "population": sorted(n_set),
            "births": int(len(b)), "interior_births": int(interior.sum()),
            "mutation_mean": float(delta.mean()), "mutation_sd": float(delta.std())}


def proof_binding() -> dict:
    """The supervisor rule and the inheritance switch each move the dynamics."""
    arms = {a["arm"]: a for a in arm_list()}
    res = {}
    for name in ("evo_pxv", "drift_uniform", "mixed_static"):
        st, payload = run_one(arms[name], 0, steps=400)
        assert st == "ok", payload
        res[name] = payload[0]
    keys = ("mean_c_final", "cumulative_flow", "largest_cluster_late")
    for a, b in (("evo_pxv", "drift_uniform"), ("evo_pxv", "mixed_static")):
        moved = [k for k in keys if res[a][k] != res[b][k]]
        assert moved, f"binding failed: {a} vs {b}"
    return {k: {kk: res[k][kk] for kk in keys} for k in res}


def probe_timing() -> dict:
    t0 = time.time()
    st, _ = run_one(arm_list()[0], 0, steps=400)
    return {"evo_pxv_400_steps_s": round(time.time() - t0, 2), "status": st}


# --------------------------------------------------------------- the sweep
def _write_csv(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(tmp, newline="") as fh:
        n_back = sum(1 for _ in csv.DictReader(fh))
    assert n_back == len(rows), f"{path.name}: wrote {len(rows)}, read {n_back}"
    os.replace(tmp, path)


def run_arm(arm: dict, n_jobs: int, log) -> dict:
    tag = arm["arm"]
    state_path = STATE_DIR / f"{tag}.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text())
        if state.get("status") == "ok":
            log(f"SKIP {tag} (already ok)")
            return state
    t0 = time.time()
    results = Parallel(n_jobs=n_jobs, return_as="list")(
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
        _write_csv(CELLS_DIR / f"{tag}_summary.csv", summaries)
        _write_csv(CELLS_DIR / f"{tag}_traj.csv", trajs)
        if births:
            _write_csv(CELLS_DIR / f"{tag}_births.csv", births)
    entry = {"arm": tag, "status": status, "params": {k: v for k, v in arm.items()},
             "seeds_ok": len(summaries), "seeds_failed": len(errors), "errors": errors,
             "wall_s": round(time.time() - t0, 1),
             "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entry, indent=1))
    os.replace(tmp, state_path)
    log(f"ARM {tag} -> {status} seeds_ok={len(summaries)}/{len(SEEDS)} wall={entry['wall_s']}s"
        + (f" ERRORS={list(errors)}" if errors else ""))
    return entry


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=18)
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
        log("PROBE start")
        res = {"identity": proof_identity()}
        log(f"PROBE identity ok: {res['identity']}")
        res["mechanics"] = proof_mechanics()
        log(f"PROBE mechanics ok: {res['mechanics']}")
        res["binding"] = proof_binding()
        log(f"PROBE binding ok: {res['binding']}")
        res["timing"] = probe_timing()
        log(f"PROBE timing: {res['timing']}")
        (PROBE_DIR / "probe_results.json").write_text(json.dumps(res, indent=1, default=str))
        return 0

    arms = arm_list()
    design = {
        "schema": "evolution_v1",
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "arms": arms, "seeds": len(SEEDS), "steps": STEPS,
        "record_every": RECORD_EVERY, "late_window": LATE_WINDOW,
        "generation_steps": GENERATION_STEPS, "refill_sigma": REFILL_SIGMA,
        "landscape": {"name": LANDSCAPE[0], "fn": LANDSCAPE[1].__name__, "params": LANDSCAPE[2]},
        "fixed": {k: (float(v) if isinstance(v, np.floating) else v) for k, v in FIXED.items()},
        "source_sha256_16": {
            p.name: _sha(p) for p in (
                SCRIPT_DIR / "evolution_model.py", SCRIPT_DIR / "run_evolution_v1.py",
                REPO / "scripts" / "refill_gaussian" / "run_refill_gaussian.py",
                REPO / "sciencemodels" / "model.py", REPO / "sciencemodels" / "agents.py",
            )
        },
        "n_jobs": args.n_jobs,
    }
    (OUT / "design.json").write_text(json.dumps(design, indent=1, default=str))
    t0 = time.time()
    log(f"sweep start: arms={len(arms)} seeds={len(SEEDS)} runs={len(arms) * len(SEEDS)} "
        f"steps={STEPS} n_jobs={args.n_jobs}")
    states = [run_arm(arm, args.n_jobs, log) for arm in arms]
    n_ok = sum(s["status"] == "ok" for s in states)
    runs_ok = sum(s["seeds_ok"] for s in states)
    log(f"DONE arms_ok={n_ok}/{len(arms)} runs_ok={runs_ok}/{len(arms) * len(SEEDS)} "
        f"wall={time.time() - t0:.0f}s")
    return 0 if n_ok == len(arms) else 1


if __name__ == "__main__":
    raise SystemExit(main())
