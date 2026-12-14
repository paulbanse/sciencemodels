"""evolution_v2 driver -- three levers on the harvest cost of curiosity selection.

Follow-up to ``evolution_v1`` (P-0012).  Paul (2026-12-07): the v1 harvest
loss (-7.4% against the non-evolving population) came from a conservative
setup; try (a) a bigger population, (b) recency-weighted ("vanishing")
prestige in the fitness weight, (c) visibility alone as the fitness weight.

World as ``evolution_v1`` (``mgstd5``, ADR-0003 clock, ``fixed_span``,
harvest-conserving Gaussian refill sigma = 5, heritable curiosity with
mutation SD 0.1, founders c ~ U(0, 1), H = 4000 steps = 50 generations),
except for the two factors below.

- **Population size** N in {20, 40, 80} on the same 20 x 20 grid, so density
  grows with N.  The arrival rate scales as g = N / tau_max, so a career
  still lasts tau_max = 80 steps (40 years) under ``fixed_span`` and one
  generation still replaces N scientists (N = 20 gives the canonical
  g = 0.25).
- **Fitness weight (supervisor rule)**:
  ``pxv``    cumulative prestige x visibility (the v1 rule),
  ``pvis``   the model's ``prestige_visibility`` stock alone (added
             2026-12-08 at Paul's request: each harvest is credited as
             the mean over the other scientists of harvest^c_j x V^(1 - c_j),
             i.e. output as the peers value it with their own curiosity),
  ``vanpxv`` prestige_vanishing x visibility (recency-weighted output,
             the model's gamma = 0.933 per step, memory about 15 steps),
  ``vis``    visibility alone.
  Visibility is the agent's unweighted peer proximity in every rule.

Arms (``*_n<N>``):

- ``evo_<rule>_n<N>``   heritable curiosity, the loop under test.
- ``mixed_<rule>_n<N>`` non-evolving reference: founders and newcomers
                        c ~ U(0, 1), same rule (the rule still places each
                        newcomer on its supervisor's tile).  The loss is
                        evo / mixed - 1, seed-paired.
- ``drift_n<N>``        heritable curiosity, uniform supervisor (no selection).
- ``homog_cXX_n<N>``    fixed curiosity c in {0.1, 0.3, 0.5, 1.0}, pxv rule
                        (yardsticks for N > 20).

The N = 20 pxv, drift and homogeneous arms are ``evolution_v1``'s and are not
re-run; the probe re-runs two of them and checks bit-identity with that
archive.  Seeds: 40 for N = 20 and N = 40, the first 20 for N = 80 (a run at
N = 80 averages over four times as many scientists).

Outputs under ``data/evolution_v2/`` with the v1 layout: per-arm
``*_summary.csv``, ``*_traj.csv`` (every 10 steps), ``*_births.csv``
(heterogeneous arms), ``state/*.json`` checkpoints, ``probe/``,
``design.json``, ``run_log.txt``.
"""
from __future__ import annotations

import argparse
import json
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

import run_evolution_v1 as V1  # noqa: E402  read-only reuse of the v1 world
from evolution_model import EvolutionModel  # noqa: E402
from sciencemodels import landscapes as L  # noqa: E402

OUT = REPO / "data" / "evolution_v2"
CELLS_DIR = OUT / "cells"
STATE_DIR = OUT / "state"
PROBE_DIR = OUT / "probe"
V1_CELLS = REPO / "data" / "evolution_v1" / "cells"

STEPS = V1.STEPS
RECORD_EVERY = V1.RECORD_EVERY
GENERATION_STEPS = V1.GENERATION_STEPS
LATE_WINDOW = V1.LATE_WINDOW
EARLY_WINDOW = V1.EARLY_WINDOW
MID_WINDOW = (800, 2400)  # generations 11-30, where the v1 loss peaked
REFILL_SIGMA = V1.REFILL_SIGMA
MUTATION_SD = V1.MUTATION_SD
SEEDS_BY_N = {20: list(range(40)), 40: list(range(40)), 80: list(range(20))}

RULES = {
    "pxv": ("prestige_x_visibility", "prestige"),
    "vanpxv": ("prestige_x_visibility", "prestige_vanishing"),
    "vis": ("visibility", "prestige"),
    "pvis": ("prestige", "prestige_visibility"),
}
YARDSTICK_C = (0.1, 0.3, 0.5, 1.0)


def _arm(name, n, rule, inherit, founders, curiosity=None, supervisor_rule=None,
         stock="prestige"):
    if supervisor_rule is None:
        supervisor_rule, stock = RULES[rule]
    return dict(arm=name, n_agents=n, rule=rule, supervisor_rule=supervisor_rule,
                fitness_prestige_stock=stock, inherit_curiosity=inherit,
                mutation_sd=MUTATION_SD if inherit else 0.0,
                founders=founders, curiosity=curiosity)


def arm_list() -> list[dict]:
    """All arms, in run order (the most informative first).

    The ``pvis`` arms were added on 2026-12-08 when the sweep was resumed
    after 9 completed arms; finished arms are skipped through their
    checkpoints, so the pvis pairs run first on the resume.
    """
    arms = []
    for rule in ("vis", "vanpxv"):
        arms.append(_arm(f"evo_{rule}_n20", 20, rule, True, "uniform"))
        arms.append(_arm(f"mixed_{rule}_n20", 20, rule, False, "uniform"))
    for n in (20, 80):
        arms.append(_arm(f"evo_pvis_n{n}", n, "pvis", True, "uniform"))
        arms.append(_arm(f"mixed_pvis_n{n}", n, "pvis", False, "uniform"))
    for n in (80, 40):
        for rule in ("pxv", "vis", "vanpxv", "pvis"):
            if n == 80 and rule == "pvis":
                continue  # queued above
            arms.append(_arm(f"evo_{rule}_n{n}", n, rule, True, "uniform"))
            arms.append(_arm(f"mixed_{rule}_n{n}", n, rule, False, "uniform"))
        arms.append(_arm(f"drift_n{n}", n, "uniform", True, "uniform",
                         supervisor_rule="uniform"))
        arms.append(_arm(f"homog_c10_n{n}", n, "pxv", False, "fixed", curiosity=1.0))
    for n in (80, 40):
        for c in YARDSTICK_C[:-1]:
            arms.append(_arm(f"homog_c{round(c * 10):02d}_n{n}", n, "pxv", False,
                             "fixed", curiosity=c))
    return arms


def params_for(arm: dict, seed: int, steps: int = STEPS) -> dict:
    n = arm["n_agents"]
    _name, fn, gparams = V1.LANDSCAPE
    p = dict(V1.FIXED, step_limit=steps, n_agents=n,
             agent_generation_time=n / V1.FIXED["tau_max"])
    p.update(
        cell_init_function=fn,
        generation_params=dict(gparams),
        agent_seed=seed,
        refill_sigma=REFILL_SIGMA,
        supervisor_rule=arm["supervisor_rule"],
        fitness_prestige_stock=arm["fitness_prestige_stock"],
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
        late_lo = steps - LATE_WINDOW
        wm = V1.window_mean
        for r in traj:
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
        ages = np.array([float(a.age) for a in model._scientists])
        summary = {
            "arm": arm["arm"], "seed": seed, "steps": steps,
            "n_agents": arm["n_agents"], "rule": arm["rule"],
            "supervisor_rule": arm["supervisor_rule"],
            "fitness_prestige_stock": arm["fitness_prestige_stock"],
            "agent_generation_time": model.agent_generation_time,
            "inherit_curiosity": arm["inherit_curiosity"],
            "mutation_sd": arm["mutation_sd"],
            "fixed_curiosity": arm["curiosity"] if arm["curiosity"] is not None else float("nan"),
            "refill_sigma": REFILL_SIGMA,
            "mean_c_initial": traj[0]["mean_c"],
            "mean_c_mid": wm(mean_c, st, *MID_WINDOW),
            "mean_c_late": wm(mean_c, st, late_lo, steps),
            "mean_c_final": float(mean_c[-1]),
            "share_low_c_late": wm(low_c, st, late_lo, steps),
            "flow_rate_early": wm(flow_rate, st, 0, EARLY_WINDOW),
            "flow_rate_mid": wm(flow_rate, st, *MID_WINDOW),
            "flow_rate_late": wm(flow_rate, st, late_lo, steps),
            "cumulative_flow": float(model.cumulative_harvest_flow),
            "largest_cluster_late": wm(cluster, st, late_lo, steps),
            "occupied_tiles_late": wm(tiles, st, late_lo, steps),
            "corr_prestige_ideal_late": wm(corr, np.arange(1, steps + 1), late_lo, steps),
            "selection_diff_early": float(np.mean(sel[bsteps <= 4 * GENERATION_STEPS])) if sel.size else float("nan"),
            "selection_diff_late": float(np.mean(sel[bsteps > late_lo])) if sel.size else float("nan"),
            "final_stock": float(np.sum(model.grid.properties["knowledge"].data)),
            "n_agents_final": len(model._scientists),
            "n_births": len(model.births),
            "max_age_final": float(ages.max()),
            "mean_age_final": float(ages.mean()),
        }
        keep_births = arm["founders"] == "uniform"
        return "ok", (summary, traj, births if keep_births else [])
    except Exception:  # noqa: BLE001
        return "fail", traceback.format_exc()


# ------------------------------------------------------------------ proofs
def proof_v1_reproduction() -> dict:
    """At N = 20 the v2 parameter builder and the edited model reproduce the
    archived evolution_v1 runs bit-for-bit (full 4000 steps, seed 0)."""
    import csv
    out = {}
    pairs = (("evo_pxv", _arm("x", 20, "pxv", True, "uniform")),
             ("mixed_static", _arm("x", 20, "pxv", False, "uniform")))
    for v1_name, arm in pairs:
        with open(V1_CELLS / f"{v1_name}_summary.csv", newline="") as fh:
            ref = next(r for r in csv.DictReader(fh) if r["seed"] == "0")
        st, payload = run_one(arm, 0)
        assert st == "ok", payload
        mine = payload[0]
        keys = [k for k in ref if k in mine and k not in ("arm",)]
        bad = []
        for k in keys:
            rv, mv_ = ref[k], mine[k]
            if isinstance(mv_, bool) or isinstance(mv_, str):
                same = str(mv_) == rv
            else:
                same = float(rv) == float(mv_) or (np.isnan(float(rv)) and np.isnan(float(mv_)))
            if not same:
                bad.append(k)
        assert not bad, f"{v1_name}: v2 differs from the v1 archive on {bad}"
        out[v1_name] = {"keys_compared": len(keys)}
    return out


def proof_mechanics() -> dict:
    """N = 80: constant population, arrival rate, career length, conservation."""
    arm = _arm("x", 80, "vis", True, "uniform")
    steps = 400
    model = EvolutionModel(**params_for(arm, 0, steps=steps))
    for _ in range(steps):
        model.step(True)
    stock_err = abs(float(np.sum(model.grid.properties["knowledge"].data)) - 1.0)
    flow_err = abs(float(model.cumulative_refill_added - model.cumulative_harvest_flow))
    assert stock_err < 1e-9 and flow_err < 1e-9, (stock_err, flow_err)
    n_set = {r["n_agents"] for r in model.trajectory}
    assert n_set == {80}, f"population not constant: {n_set}"
    births_in_run = sum(1 for b in model.births if b[0] >= 1)
    assert abs(births_in_run - steps) <= 1, f"g = 1 should give one birth per step, got {births_in_run}"
    ages = np.array([float(a.age) for a in model._scientists])
    assert ages.max() <= 65.5 and ages.min() >= 25.0, (ages.min(), ages.max())
    # visibility-rule weights are V / mean V on the live roster
    roster = list(model._scientists)
    w = model._supervisor_weights(roster)
    v = np.array([float(a.visibility) for a in roster])
    assert np.allclose(w, v / v.mean()), "visibility weights != V / mean V"
    return {"stock_err": stock_err, "flow_err": flow_err, "population": sorted(n_set),
            "births_in_run": births_in_run, "age_min": float(ages.min()),
            "age_max": float(ages.max()), "age_mean": float(ages.mean())}


def proof_binding() -> dict:
    """Each rule moves the dynamics away from pxv (N = 20, 400 steps)."""
    res = {}
    for rule in ("pxv", "vanpxv", "vis"):
        st, payload = run_one(_arm(f"evo_{rule}", 20, rule, True, "uniform"), 0, steps=400)
        assert st == "ok", payload
        res[rule] = payload[0]
    keys = ("mean_c_final", "cumulative_flow", "largest_cluster_late")
    for other in ("vanpxv", "vis"):
        moved = [k for k in keys if res["pxv"][k] != res[other][k]]
        assert moved, f"binding failed: pxv vs {other}"
    return {k: {kk: res[k][kk] for kk in keys} for k in res}


def proof_pvis() -> dict:
    """The pvis rule draws on prestige_visibility, through the logged path,
    for both the evolving and the non-evolving arm, and binds."""
    res = {}
    for name, inherit in (("evo", True), ("mixed", False)):
        model = EvolutionModel(**params_for(_arm("x", 20, "pvis", inherit, "uniform"), 0, steps=400))
        for _ in range(400):
            model.step(True)
        roster = list(model._scientists)
        w = model._supervisor_weights(roster)
        pv = np.array([float(a.prestige_visibility) for a in roster])
        assert np.array_equal(w, pv), f"{name}: pvis weights != prestige_visibility"
        assert len(model.births) >= 99, f"{name}: births not logged ({len(model.births)})"
        res[name] = {"births_logged": len(model.births),
                     "mean_c_final": model.trajectory[-1]["mean_c"]}
    st, payload = run_one(_arm("x", 20, "pxv", True, "uniform"), 0, steps=400)
    assert st == "ok" and payload[0]["mean_c_final"] != res["evo"]["mean_c_final"], "pvis does not bind"
    res["pxv_mean_c_final"] = payload[0]["mean_c_final"]
    return res


def probe_timing() -> dict:
    out = {}
    for n in (20, 40, 80):
        t0 = time.time()
        st, _ = run_one(_arm("x", n, "vis", True, "uniform"), 0, steps=400)
        out[f"n{n}_400_steps_s"] = round(time.time() - t0, 2)
        assert st == "ok"
    return out


# --------------------------------------------------------------- the sweep
def run_arm(arm: dict, n_jobs: int, log) -> dict:
    tag = arm["arm"]
    seeds = SEEDS_BY_N[arm["n_agents"]]
    state_path = STATE_DIR / f"{tag}.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text())
        if state.get("status") == "ok":
            log(f"SKIP {tag} (already ok)")
            return state
    t0 = time.time()
    results = Parallel(n_jobs=n_jobs, return_as="list")(
        delayed(run_one)(arm, s) for s in seeds
    )
    summaries, trajs, births, errors = [], [], [], {}
    for seed, (status, payload) in zip(seeds, results):
        if status == "ok":
            summaries.append(payload[0])
            trajs.extend(payload[1])
            births.extend(payload[2])
        else:
            errors[str(seed)] = str(payload)[-2000:]
    status = "ok" if len(summaries) == len(seeds) else ("partial" if summaries else "crashed")
    if summaries:
        V1._write_csv(CELLS_DIR / f"{tag}_summary.csv", summaries)
        V1._write_csv(CELLS_DIR / f"{tag}_traj.csv", trajs)
        if births:
            V1._write_csv(CELLS_DIR / f"{tag}_births.csv", births)
    entry = {"arm": tag, "status": status, "params": dict(arm),
             "seeds_ok": len(summaries), "seeds_failed": len(errors), "errors": errors,
             "wall_s": round(time.time() - t0, 1),
             "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entry, indent=1))
    tmp.replace(state_path)
    log(f"ARM {tag} -> {status} seeds_ok={len(summaries)}/{len(seeds)} wall={entry['wall_s']}s"
        + (f" ERRORS={list(errors)}" if errors else ""))
    return entry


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
        res = {"v1_reproduction": proof_v1_reproduction()}
        log(f"PROBE v1 reproduction ok: {res['v1_reproduction']}")
        res["mechanics"] = proof_mechanics()
        log(f"PROBE mechanics ok: {res['mechanics']}")
        res["binding"] = proof_binding()
        log(f"PROBE binding ok: {res['binding']}")
        res["pvis"] = proof_pvis()
        log(f"PROBE pvis ok: {res['pvis']}")
        res["timing"] = probe_timing()
        log(f"PROBE timing: {res['timing']}")
        (PROBE_DIR / "probe_results.json").write_text(json.dumps(res, indent=1, default=str))
        return 0

    arms = arm_list()
    n_runs = sum(len(SEEDS_BY_N[a["n_agents"]]) for a in arms)
    design = {
        "schema": "evolution_v2",
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "arms": arms, "seeds_by_n": {str(k): len(v) for k, v in SEEDS_BY_N.items()},
        "steps": STEPS, "record_every": RECORD_EVERY, "late_window": LATE_WINDOW,
        "mid_window": list(MID_WINDOW), "generation_steps": GENERATION_STEPS,
        "refill_sigma": REFILL_SIGMA, "mutation_sd": MUTATION_SD,
        "agent_generation_time": "n_agents / tau_max",
        "landscape": {"name": V1.LANDSCAPE[0], "fn": V1.LANDSCAPE[1].__name__,
                      "params": V1.LANDSCAPE[2]},
        "fixed": {k: (float(v) if isinstance(v, np.floating) else v)
                  for k, v in V1.FIXED.items() if k not in ("n_agents", "agent_generation_time")},
        "reused_from_evolution_v1": ["evo_pxv", "mixed_static", "drift_uniform", "homog_c00..c10"],
        "source_sha256_16": {
            p.name: V1._sha(p) for p in (
                SCRIPT_DIR / "evolution_model.py", SCRIPT_DIR / "run_evolution_v2.py",
                SCRIPT_DIR / "run_evolution_v1.py",
                REPO / "scripts" / "refill_gaussian" / "run_refill_gaussian.py",
                REPO / "sciencemodels" / "model.py", REPO / "sciencemodels" / "agents.py",
            )
        },
        "n_jobs": args.n_jobs,
    }
    prev = OUT / "design.json"
    if prev.is_file():  # keep the design of every (re)start
        hist = OUT / "design_history"
        hist.mkdir(exist_ok=True)
        stamp = json.loads(prev.read_text()).get("written_at", "unknown").replace(":", "")
        prev.replace(hist / f"design_{stamp}.json")
    (OUT / "design.json").write_text(json.dumps(design, indent=1, default=str))
    t0 = time.time()
    log(f"sweep start: arms={len(arms)} runs={n_runs} steps={STEPS} n_jobs={args.n_jobs}")
    states = [run_arm(arm, args.n_jobs, log) for arm in arms]
    n_ok = sum(s["status"] == "ok" for s in states)
    runs_ok = sum(s["seeds_ok"] for s in states)
    log(f"DONE arms_ok={n_ok}/{len(arms)} runs_ok={runs_ok}/{n_runs} "
        f"wall={time.time() - t0:.0f}s")
    return 0 if n_ok == len(arms) else 1


if __name__ == "__main__":
    raise SystemExit(main())
