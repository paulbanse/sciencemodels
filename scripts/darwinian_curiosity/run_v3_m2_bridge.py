"""Darwinian v3 -- M2 bridge (CONT8 / IE-0008 follow-up round).

Crosses the Darwinian curiosity engine (``DarwinianModel`` from
``run_darwinian_curiosity.py``) with the Tier M2 collaboration layer on
the ADR-0003 clock to answer one question: does goal-matched
collaboration (M2, dyadic_lambda = 1) slow or buffer the
visibility-driven curiosity collapse, or does M2 leave the Darwinian
drift unchanged -- which would confirm M2 belongs cleanly in Paper 2?

Grid (owner brief, task/darwinian-v3-m2-bridge):
  Collaboration arm x Reproduction fitness x Landscape
  = {M1 (dyadic off), M2 prestige-matching (logit, lambda = 0),
     M2 goal-matching (logit, lambda = 1)}
    x {prestige, visibility} x {mgstd5, noisypr5}
  = 12 cells x 20 seeds = 240 runs.

M2 arms run dyadic_mode = "logit", dyadic_move_pull = 1.0,
credit_sharing = "equal_split" (the brief's Tier-M2 configuration);
dyadic_proposal_regime stays at the model default "newcomer", which is
what every earlier M2 round on the ADR-0003 clock used. All Darwinian
knobs at the pilot baseline: inherit_curiosity = True, sigma_c = 0.05,
alpha = 1.0, p_reloc = 0.0, r_spawn = "exact". N = 20, g = 0.25,
exit_mode = "fixed_span", tau_max = 80, gamma = 0.933, harvest = 0.02,
epsilon = 0.1, use_visibility_reward = True, H = 800 = 10 generations.

No model file is touched (owner boundary); the driver reuses the
probe-proven ``DarwinianModel``. Checkpoint per cell into ``cells/``
with an atomic replace, state JSON per cell, restart skips verified
units, failing seeds recorded never dropped silently.

Proofs before the grid (``--probe``): tests/test_smoke.py PASS,
bit-identity of the M1 baseline configuration against plain ``MyModel``
(3 seeds x 2 landscapes), binding of the M2 layer (M1 vs M2-lambda=0 vs
M2-lambda=1 move trajectories; M2 arms form links), schema of a
WORKER-written cell file, and per-run timing.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from joblib import Parallel, delayed  # noqa: E402

from sciencemodels.model import MyModel  # noqa: E402
from run_darwinian_curiosity import (  # noqa: E402
    CLIFF,
    FIXED,
    GAMMA,
    LANDSCAPES,
    SEEDS,
    STEPS,
    DarwinianModel,
    proof_smoke,
)

OUT = REPO / "data" / "darwinian_v3_m2"
CELLS_DIR = OUT / "cells"
STATE_DIR = OUT / "state"
PROBE_DIR = OUT / "probe"
ANALYSIS_DIR = OUT / "analysis"
for d in (OUT, CELLS_DIR, STATE_DIR, PROBE_DIR, ANALYSIS_DIR):
    d.mkdir(parents=True, exist_ok=True)

#: collaboration arms. M1 is the model's dyadic off-mode (bit-identical to
#: the pilot's Part-A cells at the same Darwinian settings); the two M2
#: arms are the brief's Tier-M2 configuration.
ARMS = {
    "m1": {},
    "m2lam0": {"dyadic_mode": "logit", "dyadic_lambda": 0.0,
               "dyadic_move_pull": 1.0, "credit_sharing": "equal_split"},
    "m2lam1": {"dyadic_mode": "logit", "dyadic_lambda": 1.0,
               "dyadic_move_pull": 1.0, "credit_sharing": "equal_split"},
}
ARM_LABEL = {"m1": "M1 (no dyads)", "m2lam0": "M2 prestige-matching",
             "m2lam1": "M2 goal-matching"}
FITNESSES = ("prestige", "visibility")

REQUIRED_COLUMNS = [
    "agent_seed", "step",
    "mean_curiosity", "std_curiosity", "pct_low_curiosity",
    "percentage_knowledge_harvested", "explored_percentage",
    "corr_prestige_ideal_merit", "top10pct_prestige_share",
    "mean_team_size", "n_active_links",
]


# ------------------------------------------------------------------ cells
def cell_list() -> list[dict]:
    cells = []
    for arm, overrides in ARMS.items():
        for fitness in FITNESSES:
            for land in LANDSCAPES:
                cells.append(dict(
                    arm=arm, fitness=fitness, landscape=land,
                    sigma_c=0.05, inherit_curiosity=True, alpha=1.0,
                    p_reloc=0.0, gamma=float(GAMMA), epsilon_junior=None,
                    r_spawn="exact", **overrides))
    assert len(cells) == 12, f"expected 12 cells, got {len(cells)}"
    return cells


def cell_tag(cell: dict) -> str:
    return f"V3_{cell['arm']}_{cell['fitness']}_{cell['landscape']}"


def params_for(cell: dict, seed: int) -> dict:
    fname, gparams = LANDSCAPES[cell["landscape"]]
    p = dict(FIXED)
    p.update(
        cell_init_function=fname,
        generation_params=dict(gparams),
        agent_seed=seed,
        vanishing_factor_for_prestige=cell["gamma"],
        fitness=cell["fitness"],
        inherit_curiosity=cell["inherit_curiosity"],
        sigma_c=cell["sigma_c"],
        alpha=cell["alpha"],
        p_reloc=cell["p_reloc"],
        epsilon_junior=cell["epsilon_junior"],
        r_spawn=cell["r_spawn"],
    )
    for k in ("dyadic_mode", "dyadic_lambda", "dyadic_move_pull",
              "credit_sharing"):
        if k in cell:
            p[k] = cell[k]
    return p


# ------------------------------------------------------------ one run/probe
def run_one(cell: dict, seed: int, model_cls=None):
    """One seeded run. Returns (status, trajectory_frame_or_traceback)."""
    cls = model_cls or DarwinianModel
    params = params_for(cell, seed)
    if cls is MyModel:
        for k in ("fitness", "inherit_curiosity", "sigma_c", "alpha",
                  "p_reloc", "epsilon_junior", "r_spawn"):
            params.pop(k, None)
    try:
        model = cls(**params)
        model.run_mode_for_bulk()
        dc = model.datacollector.get_model_vars_dataframe()
        if model_cls is MyModel:
            return "ok", (model, dc)
        cur = pd.DataFrame(model._curiosity_log)
        assert len(cur) == len(dc), (
            f"curiosity log {len(cur)} != datacollector rows {len(dc)}")
        frame = pd.DataFrame({
            "agent_seed": seed,
            "step": dc["Step"].to_numpy(),
            "mean_curiosity": cur["mean_curiosity"].to_numpy(),
            "std_curiosity": cur["std_curiosity"].to_numpy(),
            "pct_low_curiosity": cur["pct_low_curiosity"].to_numpy(),
            "percentage_knowledge_harvested":
                dc["percentage_knowledge_harvested"].to_numpy(),
            "explored_percentage": dc["explored_percentage"].to_numpy(),
            "corr_prestige_ideal_merit":
                dc["Corr_prestige_ideal_merit"].to_numpy(),
            "top10pct_prestige_share":
                dc["top10pct_prestige_share"].to_numpy(),
            "mean_team_size": dc["mean_team_size"].to_numpy(),
            "n_active_links": dc["n_active_links"].to_numpy(),
        })
        return "ok", frame
    except Exception:                              # noqa: BLE001
        return "fail", traceback.format_exc()


# ------------------------------------------------------------------ proofs
def proof_identity() -> dict:
    """The M1 baseline configuration must reproduce plain MyModel
    (exit_mode="fixed_span", g=0.25, tau_max=80, vanishing=0.933)
    bit-for-bit, 3 seeds x 2 landscapes."""
    results = []
    for land in LANDSCAPES:
        for seed in (0, 1, 2):
            cell = dict(cell_list()[0], fitness="prestige", landscape=land,
                        inherit_curiosity=False)
            st_plain, (m_plain, dc_plain) = run_one(cell, seed,
                                                    model_cls=MyModel)
            assert st_plain == "ok", st_plain
            m_mine = DarwinianModel(**params_for(cell, seed))
            m_mine.run_mode_for_bulk()
            dc_mine = m_mine.datacollector.get_model_vars_dataframe()
            same = dc_plain.equals(dc_mine)
            rep_plain = m_plain.get_report()
            rep_mine = m_mine.get_report()
            common = sorted(set(rep_plain) & set(rep_mine))
            worst = 0.0
            for k in common:
                va, vb = rep_plain[k], rep_mine[k]
                if isinstance(va, (int, float, np.floating, np.integer)) \
                        and isinstance(vb, (int, float, np.floating, np.integer)):
                    worst = max(worst, abs(float(va) - float(vb)))
                elif va != vb:
                    worst = float("inf")
            assert same and worst == 0.0, (
                f"M1 baseline not bit-identical on {land}/seed{seed}: "
                f"trajectory_equal={same} worst_report_diff={worst}")
            results.append(dict(landscape=land, seed=seed,
                                trajectory_equal=bool(same), worst=worst))
    return {"checks": len(results), "worst": 0.0}


def proof_binding() -> dict:
    """The M2 layer must move trajectories, and the two matchings must
    differ from each other; M2 arms must actually form links."""
    base = dict(cell_list()[0], fitness="visibility", landscape="mgstd5")
    st1, m1 = run_one(dict(base, **ARMS["m1"]), 0)
    st2, l0 = run_one(dict(base, **ARMS["m2lam0"]), 0)
    st3, l1 = run_one(dict(base, **ARMS["m2lam1"]), 0)
    assert st1 == st2 == st3 == "ok"
    out = {}
    for name, frame in (("m2lam0_vs_m1", l0), ("m2lam1_vs_m1", l1)):
        moved = [c for c in REQUIRED_COLUMNS
                 if c not in ("agent_seed", "step")
                 and not np.array_equal(m1[c].to_numpy(float),
                                        frame[c].to_numpy(float),
                                        equal_nan=True)]
        assert moved, f"binding failed: {name} moved nothing"
        out[name] = moved
    moved = [c for c in REQUIRED_COLUMNS
             if c not in ("agent_seed", "step")
             and not np.array_equal(l0[c].to_numpy(float),
                                    l1[c].to_numpy(float), equal_nan=True)]
    assert moved, "binding failed: lambda=0 vs lambda=1 identical"
    out["lambda0_vs_lambda1"] = moved
    for name, frame in (("m2lam0", l0), ("m2lam1", l1)):
        n_links = int((frame["n_active_links"] > 0).sum())
        assert n_links > 0, f"{name}: no links ever formed"
        out[f"{name}_link_steps"] = n_links
    return out


def proof_schema(n_jobs: int) -> dict:
    """A WORKER-written cell file must carry every analysis column."""
    cell = cell_list()[0]
    rows = Parallel(n_jobs=n_jobs, return_as="list")(
        delayed(run_one)(cell, s) for s in SEEDS[:2])
    ok = [r for st, r in rows if st == "ok"]
    assert len(ok) == 2, f"schema probe: {len(ok)}/2 runs ok"
    frame = pd.concat(ok, ignore_index=True)
    path = PROBE_DIR / "schema_probe.csv"
    tmp = path.with_suffix(".csv.tmp")
    frame.to_csv(tmp, index=False)
    back = pd.read_csv(tmp)
    os.replace(tmp, path)
    missing = [c for c in REQUIRED_COLUMNS if c not in back.columns]
    assert not missing, f"worker-written file missing columns: {missing}"
    assert len(back) == 2 * (STEPS + 1), (
        f"expected {2 * (STEPS + 1)} rows, got {len(back)}")
    return {"rows": int(len(back)), "missing": missing}


def probe_timing() -> dict:
    out = {}
    for arm in ARMS:
        cell = dict(cell_list()[0], arm=arm, fitness="visibility",
                    landscape="mgstd5", **ARMS[arm])
        t0 = time.time()
        st, _ = run_one(cell, 0)
        out[arm] = {"wall_s": round(time.time() - t0, 2), "status": st}
    return out


# --------------------------------------------------------------- the sweep
def run_cell(cell: dict, n_jobs: int, log) -> dict:
    tag = cell_tag(cell)
    csv_path = CELLS_DIR / f"{tag}.csv"
    state_path = STATE_DIR / f"{tag}.json"
    if state_path.is_file():
        st = json.loads(state_path.read_text())
        if st.get("status") in ("ok", "ok_with_failures", "crashed"):
            log(f"SKIP {tag} (already {st['status']})")
            return st
    t0 = time.time()
    results = Parallel(n_jobs=n_jobs, return_as="list")(
        delayed(run_one)(cell, s) for s in SEEDS)
    frames, errors = [], {}
    for seed, (status, payload) in zip(SEEDS, results):
        if status == "ok":
            frames.append(payload)
        else:
            errors[str(seed)] = payload[-2000:]
    n_expect = len(SEEDS)
    status = "ok" if len(frames) == n_expect else (
        "ok_with_failures" if frames else "crashed")
    n_rows = 0
    if frames:
        full = pd.concat(frames, ignore_index=True)
        n_rows = len(full)
        tmp = csv_path.with_suffix(".csv.tmp")
        full.to_csv(tmp, index=False)
        back = pd.read_csv(tmp)
        assert len(back) == n_rows, (
            f"{tag}: wrote {n_rows} rows, read back {len(back)}")
        os.replace(tmp, csv_path)
    entry = {
        "cell_tag": tag, "arm": cell["arm"], "fitness": cell["fitness"],
        "landscape": cell["landscape"],
        "status": status,
        "params": {k: v for k, v in cell.items()},
        "seeds_ok": len(frames), "seeds_failed": len(errors),
        "rows": n_rows, "rows_expected": n_expect * (STEPS + 1),
        "errors": errors,
        "csv": csv_path.name if frames else None,
        "wall_s": round(time.time() - t0, 2),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    tmp_state = state_path.with_suffix(".json.tmp")
    tmp_state.write_text(json.dumps(entry, indent=1))
    os.replace(tmp_state, state_path)
    log(f"CELL {tag} -> {status} seeds_ok={entry['seeds_ok']} "
        f"rows={entry['rows']}/{entry['rows_expected']} wall={entry['wall_s']}s"
        + (f" ERRORS={list(errors)}" if errors else ""))
    return entry


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=4)
    args = ap.parse_args()

    log_path = OUT / "run_log.txt"

    def log(msg):
        line = f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")

    if args.probe:
        log("PROBE start")
        smoke = proof_smoke()
        log(f"PROBE smoke ok: rc={smoke['rc']} ({smoke['tail']})")
        ident = proof_identity()
        log(f"PROBE identity ok: {ident['checks']} checks, worst diff 0.0")
        binding = proof_binding()
        log("PROBE binding ok: "
            + "; ".join(f"{k}->{','.join(map(str, v)) if isinstance(v, list) else v}"
                        for k, v in binding.items()))
        schema = proof_schema(args.n_jobs)
        log(f"PROBE schema ok: {schema['rows']} rows, missing={schema['missing']}")
        timing = probe_timing()
        log(f"PROBE timing: {timing}")
        (PROBE_DIR / "probe_results.json").write_text(json.dumps(
            {"smoke": smoke, "identity": ident, "binding": binding,
             "schema": schema, "timing": timing}, indent=1, default=str))
        print(json.dumps({"identity": ident, "binding": binding,
                          "schema": schema, "timing": timing},
                         indent=1, default=str))
        return 0

    t_start = time.time()
    cells = cell_list()
    design = {
        "schema": "darwinian_v3_m2",
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "grid": f"cells={len(cells)} seeds={len(SEEDS)} steps={STEPS}",
        "arms": {k: (v or {"dyadic_mode": "off (model default)"})
                 for k, v in ARMS.items()},
        "fitnesses": list(FITNESSES),
        "fixed_inherited": {
            k: (v if not callable(v) else v.__name__)
            for k, v in FIXED.items()},
        "darwinian_baseline": {
            "inherit_curiosity": True, "sigma_c": 0.05, "alpha": 1.0,
            "p_reloc": 0.0, "gamma": float(GAMMA), "r_spawn": "exact"},
        "model_boundary": "reuses probe-proven DarwinianModel; no model edit",
    }
    (OUT / "design.json").write_text(json.dumps(design, indent=1, default=str))

    gross = len(cells) * len(SEEDS)
    log(f"sweep start: cells={len(cells)} gross_runs={gross} "
        f"seeds/cell={len(SEEDS)} steps={STEPS} n_jobs={args.n_jobs}")

    states = [run_cell(cell, args.n_jobs, log) for cell in cells]
    n_ok = sum(1 for s in states if s["status"] == "ok")
    n_part = sum(1 for s in states if s["status"] == "ok_with_failures")
    n_crash = sum(1 for s in states if s["status"] == "crashed")
    runs_ok = sum(s["seeds_ok"] for s in states)
    runs_fail = sum(s["seeds_failed"] for s in states)
    wall = time.time() - t_start
    line = (f"GROSS cells={len(cells)} runs={gross} | NET ok_cells={n_ok} "
            f"ok_with_failures={n_part} crashed={n_crash} "
            f"runs_ok={runs_ok} runs_failed={runs_fail} "
            f"wall={wall:.1f}s")
    log(line)
    print(line)
    return 0 if n_crash == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
