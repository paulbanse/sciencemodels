"""ADR-0006 Module 2 renormalization diagnostic: legacy vs canonical pvis.

Isolated comparison driver.  Nothing under ``sciencemodels/``, ``drafts/`` or
the existing ``output/reports/darwinian_*`` / ``evolution_v1*`` archives is
edited.  All outputs go to ``data/pvis_renorm_check_v1/`` and the report
``output/reports/pvis_renorm_check_v1.md``.

The comparison toggles ``pvis_mode`` on a driver-side ``RenormScientist``:

- ``legacy_unnorm``: exact pre-ADR-0006 formula
  ``mean_{a' != a}(value**c_a' * visibility**(1-c_a'))``.
- ``canonical_norm``: live ADR-0006 Module 2 formula
  ``mean_{a' != a}((value/(h*avg_k))**c_a' * visibility**(1-c_a'))``.

Track 1 mirrors ``scripts/evolution/evolution_model.py`` (heritable
curiosity, supervisor roulette, ADR-0003 clock, optional Gaussian refill).
Track 2 is a lightweight ``MyModel`` M1 + Tier M2 bridge.

NOT CALIBRATED: model-internal, diagnostic only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from joblib import Parallel, delayed  # noqa: E402

from sciencemodels import landscapes as L  # noqa: E402
from sciencemodels.agents import Scientist  # noqa: E402
from sciencemodels.model import (  # noqa: E402
    CANONICAL_AGENT_GENERATION_TIME,
    CANONICAL_TAU_MAX,
    CANONICAL_VANISHING_FACTOR,
    MyModel,
)
import sciencemodels.model as _model_module  # noqa: E402
import scripts.evolution.evolution_model as _evo_module  # noqa: E402
from scripts.evolution.evolution_model import EvolutionModel  # noqa: E402

OUT = REPO / "data" / "pvis_renorm_check_v1"
TRACK1 = OUT / "track1"
TRACK2 = OUT / "track2"
PROBE = OUT / "probe"
for _d in (OUT, TRACK1, TRACK2, PROBE,
           TRACK1 / "cells", TRACK1 / "traj", TRACK1 / "state",
           TRACK2 / "cells", TRACK2 / "state"):
    _d.mkdir(parents=True, exist_ok=True)

SEEDS = list(range(10))
RECORD_EVERY = 10
LATE_WINDOW = 80
CLIFF = 0.25
TERRAINS = ("mgstd5", "noisypr5")

LANDSCAPES = {
    "mgstd5": (L.multipleGaussians, {"std": 5, "number_gaussians": 2}),
    "noisypr5": (
        L.noisyGaussian,
        {"prop_random": 5, "std": 5, "std_curiosity": 0.1},
    ),
}

BASE = {
    "n_agents": 20,
    "epsilon": 0.1,
    "harvest": 0.02,
    "grid_size": 20,
    "use_distance": True,
    "use_visibility_reward": True,
    "knowledge_normalization": "share",
    "prestige_accrual": "harvested",
    "entry_prestige_stock": "prestige",
    "dyadic_mode": "off",
    "vanishing_factor_for_prestige": CANONICAL_VANISHING_FACTOR,
    "tau_max": CANONICAL_TAU_MAX,
    "agent_generation_time": CANONICAL_AGENT_GENERATION_TIME,
    "agent_generation_function": L.uniform,
    "initial_curiosity": 0.5,
}

TRACK1_ARMS = {
    "prestige": dict(supervisor_rule="prestige",
                     fitness_prestige_stock="prestige",
                     pvis_mode="canonical_norm"),
    "visibility": dict(supervisor_rule="visibility",
                       fitness_prestige_stock="prestige",
                       pvis_mode="canonical_norm"),
    "pvis_legacy_cum": dict(supervisor_rule="prestige",
                            fitness_prestige_stock="prestige_visibility",
                            pvis_mode="legacy_unnorm"),
    "pvis_norm_cum": dict(supervisor_rule="prestige",
                          fitness_prestige_stock="prestige_visibility",
                          pvis_mode="canonical_norm"),
    "pvis_norm_van": dict(
        supervisor_rule="prestige",
        fitness_prestige_stock="prestige_visibility_vanishing",
        pvis_mode="canonical_norm"),
}

TRACK1_ENVS = {
    "off": dict(steps=800, sigma_c=0.05, refill_sigma=None),
    "gaussian_neighbour": dict(steps=500, sigma_c=0.10, refill_sigma=5.0),
}

TRACK2_STOCKS = {
    "pvis_legacy_cum": ("legacy_unnorm", "prestige_visibility"),
    "pvis_norm_cum": ("canonical_norm", "prestige_visibility"),
    "pvis_norm_van": ("canonical_norm", "prestige_visibility_vanishing"),
}
TRACK2_LAMBDAS = (0.0, 0.5, 1.0)
TRACK2_STEPS = 200


# ------------------------------------------------------------- the toggle
class RenormScientist(Scientist):
    """Scientist with the driver-side legacy/canonical perceived flow toggle."""

    def perceived_recognition_flow(self, value) -> np.float64:
        if getattr(self.model, "_pvis_mode", "canonical_norm") == "legacy_unnorm":
            flows = [
                value ** (peer.curiosity)
                * self.visibility ** (1 - peer.curiosity)
                for peer in self.model._scientists
                if peer is not self
            ]
            return np.mean(flows) if flows else np.float64(0.0)
        return super().perceived_recognition_flow(value)

    def increase_prestige(self, value):
        super().increase_prestige(value)
        if hasattr(self.model, "_pvis_cum_harvest"):
            self.model._pvis_cum_harvest += np.float64(value)


def _install_patch() -> None:
    """Make every core/evolution construction site use RenormScientist.

    Driver-side runtime patch only; no repository file is edited.  The patch
    is applied inside every worker because joblib may ship the run function
    by value rather than re-importing this module.
    """
    _model_module.Scientist = RenormScientist
    _evo_module.Scientist = RenormScientist


def _configure(model, pvis_mode: str):
    model._pvis_mode = pvis_mode
    model._pvis_cum_harvest = np.float64(0.0)
    # 2026-12-18 (Paul's session, ADR-0010): the core's default credit no
    # longer calls ``increase_prestige`` / ``perceived_recognition_flow`` in
    # the step, so the toggle above would be inert.  This diagnostic compares
    # two forms of that per-agent flow: pin the core's legacy ADR-0006 path
    # (read at run time, before the first step).
    if hasattr(model, "credit_inputs"):
        model.credit_inputs = "adr0006"
    return model


# --------------------------------------------------------------- helpers
def _corr(xs, ys) -> float:
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys)
             if np.isfinite(x) and np.isfinite(y)]
    if len(pairs) < 2:
        return float("nan")
    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    if np.std(a) == 0.0 or np.std(b) == 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _used_stock(agent, stock: str):
    if stock == "visibility":
        return float(agent.visibility)
    return float(getattr(agent, stock))


def _final_corr_used(model, stock: str) -> float:
    agents = list(model._scientists)
    return _corr([_used_stock(a, stock) for a in agents],
                 [getattr(a, "ideal_Merit", np.nan) for a in agents])


def _base_params(cell: dict, seed: int) -> dict:
    fn, gparams = LANDSCAPES[cell["landscape"]]
    p = dict(BASE)
    p.update(
        cell_init_function=fn,
        generation_params=dict(gparams),
        agent_seed=seed,
    )
    return p


# --------------------------------------------------------------- Track 1
def track1_cells() -> list[dict]:
    cells = []
    for env, envp in TRACK1_ENVS.items():
        for land in TERRAINS:
            for arm, armp in TRACK1_ARMS.items():
                cells.append(dict(
                    track="track1", env=env, landscape=land, arm=arm,
                    steps=envp["steps"], sigma_c=envp["sigma_c"],
                    refill_sigma=envp["refill_sigma"], **armp,
                ))
    return cells


def _tag1(cell: dict) -> str:
    return f"t1_{cell['env']}_{cell['landscape']}_{cell['arm']}"


def run_track1(cell: dict, seed: int):
    _install_patch()
    try:
        params = _base_params(cell, seed)
        params.update(
            step_limit=cell["steps"],
            exit_mode="fixed_span",
            refill_sigma=cell["refill_sigma"],
            supervisor_rule=cell["supervisor_rule"],
            inherit_curiosity=True,
            mutation_sd=cell["sigma_c"],
            fitness_prestige_stock=cell["fitness_prestige_stock"],
            record_every=RECORD_EVERY,
        )
        model = _configure(EvolutionModel(**params), cell["pvis_mode"])
        for _ in range(cell["steps"]):
            model.step(True)

        traj = model.trajectory
        late = [r for r in traj if r["step"] > cell["steps"] - LATE_WINDOW]
        mv = model.datacollector.get_model_vars_dataframe()
        last = mv.iloc[-1]
        mean_c = np.array([r["mean_c"] for r in traj])
        flow_rate = np.array([r["flow_window"] / RECORD_EVERY for r in traj])
        collapse = np.array([
            r["largest_cluster"] / r["n_agents"] for r in traj])
        steps = np.array([r["step"] for r in traj])

        def window(arr, lo, hi):
            mask = (steps > lo) & (steps <= hi)
            return float(np.mean(arr[mask])) if mask.any() else float("nan")

        stock = cell["fitness_prestige_stock"]
        if cell["arm"] == "visibility":
            stock = "visibility"
        row = {
            "track": "track1", "cell_tag": _tag1(cell), "agent_seed": seed,
            "env": cell["env"], "landscape": cell["landscape"],
            "arm": cell["arm"], "pvis_mode": cell["pvis_mode"],
            "fitness_stock": stock,
            "mean_c_terminal": float(mean_c[-1]),
            "mean_c_late": window(mean_c, cell["steps"] - LATE_WINDOW,
                                  cell["steps"]),
            "ever_below_cliff": bool(np.min(mean_c) < CLIFF),
            "terminal_below_cliff": bool(mean_c[-1] < CLIFF),
            "cumulative_harvest_flow": float(model.cumulative_harvest_flow),
            "late_flow_rate": window(flow_rate,
                                     cell["steps"] - LATE_WINDOW,
                                     cell["steps"]),
            "collapse_index_late": window(
                collapse, cell["steps"] - LATE_WINDOW, cell["steps"]),
            "corr_ideal_final": float(last["Corr_prestige_ideal_merit"]),
            "corr_van_ideal_final": float(
                last["Corr_prestige_vanishing_ideal_merit"]),
            "corr_used_ideal_final": _final_corr_used(model, stock),
            "mean_prestige_final": float(last["mean_prestige"]),
            "mean_vanishing_final": float(last["mean_vanishing_prestige"]),
            "mean_visibility_final": float(last["mean_visibility_prestige"]),
            "n_agents_final": len(model._scientists),
            "steps": cell["steps"],
        }
        traj_rows = [
            dict(cell_tag=_tag1(cell), agent_seed=seed, step=int(r["step"]),
                 mean_c=float(r["mean_c"]), sd_c=float(r["sd_c"]),
                 flow_rate=float(r["flow_window"] / RECORD_EVERY),
                 collapse_index=float(r["largest_cluster"] / r["n_agents"]))
            for r in traj
        ]
        return "ok", (row, traj_rows)
    except Exception:  # noqa: BLE001
        return "fail", traceback.format_exc()


# --------------------------------------------------------------- Track 2
def track2_cells() -> list[dict]:
    cells = []
    for land in TERRAINS:
        for stock_arm, (mode, stock) in TRACK2_STOCKS.items():
            for lam in TRACK2_LAMBDAS:
                cells.append(dict(
                    track="track2", landscape=land, stock_arm=stock_arm,
                    pvis_mode=mode, dyadic_stock=stock, lam=lam,
                ))
    return cells


def _tag2(cell: dict) -> str:
    return (f"t2_{cell['landscape']}_{cell['stock_arm']}"
            f"_l{int(round(cell['lam'] * 10)):02d}")


def run_track2(cell: dict, seed: int):
    _install_patch()
    try:
        steps = int(cell.get("steps", TRACK2_STEPS))
        params = _base_params(cell, seed)
        params.update(
            step_limit=steps,
            exit_mode="fixed_span",
            agent_generation_time=CANONICAL_AGENT_GENERATION_TIME,
            dyadic_mode="logit",
            dyadic_move_pull=0.5,
            dyadic_lambda=cell["lam"],
            dyadic_visibility_stock=cell["dyadic_stock"],
            credit_sharing="structural",
            closeness_mode="grid",
        )
        model = _configure(MyModel(**params), cell["pvis_mode"])
        for _ in range(steps):
            model.step(True)
        report = model.get_report()
        frame = model.datacollector.get_model_vars_dataframe()
        last = frame.iloc[-1]
        dv = last["Corr_prestige_vanishing_ideal_merit"]
        di = last["Corr_prestige_ideal_merit"]
        dl = last["Corr_prestige_local_merit"]
        stock = ("visibility" if cell["stock_arm"] == "visibility"
                 else cell["dyadic_stock"])
        row = {
            "track": "track2", "cell_tag": _tag2(cell), "agent_seed": seed,
            "landscape": cell["landscape"], "stock_arm": cell["stock_arm"],
            "pvis_mode": cell["pvis_mode"], "dyadic_stock": cell["dyadic_stock"],
            "lambda": cell["lam"],
            "n_active_links": float(report["n_active_links"]),
            "mean_active_links": float(frame["n_active_links"].mean()),
            "dyadic_assortativity_prestige": float(
                report["dyadic_assortativity_prestige"]),
            "mean_team_size": float(report["mean_team_size"]),
            "percentage_knowledge_harvested": float(
                report["percentage_knowledge_harvested"]),
            "corr_ideal_final": float(di),
            "corr_van_ideal_final": float(dv),
            "corr_local_final": float(dl),
            "corr_used_ideal_final": _final_corr_used(model, stock),
            "delta_r": float(dl) - float(di),
            "top10pct_prestige_share": float(
                report["top10pct_prestige_share"]),
            "mean_prestige_final": float(report["mean_prestige"]),
            "mean_visibility_final": float(
                report["mean_visibility_prestige"]),
            "n_agents_final": len(model._scientists),
            "steps": steps,
        }
        return "ok", row
    except Exception:  # noqa: BLE001
        return "fail", traceback.format_exc()


# -------------------------------------------------------------- execution
def run_one(kind: str, cell: dict, seed: int):
    _install_patch()
    if kind == "track1":
        return run_track1(cell, seed)
    if kind == "track2":
        return run_track2(cell, seed)
    raise ValueError(kind)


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


def run_cell(kind: str, cell: dict, n_jobs: int, log) -> dict:
    tag = _tag1(cell) if kind == "track1" else _tag2(cell)
    base = TRACK1 if kind == "track1" else TRACK2
    cells_dir, state_dir = base / "cells", base / "state"
    csv_path = cells_dir / f"{tag}.csv"
    state_path = state_dir / f"{tag}.json"
    if state_path.is_file():
        try:
            st = json.loads(state_path.read_text())
        except json.JSONDecodeError:
            st = {}
        if st.get("status") in ("ok", "ok_with_failures", "crashed") \
                and st.get("rows") == len(SEEDS):
            log(f"SKIP {tag} (already {st['status']})")
            return st

    t0 = time.time()
    results = Parallel(n_jobs=min(n_jobs, len(SEEDS)), return_as="list")(
        delayed(run_one)(kind, cell, s) for s in SEEDS)
    rows, errors = [], {}
    traj_rows = []
    for seed, (status, payload) in zip(SEEDS, results):
        if status == "ok":
            if kind == "track1":
                row, tr = payload
                rows.append(row)
                traj_rows.extend(tr)
            else:
                rows.append(payload)
        else:
            errors[str(seed)] = payload[-2000:]
    status = "ok" if len(rows) == len(SEEDS) else (
        "ok_with_failures" if rows else "crashed")
    if rows:
        _write_csv(csv_path, rows)
        if kind == "track1":
            _write_csv(base / "traj" / f"{tag}.csv", traj_rows)
    entry = {
        "cell_tag": tag, "track": kind, "status": status,
        "params": dict(cell), "seeds_ok": len(rows),
        "seeds_failed": len(errors), "rows": len(rows),
        "rows_expected": len(SEEDS), "errors": errors,
        "csv": csv_path.name if rows else None,
        "wall_s": round(time.time() - t0, 2),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    tmp_state = state_path.with_suffix(".json.tmp")
    tmp_state.write_text(json.dumps(entry, indent=1))
    os.replace(tmp_state, state_path)
    log(f"CELL {tag} -> {status} seeds_ok={entry['seeds_ok']} "
        f"rows={entry['rows']}/{len(SEEDS)} wall={entry['wall_s']}s"
        + (f" ERRORS={list(errors)}" if errors else ""))
    return entry


# ------------------------------------------------------------------ probes
def proof_formula_binding() -> dict:
    """Legacy and canonical formulas bind exactly on a controlled state."""
    _install_patch()
    model = MyModel(**dict(
        BASE, n_agents=3, grid_size=10, step_limit=0,
        cell_init_function=L.multipleGaussians,
        generation_params={"seed": 4, "std": 5, "number_gaussians": 2},
        agent_seed=1,
    ))
    agent = model._scientists[0]
    agent.visibility = np.float64(1.3)
    model.avg_current_agent_knowledge = np.float64(0.01)
    value = np.float64(0.0003)
    peers = [a for a in model._scientists if a is not agent]
    legacy_expected = float(np.mean([
        value ** p.curiosity * agent.visibility ** (1 - p.curiosity)
        for p in peers]))
    v_bar = model.harvest * model.avg_current_agent_knowledge
    canonical_expected = float(np.mean([
        (value / v_bar) ** p.curiosity
        * agent.visibility ** (1 - p.curiosity)
        for p in peers]))

    model._pvis_mode = "legacy_unnorm"
    agent.prestige_visibility = np.float64(0.0)
    agent.prestige = np.float64(0.0)
    agent.increase_prestige(value)
    legacy_got = float(agent.prestige_visibility)
    legacy_obj = float(agent.prestige)

    agent.prestige_visibility = np.float64(0.0)
    agent.prestige = np.float64(0.0)
    model._pvis_mode = "canonical_norm"
    agent.increase_prestige(value)
    canonical_got = float(agent.prestige_visibility)
    canonical_obj = float(agent.prestige)

    assert legacy_got == legacy_expected, (legacy_got, legacy_expected)
    assert canonical_got == canonical_expected, (
        canonical_got, canonical_expected)
    assert legacy_obj == canonical_obj == float(value)
    assert abs(canonical_got - legacy_got) > 1e-6, (
        canonical_got, legacy_got)
    return {
        "legacy_expected": legacy_expected, "legacy_got": legacy_got,
        "canonical_expected": canonical_expected,
        "canonical_got": canonical_got,
        "objective_got": legacy_obj,
    }


def _run_short(mode: str, m1: bool, steps: int = 20):
    _install_patch()
    params = dict(
        BASE, n_agents=10, grid_size=10, step_limit=steps,
        cell_init_function=L.multipleGaussians,
        generation_params={"seed": 4, "std": 5, "number_gaussians": 2},
        agent_seed=1,
    )
    if m1:
        params.update(exit_mode="fixed_span", tau_max=80,
                      agent_generation_time=0.25,
                      vanishing_factor_for_prestige=CANONICAL_VANISHING_FACTOR)
    else:
        params.update(exit_mode="none", agent_generation_time=0.0)
    model = _configure(MyModel(**params), mode)
    for _ in range(steps):
        model.step(True)
    report = model.get_report()
    frame = model.datacollector.get_model_vars_dataframe()
    return report, frame


def proof_divergence_m0_m1() -> dict:
    """Objective stocks/movement exact; perceived stock dissents on M0 and M1."""
    out = {}
    for label, m1 in (("M0", False), ("M1", True)):
        a, fa = _run_short("legacy_unnorm", m1)
        b, fb = _run_short("canonical_norm", m1)
        objective_keys = (
            "mean_prestige", "mean_vanishing_prestige",
            "percentage_knowledge_harvested", "explored_percentage",
            "avg_distance_between_agents",
        )
        for k in objective_keys:
            assert a[k] == b[k], (label, k, a[k], b[k])
        cols = ["mean_prestige", "mean_vanishing_prestige",
                "percentage_knowledge_harvested"]
        assert fa[cols].equals(fb[cols]), (label, "objective trajectory moved")
        diff = abs(float(a["mean_visibility_prestige"])
                   - float(b["mean_visibility_prestige"]))
        assert diff > 1e-6, (label, diff)
        out[label] = {
            "objective_identical": True,
            "pvis_legacy": float(a["mean_visibility_prestige"]),
            "pvis_canonical": float(b["mean_visibility_prestige"]),
            "pvis_abs_diff": diff,
        }
    return out


def proof_schema(n_jobs: int) -> dict:
    _install_patch()
    c1 = track1_cells()[0]
    c2 = track2_cells()[0]
    rows1 = Parallel(n_jobs=min(n_jobs, 2), return_as="list")(
        delayed(run_one)("track1", c1, s) for s in SEEDS[:2])
    rows2 = Parallel(n_jobs=min(n_jobs, 2), return_as="list")(
        delayed(run_one)("track2", c2, s) for s in SEEDS[:2])
    ok1 = [p[0] for st, p in rows1 if st == "ok"]
    ok2 = [p for st, p in rows2 if st == "ok"]
    assert len(ok1) == 2 and len(ok2) == 2, (len(ok1), len(ok2))
    path = PROBE / "schema_probe.csv"
    rows = ok1 + ok2
    fieldnames = sorted(set().union(*(r.keys() for r in rows)))
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    with open(path, newline="") as fh:
        back = list(csv.DictReader(fh))
    required = {
        "track", "cell_tag", "agent_seed", "landscape", "arm",
        "mean_c_terminal", "mean_c_late", "cumulative_harvest_flow",
        "late_flow_rate", "collapse_index_late", "corr_ideal_final",
        "corr_van_ideal_final", "corr_used_ideal_final",
        "n_active_links", "percentage_knowledge_harvested", "delta_r",
        "top10pct_prestige_share",
    }
    missing = [k for k in sorted(required)
               if k not in (back[0] if back else {})]
    assert not missing, f"worker CSV missing: {missing}"
    return {"rows": len(back), "columns": len(back[0]), "missing": missing}


def probe_timing(n_jobs: int) -> dict:
    _install_patch()
    out = {}
    for name, kind, cell, steps in (
        ("track1_off_100", "track1", track1_cells()[0], 100),
        ("track1_gauss_100", "track1", next(
            c for c in track1_cells() if c["env"] == "gaussian_neighbour"), 100),
        ("track2_100", "track2", track2_cells()[0], 100),
    ):
        cell = dict(cell, steps=steps)
        t0 = time.time()
        if kind == "track1":
            st, _ = run_track1(cell, 0)
        else:
            st, _ = run_track2(dict(cell, steps=steps), 0)
        out[name] = {"wall_s": round(time.time() - t0, 2), "status": st}
    return out


# ------------------------------------------------------------------- main
def main() -> int:
    global SEEDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--steps-factor", type=float, default=1.0,
                    help="debug only: scale Track 1/2 horizons")
    args = ap.parse_args()

    SEEDS = list(range(args.seeds))
    _install_patch()

    log_path = OUT / "run_log.txt"

    def log(msg):
        line = (f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] "
                f"{msg}")
        print(line, flush=True)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")

    if args.probe:
        log("PROBE start")
        formula = proof_formula_binding()
        log(f"PROBE formula binding: {formula}")
        divergence = proof_divergence_m0_m1()
        log(f"PROBE M0/M1 divergence: {divergence}")
        schema = proof_schema(args.n_jobs)
        log(f"PROBE schema: {schema}")
        timing = probe_timing(args.n_jobs)
        log(f"PROBE timing: {timing}")
        payload = {"formula": formula, "divergence": divergence,
                   "schema": schema, "timing": timing,
                   "seeds": SEEDS}
        (PROBE / "probe_results.json").write_text(
            json.dumps(payload, indent=1, default=str))
        print(json.dumps(payload, indent=1, default=str))
        return 0

    c1 = track1_cells()
    c2 = track2_cells()
    if args.steps_factor != 1.0:
        for c in c1:
            c["steps"] = max(10, int(round(c["steps"] * args.steps_factor)))
        for c in c2:
            c["steps"] = max(10, int(round(c.get("steps", TRACK2_STEPS)
                                            * args.steps_factor)))
    design = {
        "schema": "pvis_renorm_check_v1",
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seeds": SEEDS,
        "track1": {"cells": len(c1), "arms": list(TRACK1_ARMS),
                   "envs": TRACK1_ENVS, "record_every": RECORD_EVERY,
                   "late_window": LATE_WINDOW, "cliff": CLIFF},
        "track2": {"cells": len(c2), "stocks": TRACK2_STOCKS,
                   "lambdas": list(TRACK2_LAMBDAS), "steps": TRACK2_STEPS,
                   "dyadic_mode": "logit", "dyadic_move_pull": 0.5},
        "fixed": BASE,
        "model_boundary": "driver-side RenormScientist patch; no repository edit",
    }
    (OUT / "design.json").write_text(json.dumps(design, indent=1, default=str))
    log(f"sweep start: track1={len(c1)} cells, track2={len(c2)} cells, "
        f"seeds={len(SEEDS)}, n_jobs={args.n_jobs}")
    states = []
    t0 = time.time()
    for kind, cells in (("track1", c1), ("track2", c2)):
        for i, cell in enumerate(cells, 1):
            states.append(run_cell(kind, cell, args.n_jobs, log))
            if i % 4 == 0:
                log(f"{kind} progress {i}/{len(cells)} "
                    f"elapsed={time.time() - t0:.0f}s")
    n_ok = sum(s["status"] == "ok" for s in states)
    n_part = sum(s["status"] == "ok_with_failures" for s in states)
    n_crash = sum(s["status"] == "crashed" for s in states)
    runs_ok = sum(s["seeds_ok"] for s in states)
    runs_fail = sum(s["seeds_failed"] for s in states)
    line = (f"GROSS cells={len(states)} runs={len(states) * len(SEEDS)} | "
            f"NET ok_cells={n_ok} ok_with_failures={n_part} "
            f"crashed={n_crash} runs_ok={runs_ok} runs_failed={runs_fail} "
            f"wall={time.time() - t0:.1f}s")
    log(line)
    print(line)
    return 0 if n_crash == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
