"""Darwinian curiosity v3: robustness and policy (CONT8 / IE-0008).

Self-contained follow-up to ``run_darwinian_curiosity.py`` (v1) and
``run_v2_smoothed_and_beta.py`` (v2), reusing ``DarwinianV2Model`` and the
ADR-0003 canonical clock (founder c_i(0) ~ U(0,1), inherit_curiosity = True,
sigma_c = 0.05, gamma = 0.933, harvest = 0.02, epsilon = 0.1,
use_visibility_reward = True, 20 seeds/cell).  No model file under
``sciencemodels/`` is modified; all v3 mechanics live in
``DarwinianV3Model(DarwinianV2Model)``.

Three focused questions on ``mgstd5`` and ``noisypr5`` (owner brief,
task/darwinian-v3-robustness-policy):

Q1 Partial PhD lottery policy threshold (N = 20, g = 0.25, H = 800,
   fitness = "visibility"):
   (a) Damped exponent alpha in {0.0, 0.25, 0.5, 0.75, 1.0};
   (b) Mixed-funding lottery share f_lot in {0.0, 0.25, 0.5, 0.75, 1.0}:
       each birth draws its supervisor uniformly with probability f_lot
       and by the visibility roulette with probability (1 - f_lot).
   20 cells x 20 seeds = 400 runs.  Estimate the minimum f_lot* (and the
   maximum alpha*) that keeps final mean_curiosity >= 0.40, safely above
   the Stage-2 cliff.

Q2 Finite-size robustness (N = 50, g = 50/80 = 0.625 so the 80-step
   generation clock is preserved, H = 800):
   fitness in {"prestige", "vis_x_prestige", "visibility",
   "visibility + lottery (f_lot = 1.0)"}; 8 cells x 20 seeds = 160 runs.
   Rules out small-N (N = 20) genetic-drift artefacts.  N = 20 reference
   values come from the v1 Part-A cells (same protocol).

Q3 Long-horizon equilibrium (N = 20, g = 0.25, H = 1600 = 20 generations):
   arms {"vis_x_prestige", "beta_blend" beta = 0.5, "v_stock"
   gamma_v = 0.933}; 6 cells x 20 seeds = 120 runs.  Checks whether
   realistic mixed/smoothed visibility incentives eventually cross
   c <= 0.2 over 20 generations.

Total: 34 cells x 20 seeds = 680 runs, checkpointed per cell under
``data/darwinian_v3_policy/`` (a fresh tree; no existing archive is
touched).

``f_lot`` is inert at 0.0 by construction: the mixture draw is consumed
only when f_lot > 0, so f_lot = 0.0 reproduces the v1/v2 roulette
bit-for-bit (proved in ``--probe``).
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
import pandas as pd
from joblib import Parallel, delayed

REPO = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (str(REPO), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_darwinian_curiosity import (  # noqa: E402
    CLIFF,
    FIXED,
    GAMMA,
    LANDSCAPES,
    REQUIRED_COLUMNS,
    SEEDS,
    DarwinianModel,
    proof_smoke,
)
from run_v2_smoothed_and_beta import DarwinianV2Model  # noqa: E402
from sciencemodels.agents import Scientist  # noqa: E402

# ------------------------------------------------------------------ paths
OUT = REPO / "data" / "darwinian_v3_policy"
CELLS_DIR = OUT / "cells"
STATE_DIR = OUT / "state"
PROBE_DIR = OUT / "probe"
ANALYSIS_DIR = OUT / "analysis"
for _d in (OUT, CELLS_DIR, STATE_DIR, PROBE_DIR, ANALYSIS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------- constants
SIGMA_C = 0.05
THRESHOLD_C = 0.40          # policy target: final mean_curiosity >= 0.40
GRID_5 = (0.0, 0.25, 0.5, 0.75, 1.0)
H_STD = 800                 # Q1/Q2 horizon (10 generations)
H_LONG = 1600               # Q3 horizon (20 generations)
N_BIG = 50                  # Q2 population
G_BIG = N_BIG / 80.0        # 0.625: preserves the 80-step generation

#: Q1 arms: ("alpha_damped", alpha) and ("mixed_funding", f_lot)
Q2_ARMS = ("prestige", "vis_x_prestige", "visibility", "visibility_lottery")
Q3_ARMS = ("vis_x_prestige", "beta_blend_b050", "v_stock_gv933")


# ----------------------------------------------------------- the subclass
class DarwinianV3Model(DarwinianV2Model):
    """``DarwinianV2Model`` plus the mixed-funding lottery share ``f_lot``.

    Each birth draws its supervisor uniformly over the roster with
    probability ``f_lot`` and by the fitness roulette with probability
    ``1 - f_lot``.  The mixture draw (``rng.uniform()``) is consumed ONLY
    when ``f_lot > 0``; at ``f_lot = 0.0`` the supervisor path consumes
    exactly the v1 roulette draws, so the run is bit-identical to
    ``DarwinianModel`` at the same configuration (proved in the probe).
    """

    def __init__(self, *, f_lot: float = 0.0, **kwargs):
        if not np.isfinite(f_lot) or not (0.0 <= float(f_lot) <= 1.0):
            raise ValueError(f"f_lot must be in [0, 1], got {f_lot!r}")
        # Attribute must exist BEFORE super().__init__(): MyModel.__init__
        # ends by calling end_loop_update() -> __generate_new_agents().
        self.f_lot = float(f_lot)
        fitness_mode = kwargs.pop("fitness_mode", "v1")
        if fitness_mode == "v1":
            # Plain v1 fitness metrics: skip DarwinianV2Model.__init__
            # (which validates fitness_mode against its own two modes) and
            # initialise via DarwinianModel directly; the v2 knobs stay at
            # inert defaults so V2's dispatch falls through to v1.
            self.fitness_mode = "v1"
            self.gamma_v = 0.0
            self.beta = 0.5
            DarwinianModel.__init__(self, **kwargs)
        else:
            super().__init__(fitness_mode=fitness_mode, **kwargs)

    def _draw_supervisor(self, weights, total_weight):
        """One supervisor draw under the mixed-funding design."""
        if self.f_lot > 0.0:
            u = self.rng.uniform()
            if u < self.f_lot:
                idx = int(self.rng.integers(0, len(self._scientists)))
                return self._scientists[idx]
        val = self.rng.uniform(0, total_weight)
        for w, a in zip(weights, self._scientists):
            if val <= w:
                return a
            val -= w
        return self._scientists[-1]

    def _MyModel__generate_new_agents(self):
        """v1's newcomer + turnover path with the mixed-funding draw.

        Verbatim from ``DarwinianModel`` except the inline roulette loop is
        replaced by ``_draw_supervisor``; at ``f_lot = 0.0`` the RNG stream
        is identical (one uniform per birth, same consumption order).
        """
        born = []
        if self.agent_generation_time > 0:
            agents_to_generate: int = np.floor(
                self.steps * self.agent_generation_time
            ) - np.floor((self.steps - 1) * self.agent_generation_time)
            weights = self._fitness_weights()
            total_weight = sum(weights)
            supervisors = [
                self._draw_supervisor(weights, total_weight)
                for _ in range(int(agents_to_generate))
            ]
            for sup in supervisors:
                w = self._birth_curiosity(sup)
                a = Scientist(self, w, self.epsilon)
                a.ideal_merit_cum = np.float64(0.0)
                a.is_newcomer = True
                self.grid.place_agent(a, self._spawn_tile(sup))
                self._scientists.append(a)
                born.append(a)

        # ADR-0003 / P-0009 turnover, verbatim from model.py.
        if self.exit_mode == "fixed_span":
            for _ in born:
                if len(self._scientists) > self.number_agents:
                    victim = max(
                        self._scientists,
                        key=lambda a: (a.age, -a.unique_id),
                    )
                    self._retire_agent(victim)
        elif self.exit_mode in ("age_hazard_sync", "age_hazard_staggered"):
            due = [
                a for a in list(self._scientists)
                if a.tenure_steps >= self.tau_max
            ]
            for a in due:
                self._retire_agent(a)
                self._spawn_one_from_roulette()

        for agent in self._scientists:
            self.grid.properties["explored"].data[agent.pos] = True

    def _spawn_one_from_roulette(self):
        """Age-hazard replacement path with the mixed-funding draw too."""
        if not self._scientists:
            return None
        weights = self._fitness_weights()
        supervisor = self._draw_supervisor(weights, sum(weights))
        a = Scientist(self, self._birth_curiosity(supervisor), self.epsilon)
        a.ideal_merit_cum = np.float64(0.0)
        a.is_newcomer = True
        self.grid.place_agent(a, self._spawn_tile(supervisor))
        self._scientists.append(a)
        return a


# ------------------------------------------------------------------ cells
def cell_list() -> list[dict]:
    """All 34 cells of the three experiments."""
    cells: list[dict] = []
    # Q1 -- partial lottery policy threshold (N=20, g=0.25, H=800)
    for land in LANDSCAPES:
        for alpha in GRID_5:
            cells.append(dict(
                exp="q1_lottery", design="alpha_damped",
                tag=f"q1_alpha{int(round(alpha * 100)):03d}_{land}",
                landscape=land, alpha=float(alpha), f_lot=0.0,
                n_agents=20, g=0.25, steps=H_STD))
        for f_lot in GRID_5:
            cells.append(dict(
                exp="q1_lottery", design="mixed_funding",
                tag=f"q1_flot{int(round(f_lot * 100)):03d}_{land}",
                landscape=land, alpha=1.0, f_lot=float(f_lot),
                n_agents=20, g=0.25, steps=H_STD))
    # Q2 -- finite-size robustness (N=50, g=0.625, H=800)
    for land in LANDSCAPES:
        for arm in Q2_ARMS:
            cells.append(dict(
                exp="q2_finitesize", design=arm,
                tag=f"q2_n{N_BIG}_{arm}_{land}",
                landscape=land, alpha=1.0,
                f_lot=1.0 if arm == "visibility_lottery" else 0.0,
                n_agents=N_BIG, g=G_BIG, steps=H_STD))
    # Q3 -- long-horizon equilibrium (N=20, g=0.25, H=1600)
    for land in LANDSCAPES:
        for arm in Q3_ARMS:
            cells.append(dict(
                exp="q3_longhorizon", design=arm,
                tag=f"q3_{arm}_{land}",
                landscape=land, alpha=1.0, f_lot=0.0,
                n_agents=20, g=0.25, steps=H_LONG))
    assert len(cells) == 34, f"expected 34 cells, got {len(cells)}"
    return cells


def params_for(cell: dict, seed: int) -> dict:
    fname, gparams = LANDSCAPES[cell["landscape"]]
    p = dict(FIXED)
    p.update(
        cell_init_function=fname,
        generation_params=dict(gparams),
        agent_seed=seed,
        vanishing_factor_for_prestige=float(GAMMA),
        inherit_curiosity=True,
        sigma_c=SIGMA_C,
        p_reloc=0.0,
        epsilon_junior=None,
        r_spawn="exact",
        n_agents=cell["n_agents"],
        agent_generation_time=cell["g"],
        step_limit=cell["steps"],
        alpha=cell["alpha"],
        f_lot=cell["f_lot"],
    )
    # fitness configuration per experiment arm
    d = cell["design"]
    if cell["exp"] == "q1_lottery":
        p.update(fitness_mode="v1", fitness="visibility")
    elif cell["exp"] == "q2_finitesize":
        if d in ("prestige", "vis_x_prestige", "visibility"):
            p.update(fitness_mode="v1", fitness=d)
        else:  # visibility_lottery: fitness is inert at f_lot = 1.0
            p.update(fitness_mode="v1", fitness="visibility")
    else:  # q3_longhorizon
        if d == "vis_x_prestige":
            p.update(fitness_mode="v1", fitness="vis_x_prestige")
        elif d == "beta_blend_b050":
            p.update(fitness_mode="beta_blend", beta=0.5, fitness="visibility")
        elif d == "v_stock_gv933":
            p.update(fitness_mode="v_stock", gamma_v=float(GAMMA),
                     fitness="visibility")
        else:
            raise ValueError(f"unknown Q3 arm {d!r}")
    return p


def run_one(cell: dict, seed: int):
    """Run one seeded simulation. Returns ('ok', DataFrame) or ('fail', tb)."""
    try:
        model = DarwinianV3Model(**params_for(cell, seed))
        model.run_mode_for_bulk()
        dc = model.datacollector.get_model_vars_dataframe()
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
        })
        return "ok", frame
    except Exception:  # noqa: BLE001
        return "fail", traceback.format_exc()


# ------------------------------------------------------------------ probes
def proof_flot_identity() -> dict:
    """f_lot = 0.0 must match v1 DarwinianModel(fitness='visibility') bit-for-bit."""
    checks = []
    for land in LANDSCAPES:
        for seed in (0, 1):
            cell = dict(exp="q1_lottery", design="mixed_funding",
                        tag=f"probe_{land}_flot000", landscape=land,
                        alpha=1.0, f_lot=0.0, n_agents=20, g=0.25,
                        steps=H_STD)
            st_v3, f_v3 = run_one(cell, seed)
            assert st_v3 == "ok", f_v3
            fname, gparams = LANDSCAPES[land]
            p_v1 = dict(FIXED)
            p_v1.update(
                cell_init_function=fname,
                generation_params=dict(gparams),
                agent_seed=seed,
                vanishing_factor_for_prestige=float(GAMMA),
                fitness="visibility",
                inherit_curiosity=True,
                sigma_c=SIGMA_C,
                alpha=1.0,
                p_reloc=0.0,
                epsilon_junior=None,
                r_spawn="exact",
            )
            m_v1 = DarwinianModel(**p_v1)
            m_v1.run_mode_for_bulk()
            dc_v1 = m_v1.datacollector.get_model_vars_dataframe()
            cur_v1 = pd.DataFrame(m_v1._curiosity_log)
            same_cur = np.array_equal(
                f_v3["mean_curiosity"].to_numpy(float),
                cur_v1["mean_curiosity"].to_numpy(float))
            same_harv = np.array_equal(
                f_v3["percentage_knowledge_harvested"].to_numpy(float),
                dc_v1["percentage_knowledge_harvested"].to_numpy(float))
            assert same_cur and same_harv, (
                f"f_lot=0 not bit-identical to v1 on {land}/seed{seed}")
            checks.append({"landscape": land, "seed": seed, "bit_identical": True})
    return {"checks": len(checks), "bit_identical": True}


def proof_flot_equivalence(n_seeds: int = 12) -> dict:
    """f_lot = 1.0 must be distributionally equivalent to alpha = 0.0.

    Both are pure uniform lotteries over the roster; the RNG streams
    differ, so equivalence is statistical.  The lottery outcome has large
    seed dispersion (sd ~ 0.25--0.29), so with ``n_seeds`` per arm the
    standard error of the mean difference is ~0.11; a hard threshold of
    0.20 (~1.8 s.e.) discriminates a real mechanistic break (v1's
    collapse gap is 0.35) from a bad draw while staying deterministic
    enough for a canary.
    """
    out = {}
    for land in LANDSCAPES:
        cell_flot = dict(exp="q1_lottery", design="mixed_funding",
                         tag=f"probe_{land}_flot100", landscape=land,
                         alpha=1.0, f_lot=1.0, n_agents=20, g=0.25,
                         steps=H_STD)
        cell_alpha = dict(exp="q1_lottery", design="alpha_damped",
                          tag=f"probe_{land}_alpha000", landscape=land,
                          alpha=0.0, f_lot=0.0, n_agents=20, g=0.25,
                          steps=H_STD)
        finals = {}
        for name, cell in (("flot100", cell_flot), ("alpha000", cell_alpha)):
            vals = []
            for seed in range(n_seeds):
                st, fr = run_one(cell, seed)
                assert st == "ok", (name, seed)
                vals.append(float(fr.loc[fr["step"] == H_STD,
                                         "mean_curiosity"].iloc[0]))
            finals[name] = np.array(vals)
        diff = float(abs(finals["flot100"].mean() - finals["alpha000"].mean()))
        assert diff < 0.20, (
            f"f_lot=1.0 vs alpha=0.0 not equivalent on {land}: "
            f"|{finals['flot100'].mean():.4f} - {finals['alpha000'].mean():.4f}| "
            f"= {diff:.4f} >= 0.20")
        out[land] = {"flot100_mean": round(float(finals["flot100"].mean()), 4),
                     "alpha000_mean": round(float(finals["alpha000"].mean()), 4),
                     "abs_diff": round(diff, 4), "n_seeds": n_seeds}
    return out


def proof_binding() -> dict:
    """f_lot binds (0.0 vs 0.5 vs 1.0 differ) and the N=50 clock holds."""
    out = {}
    frames = {}
    for flot in (0.0, 0.5, 1.0):
        cell = dict(exp="q1_lottery", design="mixed_funding",
                    tag=f"probe_mgstd5_flot{int(flot * 100):03d}",
                    landscape="mgstd5", alpha=1.0, f_lot=flot,
                    n_agents=20, g=0.25, steps=H_STD)
        st, fr = run_one(cell, 0)
        assert st == "ok", (flot, fr)
        frames[flot] = fr
    pairs = {}
    for a, b in ((0.0, 0.5), (0.0, 1.0), (0.5, 1.0)):
        diff = float(np.max(np.abs(
            frames[a]["mean_curiosity"].to_numpy(float)
            - frames[b]["mean_curiosity"].to_numpy(float))))
        assert diff > 0.0, f"f_lot inert between {a} and {b}"
        pairs[f"{a}_vs_{b}"] = round(diff, 6)
    out["flot_max_abs_diff"] = pairs

    # N=50 clock: after exactly 80 steps the 50 founders are replaced once.
    cell50 = dict(exp="q2_finitesize", design="visibility",
                  tag="probe_q2_clock", landscape="mgstd5", alpha=1.0,
                  f_lot=0.0, n_agents=N_BIG, g=G_BIG, steps=H_STD)
    m = DarwinianV3Model(**params_for(cell50, 0))
    for _ in range(80):
        m.step(True)
    ids = [a.unique_id for a in m._scientists]
    assert len(ids) == N_BIG, f"N drifted: {len(ids)} != {N_BIG}"
    assert min(ids) > N_BIG, (
        f"founders not fully replaced after 80 steps (min id {min(ids)})")
    out["n50_clock"] = {"n": len(ids), "min_id_after_80_steps": int(min(ids))}
    return out


def proof_schema_and_timing(n_jobs: int) -> dict:
    """Verify worker-written schema and per-run wall time (Q1 + Q3 cells)."""
    out = {}
    for cell in (cell_list()[0], cell_list()[-1]):
        t0 = time.time()
        rows = Parallel(n_jobs=min(n_jobs, 2), return_as="list")(
            delayed(run_one)(cell, s) for s in SEEDS[:2])
        wall = time.time() - t0
        ok = [r for st, r in rows if st == "ok"]
        assert len(ok) == 2, f"schema probe {cell['tag']}: {len(ok)}/2 ok"
        frame = pd.concat(ok, ignore_index=True)
        missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
        assert not missing, f"missing columns: {missing}"
        assert len(frame) == 2 * (cell["steps"] + 1), (
            f"expected {2 * (cell['steps'] + 1)} rows, got {len(frame)}")
        out[cell["tag"]] = {"rows": int(len(frame)), "missing": missing,
                            "two_seed_wall_s": round(wall, 2)}
    path = PROBE_DIR / "schema_probe.csv"
    pd.concat([pd.DataFrame({"tag": [k]}) for k in out]).to_csv(path,
                                                                index=False)
    return out


# --------------------------------------------------------------- the sweep
def run_cell(cell: dict, n_jobs: int, log) -> dict:
    tag = cell["tag"]
    csv_path = CELLS_DIR / f"{tag}.csv"
    state_path = STATE_DIR / f"{tag}.json"
    if state_path.is_file() and csv_path.is_file():
        st = json.loads(state_path.read_text())
        if st.get("status") == "ok" and st.get("seeds_ok") == len(SEEDS):
            log(f"SKIP {tag} (already ok, {st['rows']} rows)")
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
    status = ("ok" if len(frames) == n_expect
              else ("ok_with_failures" if frames else "crashed"))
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
        "cell_tag": tag, "exp": cell["exp"], "status": status,
        "params": dict(cell),
        "seeds_ok": len(frames), "seeds_failed": len(errors),
        "rows": n_rows, "rows_expected": n_expect * (cell["steps"] + 1),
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
    ap.add_argument("--probe", action="store_true",
                    help="run smoke, identity, equivalence, binding and "
                         "schema/timing proofs only")
    ap.add_argument("--n-jobs", type=int, default=4)
    args = ap.parse_args()

    log_path = OUT / "run_log.txt"

    def log(msg: str) -> None:
        line = f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")

    if args.probe:
        log("PROBE start")
        smoke = proof_smoke()
        log(f"PROBE smoke ok: rc={smoke['rc']} ({smoke['tail']})")
        ident = proof_flot_identity()
        log(f"PROBE f_lot=0 identity ok: {ident['checks']} checks")
        equiv = proof_flot_equivalence()
        log(f"PROBE f_lot=1 ~ alpha=0 equivalence ok: {json.dumps(equiv)}")
        binding = proof_binding()
        log(f"PROBE binding ok: {json.dumps(binding)}")
        schema = proof_schema_and_timing(args.n_jobs)
        log(f"PROBE schema/timing ok: {json.dumps(schema)}")
        res = {"smoke": smoke, "flot_identity": ident,
               "flot_equivalence": equiv, "binding": binding,
               "schema_timing": schema,
               "probed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        (PROBE_DIR / "probe_results.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return 0

    t_start = time.time()
    cells = cell_list()
    design = {
        "schema": "darwinian_v3_policy",
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "grid": f"cells={len(cells)} seeds={len(SEEDS)}",
        "fixed": {k: (v if not callable(v) else v.__name__)
                  for k, v in FIXED.items()},
        "gamma_prestige": float(GAMMA), "sigma_c": SIGMA_C,
        "threshold_c": THRESHOLD_C,
        "q1": {"alpha_levels": list(GRID_5), "flot_levels": list(GRID_5),
               "n": 20, "g": 0.25, "steps": H_STD},
        "q2": {"arms": list(Q2_ARMS), "n": N_BIG, "g": G_BIG,
               "steps": H_STD},
        "q3": {"arms": list(Q3_ARMS), "n": 20, "g": 0.25, "steps": H_LONG},
        "landscapes": {k: {"fn": v[0].__name__, "params": v[1]}
                       for k, v in LANDSCAPES.items()},
        "cliff": CLIFF,
        "n_jobs": args.n_jobs,
        "model_boundary": ("DarwinianV3Model subclasses DarwinianV2Model("
                           "DarwinianModel(MyModel)); no sciencemodels/ edit"),
    }
    (OUT / "design.json").write_text(json.dumps(design, indent=1, default=str))

    gross = len(cells) * len(SEEDS)
    log(f"sweep start: cells={len(cells)} gross_runs={gross} "
        f"seeds/cell={len(SEEDS)} n_jobs={args.n_jobs}")

    states = []
    for i, cell in enumerate(cells, 1):
        st = run_cell(cell, args.n_jobs, log)
        states.append(st)
        if i % 4 == 0 or i == len(cells):
            log(f"progress {i}/{len(cells)} cells, "
                f"elapsed={time.time() - t_start:.0f}s")

    n_ok = sum(1 for s in states if s["status"] == "ok")
    n_part = sum(1 for s in states if s["status"] == "ok_with_failures")
    n_crash = sum(1 for s in states if s["status"] == "crashed")
    runs_ok = sum(s["seeds_ok"] for s in states)
    runs_fail = sum(s["seeds_failed"] for s in states)
    wall = time.time() - t_start
    summary_line = (
        f"GROSS cells={len(cells)} runs={gross} | NET ok_cells={n_ok} "
        f"ok_with_failures={n_part} crashed={n_crash} "
        f"runs_ok={runs_ok} runs_failed={runs_fail} wall={wall:.1f}s")
    log(summary_line)
    print(summary_line)
    return 0 if n_crash == 0 and runs_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
