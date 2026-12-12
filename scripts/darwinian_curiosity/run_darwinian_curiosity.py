"""Darwinian curiosity pilot -- sciencemodels, CONT8 / IE-0008.

Empirically tests whether Darwinian evolution of curiosity under
visibility-based reproduction drives a scientific population from moderate
curiosity (c_0 ~ U(0,1), mean 0.5) down across the Stage-2 herding cliff
(c <= 0.2), and which of Paul's CONT8 countermeasures arrest that drift.

All mechanics live in ``DarwinianModel``, a SUBCLASS of ``MyModel`` -- no
model file is touched (owner boundary; the pattern follows
``scripts/interventions/run_interventions_v1.py``):

  fitness              supervisor weight metric for the reproduction
                       roulette: "prestige" | "prestige_visibility" |
                       "visibility" | "vis_x_prestige"
  inherit_curiosity    True: c_new = clip(c_sup + N(0, sigma_c), 0, 1);
                       False: fresh draw from U(0,1) (non-heritable control)
  sigma_c              bounded Gaussian mutation scale
  alpha                roulette exponent, p_i ~ W_i^alpha (alpha = 0: pure
                       uniform lottery)
  p_reloc              sabbatical relocation rate (depletion-triggered,
                       the exact hook of run_interventions_v1.py)
  epsilon_junior       perception noise for tenure < junior_tenure steps
  r_spawn              "exact" (supervisor tile) | "random" birth tile

ADR-0003 canonical clock throughout: N = 20, g = 0.25,
exit_mode = "fixed_span", tau_max = 80, gamma = 0.933, harvest = 0.02,
epsilon = 0.1, use_visibility_reward = True.  H = 800 steps = 10 academic
generations, 20 seeds per cell.

Grid (owner brief, task/darwinian-curiosity-pilot):
- Part A (selection engine): 4 fitness metrics x 2 landscapes x 2 mutation
  scales (sigma_c in {0.02, 0.05}) = 16 cells, plus the non-heritable
  control (inherit_curiosity = False on "visibility" and "prestige",
  2 landscapes) = 4 cells; 20 cells x 20 seeds = 400 runs.
  NOTE on the brief's arithmetic: the brief states "32 + 4 = 36 cells".
  The stated factor levels give 4 x 2 x 2 = 16 + 4 = 20 cells; the factor
  levels are implemented as written and the count difference is disclosed
  in the report.
- Part B (CONT8 countermeasures) on the Part A metric with the strongest
  downward drift in mean_curiosity (or on "visibility" and
  "vis_x_prestige" if both drift), sigma_c = 0.05:
  lottery alpha in {1.0, 0.5, 0.0}; sabbatical p_reloc in {0.0, 0.02};
  retention gamma in {0.5, 0.933, 1.0}; junior noise (a) sigma_c = 0.15,
  (b) epsilon_junior = 0.30 (tenure < 20), (c) r_spawn = "random".
  The alpha = 1.0 / p_reloc = 0.0 / gamma = 0.933 baseline is the Part A
  cell and is reused, so Part B adds 8 cells per (metric x landscape).

Checkpoint per cell into ``cells/`` with an atomic replace (tmp -> row-count
check -> os.replace), plus a state JSON per cell; a restart skips verified
units only.  A failing seed is recorded, never dropped silently.

Proofs before the grid (``--probe``): tests/test_smoke.py PASS, bit-identity
of the baseline configuration against plain ``MyModel`` (exit_mode =
"fixed_span", g = 0.25, tau_max = 80, vanishing = 0.933) across 3 seeds,
binding of every knob, schema of a WORKER-written cell file, and per-run
timing.
"""
from __future__ import annotations

import argparse
import importlib.util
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

from joblib import Parallel, delayed  # noqa: E402

from sciencemodels import landscapes as L  # noqa: E402
from sciencemodels.agents import Scientist  # noqa: E402
from sciencemodels.model import (  # noqa: E402
    CANONICAL_AGENT_GENERATION_TIME,
    CANONICAL_TAU_MAX,
    CANONICAL_VANISHING_FACTOR,
    MyModel,
)

# --- reuse the EXACT depletion-triggered relocation hook (p_reloc when
# --- k < 0.025) from the interventions driver, by import as the brief asks.
_spec = importlib.util.spec_from_file_location(
    "run_interventions_v1",
    REPO / "scripts" / "interventions" / "run_interventions_v1.py",
)
_interventions = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_interventions)

OUT = REPO / "data" / "darwinian_curiosity_v1"
CELLS_DIR = OUT / "cells"
STATE_DIR = OUT / "state"
PROBE_DIR = OUT / "probe"
ANALYSIS_DIR = OUT / "analysis"
for d in (OUT, CELLS_DIR, STATE_DIR, PROBE_DIR, ANALYSIS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- constants
SEEDS = list(range(20))
STEPS = 800                                # 10 academic generations
ENTRY_G = CANONICAL_AGENT_GENERATION_TIME  # 0.25 newcomers/step
TAU_MAX = CANONICAL_TAU_MAX                # 80
GAMMA = CANONICAL_VANISHING_FACTOR         # 0.5 ** (1/10) ~ 0.933
JUNIOR_TENURE = 20                         # steps (one canonical generation)
CLIFF = 0.2                                # Stage-2 herding cliff c <= 0.2

FITNESS_METRICS = ("prestige", "prestige_visibility", "visibility",
                   "vis_x_prestige")
CONTROL_METRICS = ("visibility", "prestige")   # non-heritable controls
SIGMA_A = (0.02, 0.05)
SPAWN_LEVELS = ("exact", "random")

LANDSCAPES = {
    "mgstd5": (L.multipleGaussians, {"std": 5, "number_gaussians": 2}),
    "noisypr5": (L.noisyGaussian, {"prop_random": 5, "std": 5,
                                   "std_curiosity": 0.1}),
}

FIXED = {
    "n_agents": 20,
    "initial_curiosity": 0.5,      # mean of the U(0,1) founder cohort
    "epsilon": 0.1,
    "harvest": 0.02,
    "grid_size": 20,
    "use_distance": True,
    "use_visibility_reward": True,
    "knowledge_normalization": "share",
    "prestige_accrual": "harvested",
    "dyadic_mode": "off",
    "exit_mode": "fixed_span",
    "tau_max": TAU_MAX,
    "agent_generation_time": ENTRY_G,
    # initial cohort curiosity: c_i(0) ~ U(0,1) (brief, IE-0008)
    "agent_generation_function": L.uniform,
    "step_limit": STEPS,
}

# Columns every analysis step may rely on (schema proof asserts these).
REQUIRED_COLUMNS = [
    "agent_seed", "step",
    "mean_curiosity", "std_curiosity", "pct_low_curiosity",
    "percentage_knowledge_harvested", "explored_percentage",
    "corr_prestige_ideal_merit", "top10pct_prestige_share",
]


# ------------------------------------------------------------ the subclass
class DarwinianModel(MyModel):
    """``MyModel`` plus the IE-0008 Darwinian selection loop.

    Every knob is inert at its baseline level, which is what makes the
    bit-identity proof possible: ``fitness="prestige"`` reproduces the
    model's raw prestige weights, ``alpha=1.0`` skips the exponentiation,
    ``inherit_curiosity=False`` calls the model's own
    ``agent_generation_function`` path, ``p_reloc=0.0`` short-circuits the
    relocation loop, ``epsilon_junior=None`` leaves agent noise untouched
    and ``r_spawn="exact"`` returns ``sup.pos`` without drawing from the
    RNG.
    """

    def __init__(self, *, fitness: str = "prestige",
                 inherit_curiosity: bool = True, sigma_c: float = 0.05,
                 alpha: float = 1.0, p_reloc: float = 0.0,
                 epsilon_junior: float | None = None,
                 junior_tenure: int = JUNIOR_TENURE,
                 r_spawn: str = "exact", **kwargs):
        if fitness not in FITNESS_METRICS:
            raise ValueError(
                f"fitness must be one of {FITNESS_METRICS}, got {fitness!r}")
        if not (0.0 <= float(alpha) <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
        if not np.isfinite(sigma_c) or sigma_c < 0.0:
            raise ValueError(f"sigma_c must be finite and >= 0, got {sigma_c!r}")
        if not np.isfinite(p_reloc) or not (0.0 <= p_reloc <= 1.0):
            raise ValueError(f"p_reloc must be in [0, 1], got {p_reloc!r}")
        if epsilon_junior is not None and not (0.0 <= epsilon_junior <= 1.0):
            raise ValueError(
                f"epsilon_junior must be None or in [0, 1], got {epsilon_junior!r}")
        if r_spawn not in SPAWN_LEVELS:
            raise ValueError(f"r_spawn must be one of {SPAWN_LEVELS}, got {r_spawn!r}")
        # Attributes must exist BEFORE super().__init__(): mesa wraps
        # self.step at Model-init time (resolving to this subclass's
        # override), and MyModel.__init__ ends by calling end_loop_update,
        # which the curiosity log below appends to.
        self.fitness = fitness
        self.inherit_curiosity = bool(inherit_curiosity)
        self.sigma_c = float(sigma_c)
        self.alpha = float(alpha)
        self.p_reloc = float(p_reloc)
        self.epsilon_junior = epsilon_junior
        self.junior_tenure = int(junior_tenure)
        self.r_spawn = r_spawn
        self._curiosity_log: list[dict] = []
        super().__init__(**kwargs)

    # ---- IE-0008 ingredient 1: differential reproduction (fitness W_i)
    def _fitness_weights(self) -> list[float]:
        """Supervisor roulette weights W_i^alpha over the current roster.

        Fallbacks: ``vis_x_prestige`` drops the prestige factor when mean
        prestige is zero (division guard) and falls back to pure visibility
        when the whole weighted sum is zero (the brief's rule).  An all-zero
        weight vector is NOT repaired: the roulette then draws
        ``rng.uniform(0, 0) == 0.0`` and picks the first roster agent,
        which mirrors plain ``MyModel``'s degenerate step-0 spawn (all
        stocks are zero at init) exactly -- repairing it to a uniform
        lottery would break bit-identity at the baseline.  No fallback
        consumes RNG beyond the roulette draw itself.
        """
        if self.fitness == "prestige":
            w = [a.prestige for a in self._scientists]
        elif self.fitness == "prestige_visibility":
            w = [a.prestige_visibility for a in self._scientists]
        else:
            vis = [max(a.visibility, 0.0) for a in self._scientists]
            if self.fitness == "visibility":
                w = vis
            else:  # vis_x_prestige
                mean_p = float(np.mean([a.prestige for a in self._scientists]))
                if mean_p > 0.0:
                    w = [v * (a.prestige / mean_p)
                         for v, a in zip(vis, self._scientists)]
                else:
                    w = vis
                if sum(w) == 0.0:
                    w = vis
        if self.alpha != 1.0:
            # 0.0 ** 0.0 == 1.0 in Python: alpha = 0 is a pure uniform
            # lottery even for zero-weight agents, as the brief specifies.
            w = [x ** self.alpha for x in w]
        return w

    # ---- IE-0008 ingredient 2: trait transmission with mutation
    def _birth_curiosity(self, sup) -> np.float64:
        """Newcomer curiosity: inherited with bounded Gaussian mutation, or
        a fresh U(0,1) draw through the model's own generator (control)."""
        if not self.inherit_curiosity:
            return self.agent_generation_function(
                self.initial_curiosity, self.rng, self.generation_params)
        return np.float64(np.clip(
            sup.curiosity + self.rng.normal(0.0, self.sigma_c), 0.0, 1.0))

    def _spawn_tile(self, sup):
        """Birth tile: the supervisor's tile (baseline) or a uniform tile."""
        if self.r_spawn == "exact":
            return sup.pos                      # no RNG draw: bit-identical
        return (int(self.rng.integers(0, self.size)),
                int(self.rng.integers(0, self.size)))

    # ---- the reproduction path: the model's own method with three swaps
    def _MyModel__generate_new_agents(self):
        """The model's newcomer + turnover path with Darwinian weights.

        Copied from ``model.py`` verbatim except (a) the roulette weight is
        the Darwinian ``_fitness_weights()`` vector, (b) the newborn's
        curiosity comes from ``_birth_curiosity`` and (c) the birth tile
        comes from ``_spawn_tile``.  At baseline the weight vector is
        bit-identical to the model's raw prestige values, so the whole RNG
        stream matches.  The ``fixed_span`` retirement block and the
        explored-flag sweep are kept exactly.
        """
        born = []
        if self.agent_generation_time > 0:
            agents_to_generate: int = np.floor(
                self.steps * self.agent_generation_time
            ) - np.floor((self.steps - 1) * self.agent_generation_time)
            weights = self._fitness_weights()
            total_weight = sum(weights)
            supervisors = []
            for _ in range(int(agents_to_generate)):
                val = self.rng.uniform(0, total_weight)
                for w, a in zip(weights, self._scientists):
                    if val <= w:
                        supervisors.append(a)
                        break
                    val -= w
            for sup in supervisors:
                w = self._birth_curiosity(sup)
                a = Scientist(self, w, self.epsilon)
                # accumulator init: covers the birth-step collection and
                # final-wave newcomers (mirrors model.py)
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
        """Age-hazard replacement path with the Darwinian weights too.

        Never fires under ``fixed_span`` (the experiment's only exit mode);
        overridden so the Darwinian loop is closed in every turnover mode.
        """
        if not self._scientists:
            return None
        weights = self._fitness_weights()
        total_weight = sum(weights)
        val = self.rng.uniform(0, total_weight)
        supervisor = self._scientists[0]
        for w, a in zip(weights, self._scientists):
            if val <= w:
                supervisor = a
                break
            val -= w
        a = Scientist(self, self._birth_curiosity(supervisor), self.epsilon)
        a.ideal_merit_cum = np.float64(0.0)
        a.is_newcomer = True
        self.grid.place_agent(a, self._spawn_tile(supervisor))
        self._scientists.append(a)
        return a

    # ---- CONT8 countermeasures: junior noise + sabbatical shocks
    def step(self, endupdate=True):
        if self.epsilon_junior is not None:
            # junior perception noise: epsilon_junior below junior_tenure
            # steps of tenure, the model's base epsilon afterwards.
            for a in self._scientists:
                a.epsilon = (self.epsilon_junior
                             if a.tenure_steps < self.junior_tenure
                             else self.epsilon)
        if self.p_reloc > 0.0:
            self._sabbatical_relocate()
        return super().step(endupdate=endupdate)

    # The EXACT depletion-triggered relocation hook (p_reloc when
    # knowledge < 0.025) imported from run_interventions_v1.py (P-0003.2).
    _sabbatical_relocate = _interventions.InterventionsModel._sabbatical_relocate

    # ---- per-step curiosity trajectories (read-only: no RNG consumed)
    def end_loop_update(self):
        super().end_loop_update()
        cs = np.array([a.curiosity for a in self._scientists],
                      dtype=np.float64)
        self._curiosity_log.append({
            "mean_curiosity": float(cs.mean()),
            "std_curiosity": float(cs.std()),
            "pct_low_curiosity": float(np.mean(cs <= CLIFF)),
        })


# ------------------------------------------------------------------ cells
def cell_list_part_a() -> list[dict]:
    """The 20 cells of the owner brief's Part A (16 heritable + 4 control)."""
    cells = []
    for fitness in FITNESS_METRICS:
        for land in LANDSCAPES:
            for sigma in SIGMA_A:
                cells.append(dict(
                    part="A", arm="selection", fitness=fitness, landscape=land,
                    sigma_c=sigma, inherit_curiosity=True, alpha=1.0,
                    p_reloc=0.0, gamma=float(GAMMA), epsilon_junior=None,
                    r_spawn="exact"))
    for fitness in CONTROL_METRICS:
        for land in LANDSCAPES:
            cells.append(dict(
                part="A", arm="control", fitness=fitness, landscape=land,
                sigma_c=0.05, inherit_curiosity=False, alpha=1.0,
                p_reloc=0.0, gamma=float(GAMMA), epsilon_junior=None,
                r_spawn="exact"))
    assert len(cells) == 20, f"expected 20 Part-A cells, got {len(cells)}"
    return cells


#: Part B arms beyond the reused Part-A baseline cell.  Each entry maps the
#: arm name to the knob overrides on top of (sigma_c=0.05, inherit=True,
#: alpha=1.0, p_reloc=0.0, gamma=0.933, epsilon_junior=None, r_spawn="exact").
PART_B_ARMS = {
    "lottery_a05": {"alpha": 0.5},
    "lottery_a00": {"alpha": 0.0},
    "sabbatical_p02": {"p_reloc": 0.02},
    "retention_g05": {"gamma": 0.5},
    "retention_g10": {"gamma": 1.0},
    "mutation_s015": {"sigma_c": 0.15},
    "junior_eps030": {"epsilon_junior": 0.30},
    "spawn_random": {"r_spawn": "random"},
}


def cell_list_part_b(metrics) -> list[dict]:
    """Part B cells: 8 intervention arms per (metric x landscape)."""
    cells = []
    for fitness in metrics:
        if fitness not in FITNESS_METRICS:
            raise ValueError(f"unknown Part-B metric {fitness!r}")
        for land in LANDSCAPES:
            for arm, overrides in PART_B_ARMS.items():
                cell = dict(
                    part="B", arm=arm, fitness=fitness, landscape=land,
                    sigma_c=0.05, inherit_curiosity=True, alpha=1.0,
                    p_reloc=0.0, gamma=float(GAMMA), epsilon_junior=None,
                    r_spawn="exact")
                cell.update(overrides)
                cells.append(cell)
    return cells


def cell_tag(cell: dict) -> str:
    sig = f"s{int(round(cell['sigma_c'] * 100)):03d}"
    if cell["part"] == "A":
        inh = "inh1" if cell["inherit_curiosity"] else "inh0"
        return f"A_{cell['fitness']}_{cell['landscape']}_{sig}_{inh}"
    return f"B_{cell['fitness']}_{cell['landscape']}_{cell['arm']}"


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
        })
        return "ok", frame
    except Exception:                              # noqa: BLE001
        return "fail", traceback.format_exc()


# ------------------------------------------------------------------ proofs
def proof_smoke() -> dict:
    """The repo's seeded canary must pass in this worktree."""
    env = dict(os.environ, MPLBACKEND="Agg")
    proc = subprocess.run(
        [sys.executable, str(REPO / "tests" / "test_smoke.py")],
        capture_output=True, text=True, env=env, cwd=REPO)
    tail = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    assert proc.returncode == 0, (
        f"test_smoke.py failed (rc={proc.returncode}):\n"
        f"{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
    return {"rc": proc.returncode, "tail": tail}


def proof_identity() -> dict:
    """Baseline DarwinianModel must reproduce plain MyModel bit-for-bit.

    Config per the brief: exit_mode="fixed_span", g=0.25, tau_max=80,
    vanishing=0.933 (the ADR-0003 canonical clock), 3 seeds x 2 landscapes.
    """
    results = []
    for land in LANDSCAPES:
        for seed in (0, 1, 2):
            cell = dict(part="A", arm="selection", fitness="prestige",
                        landscape=land, sigma_c=0.05, inherit_curiosity=False,
                        alpha=1.0, p_reloc=0.0, gamma=float(GAMMA),
                        epsilon_junior=None, r_spawn="exact")
            st_plain, (m_plain, dc_plain) = run_one(cell, seed, model_cls=MyModel)
            assert st_plain == "ok", st_plain
            params = params_for(cell, seed)
            m_mine = DarwinianModel(**params)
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
                f"baseline not bit-identical on {land}/seed{seed}: "
                f"trajectory_equal={same} worst_report_diff={worst}")
            results.append(dict(landscape=land, seed=seed,
                                trajectory_equal=bool(same), worst=worst,
                                n_common_keys=len(common),
                                driver_only=sorted(set(rep_mine) - set(rep_plain))))
    return {"checks": len(results), "worst": 0.0}


def proof_binding() -> dict:
    """Each knob must move the curiosity trajectory."""
    base = dict(part="A", arm="selection", fitness="prestige",
                landscape="mgstd5", sigma_c=0.05, inherit_curiosity=False,
                alpha=1.0, p_reloc=0.0, gamma=float(GAMMA),
                epsilon_junior=None, r_spawn="exact")
    variants = {
        "fitness": dict(base, fitness="visibility"),
        "inherit_curiosity": dict(base, inherit_curiosity=True),
        "sigma_c": dict(base, inherit_curiosity=True, sigma_c=0.02),
        "alpha": dict(base, alpha=0.0),
        "p_reloc": dict(base, p_reloc=0.02),
        "epsilon_junior": dict(base, epsilon_junior=0.30),
        "r_spawn": dict(base, r_spawn="random"),
    }
    st0, b = run_one(base, 0)
    assert st0 == "ok"
    out = {}
    for knob, cell in variants.items():
        st, v = run_one(cell, 0)
        assert st == "ok", (knob, st)
        moved_cols = [c for c in REQUIRED_COLUMNS
                      if c not in ("agent_seed", "step")
                      and not np.array_equal(
                          b[c].to_numpy(float), v[c].to_numpy(float),
                          equal_nan=True)]
        assert moved_cols, f"binding failed: {knob} moved nothing"
        out[knob] = moved_cols
    # sigma_c binding must go THROUGH the mutation scale: with inherit on,
    # sigma_c = 0.02 vs 0.05 must give different trajectories.
    c02 = dict(base, inherit_curiosity=True, sigma_c=0.02)
    c05 = dict(base, inherit_curiosity=True, sigma_c=0.05)
    st1, v1 = run_one(c02, 0)
    st2, v2 = run_one(c05, 0)
    assert st1 == st2 == "ok"
    assert not np.array_equal(v1["mean_curiosity"].to_numpy(float),
                              v2["mean_curiosity"].to_numpy(float),
                              equal_nan=True), "sigma_c scale inert"
    out["sigma_c_scale"] = ["mean_curiosity"]
    return out


def proof_schema(cell: dict, n_jobs: int) -> dict:
    """A WORKER-written cell file must carry every analysis column."""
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
    return {"rows": int(len(back)), "columns": sorted(back.columns),
            "missing": missing}


def probe_timing() -> dict:
    out = {}
    for land in LANDSCAPES:
        cell = dict(part="A", arm="selection", fitness="visibility",
                    landscape=land, sigma_c=0.05, inherit_curiosity=True,
                    alpha=1.0, p_reloc=0.0, gamma=float(GAMMA),
                    epsilon_junior=None, r_spawn="exact")
        t0 = time.time()
        st, _ = run_one(cell, 0)
        out[land] = {"wall_s": round(time.time() - t0, 2), "status": st}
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
        "cell_tag": tag, "part": cell["part"], "arm": cell["arm"],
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


def preflight_snapshot(path: Path) -> None:
    try:
        out = subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
        heavy = [ln for ln in out.splitlines()
                 if any(k in ln for k in ("python", "julia"))
                 and "grep" not in ln]
        path.write_text(f"{len(heavy)} live python/julia processes\n" + "\n".join(heavy))
    except Exception as exc:                       # noqa: BLE001
        path.write_text(f"snapshot failed: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true",
                    help="run smoke/identity/binding/schema/timing proofs only")
    ap.add_argument("--part", default="all", choices=["all", "A", "B"])
    ap.add_argument("--metrics", nargs="+", default=["visibility"],
                    choices=list(FITNESS_METRICS),
                    help="Part-B fitness metric(s): the Part-A strongest "
                         "drifter, or visibility + vis_x_prestige if both drift")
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
            + "; ".join(f"{k}->{','.join(v)}" for k, v in binding.items()))
        schema = proof_schema(cell_list_part_a()[0], args.n_jobs)
        log(f"PROBE schema ok: {schema['rows']} rows, missing={schema['missing']}")
        timing = probe_timing()
        log(f"PROBE timing: {timing}")
        (PROBE_DIR / "probe_results.json").write_text(json.dumps(
            {"smoke": smoke, "identity": ident, "binding": binding,
             "schema": schema, "timing": timing}, indent=1, default=str))
        print(json.dumps({"smoke": smoke, "identity": ident,
                          "binding": binding, "schema": schema,
                          "timing": timing}, indent=1, default=str))
        return 0

    t_start = time.time()
    cells = []
    if args.part in ("all", "A"):
        cells += cell_list_part_a()
    if args.part in ("all", "B"):
        cells += cell_list_part_b(args.metrics)
    design = {
        "schema": "darwinian_curiosity_v1",
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "grid": f"part={args.part} cells={len(cells)} seeds={len(SEEDS)} "
                f"steps={STEPS}",
        "fixed": {k: (v if not callable(v) else v.__name__)
                  for k, v in FIXED.items()},
        "fitness_metrics": list(FITNESS_METRICS),
        "control_metrics": list(CONTROL_METRICS),
        "sigma_A": list(SIGMA_A),
        "part_b_arms": PART_B_ARMS,
        "part_b_metrics": args.metrics,
        "landscapes": {k: {"fn": v[0].__name__, "params": v[1]}
                       for k, v in LANDSCAPES.items()},
        "cliff": CLIFF,
        "n_jobs": args.n_jobs,
        "model_boundary": "DarwinianModel subclasses MyModel; no model edit",
        "brief_arithmetic_note": (
            "brief states 32+4=36 Part-A cells; the stated factor levels "
            "give 4x2x2+4=20 cells (implemented as written)"),
    }
    (OUT / "design.json").write_text(json.dumps(design, indent=1, default=str))
    preflight_snapshot(OUT / "process_snapshot.txt")

    gross = len(cells) * len(SEEDS)
    log(f"sweep start: part={args.part} cells={len(cells)} gross_runs={gross} "
        f"seeds/cell={len(SEEDS)} steps={STEPS} n_jobs={args.n_jobs}")

    states = []
    for i, cell in enumerate(cells, 1):
        st = run_cell(cell, args.n_jobs, log)
        states.append(st)
        if i % 5 == 0:
            log(f"progress {i}/{len(cells)} cells, "
                f"elapsed={time.time() - t_start:.0f}s")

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
