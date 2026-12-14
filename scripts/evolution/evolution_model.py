"""Evolutionary curiosity loop (CONT8 storyline, IE-0008 mechanism).

``EvolutionModel`` subclasses the refill-gaussian round's
``GaussianRefillModel`` (imported read-only from
``scripts/refill_gaussian/run_refill_gaussian.py``) and adds the three design
choices Paul ruled on 2026-12-07 (recorded in
``AdmiralsLog/proposals/P-0012-evolutionary-curiosity-selection.md``):

1. **Heritable curiosity.**  A newcomer inherits the supervisor's curiosity
   plus Gaussian mutation, ``c_new = clip(c_sup + eta, 0, 1)``,
   ``eta ~ N(0, mutation_sd^2)``.
2. **Supervisor (fitness) rule.**  ``prestige_x_visibility`` draws the
   supervisor with probability proportional to ``P~_i * V~_i``, where
   ``P~_i = P_i / mean_j P_j`` (the ``fitness_prestige_stock``) and
   ``V~_i = V_i / mean_j V_j`` (the agent's unweighted peer-proximity
   ``visibility``), both normalised across all active agents.  Because both
   normalising constants are population-wide, the draw probability equals
   ``P_i V_i / sum_j P_j V_j``: the choice of normalising constant (mean, sum
   or max) does not change selection.  ``prestige`` with
   ``fitness_prestige_stock="prestige_visibility"`` draws proportional to the
   model's own ``prestige_visibility`` stock (each harvest credited as the
   mean over the other scientists of ``harvest^c_j * V^(1 - c_j)``: output as
   the peers, with their own curiosity, value it; added for
   ``evolution_v2``).  ``visibility`` draws proportional to
   ``V~_i`` alone (pure attention, added for ``evolution_v2``).  ``uniform`` is
   the neutral (no selection) reference; ``prestige`` delegates to the
   model's own roulette.
3. **Harvest-conserving Gaussian refill at any sigma.**  The refill round
   only admits sigma in {1, 3, 6} through its ``refill_mode`` labels, so the
   same kernel and target draw (``_torus_gaussian_probs`` /
   ``_draw_gaussian_target``, reused unchanged) are driven here by
   ``refill_sigma``.  With ``refill_sigma=6`` the model is bit-identical to
   ``GaussianRefillModel(refill_mode="gaussian_s6")`` (proved by the driver's
   probe).

Population turnover is the ADR-0003 ``fixed_span`` rule: founders draw ages
uniformly over the 25-65 career window, every arrival retires the oldest
scientist, ``N`` stays constant.

No file under ``sciencemodels/`` is edited.  With ``supervisor_rule="prestige"``,
``inherit_curiosity=False`` and ``refill_sigma=None`` the model reproduces
``GaussianRefillModel(refill_mode="off")`` and hence plain ``MyModel``.

2026-12-14 (ADR-0005, Paul: integrate the two evolution lines and apply the
canonical refill modes).  The selection loop (points 1 and 2, the turnover
and the trajectory record) now lives, unchanged, in
``CuriositySelectionMixin``, shared by:

- ``EvolutionModel``: the mixin on the legacy ``GaussianRefillModel``; every
  stored run is reproduced as before.
- ``SelectionModel``: the mixin on plain ``MyModel``, whose ``refill_mode``
  takes the five ``ADR-0005`` modes (``sciencemodels/refill.py``).  Its
  ``gaussian_neighbour`` mode reproduces ``EvolutionModel(refill_sigma=s)``,
  and its ``potential_landscape`` mode reproduces the runs of
  ``newpeak_model.NewPeakModel`` (retired after the check; commit ``043fa2b``).
  Both are checked bit for bit by ``scripts/evolution/check_adr0005_equivalence.py``.
  Unlike the 2026-12-07 version, this step does edit ``sciencemodels/``
  (the refill hooks in ``model.py`` and the new ``refill.py``; refill ``off``
  stays bit-identical).
  Each record also carries ``explored_percentage`` and
  ``corr_prestige_ideal_merit`` (ADR-0005 measurement rule).

2026-12-14, later (Paul: fuse the two evolution folders into one).
``scripts/darwinian_curiosity/`` (Jakob's ``DarwinianModel`` line) is fused
into this folder and deleted.  ``SelectionModel`` reproduces his Part A at
every arm (``check_darwinian_fusion.py``).  His class stays loadable from git
history for that check (``legacy_darwinian.py``).  His extensions (selection
curvature, partial lottery, blended fitness, smoothed visibility,
sabbaticals, noisier PhDs, random birth tile, the t = 400 shock, the M2
bridge) are parked in ``AdmiralsLog/proposals/P-0015``.  His junior
perception noise is not part of the paradigm and was not carried over.
``BASELINE`` below is the standard procedure (``ADR-0008``; grounds in ``CONT9``).
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RG_DIR = REPO / "scripts" / "refill_gaussian"
for _p in (REPO, RG_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sciencemodels import landscapes as L  # noqa: E402
from sciencemodels.agents import Scientist  # noqa: E402
from sciencemodels.model import (  # noqa: E402
    CANONICAL_TAU_MAX,
    CANONICAL_VANISHING_FACTOR,
    MyModel,
)
from run_refill_gaussian import GaussianRefillModel  # noqa: E402  read-only reuse

SUPERVISOR_RULES = ("prestige", "prestige_x_visibility", "visibility", "uniform")
PRESTIGE_STOCKS = ("prestige", "prestige_vanishing", "prestige_visibility",
                   "prestige_visibility_vanishing")
#: Stocks kept here rather than in ``sciencemodels/``: name -> the model stock
#: whose per-step credit it receives.  ``prestige_visibility_vanishing``
#: (Paul, 2026-12-10) is ``prestige_visibility`` with the ``prestige_vanishing``
#: rule of ADR-0003: S(t) = gamma * S(t - 1) + dPV(t), gamma =
#: ``vanishing_factor_for_prestige`` (canonical 0.5 ** (1 / 10), a 10-step =
#: 5-year half-life).  Every scientist is credited exactly once per step,
#: before the entry rule runs, so updating the copy at the top of the entry
#: rule applies one decay per step, as the model does for
#: ``prestige_vanishing``.
VANISHING_COPIES = {"prestige_visibility_vanishing": "prestige_visibility"}
HIST_BINS = np.linspace(0.0, 1.0, 11)  # ten curiosity bins for the trajectory

#: Standard procedure for simulations of the evolutionary line (Paul,
#: 2026-12-14; ``ADR-0008``, grounds in ``AdmiralsLog/contributions/CONT9``):
#: N = 50 held constant by ADR-0003 ``fixed_span`` turnover (one arrival per
#: career slot, ``g = N / tau_max``), founders c ~ U(0, 1), heritable
#: curiosity with mutation SD 0.1, and the ``random_cells`` refill with one
#: tile per step (provisional: the refill mode is not settled under
#: ADR-0005).  The selection rule (``supervisor_rule``,
#: ``fitness_prestige_stock``), the landscape, the seed and the horizon
#: (``step_limit``) are the arms of each experiment, not part of it.
BASELINE_N = 50
BASELINE = {
    "n_agents": BASELINE_N,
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
    "agent_generation_time": BASELINE_N / CANONICAL_TAU_MAX,
    "agent_generation_function": L.uniform,
    "initial_curiosity": 0.5,
    "inherit_curiosity": True,
    "mutation_sd": 0.1,
    "refill_mode": "random_cells",
    "refill_n_cells": 1,
}


def baseline_params(**overrides) -> dict:
    """``BASELINE`` with ``overrides``; a new ``n_agents`` rescales the entry rate.

    The entry rate follows N (``g = N / tau_max``) unless
    ``agent_generation_time`` is overridden too, so turnover stays one
    arrival per career slot.
    """
    p = dict(BASELINE)
    p.update(overrides)
    if "n_agents" in overrides and "agent_generation_time" not in overrides:
        p["agent_generation_time"] = p["n_agents"] / p["tau_max"]
    return p


class CuriositySelectionMixin:
    """Heritable curiosity, the supervisor roulette, ``fixed_span`` turnover and the record.

    Shared, unchanged, by ``EvolutionModel`` and ``SelectionModel``.  The
    concrete class calls ``_init_selection`` before ``super().__init__``.
    """

    def _init_selection(self, *, supervisor_rule: str, inherit_curiosity: bool,
                        mutation_sd: float, fitness_prestige_stock: str,
                        record_every: int, kwargs: dict) -> None:
        if supervisor_rule not in SUPERVISOR_RULES:
            raise ValueError(
                f"supervisor_rule must be one of {SUPERVISOR_RULES}, "
                f"got {supervisor_rule!r}"
            )
        if fitness_prestige_stock not in PRESTIGE_STOCKS:
            raise ValueError(
                f"fitness_prestige_stock must be one of {PRESTIGE_STOCKS}, "
                f"got {fitness_prestige_stock!r}"
            )
        if not np.isfinite(mutation_sd) or mutation_sd < 0.0:
            raise ValueError(f"mutation_sd must be finite and >= 0, got {mutation_sd!r}")
        if not isinstance(record_every, int) or record_every < 1:
            raise ValueError(f"record_every must be a positive int, got {record_every!r}")
        customised = supervisor_rule != "prestige" or inherit_curiosity
        if customised and kwargs.get("exit_mode", "none") != "fixed_span":
            raise ValueError(
                "the evolutionary entry rule is implemented for exit_mode='fixed_span' only"
            )
        # Set before super().__init__: MyModel.__init__ runs end_loop_update,
        # which already calls the entry rule below.
        self.supervisor_rule = supervisor_rule
        self.inherit_curiosity = bool(inherit_curiosity)
        self.mutation_sd = float(mutation_sd)
        self.fitness_prestige_stock = fitness_prestige_stock
        # ADR-0006 Module 2 made ``prestige_visibility_vanishing`` a native
        # Scientist stock, updated inside ``increase_prestige``.  The old
        # driver-side copy is therefore retired: keeping it would apply the
        # decay and credit twice.  ``VANISHING_COPIES`` stays as a historical
        # mapping only.
        self._vanishing_copies = {}
        self.record_every = record_every
        # What an all-zero weight vector draws (the entry rule's step-0 spawn,
        # when every stock is still zero): "uniform" over the roster (this
        # module's rule, behind every stored run) or "first", the first roster
        # agent, as MyModel's own roulette and DarwinianModel do.
        self.zero_weight_pick = "uniform"
        self.births: list[tuple] = []
        self.trajectory: list[dict] = []
        self._flow_at_last_record = 0.0

    # ------------------------------------------------------- entry rule
    def _update_vanishing_copies(self) -> None:
        """One step of decay plus this step's credit, for each vanishing copy."""
        gamma = np.float64(self.vanishing_factor_for_prestige)
        for a in self._scientists:
            for copy, source in self._vanishing_copies.items():
                total = np.float64(getattr(a, source))
                credit = total - getattr(a, f"_seen_{source}", np.float64(0.0))
                setattr(a, copy, getattr(a, copy, np.float64(0.0)) * gamma + credit)
                setattr(a, f"_seen_{source}", total)

    def _supervisor_weights(self, roster: list[Scientist]) -> np.ndarray:
        n = len(roster)
        ones = np.ones(n, dtype=np.float64)
        if self.supervisor_rule == "uniform":
            return ones
        if self.zero_weight_pick == "first":
            fallback = np.zeros(n, dtype=np.float64)
            fallback[0] = 1.0  # one draw, as before; it lands on roster[0]
        else:
            fallback = ones
        if self.supervisor_rule == "visibility":
            visibility = np.fromiter(
                (float(a.visibility) for a in roster), dtype=np.float64, count=n
            )
            if not np.all(np.isfinite(visibility)) or visibility.sum() <= 0.0:
                return fallback
            return visibility / visibility.mean()
        prestige = np.fromiter(
            (getattr(a, self.fitness_prestige_stock) for a in roster),
            dtype=np.float64, count=n,
        )
        if self.supervisor_rule == "prestige":
            return prestige if prestige.sum() > 0.0 else fallback
        visibility = np.fromiter(
            (float(a.visibility) for a in roster), dtype=np.float64, count=n
        )
        p_norm = prestige / prestige.mean() if prestige.mean() > 0.0 else ones
        v_norm = visibility / visibility.mean() if visibility.mean() > 0.0 else ones
        if self.zero_weight_pick == "first":
            # DarwinianModel's ``vis_x_prestige`` fallbacks (fusion check,
            # 2026-12-14): with no prestige yet it draws on attention alone,
            # and with no attention either -- the set-up spawn, before any
            # visibility exists -- it takes the first agent.  The "uniform"
            # branch below keeps the stored runs' rule.
            if not visibility.sum() > 0.0:
                return fallback
            if not prestige.mean() > 0.0:
                return v_norm
            weights = p_norm * v_norm
            return weights if weights.sum() > 0.0 else v_norm
        weights = p_norm * v_norm
        if not np.all(np.isfinite(weights)) or weights.sum() <= 0.0:
            return fallback
        return weights

    def _MyModel__generate_new_agents(self):  # overrides MyModel.__generate_new_agents
        # The model's own roulette is reused only where it draws on the same
        # stock; any other stock (e.g. prestige_visibility, evolution_v2)
        # takes the logged path below.
        if self._vanishing_copies:
            self._update_vanishing_copies()
        if (self.supervisor_rule == "prestige" and not self.inherit_curiosity
                and self.fitness_prestige_stock
                == getattr(self, "entry_prestige_stock", "prestige")):
            return MyModel._MyModel__generate_new_agents(self)

        born = []
        g = self.agent_generation_time
        if g > 0:
            n_new = int(np.floor(self.steps * g) - np.floor((self.steps - 1) * g))
            if n_new > 0 and self._scientists:
                roster = list(self._scientists)
                weights = self._supervisor_weights(roster)
                cdf = np.cumsum(weights)
                total = cdf[-1]
                pop_mean_c = float(np.mean([a.curiosity for a in roster]))
                supervisors = []
                for _ in range(n_new):
                    idx = int(np.searchsorted(cdf, self.rng.random() * total, side="right"))
                    idx = min(idx, len(roster) - 1)
                    supervisors.append((roster[idx], float(weights[idx] / total)))
                for sup, sup_share in supervisors:
                    if self.inherit_curiosity:
                        c = float(np.clip(
                            sup.curiosity + self.rng.normal(0.0, self.mutation_sd), 0.0, 1.0
                        ))
                    else:
                        c = float(self.agent_generation_function(
                            self.initial_curiosity, self.rng, self.generation_params
                        ))
                    a = Scientist(self, np.float64(c), self.epsilon)
                    a.ideal_merit_cum = np.float64(0.0)
                    a.is_newcomer = True
                    for copy in self._vanishing_copies:
                        setattr(a, copy, np.float64(0.0))
                    self.grid.place_agent(a, sup.pos)
                    self._scientists.append(a)
                    born.append(a)
                    self.births.append(
                        (int(self.steps), float(sup.curiosity), pop_mean_c, c, sup_share)
                    )

        # ADR-0003 fixed_span: each arrival retires the oldest active scientist.
        for _ in born:
            if len(self._scientists) > self.number_agents:
                victim = max(self._scientists, key=lambda a: (a.age, -a.unique_id))
                self._retire_agent(victim)
        for agent in self._scientists:
            self.grid.properties["explored"].data[agent.pos] = True

    # ------------------------------------------------------- trajectory
    def step(self, endupdate=True):
        super().step(endupdate=endupdate)
        if self.steps % self.record_every:
            return
        cs = np.fromiter((a.curiosity for a in self._scientists), dtype=np.float64)
        tiles = Counter(a.pos for a in self._scientists)
        flow = float(self.cumulative_harvest_flow)
        hist, _ = np.histogram(cs, bins=HIST_BINS)
        row = {
            "step": int(self.steps),
            "n_agents": len(cs),
            "mean_c": float(cs.mean()),
            "sd_c": float(cs.std()),
            "q10_c": float(np.quantile(cs, 0.1)),
            "q50_c": float(np.quantile(cs, 0.5)),
            "q90_c": float(np.quantile(cs, 0.9)),
            "share_c_below_0p3": float(np.mean(cs < 0.3)),
            "flow_window": flow - self._flow_at_last_record,
            "cumulative_flow": flow,
            "largest_cluster": int(max(tiles.values())),
            "occupied_tiles": int(len(tiles)),
            "mean_visibility": float(np.mean([float(a.visibility) for a in self._scientists])),
            "grid_stock": float(np.sum(self.grid.properties["knowledge"].data)),
        }
        for i, count in enumerate(hist):
            row[f"h{i}"] = int(count)
        self._flow_at_last_record = flow
        self.trajectory.append(row)


class EvolutionModel(CuriositySelectionMixin, GaussianRefillModel):
    """The selection loop on the legacy ``GaussianRefillModel`` (stored runs)."""

    def __init__(
        self,
        *,
        supervisor_rule: str = "prestige",
        inherit_curiosity: bool = False,
        mutation_sd: float = 0.1,
        refill_sigma: float | None = None,
        fitness_prestige_stock: str = "prestige",
        record_every: int = 1,
        **kwargs,
    ):
        if refill_sigma is not None:
            if not np.isfinite(refill_sigma) or refill_sigma <= 0.0:
                raise ValueError(f"refill_sigma must be positive, got {refill_sigma!r}")
            if kwargs.get("refill_mode", "off") != "off":
                raise ValueError("refill_sigma replaces refill_mode; leave refill_mode 'off'")
        self._init_selection(supervisor_rule=supervisor_rule, inherit_curiosity=inherit_curiosity,
                             mutation_sd=mutation_sd, fitness_prestige_stock=fitness_prestige_stock,
                             record_every=record_every, kwargs=kwargs)
        self.refill_sigma = None if refill_sigma is None else float(refill_sigma)
        kwargs.setdefault("refill_mode", "off")
        super().__init__(**kwargs)

        if self.refill_sigma is not None:
            self.sigma = self.refill_sigma
            self._gaussian_cdf = np.cumsum(self._torus_gaussian_probs(self.refill_sigma))

    # ------------------------------------------------------------ refill
    def farm(self, pos, agent=None):
        """Harvest; with ``refill_sigma`` move the removed flow to a Gaussian target.

        Mirrors ``GaussianRefillModel.farm``'s Gaussian branch step for step
        (same accounting, same single RNG draw after the harvest).
        """
        if self.refill_sigma is None:
            return super().farm(pos, agent)
        knowledge = self.grid.properties["knowledge"].data
        before = np.float64(knowledge[pos])
        super().farm(pos, agent)  # refill_mode "off": flow accounting only
        removed = before - np.float64(knowledge[pos])
        if removed > 0.0:
            target = self._draw_gaussian_target(pos)
            knowledge[target] += removed
            self.cumulative_refill_added += removed




class SelectionModel(CuriositySelectionMixin, MyModel):
    """The selection loop on plain ``MyModel`` with the ``ADR-0005`` refill modes.

    ``refill_mode``, ``refill_n_cells``, ``refill_sigma``, ``refill_period``,
    ``refill_peak_sigma`` and ``refill_peak_placement`` go to ``MyModel``.

    ``zero_weight_pick="first"`` makes the step-0 spawn draw the first roster
    agent, as ``MyModel`` and ``DarwinianModel`` do.  With it and
    ``refill_mode="off"``, the model reproduces Jakob's ``DarwinianModel``
    at every Part A arm (fitness name map in ``check_darwinian_fusion.py``)
    with his extensions switched off.

    ``SelectionModel(**baseline_params(supervisor_rule=..., ...))`` runs the
    standard procedure (``BASELINE``).
    """

    def __init__(
        self,
        *,
        supervisor_rule: str = "prestige",
        inherit_curiosity: bool = False,
        mutation_sd: float = 0.1,
        fitness_prestige_stock: str = "prestige",
        record_every: int = 1,
        zero_weight_pick: str = "uniform",
        **kwargs,
    ):
        self._init_selection(supervisor_rule=supervisor_rule, inherit_curiosity=inherit_curiosity,
                             mutation_sd=mutation_sd, fitness_prestige_stock=fitness_prestige_stock,
                             record_every=record_every, kwargs=kwargs)
        if zero_weight_pick not in ("uniform", "first"):
            raise ValueError(f"zero_weight_pick must be 'uniform' or 'first', got {zero_weight_pick!r}")
        self.zero_weight_pick = zero_weight_pick
        super().__init__(**kwargs)

    @property
    def cumulative_harvest_flow(self) -> np.float64:
        return self._refill_engine.harvested

    @property
    def cumulative_refill_added(self) -> np.float64:
        return self._refill_engine.added

    @property
    def refill_events(self) -> list[tuple]:
        return self._refill_engine.events

    def step(self, endupdate=True):
        n = len(self.trajectory)
        super().step(endupdate=endupdate)
        if len(self.trajectory) > n:
            row = self.trajectory[-1]
            row["explored_percentage"] = float(self.explored_percentage)
            row["corr_prestige_ideal_merit"] = float(
                self.datacollector.model_vars["Corr_prestige_ideal_merit"][-1])
            eng = self._refill_engine
            if eng.mode == "potential_landscape":
                row["potential_cycle"] = int(eng.potential_cycle)
                row["potential_left"] = float(eng.potential_left)
