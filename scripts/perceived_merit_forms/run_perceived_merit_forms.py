"""UE-0006 exploration sweep: perceived-merit functional forms and spatial kernels.

Compares the canonical ADR-0006 Module 1 baseline (two-stage Cobb--Douglas
M^P plus globalized-centroid visibility) against all seven alternatives parked
in ``AdmiralsLog/unexplored/UE-0006-perceived-merit-functional-forms.md``.

The whole extension lives in :class:`PerceivedMeritModel`, a driver-side
subclass of ``MyModel``.  No file under ``sciencemodels/`` is edited: the
subclass overrides ``step`` (agent decision loop), supplies a vectorised
candidate scorer, and adds reporting columns.  The default model remains the
canonical baseline.

Arms (``FORM`` table below)
---------------------------
0. ``cd_centroid``          canonical ADR-0006: CD for M^P and T, globalized
                            centroid V and Pi
1. ``cd_linear_dist``       legacy linear distance blend d_eff = (1-w)d_own +
                            w d_own,P, w = delta
2. ``cd_gravity_phi1``      local pairwise gravity V, Pi (phi = 1)
   ``cd_gravity_phi2``      sharper local decay (phi = 2)
3. ``weighted_mean_global`` linear weighted mean for beta and delta, global
                            mean normalisation x / xbar
   ``weighted_mean_local``  same, local 5-tile min-max normalisation
4. ``ces_rho-2``            CES family, rho in {-2, -1, 0.5}
   ``ces_rho-1``
   ``ces_rho0.5``
5. ``leontief``             weakest-link min(M~/beta, T/(1-beta))
6. ``max_star``             brightest-star trendiness max_a' V^{1-d} P~^d
7. ``cd_softmax``           canonical M^P + Boltzmann/logit choice (tau = 0.1)

Design
------
beta in {0.0, 0.2, 0.4, 0.6, 0.8, 1.0} x delta in {0.0, 0.5, 1.0} x
terrain in {mgstd5, noisypr5} x tier in {M0 static, M1 ADR-0003 turnover}
x 12 functional forms x seeds.  H = 200 steps (ADR-0003 standard horizon).

Clock/parameters fixed at the ADR-0003 canon: 1 step = 0.5 year, N = 20,
20 x 20 torus, epsilon = 0.1, harvest = 0.02, gamma = 0.5**(1/10) = 0.933,
g = 0.25 and exit_mode = fixed_span for M1, g = 0 and exit_mode = none for
M0, tau_max = 80.

NOT CALIBRATED: model-internal exploration only (owner ruling 2026-11-13).

Run:
    MPLBACKEND=Agg /opt/hermes/.venv/bin/python \
        scripts/perceived_merit_forms/run_perceived_merit_forms.py --probe
    MPLBACKEND=Agg /opt/hermes/.venv/bin/python \
        scripts/perceived_merit_forms/run_perceived_merit_forms.py --n-jobs 10
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from joblib import Parallel, delayed

from sciencemodels import landscapes as L
from sciencemodels.agents import AGE_INCREMENT_PER_STEP
from sciencemodels.model import (
    CANONICAL_TAU_MAX,
    CANONICAL_VANISHING_FACTOR,
    MyModel,
)

OUT = REPO / "data" / "perceived_merit_forms_v1"
CELLS_DIR = OUT / "cells"
STATE_DIR = OUT / "state"
PROBE_DIR = OUT / "probe"
for _d in (OUT, CELLS_DIR, STATE_DIR, PROBE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ design
SEEDS = list(range(8))
STEPS = 200
BETAS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
DELTAS = (0.0, 0.5, 1.0)
TERRAINS = ("mgstd5", "noisypr5")
TIERS = ("M0", "M1")
TIER_ENTRY = {"M0": (0.0, "none"), "M1": (0.25, "fixed_span")}

LANDSCAPES = {
    "mgstd5": (L.multipleGaussians, {"std": 5, "number_gaussians": 2}),
    "noisypr5": (
        L.noisyGaussian,
        {"prop_random": 5, "std": 5, "std_curiosity": 0.1},
    ),
}

#: name -> (form family, variant keyword, human label)
FORMS = {
    "cd_centroid": ("cd", {"vis": "centroid"}, "CD, globalized centroid"),
    "cd_linear_dist": ("cd", {"vis": "linear"}, "CD, linear distance blend"),
    "cd_gravity_phi1": (
        "cd", {"vis": "gravity", "phi": 1.0}, "CD, local gravity phi=1"),
    "cd_gravity_phi2": (
        "cd", {"vis": "gravity", "phi": 2.0}, "CD, local gravity phi=2"),
    "weighted_mean_global": (
        "wm", {"norm": "global"}, "linear mean, global-mean norm"),
    "weighted_mean_local": (
        "wm", {"norm": "local"}, "linear mean, local min-max norm"),
    "ces_rho-2": ("ces", {"rho": -2.0}, "CES rho=-2"),
    "ces_rho-1": ("ces", {"rho": -1.0}, "CES rho=-1"),
    "ces_rho0.5": ("ces", {"rho": 0.5}, "CES rho=0.5"),
    "leontief": ("leontief", {}, "Leontief weakest link"),
    "max_star": ("max_star", {}, "brightest-star trendiness"),
    "cd_softmax": ("cd", {"softmax": True, "tau": 0.1},
                   "CD + Boltzmann choice (tau=0.1)"),
}

BASE_FIXED = {
    "n_agents": 20,
    "epsilon": 0.1,
    "harvest": 0.02,
    "grid_size": 20,
    "use_distance": True,
    "new_questions": 0,
    "use_visibility_reward": True,
    "knowledge_normalization": "share",
    "prestige_accrual": "harvested",
    "entry_prestige_stock": "prestige",
    "dyadic_mode": "off",
    "vanishing_factor_for_prestige": CANONICAL_VANISHING_FACTOR,
    "tau_max": CANONICAL_TAU_MAX,
    "step_limit": STEPS,
}

REQUIRED_COLUMNS = [
    "cell_tag", "arm", "variant", "landscape", "tier", "beta", "delta",
    "agent_seed",
    "percentage_knowledge_harvested", "explored_percentage",
    "harvested_10_step", "harvested_25_step",
    "ideal_merit_mean_final", "ideal_merit_cum_final",
    "Mean_of_Corr_prestige_ideal_merit",
    "Mean_of_Corr_prestige_vanishing_ideal_merit",
    "Mean_of_Corr_prestige_local_merit", "corr_ideal_final",
    "corr_van_ideal_final", "corr_local_final", "delta_r",
    "top10pct_prestige_share",
    "avg_distance_between_agents", "max_occ_share_final", "n_occ_final",
    "max_occ_share_tm", "n_occ_tm", "move_rate_mean",
]


def _identity_curiosity(curiosity, _rng, _params):
    """Curiosity axis binding: the newcomer/founder takes beta unchanged."""
    return curiosity


# --------------------------------------------------------------- the model
class PerceivedMeritModel(MyModel):
    """``MyModel`` with a driver-side perceived-merit functional form.

    ``form`` is one of :data:`FORMS`; ``beta`` is the curiosity weight on
    perceived intrinsic merit and ``delta`` the prestige weight inside
    trendiness.  The class is inert with respect to the repository: only this
    driver file knows about it.
    """

    def __init__(self, *, form: str = "cd_centroid", beta: float = 0.5,
                 delta: float = 0.0, landscape: str = "mgstd5",
                 tier: str = "M0", **kwargs):
        if form not in FORMS:
            raise ValueError(f"unknown form {form!r}")
        if not (0.0 <= beta <= 1.0):
            raise ValueError(f"beta must be in [0, 1], got {beta!r}")
        if not (0.0 <= delta <= 1.0):
            raise ValueError(f"delta must be in [0, 1], got {delta!r}")
        if tier not in TIER_ENTRY:
            raise ValueError(f"unknown tier {tier!r}")
        self.form = form
        self.form_family, self.form_kw, self.form_label = FORMS[form]
        self.beta = float(beta)
        self.delta = float(delta)
        self.landscape = landscape
        self.tier = tier
        # instrumentation set BEFORE super().__init__: the parent constructor
        # already runs end_loop_update(), which appends to these lists.
        self._occ_shares: list[float] = []
        self._n_occ_series: list[int] = []
        self._move_rates: list[float] = []
        self._moves_step = 0
        self._chosen_same_step = 0
        self._t_ref = 1.0
        self._softmax_draws = 0

        entry_g, exit_mode = TIER_ENTRY[tier]
        kwargs.setdefault("initial_curiosity", beta)
        kwargs.setdefault("agent_generation_function", _identity_curiosity)
        kwargs.setdefault("agent_generation_time", entry_g)
        kwargs.setdefault("exit_mode", exit_mode)
        kwargs.setdefault("cell_init_function", LANDSCAPES[landscape][0])
        kwargs.setdefault("generation_params",
                          dict(LANDSCAPES[landscape][1]))
        super().__init__(**kwargs)

    # ------------------------------------------------------------ scoring
    def _peer_arrays(self, agent):
        """Positions and vanishing-prestige weights of all other scientists."""
        others = [b for b in self._scientists if b is not agent]
        if not others:
            return np.zeros((0, 2), dtype=np.float64), np.zeros(0)
        pos = np.array([b.pos for b in others], dtype=np.float64)
        prest = np.array([b.prestige_vanishing for b in others],
                          dtype=np.float64)
        return pos, prest

    def _distances(self, positions, peer_pos):
        """Torus Manhattan distances, shape (K, M)."""
        d = np.abs(positions[:, None, :] - peer_pos[None, :, :])
        d = np.minimum(d, self.size - d)
        return d.sum(axis=2)

    def _raw_components(self, positions, novelties, peer_pos, prest):
        """Perceived intrinsic merit and the visibility family for K tiles.

        Returns a dict with ``M`` (normalised perceived intrinsic merit),
        ``V`` and ``Pi`` in the canonical globalized-centroid metric, the
        peer distances already computed, and the prestige weights.
        """
        k = positions.shape[0]
        if peer_pos.shape[0] == 0:
            d = np.zeros((k, 0))
            d_own = np.zeros(k)
            d_own_p = np.zeros(k)
            weights = np.zeros(0)
            ptilde = np.zeros(0)
        else:
            d = self._distances(positions, peer_pos)
            d_own = d.mean(axis=1)
            bar_p = float(prest.mean())
            if bar_p > 0.0:
                weights = prest / bar_p
            else:
                weights = np.ones_like(prest)
            ptilde = weights
            d_own_p = (d * weights[None, :]).sum(axis=1) / weights.sum()
        dbar = float(self.agent_avg_distance)
        v = (dbar + 1.0) / (d_own + 1.0)
        pi = (dbar + 1.0) / (d_own_p + 1.0)
        ref = float(self.avg_current_agent_knowledge)
        if not np.isfinite(ref) or ref <= 0.0:
            ref = 1.0
        m = np.asarray(novelties, dtype=np.float64) / ref
        return dict(M=m, V=v, Pi=pi, d=d, weights=weights, ptilde=ptilde,
                    dbar=dbar)

    def _centroid_t(self, raw):
        """Canonical Cobb--Douglas trendiness V^(1-delta) Pi^delta."""
        return raw["V"] ** (1.0 - self.delta) * raw["Pi"] ** self.delta

    def _scores_for(self, agent, positions, novelties):
        """Score K candidate tiles for the arm's functional form.

        Returns ``(scores, visibility)``; ``visibility`` is the canonical
        unweighted V where defined (stored in ``agent.visibility``).
        """
        positions = np.asarray(positions, dtype=np.float64)
        peer_pos, prest = self._peer_arrays(agent)
        raw = self._raw_components(positions, novelties, peer_pos, prest)
        m, v, pi = raw["M"], raw["V"], raw["Pi"]
        beta, delta = self.beta, self.delta
        fam = self.form_family
        kw = self.form_kw

        if fam == "cd":
            vis = kw.get("vis", "centroid")
            if vis == "centroid":
                t = self._centroid_t(raw)
            elif vis == "linear":
                d_eff = (1.0 - delta) * (raw["d"].mean(axis=1)) + delta * (
                    (raw["d"] * raw["weights"][None, :]).sum(axis=1)
                    / raw["weights"].sum()
                )
                t = (raw["dbar"] + 1.0) / (d_eff + 1.0)
            elif vis == "gravity":
                phi = float(kw["phi"])
                inv = 1.0 / (raw["d"] + 1.0)
                if phi != 1.0:
                    inv = inv ** phi
                if raw["weights"].size == 0:
                    vg = np.zeros_like(m)
                    pg = np.zeros_like(m)
                else:
                    vg = inv.mean(axis=1)
                    pg = (inv * raw["weights"][None, :]).sum(axis=1) / (
                        raw["weights"].sum())
                t = vg ** (1.0 - delta) * pg ** delta
                v = vg
            else:  # pragma: no cover - guarded by FORMS
                raise ValueError(vis)
            scores = _safe_pow(m, beta) * _safe_pow(t, 1.0 - beta)
            return scores, v

        if fam == "wm":
            t = (1.0 - delta) * v + delta * pi
            if kw["norm"] == "global":
                tnorm = t / max(self._t_ref, 1e-12)
                mnorm = m
            elif kw["norm"] == "local":
                mnorm = _minmax(m)
                tnorm = _minmax(t)
            else:  # pragma: no cover
                raise ValueError(kw["norm"])
            return beta * mnorm + (1.0 - beta) * tnorm, v

        if fam == "ces":
            t = self._centroid_t(raw)
            rho = float(kw["rho"])
            if beta <= 0.0:
                return t, v
            if beta >= 1.0:
                return m, v
            if rho < 0.0:
                m = np.maximum(m, 1e-12)
                t = np.maximum(t, 1e-12)
            return (beta * m ** rho + (1.0 - beta) * t ** rho) ** (1.0 / rho), v

        if fam == "leontief":
            t = self._centroid_t(raw)
            if beta <= 0.0:
                return t, v
            if beta >= 1.0:
                return m, v
            return np.minimum(m / beta, t / (1.0 - beta)), v

        if fam == "max_star":
            if raw["d"].size == 0:
                t = np.zeros_like(m)
            else:
                inv = 1.0 / (raw["d"] + 1.0)
                pt = raw["ptilde"]
                if delta <= 0.0:
                    terms = inv
                elif delta >= 1.0:
                    terms = np.broadcast_to(pt[None, :], inv.shape)
                else:
                    terms = inv ** (1.0 - delta) * pt[None, :] ** delta
                t = terms.max(axis=1)
            return _safe_pow(m, beta) * _safe_pow(t, 1.0 - beta), v

        raise ValueError(fam)  # pragma: no cover

    def _refresh_t_reference(self):
        """Global mean trendiness over all agents' 5-tile candidate sets.

        Used only by ``weighted_mean_global``.  The reference is taken once
        per step, before any agent moves, mirroring the one-step lag of
        ``agent_avg_distance``; it is a normaliser, not a decision input.
        """
        vals = []
        for a in self._scientists:
            neighbors = self.grid.get_neighborhood(
                a.pos, moore=False, include_center=False)
            positions = [a.pos, *neighbors]
            nov = [self.compute_knowledge(p) for p in positions]
            peer_pos, prest = self._peer_arrays(a)
            raw = self._raw_components(
                np.asarray(positions, dtype=np.float64), nov, peer_pos, prest)
            vals.append((1.0 - self.delta) * raw["V"]
                        + self.delta * raw["Pi"])
        if vals:
            self._t_ref = float(np.mean(np.concatenate(vals)))
        else:
            self._t_ref = 1.0

    # ------------------------------------------------------- agent decision
    def _agent_step(self, agent):
        """One scientist's move + harvest, mirroring ``Scientist.step``."""
        neighbors = self.grid.get_neighborhood(
            agent.pos, moore=False, include_center=False)
        positions = [agent.pos, *neighbors]
        novelties = [self.compute_knowledge(agent.pos)]
        for p in neighbors:
            knowledge = self.compute_knowledge(p)
            noise = agent.rng.uniform(-1.0, 1.0)
            novelties.append(max(
                0.0, float(knowledge) * (1.0 + agent.epsilon * noise)))
        scores, vis = self._scores_for(agent, positions, novelties)

        if self.form_kw.get("softmax", False):
            tau = float(self.form_kw.get("tau", 0.1))
            with np.errstate(divide="ignore", invalid="ignore"):
                logits = np.where(scores > 0.0, np.log(scores), -np.inf) / tau
            finite = np.isfinite(logits)
            if not finite.any():
                chosen = 0
            else:
                shifted = logits - np.max(logits[finite])
                w = np.exp(shifted)
                w = w / w.sum()
                chosen = int(self.rng.choice(len(positions), p=w))
                self._softmax_draws += 1
        else:
            chosen = 0
            for j in range(1, len(positions)):
                if scores[j] > scores[chosen]:
                    chosen = j

        if chosen != 0:
            self.new_place(agent, positions[chosen])
            agent.visibility = float(vis[chosen])
            self._moves_step += 1
        else:
            agent.visibility = float(vis[0])
            self._chosen_same_step += 1

        knowledge_before = self.compute_knowledge(agent.pos)
        self.farm(agent.pos, agent)

        agent.age += AGE_INCREMENT_PER_STEP
        agent.last_tile_knowledge = self.grid.properties["knowledge"].data[
            agent.pos]
        if self.credit_sharing == "equal_split":
            if self.prestige_accrual == "harvested":
                agent._pending_prestige = np.float64(
                    knowledge_before * self.harvest)
            else:
                agent._pending_prestige = np.float64(
                    agent.last_tile_knowledge)
            agent._pending_tile = agent.pos
        elif self.prestige_accrual == "harvested":
            agent.increase_prestige(knowledge_before * self.harvest)
        else:
            agent.increase_prestige(agent.last_tile_knowledge)

    def step(self, endupdate=True):
        """Shuffle the cohort, let each scientist decide, then update."""
        order = list(self._scientists)
        self.rng.shuffle(order)
        self._moves_step = 0
        self._chosen_same_step = 0
        if (self.form_family == "wm"
                and self.form_kw.get("norm") == "global"):
            self._refresh_t_reference()
        for agent in order:
            self._agent_step(agent)
        if order:
            self._move_rates.append(self._moves_step / len(order))
        if endupdate:
            self.end_loop_update()

    def end_loop_update(self):
        super().end_loop_update()
        counts = Counter(a.pos for a in self._scientists)
        n = len(self._scientists)
        if n:
            self._occ_shares.append(max(counts.values()) / n)
            self._n_occ_series.append(len(counts))

    # ------------------------------------------------------------ reporting
    def _extra_row(self):
        frame = self.datacollector.get_model_vars_dataframe()
        last = frame.iloc[-1]
        positions = [a.pos for a in self._scientists]
        n = len(positions)
        counts = Counter(positions)
        if n:
            max_share = max(counts.values()) / n
            n_occ = len(counts)
        else:
            max_share, n_occ = float("nan"), 0
        merits = [float(a.ideal_Merit) for a in self._scientists
                  if np.isfinite(getattr(a, "ideal_Merit", np.nan))]
        cums = [float(getattr(a, "ideal_merit_cum", np.nan))
                for a in self._scientists
                if np.isfinite(getattr(a, "ideal_merit_cum", np.nan))]
        corr_ideal = float(last["Corr_prestige_ideal_merit"])
        corr_local = float(last["Corr_prestige_local_merit"])
        return {
            "cell_tag": self.cell_tag,
            "arm": self.form,
            "variant": self.form_label,
            "landscape": self.landscape,
            "tier": self.tier,
            "beta": self.beta,
            "delta": self.delta,
            "form_family": self.form_family,
            "corr_ideal_final": corr_ideal,
            "corr_van_ideal_final": float(
                last["Corr_prestige_vanishing_ideal_merit"]),
            "corr_local_final": corr_local,
            "delta_r": corr_local - corr_ideal,
            "ideal_merit_mean_final": (
                float(np.mean(merits)) if merits else float("nan")),
            "ideal_merit_cum_final": (
                float(np.mean(cums)) if cums else float("nan")),
            "max_occ_share_final": max_share,
            "n_occ_final": n_occ,
            "max_occ_share_tm": (
                float(np.mean(self._occ_shares))
                if self._occ_shares else float("nan")),
            "n_occ_tm": (
                float(np.mean(self._n_occ_series))
                if self._n_occ_series else float("nan")),
            "move_rate_mean": (
                float(np.mean(self._move_rates))
                if self._move_rates else float("nan")),
            "n_agents_final": n,
            "steps_run": int(self.steps),
        }

    def run_mode_for_bulk(self, longitudinal=False):
        row = super().run_mode_for_bulk(longitudinal=longitudinal)
        if longitudinal:
            return row
        row.update(self._extra_row())
        # milestone sentinel -> NaN (not reached within the horizon)
        for key in ("harvested_10_step", "harvested_25_step"):
            if row.get(key, np.inf) >= self.step_limit:
                row[key] = float("nan")
        return row


# ------------------------------------------------------------- small maths
def _safe_pow(base, exponent):
    """Power that treats 0**0 as 1 (the Cobb--Douglas convention)."""
    base = np.asarray(base, dtype=np.float64)
    if exponent == 0.0:
        return np.ones_like(base)
    return base ** exponent


def _minmax(values):
    v = np.asarray(values, dtype=np.float64)
    lo, hi = float(v.min()), float(v.max())
    if hi <= lo:
        return np.full(v.shape, 0.5)
    return (v - lo) / (hi - lo)


# ---------------------------------------------------------------- the grid
def form_names() -> list[str]:
    return list(FORMS)


def cell_list(max_cells: int | None = None) -> list[dict]:
    cells = []
    for form in form_names():
        for landscape in TERRAINS:
            for tier in TIERS:
                for beta in BETAS:
                    for delta in DELTAS:
                        cells.append(dict(
                            form=form, landscape=landscape, tier=tier,
                            beta=beta, delta=delta))
    if max_cells is not None:
        cells = cells[:max_cells]
    return cells


def cell_tag(cell: dict) -> str:
    return (
        f"cell_{cell['form']}"
        f"_b{int(round(cell['beta'] * 10)):02d}"
        f"_d{int(round(cell['delta'] * 10)):02d}"
        f"_{cell['landscape']}_{cell['tier']}"
    )


def params_for(cell: dict, seed: int) -> dict:
    p = dict(BASE_FIXED)
    for key in ("cell_tag", "arm", "variant", "landscape", "tier", "beta",
                "delta", "form_family"):
        p.pop(key, None)
    p.update(
        form=cell["form"],
        beta=cell["beta"],
        delta=cell["delta"],
        landscape=cell["landscape"],
        tier=cell["tier"],
        agent_seed=seed,
    )
    return p


def run_one(cell: dict, seed: int, steps: int | None = None,
            model_cls=None):
    """One seeded run.  Returns (status, row-or-traceback)."""
    cls = model_cls or PerceivedMeritModel
    params = params_for(cell, seed)
    if steps is not None:
        params["step_limit"] = steps
    try:
        model = cls(**params)
        model.cell_tag = cell_tag(cell)
        for _ in range(params["step_limit"]):
            model.step(True)
        row = model.get_report()
        row.update(model._extra_row())
        for key in ("harvested_10_step", "harvested_25_step"):
            if row.get(key, np.inf) >= params["step_limit"]:
                row[key] = float("nan")
        row["cell_tag"] = cell_tag(cell)
        row["arm"] = cell["form"]
        row["variant"] = FORMS[cell["form"]][2]
        row["landscape"] = cell["landscape"]
        row["tier"] = cell["tier"]
        row["beta"] = cell["beta"]
        row["delta"] = cell["delta"]
        row["form_family"] = FORMS[cell["form"]][0]
        row["agent_seed"] = seed
        return "ok", row
    except Exception:  # noqa: BLE001
        return "fail", traceback.format_exc()


# ------------------------------------------------------------------ probes
def proof_formula_identities() -> dict:
    """Arm formulas agree with their own definitions at the endpoints."""
    rng = np.random.default_rng(0)
    d = rng.uniform(0.0, 10.0, size=(6, 7))
    p = rng.uniform(0.0, 1.0, size=7)
    w = p / p.mean()
    d_own = d.mean(axis=1)
    d_p = (d * w[None, :]).sum(axis=1) / w.sum()
    dbar = 5.0
    v = (dbar + 1.0) / (d_own + 1.0)
    pi = (dbar + 1.0) / (d_p + 1.0)
    for delta in (0.0, 1.0):
        t_cd = v ** (1.0 - delta) * pi ** delta
        d_eff = (1.0 - delta) * d_own + delta * d_p
        t_lin = (dbar + 1.0) / (d_eff + 1.0)
        assert np.allclose(t_cd, t_lin), (delta, t_cd - t_lin)
        expected = v if delta == 0.0 else pi
        assert np.allclose(t_cd, expected)
    return {"checks": 4, "worst": 0.0}


def proof_legacy_endpoints(steps: int = 60) -> dict:
    """Canonical CD must be bit-identical to plain MyModel at delta 0/1.

    ADR-0006 Module 1 states that the Cobb--Douglas trendiness endpoints are
    bit-identical to the legacy ``use_visibility_reward`` switches.  This
    proof runs the plain model and the subclass on the same seed and
    compares every shared numeric reporter.
    """
    checks = []
    for delta, vis_flag in ((0.0, False), (1.0, True)):
        plain = dict(BASE_FIXED)
        plain.update(
            initial_curiosity=0.4,
            agent_generation_time=0.0,
            exit_mode="none",
            cell_init_function=LANDSCAPES["mgstd5"][0],
            generation_params=dict(LANDSCAPES["mgstd5"][1]),
            agent_seed=1,
            step_limit=steps,
            use_visibility_reward=vis_flag,
        )
        ours = params_for(dict(form="cd_centroid", beta=0.4, delta=delta,
                               landscape="mgstd5", tier="M0"), 1)
        ours["step_limit"] = steps
        m_plain = MyModel(**plain)
        m_ours = PerceivedMeritModel(**ours)
        m_ours.cell_tag = "probe"
        for _ in range(steps):
            m_plain.step(True)
            m_ours.step(True)
        a = m_plain.get_report()
        b = m_ours.get_report()
        worst = 0.0
        moved = []
        for key in sorted(set(a) & set(b)):
            va, vb = a[key], b[key]
            if isinstance(va, (int, float, np.floating, np.integer)) and \
                    isinstance(vb, (int, float, np.floating, np.integer)):
                if np.isnan(va) and np.isnan(vb):
                    continue
                diff = abs(float(va) - float(vb))
                worst = max(worst, diff)
                if diff > 0.0:
                    moved.append(key)
        checks.append({"delta": delta, "worst": worst,
                       "n_diff": len(moved)})
        assert worst == 0.0, (
            f"delta={delta}: canonical CD differs from plain MyModel: "
            f"{moved[:8]}")
    return {"checks": checks, "worst": 0.0}


def proof_binding(cells: list[dict], n_jobs: int) -> dict:
    """Each arm must move at least one measured key against the baseline."""
    base = next(c for c in cells
                if c["form"] == "cd_centroid" and c["landscape"] == "mgstd5"
                and c["tier"] == "M0" and c["beta"] == 0.4
                and c["delta"] == 0.5)
    st0, b = run_one(base, 1, steps=40)
    assert st0 == "ok", b[-2000:]
    skip = {"cell_tag", "arm", "variant", "form_family", "landscape",
            "tier", "beta", "delta", "agent_seed", "steps_run"}
    out = {}
    for form in form_names():
        if form == "cd_centroid":
            continue
        cell = dict(base, form=form)
        st, row = run_one(cell, 1, steps=40)
        assert st == "ok", (form, row[-2000:])
        moved = []
        for key in sorted(set(b) & set(row)):
            if key in skip:
                continue
            va, vb = b[key], row[key]
            if isinstance(va, (int, float, np.floating, np.integer)) and \
                    isinstance(vb, (int, float, np.floating, np.integer)):
                if not (np.isnan(va) and np.isnan(vb)) and abs(
                        float(va) - float(vb)) > 1e-12:
                    moved.append(key)
        out[form] = {"n_moved": len(moved), "sample": moved[:6]}
        assert moved, f"arm {form} moved no measured key"
    return out


def proof_schema(cell: dict, n_jobs: int, steps: int) -> dict:
    rows = Parallel(n_jobs=min(n_jobs, 4), return_as="list")(
        delayed(run_one)(cell, s, steps) for s in SEEDS[:4])
    ok = [r for st, r in rows if st == "ok"]
    assert len(ok) == 4, f"schema probe: {len(ok)}/4 runs ok"
    path = PROBE_DIR / "schema_probe.csv"
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted(ok[0].keys()))
        w.writeheader()
        w.writerows(ok)
    os.replace(tmp, path)
    with open(path, newline="") as fh:
        back = list(csv.DictReader(fh))
    missing = [c for c in REQUIRED_COLUMNS
               if c not in (back[0] if back else {})]
    assert not missing, f"worker-written file missing columns: {missing}"
    return {"rows": len(back), "columns": len(back[0]), "missing": missing}


def probe_timing(cells: list[dict], steps: int) -> dict:
    picks = [
        ("cd_centroid", c) for c in cells
        if c["form"] == "cd_centroid" and c["landscape"] == "mgstd5"
        and c["tier"] == "M0" and c["beta"] == 0.4 and c["delta"] == 0.5
    ][:1] + [
        ("cd_gravity_phi2", c) for c in cells
        if c["form"] == "cd_gravity_phi2" and c["landscape"] == "noisypr5"
        and c["tier"] == "M1" and c["beta"] == 0.4 and c["delta"] == 0.5
    ][:1] + [
        ("weighted_mean_global", c) for c in cells
        if c["form"] == "weighted_mean_global"
        and c["landscape"] == "mgstd5" and c["tier"] == "M0"
        and c["beta"] == 0.4 and c["delta"] == 0.5
    ][:1] + [
        ("cd_softmax", c) for c in cells
        if c["form"] == "cd_softmax" and c["landscape"] == "noisypr5"
        and c["tier"] == "M1" and c["beta"] == 0.4 and c["delta"] == 0.5
    ][:1]
    out = {}
    for name, cell in picks:
        t0 = time.time()
        st, _ = run_one(cell, 0, steps=steps)
        out[name] = {"wall_s": round(time.time() - t0, 2), "status": st}
    return out


# --------------------------------------------------------------- execution
def run_cell(cell: dict, n_jobs: int, steps: int, log) -> dict:
    tag = cell_tag(cell)
    csv_path = CELLS_DIR / f"{tag}.csv"
    state_path = STATE_DIR / f"{tag}.json"
    if state_path.is_file():
        try:
            st = json.loads(state_path.read_text())
        except json.JSONDecodeError:
            st = {}
        if st.get("status") in ("ok", "ok_with_failures", "crashed") and \
                st.get("rows") == len(SEEDS):
            log(f"SKIP {tag} (already {st['status']})")
            return st
    t0 = time.time()
    results = Parallel(n_jobs=min(n_jobs, len(SEEDS)), return_as="list")(
        delayed(run_one)(cell, s, steps) for s in SEEDS)
    rows, errors = [], {}
    for seed, (status, payload) in zip(SEEDS, results):
        if status == "ok":
            rows.append(payload)
        else:
            errors[str(seed)] = payload[-2000:]
    status = "ok" if len(rows) == len(SEEDS) else (
        "ok_with_failures" if rows else "crashed")
    if rows:
        tmp = csv_path.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=sorted(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        with open(tmp, newline="") as fh:
            n_back = sum(1 for _ in csv.DictReader(fh))
        assert n_back == len(rows), (
            f"{tag}: wrote {len(rows)} rows, read back {n_back}")
        os.replace(tmp, csv_path)
    entry = {
        "cell_tag": tag, "status": status, "params": dict(cell),
        "seeds_ok": len(rows), "seeds_failed": len(errors),
        "rows": len(rows), "rows_expected": len(SEEDS), "errors": errors,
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


def _pending(cells: list[dict]) -> list[dict]:
    out = []
    for c in cells:
        sp = STATE_DIR / f"{cell_tag(c)}.json"
        if sp.is_file():
            try:
                st = json.loads(sp.read_text())
            except json.JSONDecodeError:
                st = {}
            if st.get("status") in ("ok", "ok_with_failures", "crashed") \
                    and st.get("rows") == len(SEEDS):
                continue
        out.append(c)
    return out


def main() -> int:
    global SEEDS, STEPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--max-cells", type=int, default=None)
    args = ap.parse_args()

    SEEDS = list(range(args.seeds))
    STEPS = args.steps

    log_path = OUT / "run_log.txt"

    def log(msg):
        line = (f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] "
                f"{msg}")
        print(line, flush=True)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")

    cells = cell_list(args.max_cells)

    if args.probe:
        log("PROBE start")
        ident = proof_formula_identities()
        log(f"PROBE formulas ok: {ident}")
        endpoints = proof_legacy_endpoints(steps=min(60, STEPS))
        log(f"PROBE legacy endpoints ok: {endpoints}")
        binding = proof_binding(cells, args.n_jobs)
        log("PROBE binding ok: " + "; ".join(
            f"{k}->{v['n_moved']}" for k, v in binding.items()))
        schema = proof_schema(cells[0], args.n_jobs, steps=min(20, STEPS))
        log(f"PROBE schema ok: {schema}")
        timing = probe_timing(cells, steps=min(40, STEPS))
        log(f"PROBE timing: {timing}")
        payload = {"formulas": ident, "legacy_endpoints": endpoints,
                   "binding": binding, "schema": schema, "timing": timing,
                   "seeds": SEEDS, "steps": STEPS}
        (PROBE_DIR / "probe_results.json").write_text(
            json.dumps(payload, indent=1, default=str))
        print(json.dumps(payload, indent=1, default=str))
        return 0

    design = {
        "schema": "perceived_merit_forms_v1",
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cells": len(cells), "seeds": len(SEEDS), "steps": STEPS,
        "betas": list(BETAS), "deltas": list(DELTAS),
        "terrains": list(TERRAINS), "tiers": list(TIERS),
        "forms": {k: {"family": v[0], "kwargs": v[1], "label": v[2]}
                  for k, v in FORMS.items()},
        "fixed": BASE_FIXED,
        "tier_entry": TIER_ENTRY,
        "landscapes": {k: {"fn": v[0].__name__, "params": v[1]}
                       for k, v in LANDSCAPES.items()},
        "model_boundary": "PerceivedMeritModel subclasses MyModel; no model edit",
        "n_jobs": args.n_jobs,
    }
    (OUT / "design.json").write_text(json.dumps(design, indent=1, default=str))

    pending = _pending(cells)
    gross = len(cells) * len(SEEDS)
    log(f"sweep start: cells={len(cells)} pending={len(pending)} "
        f"gross_runs={gross} seeds/cell={len(SEEDS)} steps={STEPS} "
        f"n_jobs={args.n_jobs}")

    t_start = time.time()
    states = []
    # chunk cells so joblib workers are reused across several cells
    chunk = 24
    for start in range(0, len(pending), chunk):
        batch = pending[start:start + chunk]
        for i, cell in enumerate(batch, start + 1):
            states.append(run_cell(cell, args.n_jobs, STEPS, log))
            if i % 6 == 0:
                log(f"progress {start + i}/{len(pending)} pending, "
                    f"elapsed={time.time() - t_start:.0f}s")

    n_ok = sum(1 for s in states if s["status"] == "ok")
    n_part = sum(1 for s in states if s["status"] == "ok_with_failures")
    n_crash = sum(1 for s in states if s["status"] == "crashed")
    runs_ok = sum(s["seeds_ok"] for s in states)
    runs_fail = sum(s["seeds_failed"] for s in states)
    wall = time.time() - t_start
    line = (f"GROSS cells={len(cells)} runs={gross} | NET ok_cells={n_ok} "
            f"ok_with_failures={n_part} crashed={n_crash} "
            f"runs_ok={runs_ok} runs_failed={runs_fail} wall={wall:.1f}s")
    log(line)
    print(line)
    return 0 if n_crash == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
