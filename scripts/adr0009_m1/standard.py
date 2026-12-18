"""Tier M1 standard (ADR-0009): the ADR-0008 evolutionary standard procedure,
with the ADR-0007 §A.2 peer-view fitness as the supervisor rule.

Single source of truth for every M1 and M2 run. The numbers are not copied:
they are read from ``BASELINE`` in ``scripts/evolution/evolution_model.py``
(ADR-0008), so a change of the evolutionary standard moves M1 with it.

Credit inputs (ADR-0010, 2026-12-18, provisional): log z-scores across the
cohort at each step (``CREDIT_NORM`` below). The engine for that is
``ZModel`` in ``run_zscore_suite.py``, a subclass of ``ADR0007Model``: run new
M1 and M2 tasks through ``run_zscore_suite.run_task``. ``run_m1_suite.py``
stays the CONT11 runner under the earlier ratios v / v_bar, V / V_bar.

The run engine is ``ADR0007Model`` (``scripts/adr0007_recalc/recalc_model.py``),
because the §A.2 operator lives only there; the task dicts built here are
read by ``scripts/adr0007_recalc/run_recalc_all._run_one``. That worker pins
some settings itself (grid, epsilon, harvest, use_distance, tau_max, the
retention factor, refill tiles per step); ``check_worker_pins`` asserts that
those pins equal ``BASELINE``, so the worker cannot drift away from the
standard unnoticed.

Tier meanings under ADR-0009:

- ``M0``: closed cohort (no entry, no exit); unchanged by ADR-0009.
- ``M1``: ``m1_task()``. N = 50 held constant by ``fixed_span`` turnover,
  g = N / tau_max, founders c ~ U(0, 1), heritable curiosity with mutation
  SD 0.1, supervisor drawn by roulette on the §A.2 peer-view fitness
  (gamma = 0.933), refill ``random_cells`` with one tile per step.
- ``M2``: ``m2_task()``. M1 plus the ADR-0007 Module B dyadic layer.

Any argument that differs from the standard is a departure and must be
declared by the experiment (``departures()`` lists them).
"""
from __future__ import annotations

import inspect
from typing import Any

import numpy as np

from sciencemodels import landscapes
from sciencemodels.model import CANONICAL_VANISHING_FACTOR
from scripts.evolution.evolution_model import BASELINE

GAMMA_CANON = float(CANONICAL_VANISHING_FACTOR)

#: ADR-0009 item 2: the M1 supervisor rule is the ADR-0007 §A.2 operator in
#: its canonical default reading (endogenous peer view, theta_{a'} = c_{a'},
#: gamma = gamma_van), drawn by a plain roulette (ADR-0008 item 6: alpha = 1,
#: no lottery).
M1_SELECTION = {
    "evaluator_mode": "peer",
    "fitness_omega": 0.0,
    "fitness_gamma": GAMMA_CANON,
    "f_lot": 0.0,
}

#: ADR-0010 (2026-12-18, provisional; Jakob to recheck): the two inputs of
#: every perceived credit are log z-scores across the cohort at each step
#: (``ZModel.credit_norm``). "lvl" is the earlier v / v_bar, V / V_bar.
#: The core's ``MyModel(credit_inputs=...)`` takes the same values (plus the
#: legacy "adr0006"); its default must equal this pin (``check_worker_pins``).
CREDIT_NORM = "logz1"

#: ADR-0009 item 3: the M2 dyadic layer (ADR-0007 Module B, as run in CONT10).
M2_DYADIC = {
    "dyadic_mode": "logit",
    "dyadic_move_pull": 1.0,
    "credit_sharing": "equal_split",
}


def _founder_dist() -> str:
    """Map BASELINE's founder generator onto the worker's ``curiosity_dist``."""
    fn = BASELINE["agent_generation_function"]
    if fn is landscapes.uniform:
        return "uniform"
    raise ValueError(
        "BASELINE founders are no longer U(0, 1); update ADR-0009 and this "
        f"module before running M1 (got {fn!r})"
    )


def m1_task(**overrides: Any) -> dict[str, Any]:
    """Task dict for ``_run_one`` at the M1 standard, with ``overrides``.

    ``n_agents`` given without ``g`` rescales the entry rate (g = N / tau_max),
    as ``baseline_params`` does.
    """
    n = int(BASELINE["n_agents"])
    task: dict[str, Any] = {
        "n_agents": n,
        "g": float(BASELINE["agent_generation_time"]),
        "exit_mode": BASELINE["exit_mode"],
        "curiosity": float(BASELINE["initial_curiosity"]),
        "curiosity_dist": _founder_dist(),
        "evo_mode": True,
        "inherit_curiosity": bool(BASELINE["inherit_curiosity"]),
        "sigma_c": float(BASELINE["mutation_sd"]),
        "refill": BASELINE["refill_mode"],
        "dyadic_mode": BASELINE["dyadic_mode"],
        "dyadic_lambda": 0.0,
        "dyadic_move_pull": 0.0,
        "credit_sharing": "structural",
        **M1_SELECTION,
    }
    task.update(overrides)
    if "n_agents" in overrides and "g" not in overrides:
        task["g"] = float(task["n_agents"]) / float(BASELINE["tau_max"])
    return task


def m2_task(dyadic_lambda: float, **overrides: Any) -> dict[str, Any]:
    """Task dict for an M2 run: the M1 standard plus the dyadic layer."""
    return m1_task(**{**M2_DYADIC, "dyadic_lambda": float(dyadic_lambda), **overrides})


def m0_task(curiosity: float, **overrides: Any) -> dict[str, Any]:
    """Task dict for an M0 run (closed cohort, homogeneous c; not changed by ADR-0009)."""
    task: dict[str, Any] = {
        "n_agents": int(BASELINE["n_agents"]),
        "g": 0.0,
        "exit_mode": "none",
        "curiosity": float(curiosity),
        "evo_mode": False,
        "refill": BASELINE["refill_mode"],
    }
    task.update(overrides)
    return task


#: Keys of a task that are part of the M1 standard (the rest are the
#: experiment's own design: landscape, seeds, horizon, meta, recording).
STANDARD_KEYS = (
    "n_agents", "g", "exit_mode", "curiosity_dist", "evo_mode",
    "inherit_curiosity", "sigma_c", "refill", "evaluator_mode",
    "fitness_omega", "fitness_gamma", "f_lot",
)


def departures(task: dict[str, Any], tier: str = "M1") -> dict[str, tuple[Any, Any]]:
    """Standard keys where ``task`` differs from the tier standard: {key: (standard, task)}."""
    if tier == "M1":
        ref = m1_task()
    elif tier.startswith("M2"):
        ref = m2_task(task.get("dyadic_lambda", 0.0))
    else:
        raise ValueError(f"departures() covers M1 and M2, not {tier!r}")
    out = {}
    for k in STANDARD_KEYS:
        a, b = ref.get(k), task.get(k)
        if isinstance(a, float) or isinstance(b, float):
            same = a is not None and b is not None and np.isclose(float(a), float(b), rtol=0, atol=1e-12)
        else:
            same = a == b
        if not same:
            out[k] = (a, b)
    return out


def check_worker_pins() -> None:
    """Assert that the settings ``_run_one`` pins itself equal BASELINE."""
    from scripts.adr0007_recalc import run_recalc_all as rr

    src = inspect.getsource(rr._run_one)
    pins = {
        "grid_size": f"grid_size={BASELINE['grid_size']},",
        "epsilon": f"epsilon={BASELINE['epsilon']},",
        "harvest": f"harvest={BASELINE['harvest']},",
        "use_distance": f"use_distance={BASELINE['use_distance']},",
        "tau_max": f"tau_max={BASELINE['tau_max']},",
        "refill_n_cells": f"refill_n_cells={BASELINE['refill_n_cells']},",
        "vanishing_factor_for_prestige": "vanishing_factor_for_prestige=GAMMA_CANON,",
    }
    missing = [k for k, s in pins.items() if s not in src]
    assert not missing, f"_run_one pins differ from ADR-0008 BASELINE: {missing}"
    assert float(rr.GAMMA_CANON) == float(BASELINE["vanishing_factor_for_prestige"])
    # Settings _run_one leaves to MyModel's defaults must equal BASELINE too.
    from sciencemodels.model import MyModel

    sig = inspect.signature(MyModel.__init__).parameters
    for k in ("use_visibility_reward", "knowledge_normalization", "prestige_accrual"):
        if k == "use_visibility_reward":
            continue  # _run_one passes it explicitly (default True == BASELINE)
        assert sig[k].default == BASELINE[k], f"MyModel default {k} != BASELINE"
    assert BASELINE["use_visibility_reward"] is True
    # ADR-0010: the core's default credit inputs equal the standard's pin.
    assert sig["credit_inputs"].default == CREDIT_NORM, "MyModel default credit_inputs != CREDIT_NORM"


if __name__ == "__main__":
    check_worker_pins()
    t = m1_task()
    print("M1 standard (ADR-0009):", t)
    print("departures of the standard from itself:", departures(t))
