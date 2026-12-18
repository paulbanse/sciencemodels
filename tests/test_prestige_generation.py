"""ADR-0006 Module 2 reward & prestige-generation tests (plain asserts, ADR-0002).

Run:

    MPLBACKEND=Agg /opt/hermes/.venv/bin/python tests/test_prestige_generation.py

Covers the accepted Module 2 specification:

1. ``prestige_accrual="post_tile"`` is rejected with a clear ``ValueError``
   (historical implementation error, ADR-0006 Module 2.1).
2. Zero birth endowment: all four prestige stocks start at exactly ``0.0``
   for founders and for step-t newcomers.
3. Scale invariance of the perceived recognition flow
   $r^{\\mathrm{perc}}_a$ under a uniform rescaling of tile knowledge and the
   reference flow (the legacy ~3,000x low-curiosity distortion).
4. Exact recurrence identities for all four cells of the canonical
   $2 \\times 2$ matrix, at ``gamma = 1`` and
   ``gamma = 0.5**(1/10)``.
5. Bit-identity of the objective stocks and the movement trajectory against
   the pre-Module-2 tree (stored SHA-256 anchors), while the perceived stock
   is intentionally renormalized.
6. The new fourth stock is accepted by ``entry_prestige_stock`` and
   ``dyadic_visibility_stock``.
7. ADR-0010 (2026-12-18) credit inputs, ``credit_inputs``: ``log_zscore``
   has geometric mean 1 and log-SD 1 over the positive entries and its zero
   rules; the end-of-step cohort credit under ``"logz1"`` and ``"lvl"``
   equals an independent re-derivation of the peer view, stock by stock;
   the objective stocks and the movement trajectory are the same under all
   three values; invalid values are refused.

Checks 3 and 4 exercise the per-agent methods ``perceived_recognition_flow``
and ``increase_prestige``, which since ADR-0010 serve the legacy
``credit_inputs="adr0006"`` path only (test_smoke check 14a pins that path
bit for bit).
"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from sciencemodels import MyModel
from sciencemodels.model import CANONICAL_VANISHING_FACTOR
from tests.test_smoke import CANARY_PARAMS

#: Pre-Module-2 anchors measured on this exact CANARY_PARAMS configuration
#: (3 agents, 30 steps, seed 1, entry stock "prestige", dyadic off).  The
#: objective stocks and the movement trajectory are unchanged by Module 2;
#: only the perceived stock is renormalized.
PRE_MODULE2_OBJECTIVE_TRAJECTORY_SHA256 = (
    "17d22ebe35afb708734fd8f3980a547ec9baa008a771b9e8fe6c1f318da4e6bf"
)
PRE_MODULE2_OBJECTIVE_REPORT_SHA256 = (
    "0d00f1ea0c486f9c01a5e640b75c75d2550e918bbb1d230570902bc408d9725d"
)
PRE_MODULE2_MEAN_PRESTIGE = 0.025399760810316363
PRE_MODULE2_MEAN_VANISHING = 0.0015199391321918465
OBJECTIVE_TRAJECTORY_COLUMNS = [
    "mean_prestige",
    "mean_vanishing_prestige",
    "percentage_knowledge_harvested",
    "explored_percentage",
    "avg_distance_between_agents",
]
OBJECTIVE_REPORT_KEYS = [
    "avg_distance_between_agents",
    "explored_percentage",
    "mean_prestige",
    "mean_vanishing_prestige",
    "percentage_knowledge_harvested",
]


def _digest(pairs) -> str:
    return hashlib.sha256("|".join(pairs).encode()).hexdigest()


def _report_digest(report) -> str:
    return _digest(f"{k}={report[k]!r}" for k in sorted(OBJECTIVE_REPORT_KEYS))


def _trajectory_digest(model) -> str:
    frame = model.datacollector.get_model_vars_dataframe()
    return hashlib.sha256(
        frame[OBJECTIVE_TRAJECTORY_COLUMNS].to_csv(index=False).encode()
    ).hexdigest()


def test_post_tile_rejected():
    """1. The erroneous post-tile accrual is a hard error."""
    try:
        MyModel(**dict(CANARY_PARAMS, prestige_accrual="post_tile"))
    except ValueError as exc:
        message = str(exc)
        assert "post_tile" in message, message
        assert "ADR-0006" in message and "Module 2.1" in message, message
    else:
        raise AssertionError("prestige_accrual='post_tile' was accepted")
    # The canonical value still constructs and is the only accepted one.
    model = MyModel(**dict(CANARY_PARAMS, prestige_accrual="harvested"))
    assert model.prestige_accrual == "harvested"
    for bad in ("bogus", None, 1):
        try:
            MyModel(**dict(CANARY_PARAMS, prestige_accrual=bad))
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid prestige_accrual accepted: {bad!r}")
    print("post_tile rejection OK: hard ValueError, harvested still canonical")


def test_zero_birth_endowment():
    """2. Founders and newborns carry exactly zero on all four stocks."""
    model = MyModel(**CANARY_PARAMS)
    stocks = (
        "prestige",
        "prestige_vanishing",
        "prestige_visibility",
        "prestige_visibility_vanishing",
    )
    for agent in model._scientists:
        for stock in stocks:
            assert getattr(agent, stock) == 0.0, (stock, getattr(agent, stock))
    # A step-t newcomer has not acted yet: zero on all four cells.
    newborn_model = MyModel(
        **dict(
            CANARY_PARAMS,
            agent_generation_time=0.25,
            step_limit=4,
        )
    )
    newborn_model.run_mode_for_bulk()
    # ``is_newcomer`` is permanent, so an init-time newborn has already
    # acted by step 4.  The final-wave newborn is the one still unscored
    # (ideal_Merit == NaN) when the run ends.
    newborns = [
        a for a in newborn_model._scientists
        if a.is_newcomer and not np.isfinite(a.ideal_Merit)
    ]
    assert newborns, "expected an unscored final-wave newcomer at g=0.25, step 4"
    for agent in newborns:
        for stock in stocks:
            assert getattr(agent, stock) == 0.0, (
                stock,
                getattr(agent, stock),
            )
    print(
        f"zero birth endowment OK: {len(model._scientists)} founders + "
        f"{len(newborns)} newborn(s), all four stocks exactly 0.0"
    )


def _expected_perceived(agent, value):
    v_bar = agent.model.harvest * agent.model.avg_current_agent_knowledge
    if v_bar <= 0.0:
        return np.float64(0.0)
    tilde_v = np.float64(value) / v_bar
    flows = [
        tilde_v ** (peer.curiosity) * agent.visibility ** (1 - peer.curiosity)
        for peer in agent.model._scientists
        if peer is not agent
    ]
    return np.mean(flows) if flows else np.float64(0.0)


def test_perceived_flow_scale_invariance():
    """3. r^perc is invariant under a uniform knowledge rescaling."""
    model = MyModel(**CANARY_PARAMS)
    agent = model._scientists[0]
    agent.visibility = np.float64(1.3)
    value = np.float64(0.00017366776032315092)  # a typical step-1 flow
    model.avg_current_agent_knowledge = np.float64(0.008683388016157546)
    base = agent.perceived_recognition_flow(value)
    expected = _expected_perceived(agent, value)
    assert base == expected, (base, expected)

    # A power-of-two rescaling is exact in binary floating point.
    model.avg_current_agent_knowledge = (
        model.avg_current_agent_knowledge * np.float64(2.0)
    )
    scaled = agent.perceived_recognition_flow(value * np.float64(2.0))
    assert scaled == base, (scaled, base)

    # A non-binary factor agrees to floating-point tolerance.
    model.avg_current_agent_knowledge = (
        model.avg_current_agent_knowledge * np.float64(7.3 / 2.0)
    )
    scaled2 = agent.perceived_recognition_flow(value * np.float64(7.3))
    assert np.isclose(scaled2, base, rtol=1e-12, atol=0.0), (scaled2, base)

    # Legacy distortion check: raw v^c * V^(1-c) is NOT scale invariant.
    raw = np.mean([
        value ** peer.curiosity * agent.visibility ** (1 - peer.curiosity)
        for peer in model._scientists
        if peer is not agent
    ])
    raw_scaled = np.mean([
        (value * np.float64(7.3)) ** peer.curiosity
        * agent.visibility ** (1 - peer.curiosity)
        for peer in model._scientists
        if peer is not agent
    ])
    assert raw_scaled != raw, "the raw legacy flow unexpectedly scale-invariant"
    print(
        "perceived-flow scale invariance OK: normalized flow unchanged "
        f"({base:.6f}); raw legacy flow moves {raw:.3e} -> {raw_scaled:.3e}"
    )


def test_zero_reference_guard():
    """3b. A non-positive reference flow returns exactly 0.0."""
    model = MyModel(**CANARY_PARAMS)
    agent = model._scientists[0]
    agent.visibility = np.float64(1.0)
    for zero in (0.0, -1.0):
        model.avg_current_agent_knowledge = np.float64(zero)
        assert agent.perceived_recognition_flow(np.float64(1.0)) == 0.0
    print("zero reference-flow guard OK: returns exactly 0.0")


def test_recurrence_identities():
    """4. All four cells obey P <- gamma P + r for both gamma values."""
    value = np.float64(0.0003)
    for gamma in (np.float64(1.0), CANONICAL_VANISHING_FACTOR):
        model = MyModel(
            **dict(
                CANARY_PARAMS,
                vanishing_factor_for_prestige=gamma,
            )
        )
        model.avg_current_agent_knowledge = np.float64(0.01)
        agent = model._scientists[0]
        agent.visibility = np.float64(1.7)
        agent.prestige = np.float64(0.25)
        agent.prestige_vanishing = np.float64(0.5)
        agent.prestige_visibility = np.float64(2.0)
        agent.prestige_visibility_vanishing = np.float64(3.0)
        r_perc = _expected_perceived(agent, value)
        agent.increase_prestige(value)
        assert agent.prestige == np.float64(0.25) + value
        assert agent.prestige_visibility == np.float64(2.0) + r_perc
        if gamma == 1:
            assert agent.prestige_vanishing == np.float64(0.5) + value
            assert (
                agent.prestige_visibility_vanishing
                == np.float64(3.0) + r_perc
            )
        else:
            assert (
                agent.prestige_vanishing
                == np.float64(0.5) * gamma + value
            )
            assert (
                agent.prestige_visibility_vanishing
                == np.float64(3.0) * gamma + r_perc
            )
        assert np.isfinite(agent.prestige_visibility)
        assert np.isfinite(agent.prestige_visibility_vanishing)
    print(
        "recurrence identities OK: all four cells, gamma=1 and "
        f"gamma={float(CANONICAL_VANISHING_FACTOR):.6f}"
    )


def test_objective_bit_identity():
    """5. Objective stocks and movement trajectory are pre-Module-2 exact."""
    model = MyModel(**CANARY_PARAMS)
    report = model.run_mode_for_bulk()
    assert report["mean_prestige"] == PRE_MODULE2_MEAN_PRESTIGE, (
        report["mean_prestige"]
    )
    assert report["mean_vanishing_prestige"] == PRE_MODULE2_MEAN_VANISHING, (
        report["mean_vanishing_prestige"]
    )
    assert _report_digest(report) == PRE_MODULE2_OBJECTIVE_REPORT_SHA256, (
        _report_digest(report)
    )
    assert _trajectory_digest(model) == (
        PRE_MODULE2_OBJECTIVE_TRAJECTORY_SHA256
    ), _trajectory_digest(model)
    # The perceived stock intentionally changed: the full model-vars digest
    # must NOT be the old one (sanity check that the renormalization landed).
    full = hashlib.sha256(
        model.datacollector.get_model_vars_dataframe().to_csv(
            index=False
        ).encode()
    ).hexdigest()
    assert full != "6a412c8e0a26304548a7195dfb40a3c7ed014407f5ec2ddc584e2ef25047e1d7"
    print(
        "objective bit-identity OK: prestige, prestige_vanishing and movement "
        "trajectory reproduce the pre-Module-2 hashes; perceived stock moved"
    )


def test_new_stock_knobs():
    """6. The fourth stock is a legal entry and dyadic weight."""
    stock = "prestige_visibility_vanishing"
    model = MyModel(
        **dict(
            CANARY_PARAMS,
            agent_generation_time=0.1,
            step_limit=10,
            entry_prestige_stock=stock,
            dyadic_mode="threshold",
            dyadic_visibility_stock=stock,
        )
    )
    report = model.run_mode_for_bulk()
    assert report["entry_prestige_stock"] == stock
    assert report["dyadic_visibility_stock"] == stock
    assert all(
        np.isfinite(getattr(a, stock)) for a in model._scientists
    )
    # The dyadic score helper resolves the new stock without a special case.
    from sciencemodels import metrics
    values = metrics.dyadic_visibility_stock(model)
    expected = np.array([getattr(a, stock) for a in model.agents], dtype=float)
    assert np.array_equal(values, expected)
    print(
        "new fourth stock OK: accepted by entry and dyadic selectors, "
        "resolved by metrics.dyadic_visibility_stock"
    )


def _expected_inputs(credits, vis, mode):
    """Independent re-derivation of the two ADR-0010 / ADR-0007 inputs."""
    credits = np.asarray(credits, dtype=np.float64)
    vis = np.asarray(vis, dtype=np.float64)

    def logz(y):
        out = np.zeros_like(y)
        m = y > 0.0
        if m.any():
            ly = np.log(y[m])
            s = ly.std()
            out[m] = np.exp((ly - ly.mean()) / s) if s > 0.0 else 1.0
        return out

    if mode == "logz1":
        return logz(credits), logz(vis)
    return credits / credits.mean(), vis / vis.mean()


def test_credit_inputs_adr0010():
    """7. ADR-0010 log z-scored inputs, end-of-step cohort credit."""
    from sciencemodels.model import CREDIT_INPUTS, log_zscore

    # (a) log_zscore: moments and zero rules
    rng = np.random.default_rng(0)
    y = rng.lognormal(-9.0, 2.5, size=40)
    y[[3, 17]] = 0.0
    z, n_zero = log_zscore(y)
    lz = np.log(z[y > 0.0])
    assert n_zero == 2 and np.all(z[[3, 17]] == 0.0)
    assert abs(lz.mean()) < 1e-12 and abs(lz.std() - 1.0) < 1e-12, (lz.mean(), lz.std())
    assert np.array_equal(log_zscore(np.full(5, 0.3))[0], np.ones(5))
    zz, nz = log_zscore(np.zeros(4))
    assert nz == 4 and np.array_equal(zz, np.zeros(4))
    assert MyModel(**CANARY_PARAMS).credit_inputs == "logz1"

    # (b) the cohort credit equals the re-derived peer view, stock by stock
    params = dict(
        CANARY_PARAMS, n_agents=8, agent_seed=4, step_limit=15,
        agent_generation_function=lambda c, rng, p: rng.uniform(0.0, 1.0),
        vanishing_factor_for_prestige=CANONICAL_VANISHING_FACTOR,
    )
    for mode in ("logz1", "lvl"):
        model = MyModel(**dict(params, credit_inputs=mode))
        for _ in range(params["step_limit"]):
            model.step(endupdate=False)
            agents = list(model._scientists)
            credits = [float(a._step_credit_v) for a in agents]
            vis = [max(float(a.visibility), 0.0) for a in agents]
            cur = [float(a.curiosity) for a in agents]
            x, X = _expected_inputs(credits, vis, mode)
            if mode == "logz1":
                assert abs(np.log(x[x > 0.0]).std() - 1.0) < 1e-12
                assert abs(np.log(X[X > 0.0]).std() - 1.0) < 1e-12
            else:
                assert abs(x.mean() - 1.0) < 1e-12 and abs(X.mean() - 1.0) < 1e-12
            r = np.array([
                np.mean([x[i] ** cur[e] * X[i] ** (1.0 - cur[e])
                         for e in range(len(agents)) if e != i])
                for i in range(len(agents))
            ])
            pv0 = np.array([float(a.prestige_visibility) for a in agents])
            pvv0 = np.array([float(a.prestige_visibility_vanishing) for a in agents])
            model.end_loop_update()
            pv1 = np.array([float(a.prestige_visibility) for a in agents])
            pvv1 = np.array([float(a.prestige_visibility_vanishing) for a in agents])
            g = float(CANONICAL_VANISHING_FACTOR)
            assert np.allclose(pv1, pv0 + r, rtol=1e-12, atol=0.0), mode
            assert np.allclose(pvv1, pvv0 * g + r, rtol=1e-12, atol=0.0), mode
            assert all(float(a._step_credit_v) == 0.0 for a in agents)

    # (c) objective stocks and movement: the same under all three values
    for mode in CREDIT_INPUTS:
        model = MyModel(**dict(CANARY_PARAMS, credit_inputs=mode))
        report = model.run_mode_for_bulk()
        assert report["credit_inputs"] == mode
        assert _report_digest(report) == PRE_MODULE2_OBJECTIVE_REPORT_SHA256, mode
        assert _trajectory_digest(model) == PRE_MODULE2_OBJECTIVE_TRAJECTORY_SHA256, mode

    # (d) validation
    try:
        MyModel(**dict(CANARY_PARAMS, credit_inputs="bogus"))
    except ValueError:
        pass
    else:
        raise AssertionError("invalid credit_inputs accepted")
    print(
        "ADR-0010 credit inputs OK: log z moments and zero rules, cohort "
        "credit == re-derived peer view (logz1, lvl), objective stocks and "
        "movement identical under " + ", ".join(CREDIT_INPUTS)
    )


def main():
    test_post_tile_rejected()
    test_zero_birth_endowment()
    test_perceived_flow_scale_invariance()
    test_zero_reference_guard()
    test_recurrence_identities()
    test_objective_bit_identity()
    test_new_stock_knobs()
    test_credit_inputs_adr0010()
    print("ALL PRESTIGE-GENERATION TESTS PASSED")


if __name__ == "__main__":
    main()
