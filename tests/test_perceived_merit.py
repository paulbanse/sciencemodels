"""ADR-0006 Module 1 perceived-merit construct tests (plain asserts, ADR-0002).

Run:

    MPLBACKEND=Agg /opt/hermes/.venv/bin/python tests/test_perceived_merit.py

Canary run asserting, for the canonical constructs of ADR-0006 Module 1
(``true_intrinsic_merit`` M^I, ``perceived_intrinsic_merit`` M^I_hat,
``centroid_visibility`` V and Pi, ``tile_trendiness`` T, ``perceived_tile_merit``
M^P):

1. exact bit-identity against ``tests/test_smoke.py`` at delta = 0 and
   delta = 1: (a) the canary run reproduces test_smoke's pinned
   ``mean_prestige`` anchor; (b) the two pre-edit SHA-256 report digests of
   test_smoke check 14a (``use_visibility_reward`` False/True,
   ``prestige_weight_in_visibility=None``) reproduce exactly; (c) the
   w-extreme identities of checks 14b/14c (w = 0.0 == flag False,
   w = 1.0 == flag True) hold report-wise and trajectory-wise;
2. construct-level bit-identity against a verbatim re-derivation of the
   legacy (pre-ADR-0006) formulas for all four endpoint knob paths:
   V == legacy V and T == legacy ``visibility_used`` bit-for-bit, and
   M^P == (M^I_hat / k_bar)^c * T^(1-c) bit-for-bit;
3. analytic identities: T == (d_bar+1) / ((d_own+1)^(1-delta) *
   (d_own,P+1)^delta) for interior delta, beta = 1 pure M^I (and beta = 0
   pure T), the P_bar = 0 fallback (Pi == V exactly, T == V at the
   endpoints), scale invariance in k_bar and in d_bar_global + 1 (argmax
   over the 5-tile choice set unchanged, merit ratios invariant), and the
   non-negativity clamp on M^I_hat when epsilon_a >= 1 (scripts/typology
   regime);
4. the ``use_distance=False`` guard: the legacy linear fallback of
   ``compute_all_rewards`` stays outside the canonical M^P (V := 0).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from sciencemodels import MyModel
from tests.test_smoke import CANARY_PARAMS

#: test_smoke check 10 anchor: mean_prestige of the seeded canary run
#: (3 agents, 30 steps, use_visibility_reward=True) - the frozen dynamics
#: fingerprint of the whole core, pinned in tests/test_smoke.py.
SMOKE_CANARY_MEAN_PRESTIGE = 0.025399760810316363

#: test_smoke check 14a digests, measured in the pre-edit tree (branch point
#: fb797fb) on ATTR_PARAMS; equality is a bit-identity claim, not a
#: tolerance. Reproduced here as the delta = 0 / delta = 1 anchors.
# ADR-0006 Module 2 (2026-12-14) renormalized the perceived stock, so the
# report digests moved intentionally.  The Module 1 pre-edit values were
#   True : c625cd78f15c0dbba40503196aa7e33685b2789b0f26d66ee97c0233d959ea27
#   False: f8ebc78a55a46a68b35cd24c2b96362451f09ba562cb9e8e49d540d8275c953d
# Objective prestige/prestige_vanishing and movement coordinates are
# separately pinned by test_prestige_generation.py.
# ADR-0010 (2026-12-18) moved the perceived credit again (log z-scored inputs
# at the end of the step, plus the ``credit_inputs`` echo key).  The ADR-0006
# Module 2 values were
#   True : f04619fe997cd3c01fa99323ca17270f2952e80696acf9e9f4ec2a316f9a5ef6
#   False: 5afd443d5d4e606a5deb42f5866b403b50aa5358261070abdb4de1514ee36a60
# and test_smoke check 14a still reproduces them under credit_inputs="adr0006".
ATTR_PRE_EDIT_DIGEST = {
    True: "835866e2a44dfe47692ed8c5a03bcaea43951c2adca22c23c201c9fc0f7c8d12",
    False: "65e9b2637b1063404411e8683a19da3c7ed25c20daa44267a839c80971539cd5",
}
ATTR_ECHO_KEYS = {"use_visibility_reward", "prestige_weight_in_visibility"}

BASE_PARAMS = dict(CANARY_PARAMS, n_agents=6, step_limit=10, agent_seed=2)


def _report_digest(rep):
    import hashlib

    return hashlib.sha256(
        "|".join(f"{k}={v!r}" for k, v in sorted(rep.items())).encode()
    ).hexdigest()


def _dynamics(rep):
    return sorted((k, repr(v)) for k, v in rep.items() if k not in ATTR_ECHO_KEYS)


def _stepped_model(**kw):
    """A short seeded run so prestige_vanishing is heterogeneous (Pi != V)."""
    model = MyModel(**dict(BASE_PARAMS, **kw))
    model.run_mode_for_bulk()
    return model


def _candidates(agent):
    neighbors = agent.model.grid.get_neighborhood(
        agent.pos, moore=False, include_center=False
    )
    return [agent.pos, *neighbors]


def legacy_visibility_used(agent, pos, use_visibility_reward, w):
    """Verbatim re-derivation of the PRE-ADR-0006 compute_all_rewards core.

    This is the frozen legacy oracle (linear distance blend d_eff(w)
    included); every exact-equality claim below is against these
    expressions, so a refactor drift in the canonical methods shows up as a
    bit difference here.
    """
    others = [a for a in agent.model._scientists if a is not agent]
    dists = np.fromiter(
        (a.compute_distance(pos) for a in others),
        dtype=np.float64,
        count=len(others),
    )
    prest = np.fromiter(
        (a.prestige_vanishing for a in others), dtype=np.float64, count=len(others)
    )
    avg_agent_distance = dists.mean()
    visibility = (agent.model.agent_avg_distance + 1.0) / (avg_agent_distance + 1.0)
    avg_agent_distance_p = avg_agent_distance
    if prest.sum() > 0.0:
        avg_agent_distance_p = np.average(dists, weights=prest)
    if w is None:
        visibility_used = visibility
        if use_visibility_reward:
            visibility_used = (agent.model.agent_avg_distance + 1) / (
                avg_agent_distance_p + 1
            )
    else:
        d_eff = (np.float64(1.0) - w) * avg_agent_distance + (
            w * avg_agent_distance_p
        )
        visibility_used = (agent.model.agent_avg_distance + 1) / (d_eff + 1)
    return visibility, visibility_used, avg_agent_distance, avg_agent_distance_p


def test_smoke_bit_identity():
    """1. Exact bit-identity against tests/test_smoke.py at delta 0 and 1."""
    # (a) the pinned canary-run anchor
    model = MyModel(**CANARY_PARAMS)
    report = model.run_mode_for_bulk()
    assert report["mean_prestige"] == SMOKE_CANARY_MEAN_PRESTIGE, (
        f"canary anchor moved: {report['mean_prestige']!r}"
    )
    print(f"smoke anchor OK: mean_prestige={report['mean_prestige']!r}")

    # (b) the two pre-edit digests (check 14a)
    ATTR_PARAMS = dict(CANARY_PARAMS, n_agents=5, step_limit=25, agent_seed=3)
    for flag, want in ATTR_PRE_EDIT_DIGEST.items():
        m = MyModel(**dict(ATTR_PARAMS, use_visibility_reward=flag))
        r = m.run_mode_for_bulk()
        assert _report_digest(r) == want, (
            f"pre-edit digest moved (use_visibility_reward={flag}): "
            f"{_report_digest(r)} != {want}"
        )
    print("smoke digests OK: 2 pre-edit SHA-256 anchors reproduced")

    # (c) w-extreme identities (checks 14b/14c)
    base_false = MyModel(**dict(ATTR_PARAMS, use_visibility_reward=False))
    base_true = MyModel(**dict(ATTR_PARAMS))
    w0 = MyModel(**dict(ATTR_PARAMS, prestige_weight_in_visibility=0.0))
    w1 = MyModel(**dict(ATTR_PARAMS, prestige_weight_in_visibility=1.0))
    rbf, rbt = base_false.run_mode_for_bulk(), base_true.run_mode_for_bulk()
    rw0, rw1 = w0.run_mode_for_bulk(), w1.run_mode_for_bulk()
    assert _dynamics(rbf) == _dynamics(rw0), "w=0.0 != use_visibility_reward=False"
    assert _dynamics(rbt) == _dynamics(rw1), "w=1.0 != use_visibility_reward=True"
    assert base_false.datacollector.get_model_vars_dataframe().equals(
        w0.datacollector.get_model_vars_dataframe()
    ), "w=0.0 trajectory moved vs flag False"
    assert base_true.datacollector.get_model_vars_dataframe().equals(
        w1.datacollector.get_model_vars_dataframe()
    ), "w=1.0 trajectory moved vs flag True"
    print("smoke endpoint identities OK: w=0 == False, w=1 == True (delta 0/1)")


def test_construct_bit_identity():
    """2. Construct-level bit-identity vs the legacy formulas at all 4 paths."""
    model = _stepped_model()
    configs = (
        (None, False),  # delta = 0
        (0.0, False),   # delta = 0
        (None, True),   # delta = 1
        (1.0, True),    # delta = 1
    )
    worst = 0.0
    for w, flag in configs:
        model.prestige_weight_in_visibility = w
        model.use_visibility_reward = flag
        for agent in model._scientists:
            for pos in _candidates(agent):
                # M^I and M^I_hat (own tile) are exact reads
                assert agent.true_intrinsic_merit(pos) == model.compute_knowledge(pos)
                assert (
                    agent.perceived_intrinsic_merit(pos, True)
                    == model.compute_knowledge(pos)
                )
                legacy_v, legacy_t, d_own, d_own_p = legacy_visibility_used(
                    agent, pos, flag, w
                )
                v, pi = agent.centroid_visibility(pos)
                t, tv, tpi = agent.tile_trendiness(pos)
                assert v == legacy_v, f"V moved: {v!r} != {legacy_v!r}"
                assert tv == legacy_v and tpi == pi
                assert t == legacy_t, f"T moved: {t!r} != {legacy_t!r}"
                mi = model.compute_knowledge(pos)
                merit, mv = agent.perceived_tile_merit(pos, mi)
                want = (mi / model.avg_current_agent_knowledge) ** (
                    agent.curiosity
                ) * legacy_t ** (1 - agent.curiosity)
                assert merit == want, f"M^P moved: {merit!r} != {want!r}"
                assert mv == legacy_v
                # compute_all_rewards is a thin wrapper over the chain
                # (dyadic off -> _apply_move_pull is the identity)
                r, rv = agent.compute_all_rewards(pos, mi)
                assert r == merit and rv == legacy_v
    print(
        "construct bit-identity OK: V, T and M^P match the legacy formulas "
        f"exactly on {len(model._scientists)} agents x 5 tiles x {len(configs)} paths"
    )


def test_analytic_identities():
    """3. Analytic identities of ADR-0006 Module 1."""
    model = _stepped_model()
    agent = model._scientists[0]
    kbar = model.avg_current_agent_knowledge

    # 3a. Cobb-Douglas closed form for interior delta
    for delta in (0.25, 0.5, 0.75):
        model.prestige_weight_in_visibility = delta
        for pos in _candidates(agent):
            v, pi = agent.centroid_visibility(pos)
            t, _, _ = agent.tile_trendiness(pos)
            _, _, d_own, d_own_p = legacy_visibility_used(agent, pos, True, delta)
            want = (model.agent_avg_distance + 1.0) / (
                (d_own + 1.0) ** (1.0 - delta) * (d_own_p + 1.0) ** delta
            )
            assert np.isclose(t, want, rtol=1e-12, atol=0.0), (t, want)
            assert np.isclose(t, v ** (1.0 - delta) * pi ** delta, rtol=1e-12)
    print("analytic T identity OK: T = (dbar+1)/((d_own+1)^(1-d) (d_own,P+1)^d)")

    # 3b. beta = 1 is pure M^I, beta = 0 pure T
    model.prestige_weight_in_visibility = 0.5
    mi = agent.perceived_intrinsic_merit(agent.pos, True)
    t, _, _ = agent.tile_trendiness(agent.pos)
    agent.curiosity = np.float64(1.0)
    merit, _ = agent.perceived_tile_merit(agent.pos, mi)
    assert merit == mi / kbar, (merit, mi / kbar)
    agent.curiosity = np.float64(0.0)
    merit0, _ = agent.perceived_tile_merit(agent.pos, mi)
    assert merit0 == t, (merit0, t)
    print("analytic beta endpoints OK: beta=1 pure M^I, beta=0 pure T (exact)")

    # 3c. P_bar = 0 fallback: Pi == V exactly, T == V at the endpoints.
    zero_model = MyModel(**dict(BASE_PARAMS, step_limit=0))
    zero_model.run_mode_for_bulk()
    assert all(
        a.prestige_vanishing == 0.0 for a in zero_model._scientists
    ), "fresh model must carry zero prestige stocks"
    z_agent = zero_model._scientists[0]
    for w in (0.0, 0.5, 1.0):
        zero_model.prestige_weight_in_visibility = w
        for pos in _candidates(z_agent):
            v, pi = zero_model._scientists[0].centroid_visibility(pos)
            t, _, _ = z_agent.tile_trendiness(pos)
            assert pi == v, (pi, v)
            if w in (0.0, 1.0):
                assert t == v, (t, v)  # endpoint special-case is exact
            else:
                assert np.isclose(t, v, rtol=1e-12, atol=0.0), (t, v)
    print("P_bar=0 fallback OK: Pi == V exactly, T == V (exact at endpoints)")

    # 3d. scale invariance in k_bar: M^P argmax and merit ratios are
    # invariant under a uniform rescaling of the knowledge stock.
    model.prestige_weight_in_visibility = 0.5
    agent.curiosity = np.float64(0.4)
    tiles = _candidates(agent)
    mis = [agent.perceived_intrinsic_merit(p, True) for p in tiles]
    merits = [agent.perceived_tile_merit(p, mi)[0] for p, mi in zip(tiles, mis)]
    model.grid.properties["knowledge"].data *= 7.3
    model.avg_current_agent_knowledge = (
        model.avg_current_agent_knowledge * np.float64(7.3)
    )
    mis2 = [agent.perceived_intrinsic_merit(p, True) for p in tiles]
    merits2 = [agent.perceived_tile_merit(p, mi)[0] for p, mi in zip(tiles, mis2)]
    assert int(np.argmax(merits)) == int(np.argmax(merits2)), "k-scaled argmax moved"
    for a_, b_ in zip(merits, merits2):
        assert np.isclose(a_ / b_, merits[0] / merits2[0], rtol=1e-9), (a_, b_)
    # restore k_bar consistency for the next check (T is knowledge-free)
    model.avg_current_agent_knowledge = (
        model.avg_current_agent_knowledge / np.float64(7.3)
    )
    model.grid.properties["knowledge"].data /= 7.3

    # 3e. scale invariance in d_bar_global + 1: the normalizer shifts all
    # five candidates by the same factor, so M^P comparisons are unchanged.
    mis = [agent.perceived_intrinsic_merit(p, True) for p in tiles]
    merits = [agent.perceived_tile_merit(p, mi)[0] for p, mi in zip(tiles, mis)]
    dbar_old = model.agent_avg_distance
    model.agent_avg_distance = dbar_old * np.float64(3.0) + np.float64(2.0)
    merits2 = [agent.perceived_tile_merit(p, mi)[0] for p, mi in zip(tiles, mis)]
    assert int(np.argmax(merits)) == int(np.argmax(merits2)), "dbar-scaled argmax moved"
    for a_, b_ in zip(merits, merits2):
        assert np.isclose(a_ / b_, merits[0] / merits2[0], rtol=1e-9), (a_, b_)
    model.agent_avg_distance = dbar_old
    print("scale invariance OK: k_bar and d_bar_global+1 cancel out of M^P comparisons")

    # 3f. non-negativity clamp on M^I_hat for epsilon_a >= 1 (the
    # scripts/typology regime: crowding-amplified noise). With epsilon = 3
    # the raw factor 1 + eps*noise is negative for noise < -1/3, so the
    # clamp must bind (exact 0.0) without ever returning a negative value.
    agent.epsilon = np.float64(3.0)
    samples = [
        agent.perceived_intrinsic_merit(pos, False)
        for _ in range(150)
        for pos in _candidates(agent)[1:]
    ]
    assert all(s >= 0.0 for s in samples), "clamp returned a negative M^I_hat"
    assert any(s == 0.0 for s in samples), "clamp never bound at epsilon=3"
    assert any(s > 0.0 for s in samples), "every draw was clamped (rng dead?)"
    # the exact own-tile read stays unclamped-but-exact
    assert agent.perceived_intrinsic_merit(agent.pos, True) == model.compute_knowledge(
        agent.pos
    )
    print(
        f"clamp OK: {len(samples)} draws at eps=3, "
        f"{sum(s == 0.0 for s in samples)} clamped to 0, all >= 0"
    )


def test_use_distance_guard():
    """4. use_distance=False keeps the legacy fallback outside M^P."""
    model = _stepped_model(use_distance=False)
    agent = model._scientists[0]
    pos = agent.pos
    mi = model.compute_knowledge(pos)
    reward, vis = agent.compute_all_rewards(pos, mi)
    assert vis == 0.0
    assert reward == agent.curiosity * mi / model.avg_current_agent_knowledge
    print("use_distance=False guard OK: legacy fallback, V := 0")


def main():
    test_smoke_bit_identity()
    test_construct_bit_identity()
    test_analytic_identities()
    test_use_distance_guard()
    print("ALL PERCEIVED-MERIT TESTS PASSED")


if __name__ == "__main__":
    main()
