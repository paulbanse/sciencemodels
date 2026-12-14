---
title: "BUG-0007 - Stale typology gate: source canary count and ADR-0003 clock copy drift"
author: "Coordination Session"
date: "2026-12-14"
tags: [bug, typology, canary, adr-0003, clock, drift, p-0009]
project: "sciencemodels"
---

- **Status:** resolved (2026-12-14: subclass re-derived driver-side, all typology gates green on the current core; pinned the same day during the ADR-0006 Module 1 review)
- **Date:** 2026-12-14
- **Related:** `scripts/typology/typology_layers.py:91-213, 254-490` (lines as of the fix; pinned against `:65-103, 172-233` of the pre-fix file), `scripts/typology/run_typology_v1.py:186`, `sciencemodels/model.py`, `sciencemodels/agents.py`, `AdmiralsLog/proposals/executed/P-0005-typology-distraction-destruction-counterforce.md`, `AdmiralsLog/decisions/accepted/ADR-0003-time-scale-anchoring.md`, `output/reports/typology_v1.md`
- **Spawned:** -

## Symptom

`scripts/typology/typology_layers.py::source_canary()` raises before any run
of `scripts/typology/run_typology_v1.py`:

```
AssertionError: Scientist construction sites changed - re-derive the subclass
```

The stored `output/reports/typology_v1.md` results are unaffected (produced
2026-11-15 against the then-current core), but the round cannot be re-run
through its own gates today.

## Cause

Two independent drifts of the driver-side copy against the evolving core
(the typology round pinned the parent source on 2026-11-15; the core moved on):

1. **Construction-site count.** `source_canary()` asserts
   `model_src.count("a = Scientist(self, w, self.epsilon)") == 2`
   (founders + newcomers). P-0009 added a third construction site,
   `MyModel._spawn_one_from_roulette` (one-for-one replacement under the
   `age_hazard_*` exit modes), so the count is 3 at HEAD (`d320457`,
   verified via `git show HEAD:sciencemodels/model.py`). Pre-existing; not
   introduced by the ADR-0006 Module 1 pass.
2. **Clock copy drift.** `TypologyScientist.step` (a "verbatim copy" of
   `Scientist.step` with one noise change) still carries the pre-ADR-0003
   `self.age += 1`, while the parent advances `AGE_INCREMENT_PER_STEP = 0.5`.
   The copy's `identity_proof` gate (`compare_rows` over every report key,
   including `mean_age`) would therefore fail at `gamma = kappa = 0` even
   after (1) is repaired.
3. **Founder-age copy drift (found during the fix).** The
   `TypologyModel._init_agents` copy still drew raw integer ages
   `rng.choice(np.arange(23, 50))`; the parent now maps that draw onto the
   ADR-0003 25-65 window (`exit_mode="none"`) or draws ADR-0003 ages
   directly (the other exit modes). The copied `__generate_new_agents` also
   lacked the P-0009 turnover branch. The marker-only canary could not see
   either: every marker line was still present.

With the canary bypassed, `identity_proof` at HEAD reports only
age-derived keys as different (`mean_age`, `mean_tenure`, `gap_recent`);
every dynamics key was already identical.

## Notes from the ADR-0006 Module 1 pass (2026-12-14)

- The agents-side markers (`AGENTS_MARKERS`, the unique
  `self.epsilon * noise` site) still resolve after the Module 1
  decomposition: the single epsilon site moved into
  `Scientist.perceived_intrinsic_merit` but keeps the canaried expression
  verbatim, so the guard semantics ("epsilon enters the dynamics at exactly
  one site in agents.py") hold unchanged.
- `TypologyScientist.step` keeps calling `compute_all_rewards(pos, novelty)`,
  which survives as the thin compatibility wrapper, so the subclass's
  dynamics (including its documented unclamped NaN regime at
  `epsilon_eff >= 1`, `typology_v1.md` D5) are unchanged. Aligning that copy
  with the canonical clamped `perceived_intrinsic_merit` of ADR-0006 would
  move results in crowded regimes and is a ruling for a later module, not a
  silent fix.

## Fix

The pass was proposed as: re-derive `scripts/typology/typology_layers.py`,
update the construction-site check, align the step copy with the ADR-0003
clock, re-run `identity_proof` + `binding_probe`. It was carried out on
2026-12-14, with the copy surface reduced where the ADR-0006 Module 1
decomposition allowed it. No file under `sciencemodels/` was edited.

1. **No step copy.** `TypologyScientist.step` is removed. The subclass now
   overrides only the candidate branch of
   `Scientist.perceived_intrinsic_merit`, which Module 1 made the single
   epsilon site; the parent step routes all four candidate reads through it.
   The clock, accrual and movement rule are therefore the parent's own, so
   the clock cannot drift again. The dead `post_tile` branches go with the
   copy; Module 2 had already removed that mode from the core.
2. **Unclamped percept kept.** The override reproduces the commissioned
   product `k * (1 + eps_eff * noise)` without the parent's `max(0, .)`
   clamp, so the documented NaN regime at `eps_eff >= 1` (`typology_v1`
   D5) is unchanged. Adopting the clamp remains a ruling, as the notes
   above say.
3. **All three construction sites copied.**
   - `_init_agents` is re-copied with the ADR-0003 founder ages.
   - `_MyModel__generate_new_agents` is re-copied with the P-0009 turnover
     branch.
   - `_spawn_one_from_roulette` is newly overridden.

   Replacement newcomers of the age-hazard modes are `TypologyScientist`s
   and carry the supervisor stamp like scheduled newborns. Without this they
   would have been plain `Scientist`s outside both channels. This is a
   disclosed pin; it is inert in `typology_v1`, which runs
   `exit_mode="none"`.
4. **Structural canary.** `source_canary` keeps the markers and the
   unique-epsilon check, and adds three structural checks:
   - every `Scientist(...)` call in `model.py` must sit in one of the three
     copied methods;
   - each copied method must equal its parent once the declared edits are
     undone (class swap, `typology_prestige_sup` stamp);
   - the parent perception hook must equal the pinned `PARENT_PERCEPT_SRC`.

   The comparisons are on ASTs, so comment, docstring and line edits pass,
   while any code change fails loudly and names the method to re-derive.
5. **Gate hardening.** `compare_rows` let a NaN on one side pass silently
   (`abs(nan) > worst` is false). NaN now matches only NaN.
   `identity_proof` gains an optional `exit_modes` argument. Its default
   keeps the round's config and cost.
6. **Runner.** `agent_finals` wrote `age=int(a.age)`, which would truncate
   the half-year ages. It now writes `float(a.age)`. No analysis reads that
   column.

## Resolution

Verified first-hand on 2026-12-14 (mesa 3.1.4, numpy 2.5.1, this host). The
gate functions were called directly from a scratch driver.
`run_typology_v1.py --gates-only` was not used: it would overwrite the
stored `data/typology_v1/gates.txt` and `canary_smoke.txt`.

- **Gate 1:** `tests/test_smoke.py` reports `ALL SMOKE TESTS PASSED`
  (exit 0).
- **Gate 2:** `source_canary` PASS. The check was also run against the
  pre-fix copies: it rejects the pre-fix `_init_agents` and
  `__generate_new_agents`, which the old canary accepted. A comment or
  docstring-only edit of a parent method passes, as intended.
- **Gate 3:** `identity_proof(BASE_PARAMS)` PASS: 10 comparisons
  (5 seeds x g in {0.0, 0.1}), `max_abs_diff = 0.0` on every report key
  and driver extra. Run over all four exit modes (`none`, `fixed_span`,
  `age_hazard_sync`, `age_hazard_staggered`) it also PASSes: 40
  comparisons, `max_abs_diff = 0.0`.
- **Gate 4:** `binding_probe` PASS. Gamma binds at both entry levels
  (wedge deltas -0.030075, +0.122155 at g = 0.0; -0.335118, +0.006045 at
  g = 0.1). Kappa is bit-identical at g = 0.0 and binds at g = 0.1
  (-0.000039, +0.004464).
- **Replacement wiring:** under both age-hazard modes at g = 0.0, after 200
  steps 20 of 20 agents are replacements. All are `TypologyScientist`s, all
  carry `typology_prestige_sup`, and kappa now binds through them.
- **Channel arithmetic unchanged:** the fixed and pre-fix subclasses were
  run on the current core, paired, at all four (gamma, kappa) corners x
  g in {0.0, 0.1} x 2 seeds. Every non-age report key is bit-identical
  (`max diff = 0.0`, no mismatches). Only `mean_age` and `mean_tenure`
  move, plus `gap_recent` at g = 0.1: these are the intended ADR-0003
  clock and founder-age corrections.

The stored `typology_v1` outputs stand as produced on 2026-11-15. A
re-measure on the current core is now possible through the round's own
gates; whether to run one is the owner's call. It is not part of this fix.
Two documents still describe the pre-fix file:

- the line anchors to this file in `docs/merit_and_reward_constructs.md`
  (§2.2 and the sources list);
- the file-role line of `scripts/typology/make_doc.py`, which still says
  "step override".

Neither was edited here. The first belongs to the pending re-anchor pass
(log, 2026-12-14 seventh entry). The second describes the v1 round as
produced.
