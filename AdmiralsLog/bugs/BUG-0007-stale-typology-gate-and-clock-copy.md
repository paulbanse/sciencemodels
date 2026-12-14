---
title: "BUG-0007 - Stale typology gate: source canary count and ADR-0003 clock copy drift"
author: "Coordination Session"
date: "2026-12-14"
tags: [bug, typology, canary, adr-0003, clock, drift, p-0009]
project: "sciencemodels"
---

- **Status:** open (pinned 2026-12-14 during the ADR-0006 Module 1 review; not fixed — re-deriving the subclass is a separate decision)
- **Date:** 2026-12-14
- **Related:** `scripts/typology/typology_layers.py:65-103, 172-233`, `sciencemodels/model.py`, `sciencemodels/agents.py`, `AdmiralsLog/proposals/executed/P-0005-typology-distraction-destruction-counterforce.md`, `AdmiralsLog/decisions/accepted/ADR-0003-time-scale-anchoring.md`, `output/reports/typology_v1.md`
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

## Fix (proposed, not applied)

Re-derive `scripts/typology/typology_layers.py` in one dedicated pass:
update the marker count to the three construction sites (or track
`_spawn_one_from_roulette` explicitly), align the step copy with the
ADR-0003 clock, and re-run `identity_proof` + `binding_probe` before any
typology re-measure. Until then the round's stored outputs stand as produced
and the failing gate is the loud signal (the canary's designed behavior).
