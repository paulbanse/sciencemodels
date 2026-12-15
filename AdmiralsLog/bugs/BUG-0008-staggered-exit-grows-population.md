---
title: "BUG-0008 - age_hazard_staggered with g > 0 grows the population instead of holding N constant"
author: "Paul Banse"
date: "2026-12-15"
tags: [bug, turnover, exit-mode, age-hazard, adr-0003, p-0009, m1]
project: "sciencemodels"
---

- **Status:** open (pinned 2026-12-15; no code changed)
- **Date:** 2026-12-15
- **Related:** `sciencemodels/model.py:590-650` (`__generate_new_agents`,
  `_spawn_one_from_roulette`), `scripts/adr0007_recalc/recalc_model.py:454-485`
  (`_reproduce_and_retire`, same logic),
  `AdmiralsLog/decisions/accepted/ADR-0003-time-scale-anchoring.md` (item 2),
  `AdmiralsLog/decisions/accepted/ADR-0009-m1-follows-evolutionary-standard.md`
  (item 4), `AdmiralsLog/proposals/executed/P-0009-core-turnover-and-steady-state-interventions.md`,
  `AdmiralsLog/contributions/CONT6-canonical-model-specifications-basic-vs-collaborators.md`,
  `AdmiralsLog/contributions/CONT10-updated-key-figures-v2.md`,
  `drafts/paper_sketch_v1.md`
- **Spawned:** -

## Symptom

Under `exit_mode = "age_hazard_staggered"` (and `"age_hazard_sync"`) with an
entry rate $g > 0$, the number of scientists grows linearly instead of
staying at $N$. Measured on the current core (`MyModel`, `mgstd5`, seed 0,
population at steps 100, 200, 300 and 400):

| Exit mode | $N$ | $g$ | Population |
| --- | --- | --- | --- |
| `age_hazard_staggered` | 20 | 0.25 | 46, 71, 96, 121 |
| `age_hazard_staggered` | 20 | 0 | 20, 20, 20, 20 |
| `fixed_span` | 20 | 0.25 | 20, 20, 20, 20 |

`ADR0007Model` (the `CONT10` engine) does the same: at $N = 50$,
$g = 0.625$ the population reaches 112, 175, 237 and 300.

## Cause

Each step runs two entry paths:

1. the scheduled arrivals, $\lfloor t g \rfloor - \lfloor (t - 1) g \rfloor$
   newcomers per step;
2. under the age-hazard modes, one replacement for every scientist who
   reaches the tenure cap (`_spawn_one_from_roulette`).

`fixed_span` retires the oldest scientist for each scheduled arrival, so
path 1 is balanced. The age-hazard modes balance only path 2, and the
scheduled arrivals of path 1 accumulate.

## Impact

- The documents describe the age-hazard modes as stationary:
  `CONT6` §3 and `drafts/paper_sketch_v1.md` §2.2 ("$N \equiv 20$
  stationary"), `ADR-0003` item 2.
- Every stored `M1_staggered` result used $g > 0$, so its population grew:
  `adr0003_remeasure` ($g = 0.25$), `adr0003_gaps`, `turnover_v2`
  ($g = 0.10$), and `CONT10` ($g = 0.25$ at $N = 20$, $g = 0.625$ at
  $N = 50$).
- Comparisons of staggered against `fixed_span` therefore mix the
  retirement rule with population size. In `CONT10` at $N = 50$ under
  `random_cells`, `M1_staggered` harvests 5.818 against 2.043 for
  `M1_fixed` at $\xi = 0.1$. A larger population is a plausible part of
  that gap; not separated.

## Disposition

`ADR-0009` item 4 removes `age_hazard_staggered` from the `M1` tier, so new
standard runs are unaffected. Open: whether the core should drop the
scheduled arrivals under the age-hazard modes, or document the growth as
intended. Either is a change to `sciencemodels/` and needs an Admiral's
ruling (`IDEA.md`: code changes ask first).
