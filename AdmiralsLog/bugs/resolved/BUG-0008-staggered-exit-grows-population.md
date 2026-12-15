---
title: "BUG-0008 - age_hazard_staggered with g > 0 grows the population instead of holding N constant"
author: "Paul Banse"
date: "2026-12-15"
tags: [bug, turnover, exit-mode, age-hazard, adr-0003, p-0006, p-0009, m1]
project: "sciencemodels"
---

- **Status:** resolved (2026-12-15: the core refuses the age-hazard modes
  with $g > 0$, so every run it accepts holds $N$ constant; pinned the same
  day)
- **Date:** 2026-12-15
- **Related:**
  - `sciencemodels/model.py:230-249` (guard in `MyModel.__init__`),
    `:659-672` (age-hazard branch of `__generate_new_agents`), `:583`
    (`_spawn_one_from_roulette`); lines as of the fix
  - `tests/test_smoke.py:582-607` (`ADR-0003` turnover canary)
  - `scripts/adr0007_recalc/recalc_model.py:454-485` (`_reproduce_and_retire`,
    same logic)
  - `AdmiralsLog/decisions/accepted/ADR-0003-time-scale-anchoring.md` (item 2)
  - `AdmiralsLog/decisions/accepted/ADR-0009-m1-follows-evolutionary-standard.md`
    (item 4; the closing ADR)
  - `AdmiralsLog/proposals/executed/P-0006-demographic-turnover-steady-state.md`,
    `AdmiralsLog/proposals/executed/P-0009-core-turnover-and-steady-state-interventions.md`,
    `output/reports/turnover_v1.md`
  - `AdmiralsLog/contributions/CONT6-canonical-model-specifications-basic-vs-collaborators.md`,
    `AdmiralsLog/contributions/CONT10-updated-key-figures-v2.md`,
    `drafts/paper_sketch_v1.md`
- **Spawned:** none

## Symptom

Under `exit_mode = "age_hazard_staggered"` (and `"age_hazard_sync"`) with an
entry rate $g > 0$, the number of scientists grows linearly instead of
staying at $N$. Measured on the core before the fix (`MyModel`, `mgstd5`,
seed 0, population at steps 100, 200, 300 and 400):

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

## History

The growth was the original design, not a slip. `turnover_v1` (`P-0006`)
introduced `age_hazard` as a driver-side rule and described it as
"stationary in *tenure* but not in headcount: retirement is offset
one-for-one, so the population tracks the benchmark exactly"
(`output/reports/turnover_v1.md`, exit-rule table). `P-0009` promoted the
rule into the core and framed it as a "stationary multi-generational
community". Later tier tables read "stationary" as $N \equiv 20$.

## Impact

Corrected on 2026-12-15 after the first version of this record. That version
also listed `ADR-0003` item 2, which names `age_hazard_staggered` beside
`fixed_span` without stating its headcount. It did not mention the records
that report the growth.

- Records that call the age-hazard modes stationary in headcount: the tier
  tables of `CONT6` §3.2 and of `drafts/paper_sketch_v1.md` §2.2 ("$N \equiv
  20$ stationary" for `fixed_span` / `age_hazard`).
- Records that report the growth: `output/reports/turnover_v1.md`, and
  `drafts/paper_sketch_v1.md` §4.3 with Figs. 11–12 ("growing
  ($46/71/121$)", "a regime comparison, not same-$N$"). `CONT10` reports
  `M1_staggered` without its population.
- Stored results with a growing population: every `M1_staggered` run that
  used $g > 0$. That covers `adr0003_remeasure` ($g = 0.25$),
  `adr0003_gaps`, `turnover_v1` and `turnover_v2` (driver-side rule,
  $g = 0.05$–$0.20$), and `CONT10` ($g = 0.25$ at $N = 20$, $g = 0.625$ at
  $N = 50$).
- Comparisons of staggered against `fixed_span` therefore mix the
  retirement rule with population size. In `CONT10` at $N = 50$ under
  `random_cells`, `M1_staggered` harvests 5.818 against 2.043 for
  `M1_fixed` at $\xi = 0.1$. A larger population is a plausible part of
  that gap; not separated.

## Fix

Ruled by Paul on 2026-12-15 ("try to resolve bug 8"), after his
fixed-population ruling for `M1` (`ADR-0009` item 4).

1. `sciencemodels/model.py`, `MyModel.__init__`: a `ValueError` when
   `exit_mode` is `age_hazard_sync` or `age_hazard_staggered` and
   `agent_generation_time > 0`. The message names this bug and points to
   `fixed_span` for a directly set entry rate. In the age-hazard modes entry
   is the one-for-one replacement at the tenure cap. The population
   therefore holds at $N$, and newcomers arrive at $N / \tau_{\max}$ per
   step on average.
2. The age-hazard branch of `__generate_new_agents` gains a comment only.
   No line that runs in the simulation changed.
3. `tests/test_smoke.py`, `ADR-0003` turnover canary: both age-hazard modes
   run at $g = 0$, and the canary asserts $N = 20$ exactly and at least one
   replaced founder. The two refused combinations join the invalid-knob list.

Why the combination is refused, rather than the hazard modes silently
dropping the scheduled arrivals:

- every configuration the core still accepts runs exactly as before, so no
  stored result changes meaning;
- a script that passes $g > 0$ would otherwise run with a different
  population from its stored results without saying so; now it stops and
  names this bug;
- `ADR0007Model` (`scripts/adr0007_recalc/`) keeps its own copy of the
  turnover step but inherits the guard through `super().__init__`, so the
  core and that driver cannot disagree.

## Resolution

Verified first-hand on 2026-12-15 (mesa 3.1.4, numpy 2.5.1, this host).

- **Before/after fingerprints.** A scratch driver ran `MyModel` (`mgstd5`,
  seeds 0–2, up to 400 steps) once on the core before the fix and once after
  it. Each fingerprint covers the knowledge grid, every scientist's
  position, curiosity, age, `prestige_vanishing` and `ideal_merit_cum`, and
  the population at every step.
  - 21 accepted runs are bit-identical: `none` and `fixed_span` at
    $g = 0.25$ ($N = 20$), `fixed_span` at $g = 0.625$ ($N = 50$, uniform
    curiosity draws), and both age-hazard modes at $g = 0$ ($N = 20$ and
    50).
  - The 6 age-hazard runs at $g = 0.25$ grew to 121 before the fix and are
    now refused.
- **Constant $N$ at $g = 0$.** Both age-hazard modes hold $N$ at every step
  (20 and 50), with 100 and 250 arrivals in 400 steps: 0.25 and 0.625 per
  step, which is $N / \tau_{\max}$.
- **`tests/test_smoke.py`:** `ALL SMOKE TESTS PASSED` (10 s).
- **`scripts/typology/typology_layers.py::source_canary()`:** PASS. It was
  called directly, so no stored gate file was rewritten. It compares ASTs,
  so the comment edit in `__generate_new_agents` does not trip it.
- **`ADR0007Model`** through `scripts/adr0007_recalc/run_recalc_all._run_one`:
  - refused for `age_hazard_staggered` and `age_hazard_sync` at
    $g = 0.625$;
  - runs for `age_hazard_staggered` at $g = 0$ and for `fixed_span` at
    $g = 0.625$.

## Consequences

- **Scripts that now stop with the `ValueError`.** These build an age-hazard
  model with $g > 0$ through the core constructor:
  - the `M1_staggered` arm of `scripts/adr0007_recalc/run_recalc_all.py`
    (`CONT10`);
  - the staggered cells of `scripts/adr0003_remeasure/run_adr0003_wave.py`
    and `scripts/adr0003_gaps/run_adr0003_gaps.py`, which uses the same
    `params_for`.

  Their stored outputs are unchanged. They reproduce on commit `9f3ad67` or
  earlier.
- **Not reached by the guard.** `scripts/turnover/run_turnover_v1.py` and
  `run_turnover_v2.py` apply their own driver-side rule. Rerun as they are,
  they still grow, by their documented design.
- **To run an age-hazard arm now,** pass $g = 0$; entry is then
  $N / \tau_{\max}$. A different renewal speed needs a different `tau_max`,
  which is also the career length. `fixed_span` sets the entry rate
  directly, and it is the `M1` rule under `ADR-0009`.
- **Not edited** (`ADR-0004`): the tier tables of `CONT6` and
  `drafts/paper_sketch_v1.md`, and the `CONT10` text and figures. These are
  flagged for joint review, together with the comparisons listed under
  Impact.
