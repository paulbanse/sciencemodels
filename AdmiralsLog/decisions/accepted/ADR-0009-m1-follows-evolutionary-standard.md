---
title: "ADR-0009 - Tier M1 follows the evolutionary standard procedure (N = 50, fixed_span, U(0, 1) founders, mutation SD 0.1, peer-view fitness)"
author: "Paul Banse"
date: "2026-12-15"
tags: [adr, tiers, m1, m2, evolution, standard-procedure, terminology, adr-0008]
project: "sciencemodels"
---

- **Status:** accepted (ruled by Paul, 2026-12-15). Under `ADR-0004` a ruling
  by either Admiral binds. Where it departs from standing items on Jakob's
  line (see Consequences), the departure is flagged for joint review, not
  resolved silently.
- **Date:** 2026-12-15
- **Supersedes:** for every new run labelled `M1` or `M2`:
  - the tier specification of `CONT6` §3, `P-0011` and
    `drafts/paper_sketch_v1.md` §2.2 (one curiosity $c = 1 - \xi$ shared by
    founders and newcomers, no inheritance, $N = 20$);
  - `ADR-0003` items 2 and 3 where they define `M1`: `age_hazard_staggered`
    as an `M1` turnover baseline, and $g = 20 / 80 = 0.25$ (the rule
    $g = N / \tau_{\max}$ stays; $N$ becomes 50);
  - the label `M1-Evo` (`CONT8`–`CONT10`): `M1` is now the evolving
    population.

  Results produced under the earlier meaning stay valid as the records of
  the runs made under them.
- **Related:** `IDEA.md`,
  `AdmiralsLog/decisions/accepted/ADR-0003-time-scale-anchoring.md`,
  `AdmiralsLog/decisions/accepted/ADR-0004-two-admirals-co-command.md`,
  `AdmiralsLog/decisions/accepted/ADR-0005-canonical-refill-modes.md`,
  `AdmiralsLog/decisions/ADR-0007-downstream-constructs.md`,
  `AdmiralsLog/decisions/accepted/ADR-0008-standard-evolutionary-run.md`,
  `AdmiralsLog/contributions/CONT6-canonical-model-specifications-basic-vs-collaborators.md`,
  `AdmiralsLog/contributions/CONT10-updated-key-figures-v2.md`,
  `AdmiralsLog/proposals/executed/P-0011-canonical-three-tier-model-specification.md`,
  `AdmiralsLog/proposals/P-0012-evolutionary-curiosity-selection.md`,
  `drafts/paper_sketch_v1.md`
- **Spawned:** `scripts/adr0009_m1/` (`standard.py`, `probe.py`,
  `run_m1_suite.py`, `plot_m1_figures.py`), `data/adr0009_m1_v1/`,
  `AdmiralsLog/contributions/CONT11-key-figures-under-adr0009.md`,
  `AdmiralsLog/bugs/resolved/BUG-0008-staggered-exit-grows-population.md`

## Context

Until 2026-12-15 `M1` meant a cohort with turnover added to the `M0` setup
(`CONT6` §3, `P-0011`, `drafts/paper_sketch_v1.md` §2.2, `CONT10`):

| | `M1` before this ADR | Evolutionary standard (`ADR-0008`) |
| --- | --- | --- |
| $N$ | 20 (`CONT10` also 50) | 50 |
| Entry rate | $g = N / 80$ | $g = N / 80$ |
| Retirement | `fixed_span` or `age_hazard_staggered` | `fixed_span` |
| Founders' curiosity | everyone at $c = 1 - \xi$ | $U(0, 1)$ |
| Newcomers' curiosity | the same $c$ | supervisor's $c$ plus mutation, SD 0.1 |
| Supervisor draw | roulette on `prestige_vanishing` (`ADR-0007` §A.1) | roulette on the experiment's fitness weight |

Two findings of 2026-12-15 (log, first entry) led to this ADR:

- **Nobody decided that `M1` populations share one curiosity.** It is the
  default of the model's curiosity generator since 2025-11-24 (commit
  `aaecf91`): the generator returns the swept value unchanged for founders
  and newcomers alike. The tier definitions never addressed curiosity, so
  `M1` inherited that default.
- **`age_hazard_staggered` does not hold $N$ constant.** With $g > 0$ it adds
  the scheduled arrivals and also replaces every retiree one for one, so
  $N$ grows from 50 to 300 in 400 steps. The tier tables call it stationary
  (`BUG-0008`).

The evolutionary line and `M1` therefore described the same demography with
two specifications, and the same word meant different runs on the two
Admirals' lines.

## Decision

1. **One population standard.** `M1` is the `ADR-0008` standard population
   (items 2–5 and 8 of `ADR-0008`):
   - $N = 50$, held constant by `fixed_span` turnover (each arrival retires
     the oldest scientist);
   - entry rate $g = N / \tau_{\max} = 50 / 80 = 0.625$ arrivals per step;
   - founders' curiosity $c_i(0) \sim U(0, 1)$;
   - a newcomer takes its supervisor's curiosity plus mutation,
     $c_{\text{new}} = \text{clip}(c_{\text{sup}} + \eta, 0, 1)$,
     $\eta \sim \mathcal{N}(0, 0.1^2)$;
   - refill `random_cells`, one tile per step (provisional, as in `ADR-0008`
     item 5).
2. **Supervisor rule.** The supervisor is drawn in proportion to the
   `ADR-0007` §A.2 fitness stock in its canonical reading:
   - endogenous peer view, $\theta_{a'} = c_{a'}$;
   - retention $\gamma = \gamma_{\text{van}} = 0.5^{1/10} \approx 0.933$;
   - this is the mean-$\tilde{V}$-normalised `prestige_visibility_vanishing`
     stock;
   - no curvature ($\alpha = 1$), no lottery (`ADR-0008` item 6).

   Other rules (planner $\omega$, other $\gamma$, lotteries, the
   non-heritable control) are experiment arms that depart on purpose.
3. **`M2` is `M1` plus the dyadic layer** (`ADR-0007` Module B: logit
   utility with weight $\lambda$, move pull 1, `equal_split` credit). Founders,
   inheritance, mutation, turnover and supervisor rule are those of `M1`.
4. **Retirement is `fixed_span`.** `age_hazard_staggered` is no longer an
   `M1` tier: under item 1 it would be `M1` itself. A run that uses it
   declares it as a departure.
5. **`M0` is unchanged:** closed cohort, no entry, no exit. Sweeps over one
   shared $c$ and mixed-cohort comparisons remain `M0` designs.
6. **One meaning of the tier names, on both lines.**
   - From 2026-12-15, `M1` and `M2` in any record, driver, figure or draft,
     by either Admiral or any agent, mean items 1–4.
   - An earlier result is cited with its protocol, for example
     "`M1` (pre-`ADR-0009`: one shared $c$, no inheritance, $N = 20$,
     $g = 0.25$, `prestige_vanishing` roulette)".
   - An agent that reuses settings from a document older than this ADR
     applies this item first.
7. **Engine.** Until `ADR-0007` §A.3 consolidates the engines, `M1` and `M2`
   runs use `ADR0007Model` (`scripts/adr0007_recalc/recalc_model.py`), the
   only engine with the §A.2 operator. This is a declared departure from
   `ADR-0008` item 1 (`SelectionModel`).

## Measurement & Implementation Rules

- **Code.** `scripts/adr0009_m1/standard.py` builds every run:
  - `m1_task()`, `m2_task()` and `m0_task()` return the run settings;
  - the numbers are read from `BASELINE` in
    `scripts/evolution/evolution_model.py`, not copied, so a change of the
    evolutionary standard moves `M1` with it;
  - `check_worker_pins()` asserts that the settings the run worker pins
    itself (grid, $\epsilon$, $h$, $\tau_{\max}$, $\gamma$, refill tiles)
    equal `BASELINE`;
  - `departures(task)` lists the standard settings a run changes; drivers
    store it with each run (`adr0009_departures`).
- **Probe gates** (`scripts/adr0009_m1/probe.py`), run before a suite:
  - $N$ constant;
  - founders spread over $[0, 1]$;
  - arrivals equal to $g$;
  - mutation SD 0.1 on inherited curiosity;
  - no supervisor–child correlation in the non-heritable control.
- **Reporting.** A run design or report says "`M1` (`ADR-0009`)" and lists
  every departure.
- **Flows.** The `ADR-0005` rule applies: under `random_cells` the stock is
  constant, so report flows.
- **Figures.** `M1` and `M2` populations have no curiosity axis. A figure
  that plots `M0` against $\xi = 1 - c$ shows each population as:
  - a band (mean and 95% CI over seeds);
  - a marker at $\xi_{\text{eff}} = 1 - \bar{c}$, with $\bar{c}$ the
    time-mean of the population's mean curiosity.

## Consequences

- **`CONT10`.** Its `M1`, `M1_staggered` and `M2` results (Paper 1 Figs. 1,
  1b, 2, 18) and its Paper 2 runs (mutation SD 0.05) are records under the
  earlier specification. `CONT11` reruns the `CONT10` suite under this ADR
  at $N = 50$.
- **Departures from Jakob's line, flagged for joint review (`ADR-0004`):**
  - `ADR-0007` §A.1 (anchored 2026-12-14) makes `prestige_vanishing` the
    `M1` recruitment stock; item 2 replaces it with the §A.2 peer-view
    stock. §A.1 stays available as an experiment arm.
  - `ADR-0007` §A.3 (open for Paul): this ADR settles its mutation SD
    (0.10) and $N$ (50) for `M1`, `M2` and the §A.2 evolution runs. The
    engine consolidation and the `P-0015` dispositions stay open.
  - `ADR-0003` items 2 and 3 as they define `M1` (see Supersedes).
  - `drafts/paper_sketch_v1.md` (§2.2 tier table, §4) and
    `drafts/paper_darwinian_v1.md` use the earlier `M1`. Their next version
    needs, for each section, either a rerun under this ADR or an explicit
    label as a historical result with its protocol.
- **`age_hazard_staggered`** keeps its growing population in the core model
  (`BUG-0008`). The fix is a code decision on `sciencemodels/` and is not
  made here. *Update 2026-12-15 (log, second entry):* `BUG-0008` is
  resolved. The core now refuses the age-hazard modes with $g > 0$, so they
  hold $N$ constant with entry at $N / \tau_{\max}$. Stored runs keep their
  results.

## Enforcement

- New `M1` and `M2` drivers build their runs with
  `scripts/adr0009_m1/standard.py` and run `check_worker_pins()` and the
  probe gates first.
- A run labelled `M1` or `M2` that departs from items 1–4 without a declared
  reason is a finding for review.
