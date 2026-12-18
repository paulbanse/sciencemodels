---
title: "ADR-0010 - The perceived credit compares researchers on log z-scores (provisional; Jakob to recheck)"
author: "Paul Banse (ruling), Jakob Kapeller (approval)"
date: "2026-12-18"
tags: [adr, credit, normalisation, z-score, fitness, m1, m2, adr-0006, adr-0007, adr-0009, provisional]
project: "sciencemodels"
---

- **Status:** accepted, **provisional**. Paul ruled it on 2026-12-18, with
  Jakob's approval as Paul reported it ("the z-scoring can be adopted for
  the moment"). Under `ADR-0004` a ruling by either Admiral binds.
- **Reminder for Jakob: please recheck the z-scoring.** Jakob has already
  approved it, so the recheck confirms or revises; it does not hold the
  decision up. The points to look at are in "For the recheck" below.
- **Date:** 2026-12-18
- **Supersedes:** for every new run, the normalisation of the two credit
  inputs:
  - `ADR-0007` §A.2: $\tilde{v}_a = v_a / \bar{v}$ and
    $\tilde{V}_a = V_a / \bar{V}$;
  - `ADR-0006` Module 2: the scale normalisation $v_a / \bar{v}$ of the
    perceived flow, and with it the raw visibility next to it.

  The two credit formulas themselves are unchanged (peer view, planner view,
  Flow-First accumulation). Results produced under the earlier
  normalisation stay valid as the records of the runs made under it
  (`CONT10`, `CONT11`).
- **Related:**
  - `AdmiralsLog/decisions/accepted/ADR-0004-two-admirals-co-command.md`
  - `AdmiralsLog/decisions/accepted/ADR-0006-main-construct-definitions.md`
    (Module 2)
  - `AdmiralsLog/decisions/ADR-0007-downstream-constructs.md` (§A.2,
    Module B)
  - `AdmiralsLog/decisions/accepted/ADR-0009-m1-follows-evolutionary-standard.md`
  - `AdmiralsLog/proposals/P-0014-synchronize-reference-flow-and-equal-split.md`
    (folded into `ADR-0007` §A.2)
  - `AdmiralsLog/contributions/CONT12-key-figures-under-zscored-credit.md`
  - `AdmiralsLog/logs/2026-12.md`, 2026-12-18, fifth to eighth entries
- **Spawned:**
  - `AdmiralsLog/contributions/CONT13-key-figures-under-adr0010.md`
  - `AdmiralsLog/proposals/P-0016-making-delta-matter.md` §4 (recomputed)
  - `scripts/adr0009_m1/run_zscore_suite.py` (`ZModel`),
    `scripts/adr0009_m1/standard.py` (`CREDIT_NORM`)
  - the core port (2026-12-18, eighth log entry): `sciencemodels/model.py`
    (`credit_inputs`, `log_zscore`, `_credit_perceived_cohort`),
    `sciencemodels/agents.py` (`credit_harvest`, `credit_perceived`),
    `tests/test_prestige_generation.py` check 7

## Context

Every perceived credit combines a researcher's step output $v_a$ and
visibility $V_a$, each compared with the cohort at that step. Before this
ADR the comparison was a ratio to the cohort mean (`ADR-0007` §A.2).

On 2026-12-18 (log, first to sixth entries) the two ratios turned out to
spread very differently. In the `M1` standard with refill, generations
1–3:

| | Output $\tilde{v}$ | Visibility $\tilde{V}$ |
| --- | --- | --- |
| Log-SD across researchers | 0.42 | 0.21 |
| Correlation with the researcher's curiosity | $+0.28$ | $-0.54$ |

Output varies twice as much; visibility tracks curiosity twice as
closely. The two cancel, so a judge of average curiosity is about neutral
(neutral judge $c^* = 0.51$), and the `M1` population keeps its curiosity
under refill (`CONT11`). The balance between the two inputs therefore came
from their units, not from a modelling choice.

Log z-scores give both inputs the same spread, so only the link to
curiosity remains. Paul asked for them as a variant (`CONT12`, 2026-12-18);
the same day he adopted them, with Jakob's approval.

## Decision

1. **The inputs.** At each step, across the researchers present (Phase 2,
   contemporaneous means as in `P-0014`):

   $$\tilde{v}_a = \exp\!\Big(\frac{\ln v_a - \overline{\ln v}}{\mathrm{sd}(\ln v)}\Big), \qquad \tilde{V}_a = \exp\!\Big(\frac{\ln V_a - \overline{\ln V}}{\mathrm{sd}(\ln V)}\Big).$$

   Both inputs have geometric mean 1 and log-SD 1. These are pure z-scores;
   the equal-range scaling tested on 2026-12-18 (fifth entry) is not
   adopted.
2. **Everything that reads the inputs takes the new ones:**
   - the peer view
     $r_a = \frac{1}{N-1}\sum_{e \ne a} \tilde{v}_a^{\,c_e} \tilde{V}_a^{\,1-c_e}$,
     which is `M1`'s fitness (`ADR-0009` item 2) and the perceived stocks
     `prestige_visibility` and `prestige_visibility_vanishing` in every
     tier;
   - the planner view $r_a = \tilde{v}_a^{\,1-\omega} \tilde{V}_a^{\,\omega}$;
   - `M2`'s dyadic score, through the perceived stock it reads (`ADR-0007`
     Module B).
3. **Zeros.** A zero input stays zero ($0^c = 0$ for $c > 0$), and the log
   statistics are taken over the positive entries. If no entry is
   positive, every input is 0; if all positive entries are equal, they are
   all 1. No zero input occurred in the 3,913 runs made with it so far
   (`CONT12`, `P-0016` §4).
4. **Unchanged:**
   - the objective stocks (`prestige`, `prestige_vanishing`);
   - movement (`ADR-0006` Module 1, including the prestige weight
     $\delta$);
   - every `M0` run, whose dynamics never read the perceived credit;
   - the lottery arms, which never read fitness.
5. **Implementation.**
   - `ZModel` (`scripts/adr0009_m1/run_zscore_suite.py`) is the
     `ADR-0007` driver with the new inputs. New `M1` and `M2` runs go
     through `run_zscore_suite.run_task`.
   - `standard.CREDIT_NORM = "logz1"` records the standard.
   - `scripts/adr0009_m1/run_m1_suite.py` stays the `CONT11` runner under
     the earlier normalisation.
   - **The core** (`sciencemodels/`). *Updated 2026-12-18 (eighth log
     entry), at Paul's go-ahead: ported.* Until then the core ran
     `ADR-0006` Module 2, with the earlier normalisation and the one-agent
     lag that `P-0014` removes. It now implements this ADR as its default,
     `MyModel(credit_inputs="logz1")`:
     - the step credits the objective stocks as before;
     - `MyModel._credit_perceived_cohort` credits the two perceived stocks
       once per step for the whole cohort, after the equal-split pooling
       and before entry, retirement and the dyadic scores (the timing of
       `P-0014`, so the lag is gone);
     - `credit_inputs="lvl"` gives the `ADR-0007` §A.2 ratios, and
       `credit_inputs="adr0006"` keeps the earlier per-agent credit bit for
       bit, to reproduce core runs made before the port;
     - the objective stocks and movement are bit-identical under all three
       values (`tests/test_prestige_generation.py` check 7).

     `ZModel` is untouched and stays the engine of the `M1` and `M2`
     suite; `standard.check_worker_pins` asserts that the core's default
     equals `CREDIT_NORM`.

## Consequences

- **`M1` loses curiosity even with refill** (`CONT12`, `CONT13`):
  - the neutral judge moves from $c^* = 0.51$ to $0.66$;
  - mean curiosity at step 400 is 0.360 instead of 0.517;
  - the peer view at step 800 ends at 0.290 / 0.178 (`mgstd5` /
    `noisypr5`) instead of 0.469 / 0.431.
- **Paper 2.** The ordering of the evaluators holds:
  - the planner's tipping point $\omega^*$ falls from 0.52–0.55 to
    0.37–0.39;
  - the extremes move apart ($\omega = 0$: 0.76, $\omega = 1$: 0.09);
  - after the paradigm shock, pure visibility finds the new peak 7–10×
    later than output-only selection, against 3.4–3.6× before.
- **No change beyond noise:** Fig. 1b ($\delta$) and Fig. 2 (ideal-merit
  loss). Under the canonical trendiness, $\delta$ stays nearly inert with
  the z-scored credit as well (`P-0016` §4).
- **Refill.** The refill-off arms are not rerun (Paul, 2026-12-18); the
  figures under this ADR use `random_cells` only.
- **Core runs** (added 2026-12-18, eighth log entry). Since the core port,
  core runs that read a perceived stock also run under this ADR: entry or
  supervisor weights on `prestige_visibility` or
  `prestige_visibility_vanishing`, and the core's dyadic layer, whose
  default `dyadic_visibility_stock` is `prestige_visibility`. To reproduce
  such a run made before the port, pass `credit_inputs="adr0006"`.

## For the recheck (Jakob)

- **Balance and strength are mixed.**
  - Pure z-scores equalise the two inputs and also make selection about
    three times stronger (log-SD 1 instead of 0.2–0.4).
  - In the `N = 50` test of 2026-12-18 (fifth entry), equal-range z-scores
    without the strength change ended generation 10 at 0.28 with refill,
    against 0.23 for pure z-scores and 0.44 under the earlier
    normalisation. Most of the drop comes from the balance.
- **The neutral points are first-order.** They are computed in logs on the
  earlier normalisation's populations. The measured $\omega^*$ (0.37–0.39)
  matches the predicted 0.34 only roughly.
- **Zeros** (item 3) are a convention; none has occurred.
- **The core port** (item 5) was done on 2026-12-18 (eighth log entry).
  The earlier per-agent credit stays available as
  `credit_inputs="adr0006"`.

## Alternatives

- **Keep the ratios** ($v / \bar{v}$, $V / \bar{V}$). This keeps `CONT11`
  as the reference. The balance between the inputs then stays an accident
  of their units.
- **Equal-range z-scores.** Both inputs get one common log-SD, their
  average. This equalises the balance without strengthening selection.
  Tested at `N = 50` only (2026-12-18, fifth entry); not run on the key
  figures.
- **A new branch** for the z-scoring. Paul offered this before Jakob's
  approval; it was not needed once both agreed.
