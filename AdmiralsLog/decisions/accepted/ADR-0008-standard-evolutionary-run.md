---
title: "ADR-0008 - Standard simulation procedure for the evolutionary selection line (N = 50, random_cells refill, mutation SD 0.1, U(0, 1) founders)"
author: "Paul Banse"
date: "2026-12-14"
tags: [adr, evolution, selection, standard-procedure, refill, population-size, mutation, cont8]
project: "sciencemodels"
---

- **Status:** accepted (ruled by Paul, 2026-12-14). Under `ADR-0004` a ruling
  by either Admiral binds. Where it departs from Jakob's line (see
  Consequences), the departure is flagged for joint review, not resolved
  silently.
- **Date:** 2026-12-14
- **Supersedes:** for new evolutionary runs, the two earlier protocols:
  - `darwinian_curiosity`: $N = 20$, mutation SD 0.02 and 0.05, no refill;
  - `evolution_v1`/`v2` and the LaTeX article: $N = 50$, mutation SD 0.1,
    Gaussian refill $\sigma = 5$, 500 steps.

  Both stay valid as the records of the runs made under them.
- **Related:** `IDEA.md`,
  `AdmiralsLog/decisions/accepted/ADR-0003-time-scale-anchoring.md`,
  `AdmiralsLog/decisions/accepted/ADR-0004-two-admirals-co-command.md`,
  `AdmiralsLog/decisions/accepted/ADR-0005-canonical-refill-modes.md`,
  `AdmiralsLog/decisions/accepted/ADR-0006-main-construct-definitions.md`,
  `AdmiralsLog/contributions/CONT8-article-story.md`,
  `AdmiralsLog/contributions/CONT9-refill-screen-and-standard-procedure.md`,
  `AdmiralsLog/proposals/P-0012-evolutionary-curiosity-selection.md`,
  `AdmiralsLog/proposals/P-0013-adr0007-downstream-constructs.md` (Module A,
  items A4 and A5), `AdmiralsLog/proposals/P-0015-evolution-extensions.md`,
  `output/reports/refill_screen_v1.md`,
  `docs/adr0005_refill_modes_by_landscape.md`
- **Spawned:** `BASELINE` and `baseline_params()` in
  `scripts/evolution/evolution_model.py` (2026-12-14)

> **Flag: `prestige_visibility` has changed definition.** The grounds below
> (`CONT9`, `refill_screen_v1`) come from runs that selected on
> `prestige_visibility` before `ADR-0006` Module 2 renormalised it. The
> change measurably moves that arm (Consequences). The standard procedure
> does not depend on the stock, but its grounds need the rerun named
> below.

*Numbering.* `ADR-0006` and `P-0013` name `ADR-0007` as the future ADR on
downstream constructs, so that id stays reserved for it.

## Context

Until 2026-12-14 the evolutionary curiosity loop (`IE-0008`, `CONT8`) ran
under two implementations with different settings:

| | Jakob's `darwinian_curiosity` | Paul's `evolution` |
| --- | --- | --- |
| $N$ | 20 | 50 |
| Mutation SD | 0.02 and 0.05 | 0.1 |
| Founders | $U(0, 1)$ | $U(0, 1)$, plus founder ranges |
| Refill | none (one shock in v2) | Gaussian $\sigma = 5$, later the new-peak refill |

The code was shown to be one model; only the settings differed (log,
2026-12-14, sixth entry; `check_darwinian_fusion.py`). The refill screen
(`CONT9`; 1,000 runs, 5 refill modes x $N \in \{20, 50\}$ x 5 landscapes)
then showed which settings matter for the outcome.

- **$N$ sets the curiosity end point:**
  - $N$ explains 23.8% of the variance of mean curiosity at $t = 800$
    (0.43 at $N = 20$, 0.22 at $N = 50$);
  - refill mode explains 0.5% and landscape 0.8%.
- **Refill sets production:** the harvest per generation is 0.086 without
  refill and 0.171–0.236 with one.
- **At $N = 50$, `random_cells`** depends least on the starting landscape
  (0.255–0.316 per generation). It is also the one refill that moves
  curiosity: +0.07 against the other modes.

On 2026-12-14 Paul fused the two implementations into `scripts/evolution/`
and ruled the standard procedure below.

## Decision

Every new simulation of the evolutionary selection line uses the following
standard procedure. An experiment may depart from it only on purpose, and
must declare each departure.

1. **Engine.** `SelectionModel` in `scripts/evolution/evolution_model.py`
   (heritable curiosity on core `MyModel`). Any added mechanism is a knob
   whose standard level is bit-identical to this ADR.
2. **Population.** $N = 50$, held constant by the `ADR-0003` `fixed_span`
   turnover. The entry rate is $g = N / \tau_{\max} = 50 / 80 = 0.625$
   arrivals per step, one per career slot.
3. **Founders.** Curiosity $c_i(0) \sim U(0, 1)$.
4. **Inheritance.** A newcomer takes its supervisor's curiosity plus
   Gaussian mutation, clipped to the unit interval:
   $c_{\text{new}} = \text{clip}(c_{\text{sup}} + \eta, 0, 1)$, with
   $\eta \sim \mathcal{N}(0, 0.1^2)$.
5. **Refill.** `ADR-0005` mode `random_cells`, with $m = 1$ tile per step:
   - each step's harvest returns to one random tile;
   - the stock stays at its initial total.

   This is the provisional standard: the choice among the `ADR-0005` modes
   is not settled. A later ADR that settles it supersedes this item.
6. **Selection law.**
   - The supervisor is drawn in proportion to the fitness weight. There is
     no curvature ($\alpha = 1$) and no partial lottery.
   - The pure PhD lottery is the `uniform` rule.
   - Damped roulettes, partial lotteries and the other extensions of
     `P-0015` are not part of the standard procedure.
7. **Not part of the paradigm.** Junior perception noise (higher $\epsilon$
   for early-career scientists). It was removed from the code.
8. **The rest of the canon, unchanged** (`ADR-0003`, `ADR-0005`,
   `ADR-0006`):

   | Setting | Value |
   | --- | --- |
   | Grid | $20 \times 20$ torus |
   | Perception noise $\epsilon$ | 0.1 |
   | Harvest $h$ | 0.02 |
   | `knowledge_normalization` | `"share"` |
   | `prestige_accrual` | `"harvested"` |
   | `entry_prestige_stock` | `"prestige"` |
   | Retention $\gamma$ | the canonical vanishing factor (5-year half-life) |
   | Visibility reward | on |
   | Dyadic layer | off |

9. **Chosen by each experiment** (part of its design, not of the standard
   procedure):
   - the supervisor rule and the prestige stock it reads;
   - the landscape;
   - the seeds;
   - the horizon.

## Measurement & Implementation Rules

- **Code.** `BASELINE` and `baseline_params(**overrides)` hold the standard
  procedure. An override of `n_agents` rescales the entry rate unless
  `agent_generation_time` is overridden too. Drivers build their parameters
  from `baseline_params()`, so that any departure shows as an override.
- **Reporting.** A run design or report states "standard procedure
  (`ADR-0008`)" and lists every override.
- **Flow metrics.** The `ADR-0005` measurement rule applies: report flows,
  because `random_cells` keeps the stock constant.

## Consequences

- **`drafts/paper_darwinian_v1`**, the main storyline, uses the superseded
  `darwinian_curiosity` protocol (§2.3: $N = 20$, SD 0.02 and 0.05, no
  refill). Its next version needs, for each section:
  - a rerun at the standard procedure;
  - or an explicit label as a historical result, with its protocol.

  This departs from Jakob's line and is flagged for joint review
  (`ADR-0004`).
- **Correlation analyses.** `random_cells` lowers Corr(prestige, ideal
  merit) in the last generation by 0.19 at $N = 50$ ($p = 10^{-15}$;
  `CONT9` §4). Analyses that rest on that correlation should cross-check
  under a second refill mode.
- **Stored runs that select on `prestige_visibility`** (including
  `refill_screen_v1`) predate the `ADR-0006` Module 2 renormalisation. The
  grounds above therefore rest on the earlier stock. `pvis_renorm_check_v1`
  found robustness, not reversal, but did not cover `random_cells`.
  On Jakob's Part A protocol ($N = 20$, no refill, mutation SD 0.05, the same 20 seeds), the current code reproduces his archived `prestige`, `vis_x_prestige` and `visibility` end points to the third decimal. It moves `prestige_visibility` from 0.462 to 0.469 (`mgstd5`) and from 0.460 to **0.404** (`noisypr5`); the share at or below the cliff falls from 0.262 to 0.182 (`scripts/evolution/check_darwinian_fusion.py`, `data/evolution_fusion_check/summary.json`).
  Confirming the standard cell under the current stock is the first run
  this ADR calls for.

## Enforcement

- New evolutionary drivers start from `baseline_params()`.
- The equivalence checks guard the engine:
  - `scripts/evolution/check_darwinian_fusion.py`;
  - `scripts/evolution/check_adr0005_equivalence.py`.
- A departure from items 1–8 without a declared reason is a finding for
  review.
