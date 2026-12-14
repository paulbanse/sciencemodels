---
title: "CONT9 - Refill screen: refill works, the curiosity end point is set by N; standard simulation procedure (N = 50, random_cells)"
author: "Paul (request and rulings), Claude (synthesis)"
date: "2026-12-14"
tags: [contribution, refill, adr-0005, landscape, curiosity, evolution, standard-procedure, cont8, not-calibrated]
project: "sciencemodels"
---

- **Source:** Paul's request of 2026-12-14: a record on
  `data/refill_screen_v1/figures/screen_overview_all.pdf` that collects the
  conclusions of its sibling figures, and the choice of a standard procedure
  for simulations.
- **Date:** 2026-12-14
- **Related:** `AdmiralsLog/decisions/accepted/ADR-0005-canonical-refill-modes.md`,
  `AdmiralsLog/contributions/CONT8-article-story.md`,
  `AdmiralsLog/proposals/P-0013-adr0007-downstream-constructs.md` (Module A,
  item A4), `output/reports/refill_screen_v1.md`,
  `docs/adr0005_refill_modes_by_landscape.md`,
  `output/reports/pvis_renorm_check_v1.md`,
  `scripts/evolution/run_refill_screen.py`,
  `scripts/evolution/analyse_refill_screen.py`,
  `scripts/evolution/plot_refill_screen.py`
- **Spawned:** `AdmiralsLog/decisions/accepted/ADR-0008-standard-evolutionary-run.md`
  (the binding form of section 3); `BASELINE` in
  `scripts/evolution/evolution_model.py`

> **Flag: `prestige_visibility` has changed definition.** The screen
> behind this record selected on `prestige_visibility` before `ADR-0006`
> Module 2 renormalised it, and the current code no longer reproduces it
> (section 4).

> **Model-internal, not calibrated** (owner ruling, 2026-11-13). Every number
> below is read from `data/refill_screen_v1/analysis/summary_all.json` or
> from the figures it feeds; none is new.

# 1. The figure and the screen behind it

`screen_overview_all.pdf` shows one panel per landscape: one hill
(`gaussstd5`), two hills (`mgstd5`), six hills (`mg6std5`), a noisy hill
(`noisypr5`) and noise (`randominit`). Each panel has two rows:

- top row: mean curiosity at $t = 800$ (10 generations);
- bottom row: knowledge harvested per generation, as a share of the stock.

Each row plots the five `ADR-0005` refill modes, at $N = 20$ (blue) and
$N = 50$ (orange). Each point is the mean of 20 runs, with its spread.

The screen is the evolutionary selection loop (`SelectionModel`).

- Selection draws supervisors in proportion to the cumulative
  `prestige_visibility` stock.
- Curiosity is heritable, with mutation SD 0.1 and $U(0, 1)$ founders.
- `fixed_span` turnover runs on the `ADR-0003` clock, over 800 steps.
- There are 50 cells (5 refills x 2 $N$ x 5 landscapes) of 20 runs each, so
  1000 runs, plus 40 anchor runs at Jakob's Part A baseline.
- Every run checks the stock after every step.

The sibling figures in the same folder cut the same 1000 runs differently:

- `heatmaps_all`: cell means of mean curiosity, harvest per generation and
  explored share;
- `interactions_all`: departures from the additive refill + landscape
  prediction;
- `<refill>_n20_vs_n50_all`, one per refill mode: trajectories and final
  histograms at both sizes.

# 2. Conclusions

## 2.1 Refill works

Every refill mode raises production on every landscape at both sizes.

- Pooled over $N$ and landscapes, the harvest per generation is:
  - 0.086 without refill;
  - 0.171 to 0.236 with a refill.
- At $N = 50$ the gap is about threefold. Without refill a generation
  harvests 0.088 to 0.100; with `random_cells` it harvests 0.255 to 0.316.
- Refills also open the hills to exploration. At $N = 50$ the explored share
  at $t = 800$ rises:
  - on the three hill landscapes, from 0.70–0.80 to 0.80–0.97 (0.91–0.93
    with `random_cells`);
  - on the flat landscapes, which are already at 0.95–0.96, to 0.95–1.00.

## 2.2 The curiosity end point barely depends on refill mode and landscape

Mean curiosity at $t = 800$ (three-way ANOVA, share of variance):

| Factor | Share of variance | $p$ |
| --- | ---: | ---: |
| $N$ | 23.8% | $< 10^{-50}$ |
| Refill mode | 0.5% | 0.18 |
| Landscape | 0.8% | 0.03 |
| Refill x landscape | 1.1% | 0.56 |
| Runs within one cell | 72.5% | |

- **$N$ sets the level.** Mean curiosity is 0.43 at $N = 20$ and 0.22 at
  $N = 50$. Every `<refill>_n20_vs_n50_all` figure shows the same
  separation, whatever the refill and the landscape.
- **At $N = 20$ the refill mode changes nothing** ($p = 0.998$). Pooled
  over landscapes, the five modes end between 0.421 and 0.430. The
  landscape barely matters either ($p = 0.085$).
- **At $N = 50$ there is one exception: `random_cells`.** It gives the
  highest mean curiosity on all five landscapes:
  - 0.24 to 0.33, against 0.15 to 0.22 without refill;
  - pooled over landscapes, 0.272, which is 0.07 above the other modes
    ($p = 0.0004$).

  The other three active modes end at 0.202 to 0.213, between 0.02 and 0.03
  above no refill (0.187).
- **No refill x landscape interaction is visible for curiosity**
  (`interactions_all`). Departures from the additive prediction stay within
  0.04 at $N = 50$. With 20 runs per cell, departures smaller than about 0.07
  cannot be excluded.

## 2.3 Where refill and landscape do matter: production

Production is almost fixed by the cell: runs within a cell account for 3.1%
of the variance of the harvest per generation. Its variance splits as follows:

| Factor | Share of variance |
| --- | ---: |
| $N$ | 31.6% |
| Refill mode | 27.2% |
| Landscape | 16.8% |
| Refill x landscape | 12.1% |

- **`potential_landscape` leads on concentrated landscapes.** At $N = 50$ it
  harvests 0.543 per generation on one hill and 0.385 on two hills.
- **`random_cells` leads as landscapes flatten.** At $N = 50$ it is best from
  six hills on: 0.290 on six hills (against 0.251 for
  `potential_landscape`), 0.255 on the noisy hill, 0.266 on noise.
- **`random_cells`, `gaussian_neighbour` and `periodic_peak` erase the
  starting landscape by generation 10 at $N = 50$.** In the last generation
  the best landscape harvests at most 1.11 times the worst.
- **Over the whole ten generations, `random_cells` depends least on the
  landscape** of all modes: 0.255 to 0.316 per generation, with the best
  landscape at 1.24 times the worst.

So the choice of refill mode is a choice about production and exploration.
It is not a choice about the evolutionary outcome for curiosity.

# 3. Standard procedure for simulations (Paul, 2026-12-14; `ADR-0008`)

Unless an experiment varies them on purpose, simulations of the evolutionary
line use the following settings. `ADR-0008` holds them as the binding
decision.

| Setting | Standard | Note |
| --- | --- | --- |
| Population | $N = 50$, held constant by `fixed_span` turnover ($g = N / \tau_{\max} = 0.625$ arrivals per step) | |
| Refill | `random_cells`, $m = 1$ tile per step | The refill mode is not settled under `ADR-0005`; this is the provisional standard |
| Mutation | SD 0.1, clipped to $[0, 1]$ | Ruled the same day (`P-0013` A4) |
| Founders | $c \sim U(0, 1)$ | Ruled the same day (`P-0013` A4) |

`BASELINE` and `baseline_params()` in `scripts/evolution/evolution_model.py`
hold these settings. The selection rule, the landscape, the seeds and the
horizon remain the arms of each experiment.

Why these two choices follow from the screen:

- **$N = 50$:**
  - selection pulls curiosity down further at $N = 50$ than at $N = 20$
    (0.22 against 0.43 at $t = 800$);
  - Jakob's finite-size check found the visibility collapse deepening at
    $N = 50$, not vanishing (`CONT8` §4).
- **`random_cells`:**
  - its production depends least on the starting landscape;
  - it keeps the stock exactly constant;
  - it is the simplest of the stock-conserving modes.

# 4. Caveats

- **The stock definition changed after the screen ran.** `ADR-0006`
  Module 2 renormalised `prestige_visibility` after these runs. The merged
  code no longer reproduces them (log, 2026-12-14, eighth entry). The
  diagnostic `pvis_renorm_check_v1` found robustness, not reversal:
  - the largest late-window curiosity shift was 0.071;
  - it covered refill `off` and `gaussian_neighbour` only, not
    `random_cells`.

  The definition change does move results. On Jakob's Part A protocol ($N = 20$, no refill, mutation SD 0.05, the same 20 seeds), the current code reproduces his archived `prestige`, `vis_x_prestige` and `visibility` end points to the third decimal. It moves `prestige_visibility` from 0.462 to 0.469 (`mgstd5`) and from 0.460 to **0.404** (`noisypr5`); the share at or below the cliff falls from 0.262 to 0.182 (`scripts/evolution/check_darwinian_fusion.py`, `data/evolution_fusion_check/summary.json`).
  A rerun of the standard cell under the current definition is therefore
  needed before section 2.2 can be taken as confirmed for the standard
  procedure.
- **`random_cells` weakens the link between prestige and merit at
  $N = 50$.** Corr(prestige, ideal merit) in the last generation lies 0.19
  below the other modes ($p = 10^{-15}$), on every landscape alike. Analyses
  that rest on that correlation should be read with this in mind, or
  checked under a second refill mode.
- **The horizon is 10 generations.** The curiosity floor reported in
  `CONT8` §5 (0.12–0.15) appears only after 15–20 generations.
