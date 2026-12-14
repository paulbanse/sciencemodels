---
title: "Curiosity selection trials (P-0012, CONT8): article figures, founder ranges, the curious minority, selection stocks and mutation size"
version: 1
date: 2026-12-14
revision-vehicle: strikethrough
revision-renders: "md, pdf"
tags: [p-0012, cont8, ie-0009, evolution, curiosity, reproduction, visibility, refill, mutation, not-calibrated]
project: sciencemodels
---

**Version 1** (December 2026)

> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13).
> This report gathers the trials run for the `CONT8` storyline between
> 2026-12-09 and 2026-12-11. Paul asked for it on 2026-12-14, as the
> baseline for the next refill rule (`IE-0009`, new-peak refilling). It
> involves no new simulation. Every number comes from the log entries of
> those days in `AdmiralsLog/logs/2026-12.md`, which were computed from the
> data folders named below. The one exception is the cumulative harvest in
> "The refill sets the ceiling", computed for this report from the stored
> runs. **No model file was edited** for any of these trials: all of them
> run through `scripts/evolution/evolution_model.py`.

# Verdict

1. **Selection lowers curiosity, slowly, down to a floor.** When
   supervisors are drawn by their `prestige_visibility` stock, mean
   curiosity falls from 0.5 to about 0.25 in 6.25 generations. After 15–20
   generations it reaches a floor of 0.12–0.15. The mutation rule sets the
   floor (mutations are clipped at 0, so at the bottom they can only go
   up). Nothing in the scoring pushes back.
2. **The harvest cost is moderate.** In the last generation, selection
   harvests 0.171 per generation against 0.199 under a lottery (hills,
   500 steps). With incurious founders at generation 10 it harvests 0.142
   against 0.186.
3. **A curious minority survives even from an incurious start, and is
   rewarded less.**
   - About 15% of the population has $c \ge 0.3$.
   - Mutation rebuilds this minority every generation; nearly half of it
     has non-curious supervisors.
   - It sits on the edge of a crowd that keeps moving, which is why a
     crowded population still harvests well.
   - It gets fewer students: 0.76 per career against 1.04.
4. **Neither the stock nor the landscape changes these results.** The
   cumulative and vanishing `prestige_visibility` stocks give the same
   outcome. So do the two-hill and the noise landscapes.
5. **A noisier inheritance raises the harvest.** With a mutation SD below
   0.02–0.05, the population behaves like a homogeneous one: about 90% sit
   on one tile and the harvest is 0.095–0.099. At SD 0.15–0.2 the harvest
   is 0.166 (lottery 0.186).
6. **The refill caps everything.** The Gaussian refill spreads the initial
   hills out within about four generations. After that, every population
   harvests at most the flat-landscape rate of 0.20 per generation.
   New-peak refilling (`IE-0009`) is meant to change this.

# Common world

| Item | Setting |
| --- | --- |
| Landscape | `mgstd5`: two von Mises hills (`std = 5`) on a $20 \times 20$ torus, normalised so the stock is 1. Noise variant: `randominit`, i.i.d. $U(0, 1)$ per tile, normalised the same way |
| Researchers | $N = 50$, harvest rate 2% of the tile per step, $\epsilon = 0.1$ |
| Clock (`ADR-0003`) | 1 step = 6 months; 1 generation = 80 steps = 40 years; `fixed_span` careers (ages 25–65, one newcomer every 1.6 steps, each newcomer retires the oldest researcher) |
| Refill | Stock-conserving Gaussian refill, $\sigma = 5$: each harvested amount goes back at once onto one other tile, drawn from a Gaussian around the source |
| Inheritance | $c_{\text{new}} = \text{clip}(c_{\text{sup}} + N(0, 0.1^2), 0, 1)$ |
| Supervisor draw | `pvis`: in proportion to the cumulative `prestige_visibility` stock. `pvis_van`: the same stock, vanishing with a half-life of 10 steps. `lottery`: uniform |
| Stock credit | each step, the mean over the other researchers $j$ of $\text{value}^{c_j} \times \text{visibility}^{1 - c_j}$ |
| Harvest measure | flow per generation (80 steps), as a share of the initial stock |
| Seeds | 40 per arm |

# Trials

| Trial | Log entry | Runs | Data | Script | Figure |
| --- | --- | --- | --- | --- | --- |
| Article figures 1–5, hills | 2026-12-09 (1st) | 560 sweep + 120 recorded | `data/article_figures/` | `run_article_figures.py`, `run_article_population.py` | `drafts/article_latex_files/figures/fig1`, `fig2`, `reproduction/hills_*` |
| Figures 3–5, noise | 2026-12-10 (1st) | 120 + 120 | `data/article_figures_noise/` | same, `--landscape noise` | `reproduction/noise_*` |
| Vanishing stock, age and the draw | 2026-12-10 (3rd) | 80 + 80 | `runs/pvis_van`, `population/pvis_van` (both folders) | `analyse_article_supervisors.py` | `reproduction/*_vanishing` |
| Curiosity floor, 50 generations | 2026-12-10 (4th) | none (stored `evolution_v2`) | `data/evolution_v2/floor/` | `analyse_v2_curiosity_floor.py` | none |
| Founder ranges, 10 generations | 2026-12-10 (5th) | 280 | `data/article_founder_ranges/` | `run_founder_ranges.py`, `plot_founder_ranges.py` | `figures/founder_ranges` |
| Crowding in the 0–0.3 runs | 2026-12-10 (6th) | 80 recorded | `population/{pvis,lottery}_low` | `run_founder_ranges_population.py`, `analyse_founder_low_crowding.py` | `figures/low_crowding_by_curiosity` |
| Crowd harvest | 2026-12-10 (7th) | 24 re-runs (seeds 0–11) | `analysis/crowd_harvest.json` | `analyse_crowd_harvest.py` | none |
| Curious share | 2026-12-10 (8th) | none | `analysis/curious_share.json` | `analyse_founder_low_curious_share.py` | `figures/curious_share_low` |
| Supervisor age | 2026-12-10 (9th) | none | `analysis/supervisor_age.json` | `analyse_supervisor_age.py` | none |
| Students by curiosity | 2026-12-10 (10th, corrected in 11th) | none | `analysis/students_by_curiosity.json` | `analyse_students_by_curiosity.py` | none |
| Cumulative vs vanishing, 0–0.3 founders | 2026-12-10 (11th) | 40 + 40 | `runs/pvis_van_low`, `population/pvis_van_low` | `analyse_selection_stocks.py` | none |
| Mutation size | 2026-12-11 (1st) | 240 | `runs/pvis_low_sd*` | `analyse_mutation_sd.py` | `figures/mutation_sd_low` |

Scripts are in `scripts/evolution/`. Unless the path says otherwise, the
`analysis/`, `figures/`, `runs/` and `population/` folders are under
`data/article_founder_ranges/`. Every recorded (population) run reproduced
its sweep run exactly.

# Results

## 1. Article figures 1–5

- **Figure 1.** Harvest per generation over 500 steps rises from 0.013
  ($c = 0$) to 0.32 ($c \ge 0.6$). A mixed population with $c \sim U(0, 1)$
  harvests 0.317.
- **Figures 3–4, last 80 steps.**

  | Landscape | Stock | Harvest, selection | Harvest, lottery | Curiosity at step 500, selection | Curiosity at step 500, lottery |
  | --- | --- | --- | --- | --- | --- |
  | Hills | cumulative | 0.171 | 0.199 | 0.25 | 0.54 |
  | Hills | vanishing | 0.165 | 0.199 | 0.266 (mean, last 80 steps) | |
  | Noise | cumulative | 0.167 | 0.195 | 0.27 | 0.51 |
  | Noise | vanishing | 0.163 | 0.195 | 0.278 (mean, last 80 steps) | |

- **Figure 5, last 80 steps, hills.**
  - Curiosity is not bimodal: under selection 29% of researchers are below
    0.1, with a thin tail above.
  - 38% sit on tiles holding 21 or more researchers and 16% alone, against
    5% and 46% under the lottery.
  - The least curious harvest 0.60 of an average tile; the most curious
    about 1.2.
  - Noise gives 27%, 35% / 18%, and 0.59 / 1.20.

## 2. Selection stocks and age

- **Cumulative stock.** Career age explains 76–77% of the variance of the
  draw weight. By career band (8–16, 16–24, 24–32, 32–40 years) the
  weights are 0.61, 1.01, 1.40, 1.77.
- **Vanishing stock.** Age explains 15–16%, and the weights are 0.99,
  1.15, 1.19, 1.20.
- **The pull per birth is the same under both:** $-0.028$ to $-0.030$.
  Almost all of it comes from differences in curiosity among researchers of
  the same age. Age and curiosity are nearly uncorrelated
  ($r = +0.03$ to $+0.04$), so favouring the old adds noise but no pull.
- **Why the pull is weak.** Among researchers of the same age, the draw
  weight falls from 1.10–1.11 ($c < 0.2$) to 0.78–0.84 ($c \ge 0.8$).

## 3. Long run: the mutation floor (50-generation runs, `evolution_v2`)

- **Floor level.** Mean curiosity in generations 41–50 is 0.257
  ($N = 20$, still falling), 0.147 ($N = 40$) and 0.120 ($N = 80$).
- **The floor is a balance.** From generation 11, the selection term per
  birth is $-0.015$ to $-0.018$ and the mutation term $+0.015$ to
  $+0.018$. The mutation term comes entirely from the clip at 0: 22–26% of
  newborns are clipped to exactly 0.
- **The pull strengthens as curiosity falls.** Per unit of variance it goes
  from $-0.27$ to $-0.80$ ($N = 40$).
- **Near-collusion, not full collusion.** 66–75% of researchers sit in the
  largest pile.

## 4. Founder ranges over 10 generations (cumulative stock)

Generation 10 (steps 721–800), selection against lottery:

| Founders | Mean curiosity | Share on the most crowded tile | Harvest per generation |
| --- | --- | --- | --- |
| 0–1 | 0.192 vs 0.526 | 0.62 vs 0.20 | 0.154 vs 0.194 |
| 0–0.3 | 0.147 vs 0.337 | 0.71 vs 0.37 | 0.142 vs 0.186 |
| 0.3–0.7 | 0.248 vs 0.519 | 0.51 vs 0.20 | 0.163 vs 0.196 |
| 0.7–1 | 0.675 vs 0.688 | 0.11 vs 0.09 | 0.199 vs 0.202 |

- **Incurious founders (0–0.3).** Under selection the population stays at
  the floor (0.15). Under the lottery the clip lifts it to 0.34.
- **Curious founders (0.7–1).** Selection has no grip: the pull per unit
  of variance is $+0.05$, against $-0.75$ for 0–0.3 founders.
- **Mixed founders (0–1 and 0.3–0.7).** The populations slide, faster and
  faster.

## 5. The 0–0.3 population: crowding, crowd harvest, curious share

**Diversity (selection, generation 10).**

- Mean curiosity 0.147, SD 0.145; 21% at exactly 0; median 0.11.
- 15% have $c \ge 0.3$ and 2.4% have $c \ge 0.5$.

**Crowding.** The crowd is split over two neighbouring tiles.

- 71% of researchers are on the most crowded tile and 22% on the second.
  The second tile is next to the first in 97% of snapshots.
- 95% are on the most crowded tile or next to it, against 64% under the
  lottery.
- Below $c = 0.2$: 82% on the main tile, 18% next to it. At $c \ge 0.5$:
  8%, 34%, and 58% elsewhere.

**Crowd harvest (seeds 0–11, every harvest logged).** The mixed crowd
keeps moving, which is why a crowded population still harvests well. The
homogeneous crowd stops and grinds its tile down.

| | Mixed 0–0.3 population | Homogeneous $c = 0.1$ |
| --- | --- | --- |
| Crowd size | 35 | 48 |
| Steps on which the crowd moves | 54% | 16% |
| Steps per tile | 1.9 | 6.1 |
| Arrival tile, relative to the mean tile | 1.22 | 2.33 (ground down to 0.30) |
| Harvest per member, relative to a researcher alone on a mean tile | 67% | 41% |
| Harvest per generation | 0.156 | 0.086 |

In the mixed crowd, 62% of the harvest is taken on the crowd's tile and 31%
on the 8 tiles around it.

**Curious share ($c \ge 0.3$, selection).**

- **Over time.** The share is flat at about 15% from generation 7. Inside a
  run it moves between 6% and 25%, which is the sampling noise of 50
  researchers. A fluctuation is gone within one generation.
- **Births.** 15.1% of newborns are curious. 57% of them have a curious
  supervisor; the rest are mutations under non-curious supervisors.
- **Supervisors.** The curious are 0.76 times their share among
  supervisors (lottery: 0.99).

## 6. Overlapping generations and supervisor age

Generations are not synchronised. Careers last exactly 80 steps, ages stay
spread over 25–65, and half the population is renewed every 40 steps.

| | Selection (cumulative) | Selection (vanishing) | Lottery |
| --- | --- | --- | --- |
| Supervisor's age at the birth | 51.9 | 48.1 | 45.4 |
| Lineage step (supervisor's arrival to the trainee's) | 54 steps | 46 steps | 41 steps |
| Supervisor–trainee links per 10 generations | about 15 | | about 20 |

## 7. Students by curiosity (0–0.3 founders, births at steps 401–800)

| Curiosity | 0 | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.5 | 0.5–1 |
| --- | --- | --- | --- | --- | --- | --- |
| Students per career (cumulative stock) | 1.07 | 1.10 | 1.01 | 0.98 | 0.79 | 0.59 |

- **Curious ($c \ge 0.3$) against the rest.** The curious get 0.76
  students per career (95% CI 0.71–0.81), the rest 1.04. Under the
  vanishing stock: 0.75 against 1.05. Under the lottery: 0.99 against
  1.01.
- **Whole careers.** 46% of the curious have no student, against 37% of
  the rest.
- **Students per career quarter, curious against the rest:** 0.06 vs 0.07,
  0.13 vs 0.18, 0.25 vs 0.31, 0.30 vs 0.45.
- **Mechanism.** The curious sit away from the crowd, so they score low on
  `visibility`. Their stock relative to peers of the same age is 0.59 at
  $c$ 0.5–1, and their visibility 0.53.
- **The stock changes who gets favoured, but not the curious's
  disadvantage.**
  - Cumulative stock: students by career quarter are 0.26, 0.69, 1.20,
    1.67.
  - Vanishing stock: 0.56, 1.01, 1.15, 1.18.
  - Visibility is favoured about equally: the lowest fifth gets 0.78–0.82
    students, the highest 1.12–1.13.

## 8. Mutation size (0–0.3 founders, cumulative stock, generation 10)

| Mutation SD | Mean c | SD of c | On the most crowded tile | Harvest | Homogeneous at mean c | Diversity gain |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.116 | 0.055 | 0.89 | 0.099 | 0.090 | +0.009 |
| 0.02 | 0.104 | 0.061 | 0.88 | 0.095 | 0.086 | +0.009 |
| 0.05 | 0.125 | 0.093 | 0.82 | 0.123 | 0.097 | +0.026 |
| 0.075 | 0.131 | 0.114 | 0.76 | 0.133 | 0.102 | +0.032 |
| 0.1 | 0.147 | 0.137 | 0.71 | 0.142 | 0.108 | +0.034 |
| 0.15 | 0.185 | 0.185 | 0.58 | 0.166 | 0.121 | +0.044 |
| 0.2 | 0.209 | 0.219 | 0.49 | 0.166 | 0.129 | +0.037 |
| Lottery, 0.1 | 0.337 | 0.237 | 0.38 | 0.186 | 0.162 | +0.024 |

- **Where it breaks.** There is no sharp threshold; the clearest break is
  between SD 0.02 and 0.05. At SD 0 and 0.02 the harvest is still falling
  at generation 10.
- **Mean or spread.** From SD 0.1 down to 0.02, about half the harvest
  loss comes from the lower mean and half from the lost spread.
- **Caveat.** There are no homogeneous runs between $c = 0$ and 0.1, so
  the diversity gains at low SD are uncertain.

# The refill sets the ceiling

The Gaussian refill moves each harvested amount to a tile near the source.
Over time this spreads the initial hills into a flat landscape. Within
about four generations, every population's harvest falls from about 1.0 to
0.20 per generation. 0.20 is the rate of 50 researchers on a flat
landscape: $50 \times 0.02 \times 80 / 400$. After that, curiosity has
little left to find.

Computed for this report: the mean over 40 runs of the cumulative harvest,
read every 10 steps, in units of the initial stock.

| Data | Arm | Steps | Cumulative harvest | First reaches 1 × the initial stock | First reaches 2 × |
| --- | --- | --- | --- | --- | --- |
| `article_founder_ranges` | `pvis_low` | 800 | 2.19 | step 200 | step 700 |
| `article_founder_ranges` | `lottery_low` | 800 | 2.48 | step 190 | step 600 |
| `article_founder_ranges` | `pvis_full` | 800 | 2.47 | step 150 | step 560 |
| `article_founder_ranges` | `lottery_full` | 800 | 2.70 | step 150 | step 520 |
| `article_figures` | `homog_c01` | 500 | 0.97 | not reached | not reached |
| `article_figures` | `homog_c05` | 500 | 1.97 | step 150 | not reached |
| `article_figures` | `homog_c10` | 500 | 2.01 | step 150 | step 500 |
| `article_figures` | `pvis` | 500 | 1.89 | step 150 | not reached |
| `article_figures` | `lottery` | 500 | 1.97 | step 150 | not reached |

Under new-peak refilling, a fresh potential landscape starts each time the
harvest since the last one equals the initial stock. With today's harvest
rates that would happen about twice in 10 generations. A homogeneous
$c = 0.1$ population would not reach it even once in 500 steps. If the new
peaks keep the landscape peaked, the harvest, and with it the pace of
renewal, should rise.

# Figures and where they are

- **Article figures** go to `drafts/article_latex_files/figures/` (manifest
  `figures_manifest.json`). The folder is not committed; it was deleted on
  2026-12-14, and `plot_article_figures.py` and `plot_article_figure5.py`
  rebuild it from the data:
  - `fig1`, `fig2`;
  - `reproduction/<hills|noise>_<cumulative|vanishing>/fig3`–`fig5`.
- **Candidate figures**, not yet in the article folder, are in
  `data/article_founder_ranges/figures/`:
  - `founder_ranges`, `low_crowding_by_curiosity`, `curious_share_low`
    (cumulative stock);
  - `mutation_sd_low` (cumulative stock).
- **Not drawn yet:** students by curiosity, crowd harvest.
- **Placement.** None of these figures is included in the LaTeX sections
  yet.

# Open items

- **Choose the main stock.** The `CONT8` storyline names the vanishing
  stock, while the founder-range and mutation figures use the cumulative
  one. The results match. Redrawing the founder-range figures with the
  vanishing stock would reuse the `pvis_van_low` runs. The mutation figure
  would need 240 new runs.
- **"Around 100 years" (`CONT8`).** That is 2.5 generations. The fall in
  curiosity is visible by then, but the harvest gap opens after 3–4
  generations.
- **Offered, not approved:**
  - population records for the other founder-range arms;
  - a hidden-disposition mutation kernel;
  - homogeneous runs between $c = 0$ and 0.1;
  - a synchronous-cohort version (needs new code);
  - a students-by-curiosity figure;
  - full-range founders for the mutation sweep.
- **Next:** new-peak refilling (`IE-0009`; done 2026-12-14, see the parallel-work section).

# Parallel work on the same question (added 2026-12-14, after the merge)

`origin/jokoexplore` was merged after this report was written. It brought
two things.

- **Jakob's `darwinian_curiosity` line** (2026-12-12/13). Reports are in
  `output/reports/darwinian_*.md`, the manuscript is
  `drafts/paper_darwinian_v1.md`. It asks the same question with a
  depletable landscape (no refill in v1 and v3; v2 adds one paradigm shock
  at $t = 400$, `paper_darwinian_v1` §4.3), $N = 20$ and mutation SD
  0.02–0.05.
- **`ADR-0005`.** Its refill mode `potential_landscape` is the new-peak
  refilling of `IE-0009`.

`CONT8`, section 5, compares the two lines side by side. They agree that
selection by attention erodes curiosity, that the collapse deepens with
$N$, and that a lottery stops it. They differ on `prestige_visibility`
fitness and on noisier PhDs, but the runs behind each difference also
differ in design.

# Provenance

- **Log entries:** `AdmiralsLog/logs/2026-12.md`, 2026-12-09 (first entry)
  to 2026-12-11 (first entry). The corrections recorded there are already
  applied here: age does not slow selection (2026-12-10, third entry); the
  career stages of the students analysis (eleventh entry).
- **Data:** `data/article_figures/`, `data/article_figures_noise/`,
  `data/article_founder_ranges/`, `data/evolution_v2/`.
- **Code:** `scripts/evolution/`. The world is
  `run_evolution_v2.params_for`, and the model is `EvolutionModel` on top of
  `scripts/refill_gaussian/run_refill_gaussian.py`'s
  `GaussianRefillModel`.
- **Origin:** `P-0012`, `CONT8`.
