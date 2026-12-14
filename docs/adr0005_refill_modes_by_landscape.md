---
title: "ADR-0005 refill modes on every landscape type: results and refill x landscape interactions"
version: 1.0
date: 2026-12-14
tags: [adr-0005, refill, landscape, interaction, evolution, curiosity, selection, cont8, not-calibrated]
project: sciencemodels
revision-vehicle: strikethrough
revision-renders: "md, pdf"
---

**Version 1** (December 2026)

> **Flag (2026-12-14, added after this report): `prestige_visibility` has changed definition.** `ADR-0006` Module 2 renormalised the perceived recognition flow after these runs. Every run in this report selects on `prestige_visibility`, so every run used the earlier definition, and the current code no longer reproduces them. On Jakob's Part A protocol ($N = 20$, no refill, mutation SD 0.05, the same 20 seeds), the current code reproduces his archived `prestige`, `vis_x_prestige` and `visibility` end points to the third decimal. It moves `prestige_visibility` from 0.462 to 0.469 (`mgstd5`) and from 0.460 to **0.404** (`noisypr5`); the share at or below the cliff falls from 0.262 to 0.182 (`scripts/evolution/check_darwinian_fusion.py`, `data/evolution_fusion_check/summary.json`). The conclusions here should be rechecked under the current definition (`ADR-0008`, first run due).

> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13).
> Paul asked on 2026-12-14 for a report in `docs/` on the combination of all
> landscape types with all refill modes of `ADR-0005`:
>
> - a table summarizing the results;
> - a text on the differences, in particular where a landscape type and a
>   refill mode interact unexpectedly.
>
> It extends the refill screen of `output/reports/refill_screen_v1.md` from
> three landscapes to all five. Every number comes from
> `data/refill_screen_v1/analysis/summary_all.json`, computed from the
> stored runs by `scripts/evolution/analyse_refill_screen.py --set all`.
> The report sits in `docs/` because Paul asked for it there; `IDEA.md`
> routes round reports to `output/reports/`.

# Verdict

1. **Refill and landscape interact strongly on production and not at all on
   curiosity.**
   - The refill x landscape interaction explains 12.1% of the variance of
     the harvest per generation. It explains 11.3% of the last-generation
     harvest, more than the landscape main effect there (3.0%).
   - It explains 1.1% of the variance of mean curiosity at $t = 800$
     ($p = 0.82$ at $N = 20$, $p = 0.97$ at $N = 50$).
   - No refill-landscape combination departs from the additive prediction
     on any of these: curiosity, Corr(prestige, ideal merit), crowding.

2. **Unexpected: `potential_landscape` turns the landscape ranking upside
   down.**
   - Without refill, the single hill is the landscape most exhausted by
     generation 10. Its last-generation harvest is 0.006 ($N = 20$) and
     0.001 ($N = 50$) of the stock, against 0.033 and 0.023 on noise.
   - With `potential_landscape` the single hill is the most productive
     landscape: 0.208 and 0.412, against 0.072 and 0.166 on noise.
   - On one hill at $N = 50$ it harvests 0.543 of the stock per generation.
     That is twice `gaussian_neighbour` (0.271) and `periodic_peak`
     (0.261), and 0.160 above the additive prediction ($z = +42$). This is
     the largest departure in the screen.
   - On the noisy hill and on noise it is no better than
     `gaussian_neighbour` and `periodic_peak` (0.191 to 0.197 per
     generation at $N = 50$). It loses to `random_cells` (0.255 and 0.266).
   - The mode redraws the initial landscape's recipe, so every later
     potential is as concentrated as the starting map.

3. **Unexpected: the three recipe-free refills erase the starting landscape
   within ten generations, fully at $N = 50$.**
   - Under `random_cells`, `gaussian_neighbour` and `periodic_peak`, the
     last-generation harvest at $N = 50$ is nearly the same on all five
     landscapes: 0.213 to 0.237, 0.148 to 0.161 and 0.162 to 0.168. The
     best landscape yields at most 1.11 times the worst.
   - At $N = 20$ the erasure is partial: the single hill still yields up to
     1.34 times the worst landscape.
   - Under `off` and `potential_landscape` the starting landscape still
     decides the last generation, in opposite directions (item 2). Under
     `off`, noise yields 5 times ($N = 20$) and 21 times ($N = 50$) as much
     as one hill. Under `potential_landscape`, one hill yields 2.9 and 2.7
     times the worst landscape.
   - The ten-generation total still depends on the landscape under every
     mode: the early generations feed on the initial map.

4. **The best refill for production depends on the landscape, and the
   switch point moves with $N$.**
   - `potential_landscape` is best on concentrated landscapes, `random_cells`
     on flat ones.
   - At $N = 20$ the switch lies between six hills and the noisy hill. At
     $N = 50$ it lies between two hills and six hills. On six hills at
     $N = 50$, `random_cells` harvests 0.290 per generation and
     `potential_landscape` 0.251.
   - Over the ten generations at $N = 50$, `random_cells` depends least on
     the landscape: 0.255 to 0.316 per generation, the best landscape 1.24
     times the worst.

5. **Two of the interactions are mechanical, not surprising.**
   - Without refill, ten generations cannot harvest more than one stock (0.1
     per generation). The single hill reaches this cap (0.097 and 0.100), so
     the hill bonus that every refill shows cannot appear under `off`.
   - Without refill, flat landscapes are explored almost completely anyway
     (0.95 and 0.96 of tiles at $N = 50$), hills are not (0.70 to 0.80).
     Refills close the gap on the hills. On flat landscapes they hit the
     ceiling of 1.

6. **Curiosity: population size dominates, refill matters at $N = 50$ only,
   and the landscape changes nothing.**
   - $N$ explains 23.8% of the variance of mean curiosity (0.43 at
     $N = 20$, 0.22 at $N = 50$). Runs of the same cell account for 72.5%.
   - At $N = 50$, `random_cells` gives the highest mean curiosity on all
     five landscapes: 0.24 to 0.33, against 0.15 to 0.22 without refill.
     Pooled over landscapes it lies 0.07 above the other modes
     ($p = 0.0004$).
   - The departures from the additive prediction stay within 0.07
     ($N = 20$) and 0.04 ($N = 50$). An interaction of about 0.14 at
     $N = 20$ or 0.07 at $N = 50$ would have been flagged; smaller ones
     cannot be excluded with 20 runs per cell.

7. **`random_cells` weakens the link between prestige and merit at
   $N = 50$, on every landscape alike.**
   - Corr(prestige, ideal merit) in the last generation lies 0.19 below the
     other modes ($p = 10^{-15}$). The lowest cell is one hill (-0.01,
     against 0.20 without refill).
   - The landscape dependence of this effect is not significant ($p = 0.09$
     for refill x landscape at $N = 50$).

# What was run

**Engine.** `SelectionModel` (`scripts/evolution/evolution_model.py`) on
core `MyModel` with the `ADR-0005` refill modes (`sciencemodels/refill.py`).
With no refill it reproduces Jakob's `DarwinianModel` bit for bit, and with
the Gaussian and potential-landscape modes it reproduces Paul's stored runs
(`output/reports/refill_screen_v1.md`, "Integration").

**Held fixed.**

- 20 x 20 torus; harvest 0.02 per visit.
- `fixed_span` careers of 80 steps; one newcomer every $80 / N$ steps; the
  `ADR-0003` clock (one step is six months).
- Newcomers inherit their supervisor's curiosity with mutation SD 0.1. The
  supervisor is drawn in proportion to the cumulative `prestige_visibility`
  stock.
- Founders draw $c \sim U(0, 1)$.
- 800 steps (10 generations of 40 years); 20 runs per cell.

**Refill modes** (`ADR-0005`; the last four keep the knowledge stock at 1):

| Mode | Where the harvested knowledge goes |
| --- | --- |
| `off` | nowhere: the landscape is depleted |
| `random_cells` | at the end of each step, to one random tile ($m = 1$) |
| `gaussian_neighbour` | at once, to one tile drawn from a torus Gaussian around the harvested tile ($\sigma = 5$) |
| `periodic_peak` | accumulated, then every 100 steps returned as one torus Gaussian peak ($\sigma = 3$) at the tile farthest from every researcher |
| `potential_landscape` | at once, spread over all tiles in proportion to a hidden potential landscape drawn with the initial landscape's recipe; a new potential once a full stock has been harvested (`IE-0009`) |

**Landscape types.** Every generator in `sciencemodels/landscapes.py`,
covering every family of the bulk design (`sciencemodels/sweeps.py`).
Ordered from concentrated to flat; shape of the initial map, mean over the
20 seeds:

| Landscape | Generator and parameters | Richest tile / mean tile | Stock share on the richest 5% of tiles | Neighbour correlation |
| --- | --- | ---: | ---: | ---: |
| one hill (`gaussstd5`) | `Gaussian`, std 5 | 22.7 | 0.67 | 0.90 |
| two hills (`mgstd5`, bulk `MultG2`) | `multipleGaussians`, 2 hills, std 5 | 13.5 | 0.49 | 0.90 |
| six hills (`mg6std5`, bulk `MultG6`) | `multipleGaussians`, 6 hills, std 5 | 6.0 | 0.23 | 0.90 |
| noisy hill (`noisypr5`, bulk `Noisy2`) | `noisyGaussian`: $U(0, 1)$ per tile plus 5 x one hill, std 5 | 5.5 | 0.18 | 0.59 |
| noise (`randominit`, bulk `randominit`) | `randominit`: $U(0, 1)$ per tile | 2.0 | 0.10 | -0.02 |

Two hills and the noisy hill are Jakob's two landscapes; noise is the
article's. Six hills and one hill were added for this report. The
neighbour correlation is the correlation of each tile with the next tile
along one axis of the torus: 1 for a smooth map, 0 for independent tiles.

**Population size.** $N = 20$ (Jakob's line) and $N = 50$ (the article
line).

**Design and checks.**

- 5 refills x 5 landscapes x 2 sizes = 50 cells, 1000 runs.
- The stock was checked after every step of every run, to $10^{-12}$
  (`ADR-0005`): the accounting identity in every mode, conservation in the
  stock-conserving ones. Every run passed.
- The three landscapes run first and the two added afterwards share the
  driver, world and seeds. The addition is recorded in
  `data/refill_screen_v1/design.json` (`cells_added`).

# Results

## Summary table

**Table 1.** Every refill on every landscape, at both population sizes.
Mean of 20 runs per cell.

- $\bar c$: mean curiosity at $t = 800$ (the founders start at 0.5).
- Harvest per gen.: knowledge harvested per generation over the 800 steps,
  as a share of the stock (the stock is 1).
- Last gen.: harvest in the last generation (steps 721 to 800).
- Explored: share of tiles visited at least once by $t = 800$.
- $^{+}$ and $^{-}$: the cell lies above or below the additive prediction (grand
  mean + refill effect + landscape effect, within its $N$) at $|z| > 3.29$
  ($p < 0.001$). Curiosity has no flagged cell.
- 95% confidence half-widths:
  - $\bar c$: 0.08 to 0.14 at $N = 20$, 0.02 to 0.11 at $N = 50$;
  - harvest per generation: at most 0.018;
  - last generation: at most 0.071 (one hill under `potential_landscape`);
  - explored: at most 0.058.

| Landscape | Refill | $\bar c$, $N = 20$ | $\bar c$, $N = 50$ | Harvest per gen., $N = 20$ | Harvest per gen., $N = 50$ | Last gen., $N = 20$ | Last gen., $N = 50$ | Explored, $N = 20$ | Explored, $N = 50$ |
| ------------- | -------------------------- | -------: | -------: | -------: | -------: | -------: | -------: | -------: | -------: |
| **one hill** | off | 0.40 | 0.15 | 0.097$^{-}$ | 0.100$^{-}$ | 0.006$^{-}$ | 0.001$^{-}$ | 0.43$^{-}$ | 0.70$^{-}$ |
|  | random cells | 0.46 | 0.24 | 0.164$^{-}$ | 0.315$^{-}$ | 0.106 | 0.230$^{-}$ | 0.62 | 0.91$^{+}$ |
|  | Gaussian neighbour | 0.47 | 0.23 | 0.171 | 0.271$^{-}$ | 0.086 | 0.161$^{-}$ | 0.68$^{+}$ | 0.95$^{+}$ |
|  | periodic peak | 0.47 | 0.20 | 0.155$^{-}$ | 0.261$^{-}$ | 0.097 | 0.162$^{-}$ | 0.69 | 0.95$^{+}$ |
|  | potential landscape | 0.53 | 0.21 | 0.284$^{+}$ | 0.543$^{+}$ | 0.208$^{+}$ | 0.412$^{+}$ | 0.52 | 0.80$^{-}$ |
| **two hills** | off | 0.39 | 0.19 | 0.092$^{-}$ | 0.099$^{-}$ | 0.016 | 0.003 | 0.45 | 0.71$^{-}$ |
|  | random cells | 0.40 | 0.27 | 0.149 | 0.316 | 0.095 | 0.237 | 0.63 | 0.92$^{+}$ |
|  | Gaussian neighbour | 0.38 | 0.20 | 0.149 | 0.252 | 0.081 | 0.153 | 0.63 | 0.97$^{+}$ |
|  | periodic peak | 0.39 | 0.19 | 0.141 | 0.255 | 0.090 | 0.165 | 0.70 | 0.95$^{+}$ |
|  | potential landscape | 0.43 | 0.20 | 0.205$^{+}$ | 0.385$^{+}$ | 0.156$^{+}$ | 0.260 | 0.56 | 0.83$^{-}$ |
| **six hills** | off | 0.50 | 0.20 | 0.077$^{+}$ | 0.094$^{+}$ | 0.029 | 0.012 | 0.57 | 0.80 |
|  | random cells | 0.52 | 0.33 | 0.123$^{+}$ | 0.290$^{+}$ | 0.099 | 0.232 | 0.72 | 0.93 |
|  | Gaussian neighbour | 0.40 | 0.21 | 0.114 | 0.213 | 0.079 | 0.148 | 0.70 | 0.97 |
|  | periodic peak | 0.44 | 0.21 | 0.111 | 0.221 | 0.080 | 0.164 | 0.79 | 0.96 |
|  | potential landscape | 0.42 | 0.21 | 0.128$^{-}$ | 0.251$^{-}$ | 0.101$^{-}$ | 0.170$^{-}$ | 0.65 | 0.90 |
| **noisy hill** | off | 0.42 | 0.17 | 0.063$^{+}$ | 0.088$^{+}$ | 0.032$^{+}$ | 0.024 | 0.78$^{+}$ | 0.95$^{+}$ |
|  | random cells | 0.39 | 0.25 | 0.097 | 0.255 | 0.087 | 0.213 | 0.81 | 0.95$^{-}$ |
|  | Gaussian neighbour | 0.40 | 0.20 | 0.089 | 0.194$^{+}$ | 0.072 | 0.156 | 0.84 | 1.00$^{-}$ |
|  | periodic peak | 0.39 | 0.20 | 0.089 | 0.197$^{+}$ | 0.078 | 0.168 | 0.84$^{-}$ | 0.98$^{-}$ |
|  | potential landscape | 0.34 | 0.18 | 0.092$^{-}$ | 0.196$^{-}$ | 0.076$^{-}$ | 0.154$^{-}$ | 0.81 | 0.98$^{+}$ |
| **noise** | off | 0.45 | 0.22 | 0.061$^{+}$ | 0.088$^{+}$ | 0.033$^{+}$ | 0.023 | 0.80$^{+}$ | 0.96$^{+}$ |
|  | random cells | 0.38 | 0.27 | 0.094 | 0.266$^{+}$ | 0.080 | 0.228 | 0.85 | 0.97$^{-}$ |
|  | Gaussian neighbour | 0.47 | 0.23 | 0.085 | 0.191 | 0.079 | 0.160 | 0.87 | 1.00$^{-}$ |
|  | periodic peak | 0.47 | 0.22 | 0.087$^{+}$ | 0.196 | 0.074 | 0.163 | 0.88$^{-}$ | 0.98$^{-}$ |
|  | potential landscape | 0.39 | 0.23 | 0.087$^{-}$ | 0.194$^{-}$ | 0.072$^{-}$ | 0.166$^{-}$ | 0.86 | 0.99$^{+}$ |

![Three columns of Table 1 as heat maps. Top row $N = 20$, bottom row $N = 50$; one colour scale per outcome across both sizes.](../data/refill_screen_v1/figures/heatmaps_all.png)

Figure 1 shows three columns of Table 1 as heat maps. Harvest changes
along both axes of each map. Curiosity changes mostly between the two
rows, that is with $N$.

## What explains the variance

**Table 2.** Share of the variance of each outcome (eta², in %).
Three-way ANOVA over the 1000 runs (balanced: 20 runs in each of the 50
cells). \* $p < 0.001$. "Between runs" is the variance among the runs of
one cell.

| Outcome | Refill | $N$ | Landscape | Refill x $N$ | **Refill x landscape** | $N$ x landscape | Three-way | Between runs |
| -------------------------- | --------: | --------: | --------: | --------: | --------: | --------: | --------: | --------: |
| Mean curiosity, $t = 800$ | 0.5 | 23.8\* | 0.8 | 0.5 | **1.1** | 0.4 | 0.4 | 72.5 |
| Share with $c \le 0.2$ | 0.4 | 30.0\* | 0.7 | 0.3 | **1.7** | 0.3 | 0.5 | 66.1 |
| Harvest per generation | 27.2\* | 31.6\* | 16.8\* | 7.3\* | **12.1\*** | 0.2\* | 1.7\* | 3.1 |
| Harvest, last generation | 38.6\* | 19.1\* | 3.0\* | 7.6\* | **11.3\*** | 0.2 | 1.4\* | 18.8 |
| Explored share, $t = 800$ | 12.2\* | 43.5\* | 23.2\* | 0.2\* | **4.9\*** | 3.6\* | 0.3 | 12.1 |
| Corr(prestige, ideal merit) | 7.2\* | 19.4\* | 0.8 | 4.5\* | **1.9** | 1.0 | 1.3 | 64.0 |
| Largest pile share | 2.0\* | 0.8 | 0.9 | 1.2 | **1.3** | 0.7 | 0.6 | 92.6 |
| Occupied tiles per researcher | 1.4 | 13.9\* | 0.9 | 0.9 | **0.8** | 0.4 | 0.5 | 81.4 |

- **Production and exploration are almost fixed by the cell.** Runs of the
  same cell account for 3.1% of the variance of the harvest per
  generation. The refill x landscape term is large and significant for all
  three production and exploration outcomes.
- **Curiosity, merit and crowding are mostly run-to-run noise.** Between
  runs accounts for 64% to 93% of their variance. Refill x landscape is not
  significant for any of them; the largest share is 1.9% (Corr).
- **The three-way term is significant but small** for production (1.7% and
  1.4%). The departures in Figure 2 have the same signs at both sizes and
  are about twice as large at $N = 50$.

## Where the landscape changes what a refill does

![Departure of each cell from the additive prediction, within each $N$. Blue: more than predicted; orange: less. Outlined: $|z| > 3.29$.](../data/refill_screen_v1/figures/interactions_all.png)

Figure 2 subtracts the additive prediction from each cell. A refill that
shifted every landscape by the same amount would show a row of values near
zero.

### `potential_landscape`: a crossover

- Harvest per generation, departure from the additive prediction, from one
  hill to noise:
  - $N = 20$: +0.071, +0.019, -0.022, -0.033, -0.035;
  - $N = 50$: +0.160, +0.039, -0.047, -0.075, -0.077.
- The sign changes between two hills and six hills. The `off` row is its
  mirror image (next section). These are the two modes whose late harvest
  still depends on the starting map.
- The reading below was not tested separately.
  - A visit harvests 2% of the tile's knowledge, so the harvest grows with
    the knowledge on the tiles that researchers visit.
  - The mode returns each harvest in proportion to a potential drawn with
    the starting recipe but with fresh peak positions. On one hill, 67% of
    a potential sits on the richest 5% of tiles (20 tiles); on noise, 10%.
  - On one hill the refill lands on a few rich tiles that researchers
    find. At $N = 50$ a run harvests a full stock, and so draws a new
    potential, five times in ten generations (six potentials per run on
    average).
  - On noise the refill is spread almost evenly over the 400 tiles. A run
    draws 2.35 potentials.
- On one and two hills the mode explores the least of the four refills:
  0.80 and 0.83 of the tiles at $N = 50$, against 0.91 to 0.97.

### `off`: the cap of one stock

- The row mirrors `potential_landscape`. Harvest per generation lies 0.035
  ($N = 20$) and 0.063 ($N = 50$) below the prediction on one hill, and
  0.019 to 0.037 above it on the noisy hill and noise.
- Without refill, ten generations harvest at most one stock.
  - On one hill the runs harvest 0.97 ($N = 20$) and 1.00 ($N = 50$) of
    it; on noise 0.61 and 0.88.
  - The rich start of a hill cannot pay off beyond the cap. Under every
    refill it can.
- By the last generation the hill is empty (0.006 and 0.001), while noise
  still yields (0.033 and 0.023): 5 and 21 times as much. An unrefilled hill gives a fast start and
  an early end.
- Exploration without refill is lowest on the hills: 0.43 to 0.57 of the
  tiles at $N = 20$, 0.70 to 0.80 at $N = 50$. The poor tiles of a hill map
  are rarely visited. The departure is flagged on one hill at both sizes
  and on two hills at $N = 50$.

### `random_cells`, `gaussian_neighbour`, `periodic_peak`: the landscape is forgotten at $N = 50$

- At $N = 50$ the last-generation harvest across the five landscapes ranges
  from 0.213 to 0.237, 0.148 to 0.161 and 0.162 to 0.168. The best
  landscape yields at most 1.11 times the worst.
- At $N = 20$ the single hill keeps an edge of up to 1.34 times the worst
  landscape.
- These modes place the refill without regard to the starting recipe:
  anywhere, near the harvested tile, or far from every researcher. After
  ten generations the map is made by the refill.
- Over all ten generations they still harvest more on hills. Under
  `random_cells` at $N = 50$: 0.315 per generation on one hill, 0.266 on
  noise. The early generations still feed on the initial map.
- Of the active refills, `random_cells` gains the least from a hill: 0.042
  below the additive prediction on one hill at $N = 50$ ($z = -11$). It returns knowledge to a
  uniformly drawn tile, so it does not feed the hill that researchers
  harvest.

### Exploration

- At $N = 20$, `periodic_peak` explores the most on four of the five
  landscapes, with 0.69, 0.70 and 0.79 on the hills. Its peak lands on the
  tile farthest from every researcher.
- At $N = 50$, `gaussian_neighbour` explores the most on all five
  landscapes (0.95 to 1.00).
- On the noisy hill and noise every refill is near the ceiling of 1. The
  flagged departures there partly reflect the ceiling, not a different
  mechanism.

### Best refill per landscape

**Table 3.** The active refill with the highest cell mean, per landscape.
The last-generation harvest names the same mode as the harvest per
generation in every case. Mean curiosity at $N = 20$ has no clear best
(confidence half-widths 0.08 to 0.14).

| Landscape | Harvest per gen., $N = 20$ | Harvest per gen., $N = 50$ | Explored, $N = 20$ | Explored, $N = 50$ | $\bar c$, $N = 50$^c^ |
| ----------- | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ |
| one hill | potential landscape | potential landscape | periodic peak | Gaussian neighbour | random cells |
| two hills | potential landscape | potential landscape | periodic peak | Gaussian neighbour | random cells |
| six hills | potential landscape^a^ | random cells | periodic peak | Gaussian neighbour | random cells |
| noisy hill | random cells | random cells | Gaussian neighbour^b^ | Gaussian neighbour | random cells |
| noise | random cells | random cells | periodic peak | Gaussian neighbour | random cells |

^a^ 0.128 against 0.123 for random cells; confidence half-widths 0.006 and
0.005.
^b^ 0.838 against 0.836 for periodic peak.
^c^ On each landscape alone the lead of random cells lies within the
confidence intervals. Pooled over the landscapes it is significant
($p = 0.0004$).

## Curiosity, merit and crowding: no interaction

Figure 3 shows curiosity and harvest with their confidence intervals.

![Mean curiosity at $t = 800$ (top) and harvest per generation (bottom), with 95% confidence intervals, for every refill on every landscape. Blue $N = 20$, orange $N = 50$.](../data/refill_screen_v1/figures/screen_overview_all.png)

- **Population size moves curiosity.** Mean curiosity falls from 0.5 to
  0.43 at $N = 20$ and to 0.22 at $N = 50$.
- **Refill moves it at $N = 50$ only.**
  - At $N = 20$ no refill moves curiosity (refill: 0.0% of the within-$N$
    variance, $p = 1$).
  - At $N = 50$ refill explains 5.4% ($p = 2 \times 10^{-5}$). It comes
    from `random_cells`, 0.07 above the other modes ($p = 0.0004$), and
    `off`, 0.04 below ($p = 0.0008$).
- **The landscape does not change how refill acts on curiosity.** Within
  each size, refill x landscape explains:
  - 2.2% ($N = 20$, $p = 0.82$) and 1.3% ($N = 50$, $p = 0.97$) of the
    variance of mean curiosity;
  - 4.4% ($p = 0.15$) and 1.4% ($p = 0.98$) of the share with
    $c \le 0.2$.
- **Production and curiosity come apart.** At $N = 50$,
  `potential_landscape` harvests 0.543 per generation on one hill and
  0.194 on noise. Mean curiosity is 0.21 and 0.23. Landscape and refill
  decide how much is harvested. They do not decide which curiosity the
  prestige selection favours.
- **Merit and crowding show no interaction either.** For Corr(prestige,
  ideal merit), the largest pile and the occupied tiles per researcher,
  refill x landscape is not significant at either size ($p \ge 0.09$).

# Caveats

- **One value per refill parameter.** $m = 1$ tile; $\sigma = 5$; a peak
  every 100 steps with $\sigma = 3$. The interactions hold for these
  values. A larger $m$ or a smaller $\sigma$ may move the switch points.
- **`periodic_peak` placement.** It ran with maximin placement only. The
  `random` placement of `ADR-0005` was not run.
- **One shape per generator.** std 5; 2 and 6 hills; noise weight 5. "All
  landscape types" here means all generators and bulk families, not their
  parameter ranges.
- **Runs and horizon.** 20 runs per cell, ten generations (runs are capped
  at about 50 generations). Between two cells, curiosity differences below
  about 0.15 at $N = 20$ and 0.07 at $N = 50$ cannot be resolved.
- **Multiple tests.** 400 interaction tests (8 outcomes x 25 cells x 2
  sizes) at $p < 0.001$ leave about 0.4 false flags expected. The main
  harvest departures have $|z|$ up to 42 and are safe. Flags with $|z|$
  between 3.3 and 4 should be read with care.
- **Excluded arms.** No lottery and no noisier PhD (excluded by Paul on
  2026-12-14).
- **One selection stock.** Cumulative `prestige_visibility`.
- Model-internal, not calibrated.

# Provenance

- **Runs.** `data/refill_screen_v1/runs/` holds 52 cells: the 50 main
  cells and Jakob's two anchor cells, with 20 seeds each (1040 runs).
  - Design and code hashes: `data/refill_screen_v1/design.json`.
  - The two added landscapes are listed under `cells_added` (2026-12-14,
    13:29 UTC).
- **Added runs.** The two added landscapes have 400 runs: 10 written by
  the probe and 390 by the sweep.
  - Driver: `scripts/evolution/run_refill_screen.py`, 12 jobs at nice 19,
    1172 s.
  - No run failed and no stock check failed
    (`data/refill_screen_v1/run_log.txt`).
  - The probe before the sweep, `data/refill_screen_v1/probe.json`,
    covered 25 cells. It passed with a worst identity error of
    $2.4 \times 10^{-14}$ and was deterministic.
- **Analysis.** Command:

  ```
  python scripts/evolution/analyse_refill_screen.py --set all
  ```

  - Numbers: `analysis/summary_all.json`, in `data/refill_screen_v1/`.
  - Figures: `heatmaps_all`, `interactions_all` and `screen_overview_all`,
    in `data/refill_screen_v1/figures/`.
  - The default `--set first3` reproduces the three-landscape numbers of
    `output/reports/refill_screen_v1.md` unchanged.
- **Interaction test.** Each cell's residual from the additive prediction
  within its $N$. Standard error
  $\sqrt{\mathrm{MSE}/k \cdot (a-1)(c-1)/(ac)}$ with $k = 20$ runs and
  $a = c = 5$; flagged at $|z| > 3.29$.
- **ANOVA check.** The three-way ANOVA was validated against `statsmodels`
  (identical eta² and $F$).
