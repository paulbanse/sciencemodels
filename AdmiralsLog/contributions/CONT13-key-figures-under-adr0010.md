---
title: "CONT13 - The key figures under ADR-0010: all eleven CONT11 figures with the z-scored credit (random_cells, N = 50)"
author: "Paul (request and rulings), Claude (figures and synthesis)"
date: "2026-12-18"
tags: [contribution, key-figures, adr-0010, z-score, credit-normalisation, m0, m1, m2, random-cells, p-0016, not-calibrated]
project: "sciencemodels"
---

- **Source:** Paul's request of 2026-12-18: "I also have the validation
  from Jakob that the z-scoring can be adopted for the moment, please
  recompute all of cont 11 figures and push? Please include a reminder
  nonetheless for Jakob to recheck the z-scoring, but he already gave
  approval." The same request asked to recompute the conclusion of
  `P-0016` (§5 below).
- **Date:** 2026-12-18
- **Model tiers:** `M0` (unchanged), `M1` and `M2` as in `ADR-0009`, with
  the credit inputs of `ADR-0010`.
- **Reminder for Jakob:** `ADR-0010` is provisional. Jakob approved it; he
  will recheck the z-scoring. The points to look at are listed in
  `ADR-0010`, "For the recheck".
- **Related:**
  - `AdmiralsLog/decisions/accepted/ADR-0010-zscored-credit-inputs.md`
  - `AdmiralsLog/contributions/CONT11-key-figures-under-adr0009.md` (the
    same figures under the earlier credit)
  - `AdmiralsLog/contributions/CONT12-key-figures-under-zscored-credit.md`
    (the side-by-side comparison of the two credits)
  - `AdmiralsLog/proposals/P-0016-making-delta-matter.md` §4
  - `scripts/adr0009_m1/run_zscore_suite.py`, `plot_zscore_figures.py`;
    `data/adr0009_zscore_v1/`
- **Spawned:** none

> **Model-internal, not calibrated.** All numbers come from
> `data/adr0009_zscore_v1/summary_stats.json`. The runs are `CONT12`'s
> 2,113 z-scored runs; no new run was needed. Harvest is total harvest over
> the initial stock, as in `CONT10` and `CONT11`.

## Summary

- **What this is.** The reference figure set under `ADR-0010`: `CONT11`'s
  eleven figures with `CONT11`'s panels and file names, under the z-scored
  credit. `CONT12`'s runs already covered the `random_cells` half of every
  `CONT11` batch, including the `M0` runs of Figs. 3–6. The figures here
  use those runs, so nothing was rerun.
- **One row per figure.** `CONT11` had one row per refill mode. Here only
  `random_cells` is drawn; the `off` arms are not rerun (Paul,
  2026-12-18). The side-by-side with the earlier credit is in `CONT12`, as
  figures named `*_vs_standard`.
- **Checks pass.**
  - The numbers of the redrawn `M0` Figs. 3–6 equal `CONT11`'s
    `random_cells` values (41 of 41).
  - All 773 `M0` runs equal `CONT11`'s in every column except the
    perceived-stock correlation (`CONT12` §2).
- **Under the z-scored credit:**
  - `M1` loses curiosity even with refill: 0.360 at step 400, with 40% of
    scientists at or below 0.2.
  - Paper 2's evaluators spread out: $\omega = 0$ ends at 0.76,
    $\omega = 1$ at 0.09, the peer view at 0.29 / 0.18 (`mgstd5` /
    `noisypr5`). The tipping point is $\omega^* = 0.37$ / $0.39$.
  - After the paradigm shock, pure visibility finds the new peak 7.0× /
    10.0× later than output-only selection. The lottery restores
    discovery.
  - Unchanged: every `M0` figure, Fig. 1b ($\delta$ inert) and Fig. 2.
- **`P-0016` recomputed** (§5; 1,920 new runs):
  - $\delta$ stays nearly inert under the canonical trendiness, with the
    current `M1` and the z-scored credit;
  - the star, top-20% and elder levers make it matter in `M1`: more
    harvest, less merit alignment;
  - gravity's large harvest gains appear only in visibility-driven
    cohorts.

## 1. The figure set

| Figure | Tiers | Runs | Horizon | Under `ADR-0010` |
| --- | --- | --- | --- | --- |
| P1 Fig. 1 | `M0` along $\xi$, `M1`, `M2` | 110 + 120 | 200 / 400 | `M1`, `M2` change |
| P1 Fig. 18 | same runs, `M2` team size | | | `M2` changes |
| P1 Fig. 1b | `M0` $\xi \times \delta$, `M1` along $\delta$ | 300 + 200 | 200 | unchanged within noise |
| P1 Fig. 2 | `M1`, entry rate × $\delta$ | 240 | 200 | unchanged within noise |
| P1 Figs. 3–6 | `M0` | 363 | 80–400 | identical |
| P2 Fig. 3 | `M1`, five evaluators | 150 | 800 | changes |
| P2 Fig. 4 | `M1`, retention $\gamma$ and planner $\omega$ | 90 + 330 | 800 | changes |
| P2 Fig. 5 | `M1`, paradigm shock | 210 | 800 | changes |

All runs: $N = 50$, refill `random_cells`, `mgstd5` unless stated. The
seeds are `CONT11`'s, so every number can be paired with `CONT11`'s
`random_cells` value (`CONT12` does this).

The files are in `data/adr0009_zscore_v1/figures/`, with `CONT11`'s names
(`P1_Fig1_two_stage_scale.png` and so on).

## 2. Checks

- **G-M0FIG.** Every number of the redrawn Figs. 3–6 equals `CONT11`'s
  `random_cells` entry: harvest, explored share and largest cluster of the
  snapshots; trajectories at step 200; discovery times and correlations;
  top-10% shares and the alignment lifecycle (41 values).
- **G-M0** (`CONT12` §2). All 773 `M0` runs of the suite equal `CONT11`'s
  in every column except the perceived-stock correlation.
- **G-STD** (`CONT12` §2). The figure code reproduces `CONT11`'s numbers
  from `CONT11`'s runs (24 of 24).
- **No zero input** occurred in the 2,113 runs.

## 3. Paper 1

### 3.1 Figures 1 and 18 (`mgstd5`)

`M0` is `CONT11`'s curve (the runs are identical). The populations:

| Tier | Harvest | Corr(prestige, ideal merit) | Mean $c$, end | Share $c \le 0.2$ | Team size |
| --- | :---: | :---: | :---: | :---: | :---: |
| `M1` (400 steps) | $1.781 \pm 0.060$ | $+0.026 \pm 0.038$ | $0.360$ (SD 0.208) | 40% | 5.42 |
| `M2`, $\lambda = 1$ (200 steps) | $1.148 \pm 0.026$ | $+0.075 \pm 0.040$ | $0.484$ (SD 0.137) | 21% | 3.02 |
| `M2`, $\lambda = 0$ (200 steps) | $1.151 \pm 0.027$ | $+0.063 \pm 0.033$ | $0.416$ (SD 0.160) | 29% | 3.52 |

$\pm$ is the 95% CI over 40 runs. In Fig. 1 the populations sit at their
time-mean curiosity: $\xi_{\text{eff}} = 0.55$ (`M1`), 0.50 and 0.53
(`M2`).

- `M1`'s curiosity falls steadily from the founders' 0.5 and is still
  falling at step 400.
- `M2` with $\lambda = 0$ loses more than with $\lambda = 1$. Only the
  $\lambda = 0$ partner choice reads the perceived credit.

![Paper 1, Figure 1 under ADR-0010](../../data/adr0009_zscore_v1/figures/P1_Fig1_two_stage_scale.png)

![Paper 1, Figure 18 under ADR-0010](../../data/adr0009_zscore_v1/figures/P1_Fig18_m2_visibility_axis.png)

### 3.2 Figure 1b: prestige weight $\delta$

| | Harvest $\delta = 0 / .5 / 1$ | Slope per $\delta$ | Corr $\delta = 0 / .5 / 1$ | Slope per $\delta$ |
| :--- | :---: | :---: | :---: | :---: |
| `M0` tilt from vertical | `0.62°` | | `58.56°` | |
| `M1` | `1.175 / 1.178 / 1.175` | `+0.006` | `+0.086 / +0.064 / +0.073` | `-0.012` |

$\delta$ stays inert for harvest. The `M1` correlation has no trend within
its CIs (about $\pm 0.04$).

![Paper 1, Figure 1b under ADR-0010](../../data/adr0009_zscore_v1/figures/P1_Fig1b_attraction_heatmap.png)

### 3.3 Figure 2: ideal-merit loss and the entry rate (`M1`)

| Entry rate | Terminal loss $\delta = 1 / 0$ | Cumulative loss $\delta = 1 / 0$ |
| :--- | :---: | :---: |
| `0.5×` ($g = 0.3125$) | `0.0171 / 0.0174` | `2.882 / 2.893` |
| `1×` ($g = 0.625$) | `0.0170 / 0.0168` | `2.769 / 2.750` |
| `2×` ($g = 1.25$) | `0.0181 / 0.0180` | `2.943 / 2.923` |

There is no trend in the entry rate or in $\delta$, as in `CONT11`.

![Paper 1, Figure 2 under ADR-0010](../../data/adr0009_zscore_v1/figures/P1_Fig2_welfare_loss.png)

### 3.4 Figures 3–6: `M0`

These are `CONT11`'s `random_cells` plates, redrawn from the z-scored
suite's own `M0` runs (G-M0FIG). For reference:

- **Fig. 3** (snapshots at $t = 80$, `noisypr5`): harvest 0.353 / 0.350 /
  0.194 at $\xi = 0.1 / 0.7 / 0.9$; at $\xi = 0.9$ all 50 scientists sit in
  one cluster.
- **Fig. 4** (step 200, `noisypr5`): harvest 0.824 / 0.809 / 0.743 / 0.285
  at $\xi = 0.1 / 0.5 / 0.7 / 0.9$.
- **Fig. 5:** a mixed $U(0, 1)$ cohort and a homogeneous $c = 0.5$ cohort
  reach 10% harvest equally fast (`mgstd5`: 8.6 against 8.8 steps).
- **Fig. 6:** the top-10% prestige share stays near the equality floor
  (0.11–0.13 at $c = 0.6$).

![Paper 1, Figure 3 under ADR-0010](../../data/adr0009_zscore_v1/figures/P1_Fig3_spatial_snapshots.png)

![Paper 1, Figure 4 under ADR-0010](../../data/adr0009_zscore_v1/figures/P1_Fig4_temporal_trajectories.png)

![Paper 1, Figure 5 under ADR-0010](../../data/adr0009_zscore_v1/figures/P1_Fig5_mixed_vs_homog.png)

![Paper 1, Figure 6 under ADR-0010](../../data/adr0009_zscore_v1/figures/P1_Fig6_equality_lifecycle.png)

## 4. Paper 2, Section 4 (mutation SD 0.1)

All arms run on the `M1` standard: 800 steps (10 generations), 15 seeds.
The peer view is the `M1` standard itself.

### 4.1 Figure 3: selection by evaluator

Mean curiosity at step 800, `mgstd5` / `noisypr5`:

| Evaluator | Mean $c$ | Share $c \le 0.2$ | Harvest |
| --- | :---: | :---: | :---: |
| $\omega = 0$ (output) | 0.758 / 0.755 | 2% / 2% | 3.61 / 3.03 |
| Control (no inheritance) | 0.492 / 0.514 | 21% / 19% | 3.41 / 2.89 |
| Peer view (= `M1`) | 0.290 / 0.178 | 52% / 72% | 3.05 / 2.16 |
| $\omega = 0.5$ (planner) | 0.253 / 0.272 | 47% / 43% | 3.19 / 2.64 |
| $\omega = 1$ (visibility) | 0.091 / 0.091 | 85% / 86% | 2.12 / 1.61 |

- The peer view now selects against curiosity: about as much as the 50/50
  planner on `mgstd5` (0.290 against 0.253), more on `noisypr5` (0.178
  against 0.272). Its spread across runs is wide (SD 0.23 / 0.21).
- Harvest follows curiosity: output-only selection mines the most, pure
  visibility the least.

![Paper 2, Section 4, Figure 3 under ADR-0010](../../data/adr0009_zscore_v1/figures/P2_Fig3_selection_bifurcation.png)

### 4.2 Figure 4: retention $\gamma$ at $\omega = 1$, and the tipping point $\omega^*$

- **Retention.** At $\omega = 1$ every $\gamma$ ends near 0.09
  (0.090–0.098). How long the fitness stock remembers does not matter.
- **Tipping point.** Mean curiosity crosses 0.5 at $\omega^* = 0.372$
  (`mgstd5`) and $0.393$ (`noisypr5`): a planner who gives visibility more
  than about 0.4 of the weight selects curiosity down. First-order
  prediction from the inputs' correlations with curiosity: 0.34 (`CONT12`
  §1).

![Paper 2, Section 4, Figure 4 under ADR-0010](../../data/adr0009_zscore_v1/figures/P2_Fig4_decay_and_tipping.png)

### 4.3 Figure 5: paradigm shock (+0.50 peak at $t = 400$)

`mgstd5` / `noisypr5`:

| Arm | Mean $c$ at shock | Discovery latency (steps) | Peak mass mined |
| --- | :---: | :---: | :---: |
| $\omega = 0$ (output) | 0.763 / 0.712 | 17.1 / 9.3 | 0.67 / 0.70 |
| Control | 0.491 / 0.513 | 27.3 / 11.5 | 0.68 / 0.70 |
| Peer view | 0.418 / 0.273 | 39.7 / 38.3 | 0.64 / 0.63 |
| $\omega = 0.5$ | 0.347 / 0.381 | 28.8 / 24.2 | 0.68 / 0.71 |
| $\omega = 1$, $\gamma = 0.933$ | 0.096 / 0.094 | 119.6 / 93.6 | 0.52 / 0.55 |
| $\omega = 1$, $\gamma = 0$ | 0.096 / 0.091 | 134.3 / 92.3 | 0.49 / 0.56 |
| $\omega = 1$, lottery | 0.461 / 0.531 | 16.7 / 12.7 | 0.68 / 0.70 |

- Pure visibility finds the new peak 7.0× (`mgstd5`) and 10.0×
  (`noisypr5`) later than output-only selection, and mines a smaller share
  of it.
- The lottery keeps curiosity near the founders' level (0.46 / 0.53) and
  brings latency down to 16.7 / 12.7 steps, as fast as output-only
  selection on `mgstd5` and close to the control on `noisypr5`.

![Paper 2, Section 4, Figure 5 under ADR-0010](../../data/adr0009_zscore_v1/figures/P2_Fig5_paradigm_shock.png)

## 5. `P-0016` recomputed

The full recomputation is `P-0016` §4: 1,920 runs, `scripts/p0016_delta/`,
`data/p0016_delta_v1/`. It covers:
- $N = 50$, `random_cells`, 200 steps;
- `M0` at $\xi = 0.4, 0.6, 0.8$ and the current `M1` (`ADR-0009`, z-scored
  credit);
- three landscapes;
- the canonical centroid and the five levers of `P-0016` §§2–3, each at
  $\delta = 0$ and $1$, paired by seed.

The canonical lever on `mgstd5` reruns this record's Fig. 1b runs and
equals them (140 of 140).

- **The diagnosis holds.**
  - Under the canonical centroid, $\delta$ moves harvest by at most 2.4%
    in `M1` and 2.1% in `M0` (one noisy cell excepted).
  - $V$ and $\Pi$ pick a strictly different tile in 2–14% of decisions;
    `P-0016` §1 had 0–10.8%.
  - The z-scored credit changes nothing here, because movement never reads
    it.
- **One new effect:** on `noisypr5`, $\delta = 1$ lowers `M1`'s alignment
  by 0.074 (SE 0.023).
- **The current `M1`.** The star-weight, top-20% and elder levers give
  $\delta$ a consistent effect: +2–5% harvest and $-0.03$ to $-0.09$
  alignment on all three landscapes. Gravity costs the most alignment
  ($-0.07$ to $-0.13$ at $\eta = 3$) and adds little harvest.
- **Visibility-driven `M0` cohorts** ($c = 0.2$): gravity raises harvest
  by 13–30%. `P-0016` §2's +12% to +35% came from the old `M1` at
  $c = 0.2$; the current, mixed `M1` is not there.

The ruling on Options A–D stays with the co-Admirals.

## 6. Open points

- **Jakob's recheck of the z-scoring** (`ADR-0010`, "For the recheck"):
  - pure z-scores change both the balance between the two inputs and the
    strength of selection;
  - equal-range z-scores would change only the balance; they were tested
    at $N = 50$ but not on these figures.
- **The core port** (*updated 2026-12-18, eighth log entry*). Done:
  `sciencemodels/` now credits the perceived stocks with these inputs by
  default (`credit_inputs="logz1"`, `ADR-0010` item 5). The figures above
  were run with `ZModel`, which the port does not touch, so they stand
  as they are.
- **No refill-off figures** under `ADR-0010` (Paul, 2026-12-18).
- **Horizons.** Fig. 1b and Fig. 2 run 200 steps (2.5 generations), too
  short for selection to move the population much. Whether $\delta$ or
  the entry rate matters over 10 generations under the z-scored credit is
  not tested.
