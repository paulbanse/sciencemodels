---
title: "CONT11 - The CONT10 key figures rerun under ADR-0009 (M1 = evolutionary standard population, N = 50)"
author: "Paul (request and rulings), Claude (runs and synthesis)"
date: "2026-12-15"
tags: [contribution, key-figures, adr-0009, adr-0008, m1, m2, evolution, random-cells, not-calibrated]
project: "sciencemodels"
---

- **Source:** Paul's request of 2026-12-15: make the `M1` specification use
  the defaults of the evolutionary line (entry rate, retirement, mutation,
  founders' curiosity) and rerun the figures of `CONT10` under it.
- **Date:** 2026-12-15
- **Model tiers:** `M0` (unchanged), `M1` and `M2` as defined by `ADR-0009`.
- **Related:**
  - `AdmiralsLog/decisions/accepted/ADR-0009-m1-follows-evolutionary-standard.md`
  - `AdmiralsLog/decisions/accepted/ADR-0008-standard-evolutionary-run.md`
  - `AdmiralsLog/decisions/ADR-0007-downstream-constructs.md`
  - `AdmiralsLog/contributions/CONT10-updated-key-figures-v2.md`
  - `AdmiralsLog/bugs/resolved/BUG-0008-staggered-exit-grows-population.md`
  - `scripts/adr0009_m1/`, `data/adr0009_m1_v1/`
- **Spawned:** none

> **Model-internal, not calibrated.** All numbers come from
> `data/adr0009_m1_v1/summary_stats.json` (4,226 runs). `CONT10` values are
> quoted from `CONT10`'s own tables ($N = 50$ columns). Harvest is total
> harvest over the initial stock, as in `CONT10`.

## Summary

- **What changed.** `M1` and `M2` are now populations, not points on a
  curiosity axis:
  - founders' curiosity $U(0, 1)$;
  - newcomers inherit their supervisor's curiosity plus mutation, SD 0.1;
  - $N = 50$ held constant by `fixed_span`, $g = 0.625$;
  - supervisors drawn on the `ADR-0007` §A.2 peer-view fitness.

  `M1_staggered` is gone (`ADR-0009` item 4). The Paper 2 runs use mutation
  SD 0.1 instead of 0.05.
- **Checks.**
  - The probe gates pass: $N = 50$ at every step, 250 arrivals in 400 steps,
    mutation SD 0.102 on inherited curiosity.
  - The unchanged `M0` runs reproduce 95 of 98 published `CONT10` values
    within rounding. The 3 exceptions are all the time-mean
    Corr(prestige, ideal merit) of `M0` (§2).
  - The Paper 2 `control` arms, which draw no mutation, match `CONT10`
    exactly.
- **`M1` keeps its mean curiosity near the founders' 0.5 over 400 steps**:
  - `off`: it ends at $0.441 \pm 0.160$, with 26% of scientists at or below
    0.2;
  - `random_cells`: $0.517 \pm 0.169$, with 20%.
- **Prestige tracks ideal merit better in the new `M1` and `M2`.**
  - `M1` under `off`: Corr = $+0.206$, against $+0.051$ for `CONT10`'s
    `M1_fixed` at $\xi = 0.5$.
  - The `M2` ($\lambda = 0$) inversion of `CONT10` ($-0.206$) is gone:
    $+0.106$.
  - The change bundles three design changes (mixed founders, inheritance,
    supervisor rule), so it is not attributed to any one of them.
- **Paper 2 under mutation SD 0.1.** The `CONT10` ordering holds:
  - $\omega = 0$ selects curiosity up (0.69–0.72);
  - $\omega = 1$ selects it down (0.14–0.16);
  - the peer view (= `M1`) lies between them;
  - lotteries restore discovery after the paradigm shock.

  Two numbers move:
  - the visibility arms bottom out slightly higher (0.14–0.16 against
    0.11–0.14);
  - the peer view drifts further down under `off` (0.250 against 0.316 on
    `mgstd5`).

## 1. What changed against `CONT10`

| | `CONT10` | `CONT11` |
| --- | --- | --- |
| $N$ | 20 and 50 | 50 |
| `M0` | $c = 1 - \xi$, closed cohort | unchanged |
| `M1` founders | all at $c = 1 - \xi$ | $U(0, 1)$ |
| `M1` newcomers | same $c$ | supervisor's $c$ + $\mathcal{N}(0, 0.1^2)$, clipped |
| `M1` supervisor draw | roulette on `prestige_vanishing` | roulette on §A.2 peer-view fitness ($\gamma = 0.933$) |
| `M1` retirement | `fixed_span` and `age_hazard_staggered` | `fixed_span` |
| `M2` | `M1` turnover + dyadic layer | `M1` (`ADR-0009`) + dyadic layer |
| Seeds for `M1`, `M2` | 10 per $\xi$ point | 40 per cell (no $\xi$ axis) |
| Paper 2 mutation SD | 0.05 | 0.1 |
| Refill | `off` and `random_cells` | same (`off` is a declared departure) |

Departures from the `ADR-0009` standard are stored with every run
(`adr0009_departures` in the CSVs): the `off` refill arms, the $0.5\times$
and $2\times$ entry rates of Fig. 2, and the Paper 2 selection arms.

The run worker and the `M0`/Paper 2 plotters are `CONT10`'s
(`scripts/adr0007_recalc/`, reused read-only). The new code is in
`scripts/adr0009_m1/`:

- `standard.py`: the `M1` standard, read from `ADR-0008`'s `BASELINE`;
- `probe.py`: the gates;
- `run_m1_suite.py`: the runs, checkpointed per run;
- `plot_m1_figures.py`: Figs. 1, 1b, 2 and 18, and the `M0` check.

## 2. Checks

- **Probe gates** (`data/adr0009_m1_v1/probe.json`):
  - population 50 at every step;
  - founders' curiosity from 0.086 to 0.973;
  - 250 arrivals in 400 steps ($g = 0.625$);
  - SD of child minus supervisor curiosity 0.102 (145 interior pairs);
  - in the non-heritable control, the correlation between supervisor and
    child curiosity is $-0.002$.
- **Stock conservation** under `random_cells`: largest error $4.2 \times 10^{-15}$.
- **`M0` against `CONT10`** ($N = 50$): 95 of 98 published values match
  within rounding:
  - Fig. 1 harvest and correlations;
  - Fig. 3 snapshots, including cluster sizes;
  - Fig. 4 trajectories;
  - Fig. 5 discovery times and correlations;
  - Fig. 6 inequality and alignment.

  The 3 exceptions are all the time-mean Corr(prestige, ideal merit) of
  `M0`:
  - at $\xi = 0.9$ under `off`: $+0.065$ against $+0.066$;
  - the Fig. 1b tilt angles of that correlation: $8.40°$ against $8.24°$,
    and $58.56°$ against $57.68°$.

  Harvest matches in every compared cell, so the runs themselves agree. At
  $\xi = 0.9$ this correlation is undefined on 35–44% of steps (clustered
  scientists, zero variance; 3 seeds checked), and whether a step counts
  as zero variance is an exact floating-point test. That is consistent
  with a difference between the machine that produced `CONT10` and this
  one; not proven.
- **Paper 2 `control` arms** (no inheritance, so no mutation is drawn) match
  `CONT10` exactly in all 8 cells: end curiosity, harvest, shock latency and
  peak mass mined.

## 3. Paper 1

### 3.1 Figures 1 and 18: `M0` along $\xi$, `M1` and `M2` as populations (`mgstd5`)

`M1` runs 400 steps, `M0` and `M2` 200 (as in `CONT10`), so `M1`'s harvest
is not directly comparable with the other two. Each population is drawn as a
band (mean and 95% CI over 40 seeds), with a marker at
$\xi_{\text{eff}} = 1 - \bar{c}$, $\bar{c}$ being the time-mean of the
population's mean curiosity.

| Refill | Tier | Harvest (mean ± CI) | Corr$(P_{\text{out}}, M^*)$ | Time-mean $\bar{c}$ | $\xi_{\text{eff}}$ | $\bar{c}$ at end ± SD | Share $c \le 0.2$ at end | Team size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `off` | `M1` | `0.951 ± 0.005` | `+0.206 ± 0.022` | `0.490` | `0.51` | `0.441 ± 0.160` | `0.26` | `4.23` |
| `off` | `M2_l1` | `0.851 ± 0.011` | `+0.172 ± 0.030` | `0.516` | `0.48` | `0.527 ± 0.113` | `0.18` | `2.78` |
| `off` | `M2_l0` | `0.852 ± 0.012` | `+0.106 ± 0.041` | `0.510` | `0.49` | `0.499 ± 0.132` | `0.20` | `3.20` |
| `random_cells` | `M1` | `1.916 ± 0.040` | `+0.044 ± 0.027` | `0.523` | `0.48` | `0.517 ± 0.169` | `0.20` | `3.78` |
| `random_cells` | `M2_l1` | `1.164 ± 0.022` | `+0.060 ± 0.028` | `0.525` | `0.47` | `0.554 ± 0.133` | `0.15` | `2.96` |
| `random_cells` | `M2_l0` | `1.190 ± 0.021` | `+0.069 ± 0.023` | `0.526` | `0.47` | `0.550 ± 0.128` | `0.16` | `3.31` |

For comparison, `M0` and the `CONT10` tiers at $\xi = 0.1 / 0.5 / 0.9$:

| Refill | Tier | Harvest | Corr$(P_{\text{out}}, M^*)$ |
| :--- | :--- | :---: | :---: |
| `off` | `M0` (`CONT11`) | `0.878 / 0.877 / 0.586` | `+0.204 / +0.153 / +0.065` |
| `off` | `CONT10` `M1_fixed` | `0.961 / 0.960 / 0.770` | `+0.055 / +0.051 / +0.044` |
| `off` | `CONT10` `M2_l1` | `0.878 / 0.875 / 0.572` | `+0.038 / +0.029 / +0.104` |
| `off` | `CONT10` `M2_l0` | `0.879 / 0.876 / 0.597` | `-0.127 / -0.206 / +0.001` |
| `random_cells` | `M0` (`CONT11`) | `1.264 / 1.228 / 0.648` | `+0.119 / +0.133 / +0.077` |
| `random_cells` | `CONT10` `M1_fixed` | `2.043 / 1.942 / 0.887` | `+0.024 / +0.006 / +0.047` |
| `random_cells` | `CONT10` `M2_l1` | `1.225 / 1.203 / 0.662` | `+0.060 / +0.067 / +0.092` |
| `random_cells` | `CONT10` `M2_l0` | `1.243 / 1.221 / 0.636` | `+0.104 / +0.134 / +0.018` |

- **Harvest.** The populations sit at $\xi_{\text{eff}} \approx 0.5$, on
  the plateau. `M1` harvests about what `CONT10`'s homogeneous `M1_fixed`
  did at $\xi = 0.5$: 0.951 against 0.960 (`off`), 1.916 against 1.942
  (`random_cells`).
- **Alignment.** Under `off`, `M1`'s Corr(prestige, ideal merit) is
  $+0.206$:
  - four times `CONT10`'s `M1_fixed` at $\xi = 0.5$;
  - level with `M0` at $\xi = 0.1$.

  Under `random_cells` it is $+0.044$, against $+0.006$. All `M2` arms are
  positive. `CONT10`'s prestige-matching `M2_l0` was at $-0.206$ (`off`,
  $\xi = 0.5$); it is at $+0.106$ here. The mixed-cohort advantage of `M0`
  (`CONT10` Fig. 5) points the same way. Which of the three changes carries
  the gain is not separated here.

![Paper 1, Figure 1 under ADR-0009](../../data/adr0009_m1_v1/figures/P1_Fig1_two_stage_scale.png)

![Paper 1, Figure 18 under ADR-0009](../../data/adr0009_m1_v1/figures/P1_Fig18_m2_visibility_axis.png)

### 3.2 Figure 1b: prestige weight $\delta$ in trendiness

`M0` keeps its $\xi \times \delta$ heatmap. `M1` has no $\xi$ axis and is
shown along $\delta$ (40 seeds per point, 200 steps).

| Refill | `M0` harvest tilt | `M0` Corr tilt | `M1` harvest $\delta = 0 / .5 / 1$ | Slope per $\delta$ | `M1` Corr $\delta = 0 / .5 / 1$ | Slope per $\delta$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `off` | `1.38°` | `8.40°` | `0.851 / 0.854 / 0.856` | `+0.0043` | `+0.253 / +0.234 / +0.212` | `-0.0413` |
| `random_cells` | `0.62°` | `58.56°` | `1.203 / 1.206 / 1.211` | `+0.0088` | `+0.051 / +0.068 / +0.058` | `+0.0047` |

$\delta$ stays nearly inert for harvest. In `M1` under `off`, a higher
prestige weight lowers alignment by 0.041 over the full range of $\delta$;
under `random_cells` there is no trend.

![Paper 1, Figure 1b under ADR-0009](../../data/adr0009_m1_v1/figures/P1_Fig1b_attraction_heatmap.png)

### 3.3 Figure 2: ideal-merit loss and the entry rate (`M1`)

The entry rate is varied around the standard ($0.5\times$, $1\times$,
$2\times$ of $g = 0.625$; the other two are declared departures). 40 seeds,
200 steps.

| Refill | Entry rate | Terminal loss $\delta = 1 / 0$ | Cumulative loss $\delta = 1 / 0$ |
| :--- | :--- | :---: | :---: |
| `off` | `0.5×` ($g = 0.3125$) | `0.0003 / 0.0004` | `0.289 / 0.307` |
| `off` | `1×` ($g = 0.625$) | `0.0004 / 0.0005` | `0.292 / 0.322` |
| `off` | `2×` ($g = 1.25$) | `0.0006 / 0.0007` | `0.347 / 0.388` |
| `random_cells` | `0.5×` ($g = 0.3125$) | `0.0174 / 0.0173` | `2.879 / 2.881` |
| `random_cells` | `1×` ($g = 0.625$) | `0.0168 / 0.0166` | `2.738 / 2.754` |
| `random_cells` | `2×` ($g = 1.25$) | `0.0175 / 0.0175` | `2.919 / 2.919` |

- Under `off`, the cumulative loss rises with faster turnover (0.292 at the
  standard, 0.347 at $2\times$, $\delta = 1$), and $\delta = 0$ loses
  slightly more than $\delta = 1$.
- Under `random_cells`, there is no trend in the entry rate or in $\delta$.
- For scale: `CONT10`'s homogeneous `M1_fixed` lost 0.168 at $\xi = 0$ and
  0.621 at $\xi = 0.6$ (`off`, standard rate). The mixed population lies
  between them.

![Paper 1, Figure 2 under ADR-0009](../../data/adr0009_m1_v1/figures/P1_Fig2_welfare_loss.png)

### 3.4 Figures 3–6: `M0` (unchanged)

These reproduce `CONT10`'s $N = 50$ plates (§2); the numbers are in `CONT10`
§§3.4–3.7.

![Paper 1, Figure 3](../../data/adr0009_m1_v1/figures/P1_Fig3_spatial_snapshots.png)

![Paper 1, Figure 4](../../data/adr0009_m1_v1/figures/P1_Fig4_temporal_trajectories.png)

![Paper 1, Figure 5](../../data/adr0009_m1_v1/figures/P1_Fig5_mixed_vs_homog.png)

![Paper 1, Figure 6](../../data/adr0009_m1_v1/figures/P1_Fig6_equality_lifecycle.png)

## 4. Paper 2, Section 4 (mutation SD 0.1)

All arms run on the `M1` standard: 800 steps (10 generations), 15 seeds.
The `peer_default` arm is the `M1` standard itself. At step 400 its mean
curiosity (0.445, `mgstd5`, `off`, Fig. 5 runs) agrees with the 400-step
`M1` of Fig. 1 (0.441).

### 4.1 Figure 3: selection by evaluator

| Landscape | Refill | Arm | $\bar{c}_{800} \pm$ SD | `CONT10` (SD 0.05) | Share $c \le 0.2$ (0.1 / 0.05) | Harvest (0.1 / 0.05) | Corr$(P_{\text{van}}, M^*)$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `mgstd5` | `off` | `omega0_output` | `0.688 ± 0.120` | `0.739 ± 0.109` | `0.06 / 0.02` | `0.993 / 0.993` | `+0.199` |
| `mgstd5` | `off` | `peer_default` | `0.250 ± 0.141` | `0.316 ± 0.200` | `0.51 / 0.43` | `0.991 / 0.991` | `+0.409` |
| `mgstd5` | `off` | `omega05_blend` | `0.317 ± 0.097` | `0.371 ± 0.199` | `0.36 / 0.33` | `0.992 / 0.992` | `+0.419` |
| `mgstd5` | `off` | `omega1_vis` | `0.141 ± 0.046` | `0.113 ± 0.038` | `0.70 / 0.79` | `0.988 / 0.987` | `+0.451` |
| `mgstd5` | `off` | `control` | `0.491 ± 0.043` | `0.491 ± 0.043` | `0.21 / 0.21` | `0.993 / 0.993` | `+0.340` |
| `mgstd5` | `random_cells` | `omega0_output` | `0.718 ± 0.127` | `0.738 ± 0.129` | `0.05 / 0.02` | `3.601 / 3.588` | `+0.144` |
| `mgstd5` | `random_cells` | `peer_default` | `0.469 ± 0.231` | `0.468 ± 0.281` | `0.27 / 0.33` | `3.380 / 3.350` | `+0.116` |
| `mgstd5` | `random_cells` | `omega05_blend` | `0.531 ± 0.158` | `0.448 ± 0.165` | `0.19 / 0.22` | `3.461 / 3.390` | `+0.144` |
| `mgstd5` | `random_cells` | `omega1_vis` | `0.140 ± 0.048` | `0.108 ± 0.053` | `0.71 / 0.84` | `2.783 / 2.660` | `+0.055` |
| `mgstd5` | `random_cells` | `control` | `0.492 ± 0.050` | `0.492 ± 0.050` | `0.21 / 0.21` | `3.515 / 3.515` | `+0.145` |
| `noisypr5` | `off` | `omega0_output` | `0.700 ± 0.056` | `0.701 ± 0.120` | `0.03 / 0.02` | `0.903 / 0.903` | `+0.199` |
| `noisypr5` | `off` | `peer_default` | `0.305 ± 0.180` | `0.412 ± 0.290` | `0.47 / 0.38` | `0.889 / 0.891` | `+0.359` |
| `noisypr5` | `off` | `omega05_blend` | `0.402 ± 0.092` | `0.421 ± 0.107` | `0.28 / 0.19` | `0.900 / 0.900` | `+0.345` |
| `noisypr5` | `off` | `omega1_vis` | `0.148 ± 0.042` | `0.121 ± 0.050` | `0.71 / 0.79` | `0.862 / 0.835` | `+0.393` |
| `noisypr5` | `off` | `control` | `0.505 ± 0.032` | `0.505 ± 0.032` | `0.20 / 0.20` | `0.902 / 0.902` | `+0.274` |
| `noisypr5` | `random_cells` | `omega0_output` | `0.700 ± 0.087` | `0.695 ± 0.159` | `0.03 / 0.04` | `2.984 / 2.990` | `+0.298` |
| `noisypr5` | `random_cells` | `peer_default` | `0.431 ± 0.256` | `0.407 ± 0.290` | `0.35 / 0.37` | `2.770 / 2.715` | `+0.275` |
| `noisypr5` | `random_cells` | `omega05_blend` | `0.537 ± 0.158` | `0.508 ± 0.183` | `0.16 / 0.19` | `2.864 / 2.906` | `+0.291` |
| `noisypr5` | `random_cells` | `omega1_vis` | `0.162 ± 0.100` | `0.139 ± 0.084` | `0.68 / 0.75` | `2.216 / 2.245` | `+0.246` |
| `noisypr5` | `random_cells` | `control` | `0.514 ± 0.042` | `0.514 ± 0.042` | `0.19 / 0.19` | `2.956 / 2.956` | `+0.291` |

- The larger mutation keeps more spread at the bottom:
  - pure visibility ($\omega = 1$) ends at 0.14–0.16 instead of 0.11–0.14;
  - 68–71% of scientists at or below 0.2, instead of 75–84%;
  - the spread of the end point across seeds is smaller in 13 of the 16
    arms that inherit.
- Under `off`, the peer view (the `M1` standard) drifts further down:
  - 0.250 against 0.316 on `mgstd5`, and 0.305 against 0.412 on
    `noisypr5`;
  - about half the scientists end at or below 0.2.
- Under `random_cells` it stays near the founders' mean: 0.469 and 0.431.
- Harvest moves by at most 0.12 of the initial stock. The largest change
  is $\omega = 1$ on `mgstd5` with `random_cells` (2.783 against 2.660).

![Paper 2, Section 4, Figure 3 under ADR-0009](../../data/adr0009_m1_v1/figures/P2_Fig3_selection_bifurcation.png)

### 4.2 Figure 4: retention $\gamma$ at $\omega = 1$, and the planner's tipping point $\omega^*$

| Landscape | Refill | $\bar{c}_{800}$ at $\omega = 1$, $\gamma = 0 / .5 / .933$ | `CONT10` | $\omega^*$ | `CONT10` $\omega^*$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `mgstd5` | `off` | `0.130 / 0.126 / 0.141` | `0.113 / 0.114 / 0.113` | `0.326` | `0.372` |
| `mgstd5` | `random_cells` | `0.133 / 0.152 / 0.140` | `0.101 / 0.116 / 0.108` | `0.545` | `0.469` |
| `noisypr5` | `off` | `0.138 / 0.142 / 0.148` | `0.127 / 0.120 / 0.121` | `0.363` | `0.403` |
| `noisypr5` | `random_cells` | `0.172 / 0.171 / 0.162` | `0.145 / 0.127 / 0.139` | `0.524` | `0.507` |

- **Retention $\gamma$.** It still does not rescue a pure-visibility
  evaluator: all three retentions end at 0.13–0.17.
- **Tipping point $\omega^*$** (the visibility share at which the mean
  curiosity at step 800 crosses 0.5) moves apart by refill mode:
  - lower under `off`: 0.33 and 0.36, against 0.37 and 0.40;
  - higher under `random_cells`: 0.545 and 0.524, against 0.469 and 0.507.
- On `mgstd5` with `random_cells` the curve is not monotone (0.599 at
  $\omega = 0.3$, 0.613 at $0.4$); the first crossing below 0.5 is taken.

![Paper 2, Section 4, Figure 4 under ADR-0009](../../data/adr0009_m1_v1/figures/P2_Fig4_decay_and_tipping.png)

### 4.3 Figure 5: paradigm shock (+0.50 peak at $t = 400$)

| Landscape | Refill | Arm | $\bar{c}_{400}$ (0.1 / 0.05) | Latency, steps (0.1 / 0.05) | Peak mass mined (0.1 / 0.05) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `mgstd5` | `off` | `omega0_output` | `0.688 / 0.734` | `8.5 / 7.9` | `0.888 / 0.888` |
| `mgstd5` | `off` | `control` | `0.508 / 0.508` | `8.5 / 8.5` | `0.887 / 0.887` |
| `mgstd5` | `off` | `peer_default` | `0.445 / 0.471` | `10.1 / 9.5` | `0.873 / 0.877` |
| `mgstd5` | `off` | `omega05_blend` | `0.440 / 0.455` | `8.8 / 9.8` | `0.882 / 0.881` |
| `mgstd5` | `off` | `omega1_vis_g933` | `0.219 / 0.207` | `21.5 / 29.1` | `0.835 / 0.813` |
| `mgstd5` | `off` | `omega1_vis_g0` | `0.200 / 0.194` | `20.3 / 24.3` | `0.834 / 0.812` |
| `mgstd5` | `off` | `omega1_lottery` | `0.488 / 0.475` | `8.5 / 8.7` | `0.885 / 0.884` |
| `mgstd5` | `random_cells` | `omega0_output` | `0.714 / 0.713` | `13.5 / 18.5` | `0.673 / 0.691` |
| `mgstd5` | `random_cells` | `control` | `0.491 / 0.491` | `17.1 / 17.1` | `0.667 / 0.667` |
| `mgstd5` | `random_cells` | `peer_default` | `0.512 / 0.474` | `27.3 / 23.7` | `0.681 / 0.671` |
| `mgstd5` | `random_cells` | `omega05_blend` | `0.546 / 0.495` | `22.1 / 17.3` | `0.690 / 0.677` |
| `mgstd5` | `random_cells` | `omega1_vis_g933` | `0.251 / 0.225` | `46.3 / 75.7` | `0.630 / 0.572` |
| `mgstd5` | `random_cells` | `omega1_vis_g0` | `0.187 / 0.172` | `58.9 / 59.7` | `0.641 / 0.573` |
| `mgstd5` | `random_cells` | `omega1_lottery` | `0.461 / 0.460` | `16.7 / 25.1` | `0.682 / 0.684` |
| `noisypr5` | `off` | `omega0_output` | `0.660 / 0.598` | `5.1 / 5.9` | `0.850 / 0.851` |
| `noisypr5` | `off` | `control` | `0.489 / 0.489` | `5.8 / 5.8` | `0.849 / 0.849` |
| `noisypr5` | `off` | `peer_default` | `0.456 / 0.448` | `7.8 / 8.3` | `0.835 / 0.828` |
| `noisypr5` | `off` | `omega05_blend` | `0.483 / 0.468` | `6.2 / 8.1` | `0.846 / 0.844` |
| `noisypr5` | `off` | `omega1_vis_g933` | `0.223 / 0.190` | `21.3 / 43.1` | `0.791 / 0.759` |
| `noisypr5` | `off` | `omega1_vis_g0` | `0.195 / 0.186` | `25.3 / 43.7` | `0.800 / 0.762` |
| `noisypr5` | `off` | `omega1_lottery` | `0.542 / 0.538` | `5.9 / 5.8` | `0.852 / 0.848` |
| `noisypr5` | `random_cells` | `omega0_output` | `0.624 / 0.612` | `9.0 / 10.3` | `0.703 / 0.706` |
| `noisypr5` | `random_cells` | `control` | `0.513 / 0.513` | `14.0 / 14.0` | `0.707 / 0.707` |
| `noisypr5` | `random_cells` | `peer_default` | `0.489 / 0.475` | `16.5 / 16.8` | `0.726 / 0.704` |
| `noisypr5` | `random_cells` | `omega05_blend` | `0.480 / 0.542` | `17.3 / 15.7` | `0.709 / 0.722` |
| `noisypr5` | `random_cells` | `omega1_vis_g933` | `0.280 / 0.286` | `32.7 / 34.9` | `0.639 / 0.623` |
| `noisypr5` | `random_cells` | `omega1_vis_g0` | `0.303 / 0.284` | `51.5 / 35.6` | `0.631 / 0.650` |
| `noisypr5` | `random_cells` | `omega1_lottery` | `0.531 / 0.531` | `12.7 / 14.7` | `0.697 / 0.701` |

- **Pure visibility ($\omega = 1$, $\gamma = 0.933$) still finds the new
  peak late.** Its latency relative to $\omega = 0$:

  | Landscape, refill | Mutation SD 0.1 | `CONT10` (SD 0.05) |
  | --- | --- | --- |
  | `mgstd5`, `off` | 2.5× | 3.7× |
  | `noisypr5`, `off` | 4.2× | 7.3× |
  | `mgstd5`, `random_cells` | 3.4× | 4.1× |
  | `noisypr5`, `random_cells` | 3.6× | 3.4× |

- **The lottery** ($f_{\text{lot}} = 1$) brings latency back to the level
  of the control in all four cells: 8.5, 5.9, 16.7 and 12.7 steps, against
  8.5, 5.8, 17.1 and 14.0.

![Paper 2, Section 4, Figure 5 under ADR-0009](../../data/adr0009_m1_v1/figures/P2_Fig5_paradigm_shock.png)

## 5. Open points

- **Flagged for joint review** (`ADR-0009`, Consequences):
  - the `M1` supervisor rule (§A.2 peer view instead of `ADR-0007` §A.1
    `prestige_vanishing`);
  - the settled parts of `ADR-0007` §A.3 (mutation SD 0.10, $N = 50$);
  - the `M1` items of `ADR-0003`;
  - the drafts that use the earlier `M1`.
- **Not separated:** which of the three `M1` changes (mixed founders,
  inheritance, supervisor rule) raises the prestige–merit alignment (§3.1).
  One run set per change would separate them.
- **`BUG-0008`:** `age_hazard_staggered` grows the population when $g > 0$.
  It touches every stored `M1_staggered` result. Resolved the same day: the
  core now refuses the age-hazard modes with $g > 0$, and the stored results
  stay as they are.
