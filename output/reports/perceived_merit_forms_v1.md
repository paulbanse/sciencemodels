---
title: "Perceived-merit functional forms v1: UE-0006 exploration sweep"
version: 1
date: 2026-12-14
revision-vehicle: strikethrough
revision-renders: "md, pdf, html"
tags: [perceived-merit, functional-forms, cobb-douglas, ces, gravity-kernel, leontief, softmax, ue-0006]
project: sciencemodels
---

**Version 1** (December 2026)

> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13).
> Exploration sweep parked in `UE-0006`; no model file was edited. Every
> number below is recomputed from `data/perceived_merit_forms_v1/cells/`
> by `scripts/perceived_merit_forms/analyse_perceived_merit_forms.py`.

# Method and gates

`PerceivedMeritModel(MyModel)` is a driver-side subclass
(`scripts/perceived_merit_forms/run_perceived_merit_forms.py`).  It overrides
the agent decision loop and supplies a vectorised candidate scorer; the
repository's `MyModel` and `Scientist` are untouched.

**Grid.** `beta` in {0.0, 0.2, 0.4, 0.6, 0.8, 1.0} x `delta` in
{0.0, 0.5, 1.0} x terrain in {mgstd5, noisypr5} x tier in
{M0 (static), M1 (ADR-0003 turnover)} x 12 functional forms x
10 seeds.  `H = 200` steps (ADR-0003 standard horizon);
864 cells x 10 seeds = 8640 runs.

**Clock and fixed parameters.** ADR-0003 canon: 1 step = 0.5 year,
`N = 20`, 20 x 20 torus, `epsilon = 0.1`, `harvest = 0.02`,
`gamma = 0.5**(1/10) = 0.933`, `tau_max = 80`; `M1` uses
`exit_mode = fixed_span` and `g = 0.25`, `M0` uses `exit_mode = none` and
`g = 0`.  `beta` is the common curiosity value (identity
`agent_generation_function`), so newcomers inherit the cell's `beta`.

**Arms.** `cd_centroid` is the canonical ADR-0006 Module 1 baseline.
`cd_linear_dist`, `cd_gravity_phi1/2`, `weighted_mean_global/local`,
`ces_rho-2/-1/0.5`, `leontief`, `max_star` and `cd_softmax` are the seven
parked alternatives (CES contributes three curvature points).  The CES and
Leontief endpoints `beta = 0` and `beta = 1` are evaluated as their limiting
forms (pure trendiness and pure perceived intrinsic merit respectively);
negative CES exponents clamp components at `1e-12`.  `cd_softmax` uses a
fixed `tau = 0.1`.

| Gate | Result |
| --- | --- |
| Formula identities | endpoint `T` of the linear blend equals canonical Cobb--Douglas at `delta = 0` and `delta = 1` (4 checks, worst difference 0.0) |
| Legacy endpoint identity | canonical Cobb--Douglas reproduces plain `MyModel` at `delta = 0` (`use_visibility_reward=False`) and `delta = 1` (`True`), seed for seed (2 endpoint checks (delta = 0, 1), worst difference 0.0) |
| Binding | every non-baseline arm moves at least 31 measured keys against cd_centroid at beta = 0.4, delta = 0.5 (40-step probe) |
| Schema | worker-written cell file: 4 rows, 84 columns, 0 required columns missing |
| Timing | 40-step probe: 0.13–0.16 s per run (single process); the full grid is embarrassingly parallel |

**Gross versus net.** 8640 runs, 864 cells, 10 seeds
per cell; every row is read back from the worker-written CSV before the
per-cell state file is written, and failed seeds are recorded rather than
dropped.

# Headline: grid means

Each entry averages all 18 `(beta, delta)` cells of the corresponding arm
over both terrains and both tiers, then over seeds.  `G` is the harvested
share of initial knowledge.

| form | harvest (grid) | Corr(P_out, M*) (grid) | wedge Δr (grid) | collapse index (grid) | move rate (grid) |
| ------------------ | ------ | ------ | ------ | ------ | ------ |
| CD, globalized centroid | 0.381 | +0.112 | +0.010 | 0.550 | 0.535 |
| CD, linear distance blend | 0.381 | +0.115 | +0.003 | 0.550 | 0.535 |
| CD, local gravity phi=1 | 0.383 | +0.121 | +0.107 | 0.520 | 0.432 |
| CD, local gravity phi=2 | 0.342 | +0.123 | +0.152 | 0.545 | 0.311 |
| linear mean, global-mean norm | 0.388 | +0.125 | +0.007 | 0.526 | 0.551 |
| linear mean, local min-max norm | 0.255 | +0.076 | +0.012 | 0.588 | 0.418 |
| CES rho=-2 | 0.272 | +0.113 | +0.010 | 0.624 | 0.434 |
| CES rho=-1 | 0.302 | +0.114 | +0.011 | 0.594 | 0.471 |
| CES rho=0.5 | 0.390 | +0.122 | +0.009 | 0.530 | 0.556 |
| Leontief weakest link | 0.259 | +0.120 | +0.006 | 0.549 | 0.419 |
| brightest-star trendiness | 0.388 | +0.155 | +0.108 | 0.338 | 0.481 |
| CD + Boltzmann choice (tau=0.1) | 0.397 | +0.149 | +0.013 | 0.376 | 0.600 |

The largest grid-mean harvest is **CD + Boltzmann choice (tau=0.1)** (0.397); the smallest is
**linear mean, local min-max norm** (0.255).  The highest grid-mean
`Corr(P_out, M*)` is **brightest-star trendiness** (+0.155); the lowest is
**linear mean, local min-max norm** (+0.076).  These grid means mix very different beta
profiles, so the family sections below resolve the shape.

# Family 1 — Epistemic goal G

Main cell: **mgstd5, M1, delta = 0.5**.  `G(beta)` is the harvested share;
`explored`, `mean M*` and `cum M*` average the six `beta` cells at
`delta = 0.5` (negative `M*` is the ideal-merit loss, so less negative is
better).

| form | G(β=0) | G(β=0.4) | G(β=0.8) | G(β=1) | explored | mean M* | cum M* |
| ------------------ | ------ | ------ | ------ | ------ | ------ | ------ | ------ |
| CD, globalized centroid | 0.035 | 0.655 | 0.678 | 0.678 | 0.338 | -0.000 | -0.007 |
| CD, linear distance blend | 0.034 | 0.656 | 0.678 | 0.678 | 0.338 | -0.000 | -0.007 |
| CD, local gravity phi=1 | 0.037 | 0.653 | 0.677 | 0.678 | 0.318 | -0.000 | -0.007 |
| CD, local gravity phi=2 | 0.034 | 0.602 | 0.675 | 0.678 | 0.294 | -0.000 | -0.009 |
| linear mean, global-mean norm | 0.036 | 0.667 | 0.663 | 0.678 | 0.342 | -0.000 | -0.006 |
| linear mean, local min-max norm | 0.036 | 0.077 | 0.679 | 0.678 | 0.327 | -0.000 | -0.012 |
| CES rho=-2 | 0.035 | 0.231 | 0.678 | 0.678 | 0.324 | -0.000 | -0.013 |
| CES rho=-1 | 0.035 | 0.304 | 0.679 | 0.678 | 0.328 | -0.000 | -0.011 |
| CES rho=0.5 | 0.035 | 0.666 | 0.678 | 0.678 | 0.341 | -0.000 | -0.006 |
| Leontief weakest link | 0.035 | 0.085 | 0.678 | 0.678 | 0.329 | -0.000 | -0.012 |
| brightest-star trendiness | 0.127 | 0.668 | 0.678 | 0.678 | 0.346 | -0.000 | -0.005 |
| CD + Boltzmann choice (tau=0.1) | 0.093 | 0.664 | 0.668 | 0.668 | 0.379 | -0.000 | -0.006 |

At the main cell the low-beta harvest runs from **0.034** (CD, linear distance blend) to
**0.127** (brightest-star trendiness); at `beta = 1` the spread is
**0.668** (CD + Boltzmann choice (tau=0.1)) to **0.678** (brightest-star trendiness).

Speed milestones at the main cell (`t10`/`t25` are the mean step at which
10%/25% of the initial stock is harvested, conditional on reaching the
threshold; `reached` is the fraction of `beta` cells that reach it):

| form | t10 (step) | reached 10% | t25 (step) | reached 25% |
| ------------------ | ------ | ------ | ------ | ------ |
| CD, globalized centroid | 17.120 | 0.833 | 44.540 | 0.833 |
| CD, linear distance blend | 17.140 | 0.833 | 44.560 | 0.833 |
| CD, local gravity phi=1 | 17.160 | 0.833 | 44.460 | 0.833 |
| CD, local gravity phi=2 | 25.020 | 0.833 | 61.220 | 0.833 |
| linear mean, global-mean norm | 16.880 | 0.833 | 42.100 | 0.833 |
| linear mean, local min-max norm | 15.700 | 0.667 | 38.800 | 0.500 |
| CES rho=-2 | 15.740 | 0.833 | 44.275 | 0.667 |
| CES rho=-1 | 16.560 | 0.833 | 41.125 | 0.667 |
| CES rho=0.5 | 16.500 | 0.833 | 41.600 | 0.833 |
| Leontief weakest link | 15.225 | 0.667 | 38.967 | 0.500 |
| brightest-star trendiness | 30.492 | 1.000 | 65.633 | 1.000 |
| CD + Boltzmann choice (tau=0.1) | 28.806 | 1.000 | 41.360 | 0.833 |

Robustness corner: **noisypr5, M0, delta = 1.0**.

| form | G(β=0) | G(β=0.4) | G(β=0.8) | G(β=1) | explored | mean M* | cum M* |
| ------------------ | ------ | ------ | ------ | ------ | ------ | ------ | ------ |
| CD, globalized centroid | 0.017 | 0.271 | 0.278 | 0.276 | 0.429 | -0.000 | -0.019 |
| CD, linear distance blend | 0.017 | 0.271 | 0.278 | 0.276 | 0.429 | -0.000 | -0.019 |
| CD, local gravity phi=1 | 0.024 | 0.254 | 0.277 | 0.276 | 0.391 | -0.000 | -0.022 |
| CD, local gravity phi=2 | 0.029 | 0.194 | 0.269 | 0.276 | 0.319 | -0.000 | -0.028 |
| linear mean, global-mean norm | 0.017 | 0.274 | 0.279 | 0.276 | 0.435 | -0.000 | -0.018 |
| linear mean, local min-max norm | 0.017 | 0.031 | 0.281 | 0.276 | 0.368 | -0.000 | -0.029 |
| CES rho=-2 | 0.017 | 0.251 | 0.277 | 0.276 | 0.431 | -0.000 | -0.021 |
| CES rho=-1 | 0.017 | 0.251 | 0.277 | 0.276 | 0.429 | -0.000 | -0.020 |
| CES rho=0.5 | 0.017 | 0.271 | 0.278 | 0.276 | 0.431 | -0.000 | -0.018 |
| Leontief weakest link | 0.017 | 0.053 | 0.276 | 0.276 | 0.382 | -0.000 | -0.029 |
| brightest-star trendiness | 0.048 | 0.276 | 0.276 | 0.276 | 0.428 | -0.000 | -0.017 |
| CD + Boltzmann choice (tau=0.1) | 0.046 | 0.277 | 0.279 | 0.276 | 0.556 | -0.000 | -0.018 |

![F1](../../data/perceived_merit_forms_v1/figures/F1_canonical_harvest_surfaces.png)

**Figure 1.** Canonical ADR-0006 harvest surface in `(beta, delta)`, one
panel per terrain x tier combination.  The Stage-2 cliff is visible as the
transition from the low-beta plateau to the high-beta plateau.

![F2](../../data/perceived_merit_forms_v1/figures/F2_harvest_vs_beta_all_arms.png)

**Figure 2.** Harvest against `beta` at `delta = 0.5` for all twelve arms,
one panel per terrain x tier.  The canonical baseline is the `CD,
globalized centroid` line.

# Family 2 — Proxy alignment and equity

Main cell: **mgstd5, M1, delta = 0.5**, averaged over the interior
`beta` in {0.2, 0.4, 0.6, 0.8}.  `Δr = Corr(P_out, M_local) -
Corr(P_out, M*)` is the relational wedge (positive = prestige tracks the
local yardstick better than the global frontier).

| form | Corr(P_out, M*) | Corr(P_van, M*) | Corr(P_out, M_local) | Δr | top-10% share |
| ------------------ | ------ | ------ | ------ | ------ | ------ |
| CD, globalized centroid | 0.011 | 0.074 | 0.025 | 0.014 | 0.216 |
| CD, linear distance blend | -0.020 | 0.065 | -0.012 | 0.008 | 0.214 |
| CD, local gravity phi=1 | 0.032 | 0.128 | 0.024 | -0.008 | 0.220 |
| CD, local gravity phi=2 | 0.045 | 0.136 | 0.104 | 0.059 | 0.230 |
| linear mean, global-mean norm | -0.033 | 0.028 | -0.018 | 0.015 | 0.215 |
| linear mean, local min-max norm | 0.093 | 0.128 | 0.056 | -0.037 | 0.590 |
| CES rho=-2 | 0.047 | 0.093 | 0.050 | 0.003 | 0.686 |
| CES rho=-1 | 0.013 | 0.069 | -0.018 | -0.031 | 0.534 |
| CES rho=0.5 | 0.044 | 0.110 | 0.066 | 0.021 | 0.218 |
| Leontief weakest link | 0.050 | 0.066 | 0.030 | -0.020 | 0.589 |
| brightest-star trendiness | 0.096 | 0.180 | 0.090 | -0.005 | 0.219 |
| CD + Boltzmann choice (tau=0.1) | 0.167 | 0.322 | 0.210 | 0.043 | 0.239 |

At the main cell the highest interior `Corr(P_out, M*)` is **CD + Boltzmann choice (tau=0.1)**
(+0.167) and the lowest is **linear mean, global-mean norm** (-0.033).

![F3](../../data/perceived_merit_forms_v1/figures/F3_canonical_alignment.png)

**Figure 3.** Canonical baseline alignment components against `beta` at
`delta = 0.5`.  `M*` is the ideal-merit benchmark; `M_local` is the 5-tile
local cross.

# Family 3 — Spatial and behavioural signature

Main cell: **mgstd5, M1, delta = 0.5**, averaged over the interior `beta`.
`collapse index` is the largest single-tile occupancy share at the final
step; `N_occ` is the number of distinct occupied tiles; `move rate` is the
mean fraction of agents that change tile per step.

| form | agent_avg_distance | collapse index | N_occ | move rate |
| ------------------ | ------ | ------ | ------ | ------ |
| CD, globalized centroid | 2.459 | 0.586 | 6.400 | 0.621 |
| CD, linear distance blend | 2.269 | 0.598 | 6.600 | 0.621 |
| CD, local gravity phi=1 | 2.658 | 0.651 | 4.050 | 0.493 |
| CD, local gravity phi=2 | 2.366 | 0.741 | 2.200 | 0.325 |
| linear mean, global-mean norm | 2.224 | 0.567 | 7.075 | 0.653 |
| linear mean, local min-max norm | 2.327 | 0.593 | 7.400 | 0.455 |
| CES rho=-2 | 1.382 | 0.747 | 4.350 | 0.384 |
| CES rho=-1 | 1.800 | 0.674 | 5.375 | 0.488 |
| CES rho=0.5 | 2.536 | 0.541 | 6.975 | 0.664 |
| Leontief weakest link | 2.879 | 0.556 | 9.100 | 0.459 |
| brightest-star trendiness | 4.035 | 0.515 | 5.325 | 0.547 |
| CD + Boltzmann choice (tau=0.1) | 4.202 | 0.285 | 11.925 | 0.713 |

At the main cell the collapse index runs from **0.285** (CD + Boltzmann choice (tau=0.1)) to
**0.747** (CES rho=-2).

![F4](../../data/perceived_merit_forms_v1/figures/F4_spatial_signature.png)

**Figure 4.** Collapse index and step-level move rate at `beta = 0.6`,
`delta = 0.5`, by arm (M1 only).

# Family 4 — Phase-transition geometry

`beta*` is the first `beta` at which harvest crosses 50% of its `beta = 1`
value (linear interpolation on the seed-averaged curve, then averaged over
`delta`; the full per-`delta` values are in
`analysis/geometry.csv`).  The **contour tilt** is the angle of the OLS
harvest plane `z = a + b beta + c delta` measured from the beta-axis:
`atan2(|b|, |c|)`, so 90 degrees means vertical contours (response depends
on `beta` only) and 0 degrees means horizontal contours (response depends on
`delta` only).

Cliff `beta*`:

| form | mgstd5 M0 | mgstd5 M1 | noisypr5 M0 | noisypr5 M1 |
| ------------------ | ------ | ------ | ------ | ------ |
| CD, globalized centroid | 0.12 | 0.12 | 0.12 | 0.13 |
| CD, linear distance blend | 0.12 | 0.12 | 0.13 | 0.13 |
| CD, local gravity phi=1 | 0.11 | 0.11 | 0.13 | 0.13 |
| CD, local gravity phi=2 | 0.21 | 0.18 | 0.30 | 0.24 |
| linear mean, global-mean norm | 0.11 | 0.11 | 0.11 | 0.12 |
| linear mean, local min-max norm | 0.49 | 0.49 | 0.49 | 0.49 |
| CES rho=-2 | 0.53 | 0.55 | 0.22 | 0.31 |
| CES rho=-1 | 0.42 | 0.42 | 0.22 | 0.31 |
| CES rho=0.5 | 0.11 | 0.11 | 0.11 | 0.12 |
| Leontief weakest link | 0.49 | 0.49 | 0.48 | 0.48 |
| brightest-star trendiness | 0.13 | 0.11 | 0.14 | 0.11 |
| CD + Boltzmann choice (tau=0.1) | 0.10 | 0.10 | 0.10 | 0.10 |

Contour tilt (degrees from the beta-axis):

| form | mgstd5 M0 | mgstd5 M1 | noisypr5 M0 | noisypr5 M1 |
| ------------------ | ------ | ------ | ------ | ------ |
| CD, globalized centroid | 89.6 | 89.3 | 90.0 | 89.6 |
| CD, linear distance blend | 89.6 | 89.3 | 90.0 | 89.6 |
| CD, local gravity phi=1 | 89.3 | 88.7 | 88.5 | 89.3 |
| CD, local gravity phi=2 | 86.0 | 87.8 | 87.6 | 89.6 |
| linear mean, global-mean norm | 87.6 | 89.0 | 88.6 | 89.9 |
| linear mean, local min-max norm | 88.7 | 88.3 | 89.1 | 89.2 |
| CES rho=-2 | 89.3 | 89.9 | 87.8 | 88.1 |
| CES rho=-1 | 89.5 | 89.6 | 88.9 | 89.2 |
| CES rho=0.5 | 88.9 | 89.1 | 89.9 | 89.4 |
| Leontief weakest link | 89.2 | 89.0 | 89.0 | 89.1 |
| brightest-star trendiness | 82.9 | 85.5 | 77.2 | 81.2 |
| CD + Boltzmann choice (tau=0.1) | 88.3 | 88.0 | 89.4 | 89.4 |

![F5](../../data/perceived_merit_forms_v1/figures/F5_phase_geometry.png)

**Figure 5.** Estimated Stage-2 cliff and OLS contour tilt across arms and
terrain x tier combinations.

# Reading

- **The cliff survives, its location moves.** A finite Stage-2 cliff appears
  in **48/48** arm x terrain x tier planes.  It
  sits at `beta*` around **0.12** in the curvature-rich group
  (canonical, linear blend, gravity `phi=1`, CES `rho=0.5`, global-mean
  linear, softmax, brightest star) and around **0.39** in the
  complementarity group (gravity `phi=2`, negative-rho CES, Leontief, local
  min-max).  Complementarity therefore raises the amount of intrinsic-merit
  weight needed to rescue harvest; it does not abolish the transition.
- **Vertical contours are robust.** The harvest-contour tilt spans
  **77.2 to 90.0 degrees**, with **47/48** planes within 10
  degrees of vertical.  The one exception is the brightest-star arm on the
  rough terrain at `M0` (77.2 degrees), where
  extremal trendiness starts to give `delta` a visible role.
- **Legacy linear blending is not an improvement.** At the main cell the
  canonical geometric blend reaches `Corr(P_out, M*)` **+0.011**
  against **-0.020** for the legacy
  arithmetic blend; over the whole grid the two are
  **+0.112** and **+0.115**.  The
  `ADR-0006` interior-`delta` change is essentially neutral over the grid and
  clearly favourable at this cell.
- **Stochastic choice improves alignment and spreads the cohort.**
  `cd_softmax` keeps the canonical valuation and changes only the move rule.
  At the main cell it raises interior `Corr(P_out, M*)` from
  **+0.011** to
  **+0.167**, lowers the collapse
  index from **0.586** to
  **0.285**, and raises the
  low-beta harvest from **0.035** to
  **0.093**.  Deterministic lock-in is therefore not
  required for the headline patterns, and replacing it does not hurt them.
- **Among the valuation/aggregation alternatives, extremal trendiness is
  the strongest spatial fix.** The brightest-star arm raises the low-beta
  harvest from **0.035** (canonical) to
  **0.127**, raises interior
  `Corr(P_out, M*)` from **+0.011** to
  **+0.096**, and lowers the collapse
  index from **0.586** to
  **0.515**, while keeping a finite
  cliff near **0.12**.  The softmax arm
  improves the same three main-cell metrics (above) but changes the choice
  rule; among arms that keep greedy choice, brightest star is the clearest
  win.
- **Equity separates the complementarity arms.** The top-10% prestige share
  at the main cell is **0.216**
  for the canonical baseline, but
  **0.590** for local
  min-max, **0.686** for CES
  `rho=-2`, and **0.589** for
  Leontief.  Their alignment is not uniformly worse; the concentration of
  prestige is.

# Files

- Driver: `scripts/perceived_merit_forms/run_perceived_merit_forms.py`
- Analysis and report generator:
  `scripts/perceived_merit_forms/analyse_perceived_merit_forms.py`
- Runs: `data/perceived_merit_forms_v1/cells/` (one CSV per cell)
- Aggregates: `data/perceived_merit_forms_v1/analysis/`
- Figures: `data/perceived_merit_forms_v1/figures/`
- Probe: `data/perceived_merit_forms_v1/probe/probe_results.json`

# Caveats

- Model-internal exploration only; no empirical calibration (owner ruling
  2026-11-13).
- The Leontief and CES endpoints are limiting forms, not interior
  evaluations; they are flagged in the arm definitions above.
- `cd_softmax` fixes `tau = 0.1`; the Boltzmann arm is therefore one point
  on a temperature axis, not a temperature sweep.
- The global-mean normalisation of `weighted_mean_global` uses the mean
  trendiness over all agents' five-tile candidate sets at the start of each
  step; the local variant min-max normalises within each agent's five
  candidates.  Both choices are implementation decisions, stated here so
  the comparison is auditable.
- `beta*` is defined against the seed-averaged curve and may be censored at
  the grid boundary (0.0 means the cliff lies at or below `beta = 0`; a
  dash means no 50% crossing was found).
