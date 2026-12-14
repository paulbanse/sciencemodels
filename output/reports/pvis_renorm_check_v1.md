---
title: "pvis renormalization check v1: legacy vs canonical ADR-0006 Module 2 recognition"
version: 1
date: 2026-12-14
tags: [pvis, prestige-visibility, adr-0006, module-2, darwinian, evolution, dyadic, diagnostic]
project: sciencemodels
---

**Version 1** (December 2026)

> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13).
> Isolated diagnostic sweep. No file under `sciencemodels/`, `drafts/` or the
> existing `darwinian_*` / `evolution_v1*` archives was edited. All numbers
> below are recomputed from `data/pvis_renorm_check_v1/`.

# Method and probe gate

`RenormScientist` is a driver-side subclass of `Scientist` with a
`pvis_mode` toggle.  It is installed at runtime in the worker processes; the
repository model is untouched.

- `legacy_unnorm`: exact pre-ADR-0006 formula
  `mean_{a' != a}(value**c_a' * visibility**(1-c_a'))`.
- `canonical_norm`: live ADR-0006 Module 2 formula
  `mean_{a' != a}((value/(h*avg_k))**c_a' * visibility**(1-c_a'))`.

| Gate | Result |
| --- | --- |
| Formula binding | legacy and canonical formulas match their closed forms exactly on a controlled state (legacy 0.356692, canonical 1.391780); objective flow is identical |
| M0/M1 divergence | objective `prestige` and `prestige_vanishing` and the movement trajectory are exactly identical between modes; `prestige_visibility` diverges (M0 0.708 vs 21.012; M1 3.155 vs 14.279 in the 20-step probe) |
| Schema | worker-written CSV rows/columns complete (34 columns) |
| Runtime | 100-step probe: track1 0.28 s, track2 0.34 s; full grid is parallel |

**Track 1** mirrors `scripts/evolution/evolution_model.py`: heritable
curiosity, supervisor roulette, ADR-0003 clock (`fixed_span`, `g=0.25`,
`tau_max=80`, `gamma=0.933`), N=20.  Depletable `off` uses H=800,
`sigma_c=0.05`; `gaussian_neighbour` uses H=500, `sigma_c=0.10`,
`refill_sigma=5`.  Ten paired seeds per cell.

**Track 2** is a `MyModel` M1 bridge: H=200, `dyadic_mode="logit"`,
`dyadic_move_pull=0.5`, `lambda` in {0.0, 0.5, 1.0}, ten paired seeds.
`pvis_legacy_cum` reads the legacy `prestige_visibility`; `pvis_norm_cum`
reads canonical `prestige_visibility`; `pvis_norm_van` reads canonical
`prestige_visibility_vanishing`.

# Track 1 — Darwinian / evolutionary curiosity selection

Cells: 2 environments x 2 terrains x 5 arms, 10 seeds.  Late window = last
80 steps.  `below` is the fraction of seeds whose terminal mean
curiosity is below the Stage-2 cliff `c < 0.25`.

## Curiosity, flow, and late-window dynamics

**Depletable off**

| arm | metric | mgstd5 | noisypr5 |
| ------------------ | -------------- | -------------- | -------------- |
| prestige | mean c (late) | 0.720 ± 0.155 | 0.636 ± 0.150 |
| prestige | terminal <0.25 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| prestige | ever <0.25 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| prestige | cum flow | 0.942 ± 0.025 | 0.649 ± 0.007 |
| prestige | flow rate | 0.000 ± 0.000 | 0.000 ± 0.000 |
| visibility | mean c (late) | 0.290 ± 0.211 | 0.218 ± 0.136 |
| visibility | terminal <0.25 | 0.70 ± 0.48 | 0.70 ± 0.48 |
| visibility | ever <0.25 | 0.70 ± 0.48 | 0.70 ± 0.48 |
| visibility | cum flow | 0.926 ± 0.038 | 0.570 ± 0.061 |
| visibility | flow rate | 0.000 ± 0.000 | 0.000 ± 0.000 |
| pvis_legacy_cum | mean c (late) | 0.532 ± 0.255 | 0.469 ± 0.270 |
| pvis_legacy_cum | terminal <0.25 | 0.20 ± 0.42 | 0.20 ± 0.42 |
| pvis_legacy_cum | ever <0.25 | 0.20 ± 0.42 | 0.30 ± 0.48 |
| pvis_legacy_cum | cum flow | 0.937 ± 0.026 | 0.628 ± 0.029 |
| pvis_legacy_cum | flow rate | 0.000 ± 0.000 | 0.000 ± 0.000 |
| pvis_norm_cum | mean c (late) | 0.474 ± 0.235 | 0.503 ± 0.265 |
| pvis_norm_cum | terminal <0.25 | 0.30 ± 0.48 | 0.10 ± 0.32 |
| pvis_norm_cum | ever <0.25 | 0.30 ± 0.48 | 0.30 ± 0.48 |
| pvis_norm_cum | cum flow | 0.936 ± 0.025 | 0.627 ± 0.044 |
| pvis_norm_cum | flow rate | 0.000 ± 0.000 | 0.000 ± 0.000 |
| pvis_norm_van | mean c (late) | 0.355 ± 0.225 | 0.514 ± 0.248 |
| pvis_norm_van | terminal <0.25 | 0.40 ± 0.52 | 0.10 ± 0.32 |
| pvis_norm_van | ever <0.25 | 0.60 ± 0.52 | 0.10 ± 0.32 |
| pvis_norm_van | cum flow | 0.934 ± 0.030 | 0.633 ± 0.031 |
| pvis_norm_van | flow rate | 0.000 ± 0.000 | 0.000 ± 0.000 |

**Gaussian neighbour**

| arm | metric | mgstd5 | noisypr5 |
| ------------------ | -------------- | -------------- | -------------- |
| prestige | mean c (late) | 0.627 ± 0.082 | 0.571 ± 0.123 |
| prestige | terminal <0.25 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| prestige | ever <0.25 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| prestige | cum flow | 1.256 ± 0.111 | 0.654 ± 0.013 |
| prestige | flow rate | 0.001 ± 0.000 | 0.001 ± 0.000 |
| visibility | mean c (late) | 0.275 ± 0.182 | 0.195 ± 0.073 |
| visibility | terminal <0.25 | 0.60 ± 0.52 | 0.80 ± 0.42 |
| visibility | ever <0.25 | 0.70 ± 0.48 | 1.00 ± 0.00 |
| visibility | cum flow | 1.165 ± 0.144 | 0.569 ± 0.038 |
| visibility | flow rate | 0.001 ± 0.000 | 0.001 ± 0.000 |
| pvis_legacy_cum | mean c (late) | 0.446 ± 0.230 | 0.422 ± 0.197 |
| pvis_legacy_cum | terminal <0.25 | 0.10 ± 0.32 | 0.20 ± 0.42 |
| pvis_legacy_cum | ever <0.25 | 0.30 ± 0.48 | 0.40 ± 0.52 |
| pvis_legacy_cum | cum flow | 1.226 ± 0.123 | 0.620 ± 0.054 |
| pvis_legacy_cum | flow rate | 0.001 ± 0.000 | 0.001 ± 0.000 |
| pvis_norm_cum | mean c (late) | 0.428 ± 0.195 | 0.350 ± 0.168 |
| pvis_norm_cum | terminal <0.25 | 0.10 ± 0.32 | 0.30 ± 0.48 |
| pvis_norm_cum | ever <0.25 | 0.40 ± 0.52 | 0.30 ± 0.48 |
| pvis_norm_cum | cum flow | 1.226 ± 0.116 | 0.612 ± 0.060 |
| pvis_norm_cum | flow rate | 0.001 ± 0.000 | 0.001 ± 0.000 |
| pvis_norm_van | mean c (late) | 0.520 ± 0.240 | 0.412 ± 0.213 |
| pvis_norm_van | terminal <0.25 | 0.10 ± 0.32 | 0.30 ± 0.48 |
| pvis_norm_van | ever <0.25 | 0.10 ± 0.32 | 0.30 ± 0.48 |
| pvis_norm_van | cum flow | 1.231 ± 0.127 | 0.619 ± 0.043 |
| pvis_norm_van | flow rate | 0.001 ± 0.000 | 0.001 ± 0.000 |

## Collapse and alignment

**Depletable off**

| arm | metric | mgstd5 | noisypr5 |
| ------------------ | -------------- | -------------- | -------------- |
| prestige | collapse | 0.206 ± 0.105 | 0.224 ± 0.129 |
| prestige | corr ideal | +0.101 ± 0.259 | -0.018 ± 0.282 |
| prestige | corr van | +0.152 ± 0.291 | +0.070 ± 0.359 |
| prestige | corr used | +0.101 ± 0.259 | -0.018 ± 0.282 |
| visibility | collapse | 0.751 ± 0.246 | 0.878 ± 0.091 |
| visibility | corr ideal | +0.164 ± 0.240 | +0.107 ± 0.364 |
| visibility | corr van | +0.238 ± 0.272 | +0.176 ± 0.448 |
| visibility | corr used | -0.715 ± 0.346 | -0.233 ± 0.748 |
| pvis_legacy_cum | collapse | 0.501 ± 0.332 | 0.558 ± 0.340 |
| pvis_legacy_cum | corr ideal | +0.133 ± 0.155 | +0.055 ± 0.157 |
| pvis_legacy_cum | corr van | +0.160 ± 0.191 | +0.091 ± 0.290 |
| pvis_legacy_cum | corr used | +0.101 ± 0.188 | -0.022 ± 0.072 |
| pvis_norm_cum | collapse | 0.521 ± 0.300 | 0.455 ± 0.356 |
| pvis_norm_cum | corr ideal | +0.233 ± 0.136 | -0.101 ± 0.236 |
| pvis_norm_cum | corr van | +0.294 ± 0.193 | +0.012 ± 0.309 |
| pvis_norm_cum | corr used | +0.177 ± 0.158 | -0.200 ± 0.154 |
| pvis_norm_van | collapse | 0.670 ± 0.229 | 0.445 ± 0.298 |
| pvis_norm_van | corr ideal | +0.161 ± 0.238 | +0.044 ± 0.249 |
| pvis_norm_van | corr van | +0.287 ± 0.270 | +0.261 ± 0.356 |
| pvis_norm_van | corr used | +0.057 ± 0.285 | +0.021 ± 0.289 |

**Gaussian neighbour**

| arm | metric | mgstd5 | noisypr5 |
| ------------------ | -------------- | -------------- | -------------- |
| prestige | collapse | 0.236 ± 0.092 | 0.256 ± 0.148 |
| prestige | corr ideal | +0.033 ± 0.230 | +0.130 ± 0.211 |
| prestige | corr van | +0.134 ± 0.214 | +0.190 ± 0.316 |
| prestige | corr used | +0.033 ± 0.230 | +0.130 ± 0.211 |
| visibility | collapse | 0.759 ± 0.248 | 0.832 ± 0.128 |
| visibility | corr ideal | +0.016 ± 0.134 | +0.218 ± 0.231 |
| visibility | corr van | +0.081 ± 0.206 | +0.411 ± 0.268 |
| visibility | corr used | -0.341 ± 0.395 | -0.752 ± 0.330 |
| pvis_legacy_cum | collapse | 0.502 ± 0.288 | 0.480 ± 0.261 |
| pvis_legacy_cum | corr ideal | +0.166 ± 0.358 | +0.228 ± 0.233 |
| pvis_legacy_cum | corr van | +0.236 ± 0.270 | +0.396 ± 0.255 |
| pvis_legacy_cum | corr used | -0.055 ± 0.320 | +0.028 ± 0.262 |
| pvis_norm_cum | collapse | 0.533 ± 0.274 | 0.552 ± 0.273 |
| pvis_norm_cum | corr ideal | +0.175 ± 0.219 | +0.153 ± 0.289 |
| pvis_norm_cum | corr van | +0.277 ± 0.291 | +0.298 ± 0.295 |
| pvis_norm_cum | corr used | -0.072 ± 0.236 | -0.044 ± 0.238 |
| pvis_norm_van | collapse | 0.454 ± 0.288 | 0.511 ± 0.300 |
| pvis_norm_van | corr ideal | +0.146 ± 0.216 | +0.116 ± 0.255 |
| pvis_norm_van | corr van | +0.259 ± 0.264 | +0.211 ± 0.360 |
| pvis_norm_van | corr used | -0.017 ± 0.289 | -0.054 ± 0.270 |

## Paired deltas: canonical norm minus legacy (pvis_norm_cum - pvis_legacy_cum)

Values are mean ± SD of the ten seed-paired differences; the integer in
parentheses counts seeds where the canonical value is lower (out of 10).

| metric | off·mgstd5 | off·noisypr5 | gaussian_neighbour·mgstd5 | gaussian_neighbour·noisypr5 |
| ------------------ | ---------------- | ---------------- | ---------------- | ---------------- |
| mean_c_late | -0.06±0.16 (6) | +0.03±0.33 (6) | -0.02±0.18 (6) | -0.07±0.22 (6) |
| cumulative_harvest_flow | -0.00±0.00 (5) | -0.00±0.03 (5) | -0.00±0.06 (5) | -0.01±0.09 (5) |
| late_flow_rate | -0.00±0.00 (5) | +0.00±0.00 (5) | +0.00±0.00 (4) | -0.00±0.00 (6) |
| collapse_index_late | +0.02±0.25 (3) | -0.10±0.38 (4) | +0.03±0.27 (4) | +0.07±0.35 (4) |
| corr_used_ideal_final | +0.08±0.21 (5) | -0.18±0.15 (9) | -0.02±0.41 (7) | -0.04±0.37 (5) |
| corr_ideal_final | +0.10±0.20 (4) | -0.16±0.21 (7) | +0.01±0.43 (7) | -0.07±0.23 (8) |

## Paired deltas: canonical vanishing minus legacy (pvis_norm_van - pvis_legacy_cum)

| metric | off·mgstd5 | off·noisypr5 | gaussian_neighbour·mgstd5 | gaussian_neighbour·noisypr5 |
| ------------------ | ---------------- | ---------------- | ---------------- | ---------------- |
| mean_c_late | -0.18±0.25 (7) | +0.04±0.38 (3) | +0.07±0.26 (4) | -0.01±0.30 (4) |
| cumulative_harvest_flow | -0.00±0.01 (6) | +0.01±0.03 (3) | +0.00±0.07 (6) | -0.00±0.06 (5) |
| late_flow_rate | -0.00±0.00 (5) | +0.00±0.00 (4) | +0.00±0.00 (3) | -0.00±0.00 (7) |
| collapse_index_late | +0.17±0.29 (3) | -0.11±0.49 (7) | -0.05±0.32 (5) | +0.03±0.42 (5) |
| corr_used_ideal_final | -0.04±0.31 (5) | +0.04±0.26 (5) | +0.04±0.34 (6) | -0.06±0.39 (6) |
| corr_ideal_final | +0.03±0.33 (4) | -0.01±0.27 (6) | -0.02±0.48 (4) | -0.11±0.34 (6) |

![F1](../../data/pvis_renorm_check_v1/figures/F1_curiosity_trajectories.png)

**Figure 1.** Mean curiosity trajectories (20-step rolling mean over seeds).
The dotted line is the Stage-2 cliff `c = 0.25`.

![F2](../../data/pvis_renorm_check_v1/figures/F2_track1_terminal_bars.png)

**Figure 2.** Terminal late-window curiosity and cumulative harvest flow by
arm, environment, and terrain.

# Track 2 — Tier M2 dyadic collaboration bridge

Cells: 2 terrains x 3 stocks x 3 lambdas, 10 seeds.  `links(final)` is the
terminal active-link count; `links(mean)` is its time mean; `assort` is the
final prestige assortativity over active co-harvest pairs.

**mgstd5**

| stock | links(final) | links(mean) | assort |
| -------------- | -------------- | -------------- | -------------- |
| legacy λ0.0 | 2.200 ± 0.789 | 2.521 ± 0.123 | -0.051 ± 0.285 |
| legacy λ0.5 | 3.800 ± 0.789 | 3.453 ± 0.403 | -0.037 ± 0.138 |
| legacy λ1.0 | 7.800 ± 1.476 | 7.667 ± 0.788 | -0.168 ± 0.159 |
| norm_cum λ0.0 | 2.000 ± 0.667 | 2.567 ± 0.079 | +0.064 ± 0.372 |
| norm_cum λ0.5 | 3.500 ± 0.972 | 3.440 ± 0.271 | -0.132 ± 0.095 |
| norm_cum λ1.0 | 7.800 ± 1.476 | 7.667 ± 0.788 | -0.168 ± 0.159 |
| norm_van λ0.0 | 4.200 ± 1.135 | 3.935 ± 0.153 | -0.089 ± 0.153 |
| norm_van λ0.5 | 5.300 ± 1.059 | 4.444 ± 0.460 | -0.017 ± 0.287 |
| norm_van λ1.0 | 7.800 ± 1.476 | 7.667 ± 0.788 | -0.168 ± 0.159 |

**noisypr5**

| stock | links(final) | links(mean) | assort |
| -------------- | -------------- | -------------- | -------------- |
| legacy λ0.0 | 2.400 ± 1.075 | 2.477 ± 0.131 | -0.128 ± 0.324 |
| legacy λ0.5 | 3.500 ± 0.527 | 3.272 ± 0.163 | -0.114 ± 0.260 |
| legacy λ1.0 | 8.300 ± 1.160 | 6.655 ± 0.299 | -0.155 ± 0.298 |
| norm_cum λ0.0 | 2.300 ± 1.059 | 2.393 ± 0.144 | -0.157 ± 0.318 |
| norm_cum λ0.5 | 3.400 ± 1.075 | 3.188 ± 0.224 | -0.103 ± 0.257 |
| norm_cum λ1.0 | 8.300 ± 1.160 | 6.655 ± 0.299 | -0.155 ± 0.298 |
| norm_van λ0.0 | 4.200 ± 0.919 | 3.567 ± 0.327 | -0.029 ± 0.239 |
| norm_van λ0.5 | 4.900 ± 1.449 | 4.150 ± 0.411 | -0.074 ± 0.236 |
| norm_van λ1.0 | 8.300 ± 1.160 | 6.655 ± 0.299 | -0.155 ± 0.298 |

**mgstd5**

| stock | corr_ideal | corr_van | corr_used |
| -------------- | -------------- | -------------- | -------------- |
| legacy λ0.0 | -0.031 ± 0.295 | +0.202 ± 0.240 | -0.285 ± 0.236 |
| legacy λ0.5 | -0.091 ± 0.246 | +0.236 ± 0.183 | -0.313 ± 0.194 |
| legacy λ1.0 | +0.079 ± 0.312 | +0.382 ± 0.229 | -0.201 ± 0.307 |
| norm_cum λ0.0 | -0.160 ± 0.220 | +0.191 ± 0.255 | -0.324 ± 0.212 |
| norm_cum λ0.5 | +0.057 ± 0.206 | +0.278 ± 0.258 | -0.136 ± 0.168 |
| norm_cum λ1.0 | +0.079 ± 0.312 | +0.382 ± 0.229 | -0.109 ± 0.321 |
| norm_van λ0.0 | +0.038 ± 0.129 | +0.285 ± 0.197 | -0.125 ± 0.293 |
| norm_van λ0.5 | -0.061 ± 0.138 | +0.205 ± 0.211 | -0.207 ± 0.304 |
| norm_van λ1.0 | +0.079 ± 0.312 | +0.382 ± 0.229 | -0.040 ± 0.312 |

**noisypr5**

| stock | corr_ideal | corr_van | corr_used |
| -------------- | -------------- | -------------- | -------------- |
| legacy λ0.0 | -0.026 ± 0.288 | +0.264 ± 0.266 | -0.250 ± 0.322 |
| legacy λ0.5 | -0.000 ± 0.215 | +0.405 ± 0.159 | -0.237 ± 0.183 |
| legacy λ1.0 | +0.102 ± 0.260 | +0.446 ± 0.191 | -0.082 ± 0.322 |
| norm_cum λ0.0 | -0.072 ± 0.253 | +0.272 ± 0.202 | -0.255 ± 0.230 |
| norm_cum λ0.5 | -0.003 ± 0.217 | +0.282 ± 0.215 | -0.157 ± 0.222 |
| norm_cum λ1.0 | +0.102 ± 0.260 | +0.446 ± 0.191 | -0.049 ± 0.287 |
| norm_van λ0.0 | -0.118 ± 0.249 | +0.259 ± 0.217 | -0.146 ± 0.223 |
| norm_van λ0.5 | +0.032 ± 0.239 | +0.352 ± 0.202 | -0.088 ± 0.252 |
| norm_van λ1.0 | +0.102 ± 0.260 | +0.446 ± 0.191 | +0.095 ± 0.245 |

**mgstd5**

| stock | harvest | Δr | top10 |
| -------------- | -------------- | -------------- | -------------- |
| legacy λ0.0 | 0.676 ± 0.064 | -0.052 ± 0.234 | 0.228 ± 0.010 |
| legacy λ0.5 | 0.674 ± 0.066 | +0.119 ± 0.125 | 0.226 ± 0.008 |
| legacy λ1.0 | 0.671 ± 0.066 | -0.012 ± 0.120 | 0.234 ± 0.019 |
| norm_cum λ0.0 | 0.674 ± 0.066 | +0.132 ± 0.206 | 0.227 ± 0.014 |
| norm_cum λ0.5 | 0.674 ± 0.066 | +0.010 ± 0.165 | 0.230 ± 0.013 |
| norm_cum λ1.0 | 0.671 ± 0.066 | -0.012 ± 0.120 | 0.234 ± 0.019 |
| norm_van λ0.0 | 0.675 ± 0.065 | -0.035 ± 0.182 | 0.226 ± 0.013 |
| norm_van λ0.5 | 0.674 ± 0.066 | +0.113 ± 0.136 | 0.229 ± 0.017 |
| norm_van λ1.0 | 0.671 ± 0.066 | -0.012 ± 0.120 | 0.234 ± 0.019 |

**noisypr5**

| stock | harvest | Δr | top10 |
| -------------- | -------------- | -------------- | -------------- |
| legacy λ0.0 | 0.276 ± 0.005 | +0.147 ± 0.239 | 0.218 ± 0.016 |
| legacy λ0.5 | 0.269 ± 0.021 | +0.075 ± 0.252 | 0.207 ± 0.009 |
| legacy λ1.0 | 0.269 ± 0.011 | -0.009 ± 0.203 | 0.225 ± 0.027 |
| norm_cum λ0.0 | 0.276 ± 0.006 | -0.027 ± 0.096 | 0.214 ± 0.016 |
| norm_cum λ0.5 | 0.274 ± 0.008 | +0.020 ± 0.342 | 0.210 ± 0.011 |
| norm_cum λ1.0 | 0.269 ± 0.011 | -0.009 ± 0.203 | 0.225 ± 0.027 |
| norm_van λ0.0 | 0.274 ± 0.006 | +0.070 ± 0.175 | 0.216 ± 0.015 |
| norm_van λ0.5 | 0.270 ± 0.011 | -0.097 ± 0.217 | 0.217 ± 0.016 |
| norm_van λ1.0 | 0.269 ± 0.011 | -0.009 ± 0.203 | 0.225 ± 0.027 |

## Paired deltas: canonical norm minus legacy (pvis_norm_cum - pvis_legacy_cum)

### mgstd5

| metric | λ0.0 | λ0.5 | λ1.0 |
| ---------------------- | ---------------- | ---------------- | ---------------- |
| links | -0.20±1.14 (4) | -0.30±1.25 (4) | +0.00±0.00 (0) |
| links(mean) | +0.05±0.09 (3) | -0.01±0.18 (6) | +0.00±0.00 (0) |
| assort | +0.11±0.36 (4) | -0.10±0.15 (7) | +0.00±0.00 (0) |
| harvest | -0.00±0.00 (7) | -0.00±0.00 (4) | +0.00±0.00 (0) |
| corr_ideal | -0.13±0.23 (8) | +0.15±0.24 (2) | +0.00±0.00 (0) |
| Δr | +0.18±0.19 (2) | -0.11±0.14 (9) | +0.00±0.00 (0) |
| top10 | -0.00±0.01 (5) | +0.00±0.01 (5) | +0.00±0.00 (0) |
| corr_used | -0.04±0.23 (6) | +0.18±0.18 (2) | +0.09±0.08 (1) |

### noisypr5

| metric | λ0.0 | λ0.5 | λ1.0 |
| ---------------------- | ---------------- | ---------------- | ---------------- |
| links | -0.10±1.29 (2) | -0.10±1.20 (4) | +0.00±0.00 (0) |
| links(mean) | -0.08±0.16 (6) | -0.08±0.32 (6) | +0.00±0.00 (0) |
| assort | -0.03±0.32 (5) | +0.01±0.41 (6) | +0.00±0.00 (0) |
| harvest | +0.00±0.00 (4) | +0.00±0.01 (5) | +0.00±0.00 (0) |
| corr_ideal | -0.05±0.35 (6) | -0.00±0.34 (5) | +0.00±0.00 (0) |
| Δr | -0.17±0.24 (8) | -0.06±0.38 (6) | +0.00±0.00 (0) |
| top10 | -0.00±0.02 (6) | +0.00±0.01 (4) | +0.00±0.00 (0) |
| corr_used | -0.00±0.33 (5) | +0.08±0.23 (4) | +0.03±0.06 (3) |

## Paired deltas: canonical vanishing minus legacy (pvis_norm_van - pvis_legacy_cum)

### mgstd5

| metric | λ0.0 | λ0.5 | λ1.0 |
| ---------------------- | ---------------- | ---------------- | ---------------- |
| links | +2.00±1.05 (0) | +1.50±1.18 (0) | +0.00±0.00 (0) |
| links(mean) | +1.41±0.14 (0) | +0.99±0.28 (0) | +0.00±0.00 (0) |
| assort | -0.04±0.35 (4) | +0.02±0.28 (6) | +0.00±0.00 (0) |
| harvest | -0.00±0.00 (5) | -0.00±0.00 (5) | +0.00±0.00 (0) |
| corr_ideal | +0.07±0.27 (6) | +0.03±0.19 (4) | +0.00±0.00 (0) |
| Δr | +0.02±0.26 (3) | -0.01±0.18 (4) | +0.00±0.00 (0) |
| top10 | -0.00±0.01 (5) | +0.00±0.01 (5) | +0.00±0.00 (0) |
| corr_used | +0.16±0.33 (4) | +0.11±0.30 (4) | +0.16±0.22 (3) |

### noisypr5

| metric | λ0.0 | λ0.5 | λ1.0 |
| ---------------------- | ---------------- | ---------------- | ---------------- |
| links | +1.80±1.62 (1) | +1.40±1.71 (1) | +0.00±0.00 (0) |
| links(mean) | +1.09±0.33 (0) | +0.88±0.46 (0) | +0.00±0.00 (0) |
| assort | +0.10±0.26 (3) | +0.04±0.24 (5) | +0.00±0.00 (0) |
| harvest | -0.00±0.00 (8) | +0.00±0.01 (8) | +0.00±0.00 (0) |
| corr_ideal | -0.09±0.19 (7) | +0.03±0.28 (4) | +0.00±0.00 (0) |
| Δr | -0.08±0.26 (7) | -0.17±0.33 (7) | +0.00±0.00 (0) |
| top10 | -0.00±0.01 (6) | +0.01±0.01 (3) | +0.00±0.00 (0) |
| corr_used | +0.10±0.31 (5) | +0.15±0.29 (3) | +0.18±0.24 (2) |

![F3](../../data/pvis_renorm_check_v1/figures/F3_track2_paired_deltas.png)

**Figure 3.** Track 2 paired deltas against the legacy unnormalized stock.

# Verdict

For Track 1, the renormalization does not overturn the Track-1 headline conclusions: the largest late-window
curiosity shift is **0.071**, and the pvis arm stays inside the
prestige-visibility interval in **4/4** cells (legacy:
**4/4**).  The answer to the `CONT8` /
`paper_darwinian_v1` Fig. 3 and `evolution_v1` question is therefore
**robustness, not reversal**: the corrected stock keeps pvis as the
intermediate selection regime and cleans its interpretation, rather than
changing which arm drifts or which arm preserves curiosity.

**Terminal late-window curiosity by environment (legacy → canonical):**

- off·mgstd5: legacy 0.532, norm_cum 0.474, norm_van 0.355; prestige 0.720, visibility 0.290
- off·noisypr5: legacy 0.469, norm_cum 0.503, norm_van 0.514; prestige 0.636, visibility 0.218
- gaussian_neighbour·mgstd5: legacy 0.446, norm_cum 0.428, norm_van 0.520; prestige 0.627, visibility 0.275
- gaussian_neighbour·noisypr5: legacy 0.422, norm_cum 0.350, norm_van 0.412; prestige 0.571, visibility 0.195

**Track 2 active links (legacy → canonical):**

- mgstd5·λ0.0: legacy 2.20, norm_cum 2.00, norm_van 4.20
- mgstd5·λ0.5: legacy 3.80, norm_cum 3.50, norm_van 5.30
- mgstd5·λ1.0: legacy 7.80, norm_cum 7.80, norm_van 7.80
- noisypr5·λ0.0: legacy 2.40, norm_cum 2.30, norm_van 4.20
- noisypr5·λ0.5: legacy 3.50, norm_cum 3.40, norm_van 4.90
- noisypr5·λ1.0: legacy 8.30, norm_cum 8.30, norm_van 8.30

**Reading.**
- The legacy pvis arm sits between the objective `prestige` and pure
  `visibility` controls in **4/4** environment-terrain
  cells; the canonical pvis arm sits between them in
  **4/4**.  The renormalization therefore preserves (or
  sharpens) the intended midpoint interpretation rather than collapsing pvis
  onto one of the controls.
- The numerical level of `prestige_visibility` moves by more than an order of
  magnitude (it is a normalized flow now), but the *selection conclusions*
  are read from the paired deltas above, not from the raw stock level.
- At `lambda = 1.0` the dyadic utility is stock-blind by construction; the
  exact zero paired deltas there are a design check, not a substantive result.
- **Track 2 is a two-part answer.**  The normalized cumulative stock is close
  to the legacy stock at `lambda < 1`: it changes active links by
  **-0.17** on average and `Corr(P_out, M*)` by
  **-0.008**.  The new vanishing cell is **not a drop-in
  replacement**: at `lambda < 1` it raises active links by
  **+1.67** and changes `Corr(P_out, M*)` by
  **+0.010**.  The fourth stock is therefore a distinct
  behavioural object, while the cumulative renormalization preserves the M2
  bridge's qualitative ordering.

# Caveats

- Model-internal diagnostic; no empirical calibration.
- The legacy mode reproduces the pre-Module-2 *formula*, but the rest of the
  model is the current tree (Module 1/2).  It is a controlled formula
  comparison, not a full checkout of the historical archive.
- Track 1 uses heritable curiosity and fixed_span under the ADR-0003 clock;
  it mirrors the `EvolutionModel` selection rule, not the older
  `DarwinianModel` junior-noise/relocation extras.
- Track 2 is a bridge, not the full Path B grid: logit choice, pull 0.5,
  structural credit, grid closeness.

# Files

- Driver: `scripts/pvis_renorm_check/run_pvis_renorm_check.py`
- Analysis: `scripts/pvis_renorm_check/analyse_pvis_renorm_check.py`
- Runs: `data/pvis_renorm_check_v1/track1/`, `data/pvis_renorm_check_v1/track2/`
- Probe: `data/pvis_renorm_check_v1/probe/probe_results.json`
