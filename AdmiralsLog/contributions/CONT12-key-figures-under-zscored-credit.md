---
title: "CONT12 - The CONT11 key figures under a z-scored credit, compared with the earlier credit (random_cells, N = 50)"
author: "Paul (request and rulings), Claude (runs and synthesis)"
date: "2026-12-18"
tags: [contribution, key-figures, variant, z-score, credit-normalisation, m1, m2, random-cells, not-calibrated]
project: "sciencemodels"
---

- **Source:** Paul's request of 2026-12-18: "can you recompute the draft and
  the figures using a z-scored normalization?"
- **Rulings of the same day (Paul):**
  - the draft is `CONT11`'s key figures;
  - the normalisation is pure log z-scores (log-SD 1);
  - it is a **variant**, not a new standard. `sciencemodels/` and
    `ADR-0006`, `ADR-0007` and `ADR-0009` are unchanged. Before any push,
    Paul picks one normalisation or pushes the z-scoring on a new branch;
  - no runs without refill.
- **Update, later on 2026-12-18:** Paul adopted the z-scoring, with
  Jakob's approval, as `ADR-0010` (provisional; Jakob to recheck). The
  reference figure set under it is `CONT13`. This record stays the
  comparison of the two credits; its figures are the files named
  `*_vs_standard`.
- **Date:** 2026-12-18
- **Model tiers:** `M0` (unchanged), `M1` and `M2` as in `ADR-0009`, with
  the variant credit.
- **Related:**
  - `AdmiralsLog/contributions/CONT11-key-figures-under-adr0009.md` (the
    standard-credit counterpart);
  - `AdmiralsLog/decisions/accepted/ADR-0009-m1-follows-evolutionary-standard.md`;
  - `AdmiralsLog/decisions/ADR-0007-downstream-constructs.md`;
  - `AdmiralsLog/logs/2026-12.md`, 2026-12-18, fifth and sixth entries;
  - `scripts/adr0009_m1/run_zscore_suite.py`, `plot_zscore_figures.py`;
  - `data/adr0009_zscore_v1/`.
- **Spawned:** `ADR-0010`, `CONT13`

> **Model-internal, not calibrated.** All numbers come from
> `data/adr0009_zscore_v1/summary_stats.json` (2,113 new runs) and, for the
> standard credit, from `CONT11`'s `random_cells` runs. The two credits share
> tasks and seeds, so differences are paired by seed (mean, SE, and how many
> pairs fall).

## Summary

- **What changed.** In the standard, each credit compares a researcher's
  step output $v$ and visibility $V$ with their cohort means:
  $x = v/\bar{v}$, $X = V/\bar{V}$. The variant uses log z-scores across the
  cohort at each step:
  $x = \exp\big((\ln v - \overline{\ln v}) / \mathrm{sd}(\ln v)\big)$, and
  likewise $X$. Both inputs then have geometric mean 1 and log-SD 1.
  Everything that reads $x$ and $X$ takes the new values:
  - the peer view (`M1`'s fitness);
  - the planner view (Paper 2's $\omega$ arms);
  - `M2`'s dyadic score, through the perceived stock.
- **Why it matters.** Under the standard with refill, output's log range is
  twice visibility's (0.42 against 0.21), but visibility tracks curiosity
  twice as closely (correlation $-0.54$ against $+0.28$). The two cancel, so
  a judge of average curiosity is roughly neutral. Z-scoring removes the
  range difference and leaves visibility's tighter link. It also makes
  selection stronger: log-SD 1 instead of 0.2–0.4.
- **Checks pass.**
  - The variant code reproduces the standard exactly when its normalisation
    is switched back.
  - All 773 `M0` runs equal `CONT11`'s in every column except the
    perceived-stock correlation.
  - The lottery arm, which never reads fitness, is identical too.
  - The standard numbers recomputed here equal `CONT11`'s (24/24).
- **`M1` loses curiosity even with refill.**
  - Fig. 1, 400 steps: mean curiosity ends at 0.360 against 0.517 (paired
    $-0.157$, SE 0.039); 40% of scientists at or below 0.2, against 20%.
  - Paper 2, 800 steps: the peer view ends at 0.290 / 0.178 on `mgstd5` /
    `noisypr5`, against 0.469 / 0.431, with 52% / 72% at or below 0.2.
- **Paper 2's ordering holds, with the extremes further apart and the
  middle lower.**
  - $\omega = 0$: 0.758 / 0.755 (standard 0.718 / 0.700).
  - $\omega = 1$: 0.091 / 0.091 (0.140 / 0.162).
  - The 50/50 planner: 0.253 / 0.272 (0.531 / 0.537).
  - The tipping point $\omega^*$ falls from 0.545 / 0.524 to 0.372 / 0.393.
- **Costs.**
  - Harvest by step 800 drops by 0.33 / 0.61 of the initial stock under the
    peer view, and by 0.66 / 0.61 at $\omega = 1$.
  - After the paradigm shock, pure visibility finds the new peak 7.0× /
    10.0× later than output-only selection (standard 3.4× / 3.6×).
  - The lottery still restores discovery.
- **Unchanged within noise:** Fig. 2's ideal-merit loss, and Fig. 1b's
  inert prestige weight $\delta$. Both run 200 steps, 2.5 generations.

## 1. The variant

| | Standard (`CONT11`) | Variant (`CONT12`) |
| --- | --- | --- |
| Output input $x$ | $v / \bar{v}$ | $\exp(z_{\ln v})$ |
| Visibility input $X$ | $V / \bar{V}$ | $\exp(z_{\ln V})$ |
| Centre | arithmetic mean 1 | geometric mean 1 |
| Log-SD of the inputs (`M1`, refill, generations 1–3) | 0.42 and 0.21 | 1 and 1 |
| Peer credit | $\frac{1}{N-1}\sum_{e \ne a} x_a^{c_e} X_a^{1-c_e}$ | same formula |
| Planner credit | $x^{1-\omega} X^{\omega}$ | same formula |
| Refill | `random_cells` (`CONT11` also ran `off`) | `random_cells` only |
| Code | `ADR0007Model` | `ZModel`, a subclass in `scripts/adr0009_m1/run_zscore_suite.py` |

- A zero output would stay zero, and the log statistics would then be taken
  over the positive outputs. No zero input occurred in any run.
- Tasks, seeds, horizons and arms are `CONT11`'s `random_cells` half,
  unchanged: 2,113 runs, 22 minutes on 12 workers.
- `M0`'s movement and harvest never read the perceived credit, so its runs
  are a gate here, not a result.

**What to expect.** For a judge of curiosity $c$, the log of the credit term
is $c \ln x + (1 - c) \ln X$. It is neutral toward the researcher's
curiosity when

$$c \cdot r_x \sigma_x + (1-c) \cdot r_X \sigma_X = 0,$$

where $r$ is the input's correlation with curiosity and $\sigma$ its log-SD.

| | Output | Visibility |
| --- | --- | --- |
| $r$ (standard, refill, generations 1–3, 20 runs) | $+0.28$ | $-0.54$ |
| $\sigma$ | 0.42 | 0.21 |
| $r \sigma$ | 0.118 | 0.116 |

- **Standard:** the neutral judge sits at $c^* = 0.51$.
- **Z-scores:** $\sigma$ drops out, and $c^* = 0.54 / (0.28 + 0.54) = 0.66$.
  A population near 0.5 then mostly favours the incurious.
- **The planner:** the same argument puts its neutral weight on
  visibility at $\omega = 0.50$ (standard) and $0.34$ (z-scores).

This is first-order (in logs) and uses the standard-credit populations.

## 2. Checks

`data/adr0009_zscore_v1/probe.json` and `summary_stats.json`:

- **G1:** with the normalisation switched back to the standard, `ZModel`
  equals `ADR0007Model` in every output field (120 steps, seed 3). Tested
  on `M0`, `M1` (peer view), `M1` (planner, $\omega = 0.5$) and `M2`
  ($\lambda = 0$, equal-split pooling).
- **G2:** under z-scores, an `M0` run equals the standard in every field
  except Corr(perceived stock, ideal merit).
- **G3:** at step 30 of an `M1` run, both inputs have geometric mean 1 and
  log-SD 1 (within $2 \times 10^{-15}$).
- **G-M0:** the 773 `M0` runs of Figs. 1, 1b and 3–6 equal `CONT11`'s
  `random_cells` runs in every column except that correlation.
- **G-STD:** the standard numbers of Figs. 1 and 3 and of $\omega^*$,
  recomputed by this plotter from `CONT11`'s tables, equal `CONT11`'s
  summary (24/24).
- **Built-in control:** the $\omega = 1$ lottery arm draws supervisors
  uniformly, so it never reads fitness. Its 30 runs are identical under both
  credits, apart from that correlation.

## 3. Paper 1

### 3.1 Figures 1 and 18: `M1` and `M2` as populations (`mgstd5`, `random_cells`)

`M1` runs 400 steps; `M2` and `M0` run 200. Bands show the mean and 95% CI
over 40 seeds.

| Tier | Credit | Harvest | Corr$(P_{\text{out}}, M^*)$ | $\xi_{\text{eff}}$ | $\bar{c}$ at end ± SD | Share $c \le 0.2$ | Team size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1` | standard | `1.916 ± 0.040` | `+0.044 ± 0.027` | `0.48` | `0.517 ± 0.169` | `0.20` | `3.78` |
| `M1` | z-scores | `1.781 ± 0.060` | `+0.026 ± 0.038` | `0.55` | `0.360 ± 0.208` | `0.40` | `5.42` |
| `M2_l1` | standard | `1.164 ± 0.022` | `+0.060 ± 0.028` | `0.47` | `0.554 ± 0.133` | `0.15` | `2.96` |
| `M2_l1` | z-scores | `1.148 ± 0.026` | `+0.075 ± 0.040` | `0.50` | `0.484 ± 0.137` | `0.21` | `3.02` |
| `M2_l0` | standard | `1.190 ± 0.021` | `+0.069 ± 0.023` | `0.47` | `0.550 ± 0.128` | `0.16` | `3.31` |
| `M2_l0` | z-scores | `1.151 ± 0.027` | `+0.063 ± 0.033` | `0.53` | `0.416 ± 0.160` | `0.29` | `3.52` |

Paired by seed, z-scores minus standard:

| Tier | End curiosity | Harvest | Corr$(P_{\text{out}}, M^*)$ |
| :--- | :---: | :---: | :---: |
| `M1` | $-0.157$ (SE 0.039; lower in 31 of 40) | $-0.135$ (SE 0.030) | $-0.017$ (SE 0.013) |
| `M2_l1` | $-0.070$ (SE 0.023; 30 of 40) | $-0.016$ (SE 0.010) | $+0.015$ (SE 0.013) |
| `M2_l0` | $-0.134$ (SE 0.025; 31 of 40) | $-0.038$ (SE 0.010) | $-0.006$ (SE 0.013) |

- **`M1` now drifts down under refill.** The band moves from
  $\xi_{\text{eff}} = 0.48$ to 0.55, and twice as many scientists end at or
  below 0.2.
- **Crowding and harvest.** Co-harvest teams grow from 3.8 to 5.4
  scientists, and harvest falls by 7% of the standard's.
- **`M2`.** $\lambda = 0$, whose partner score reads the perceived stock,
  loses about twice as much curiosity as $\lambda = 1$, whose score does
  not.
- **Alignment.** Prestige–merit alignment does not change beyond its noise.

![Paper 1, Figure 1, standard against z-scored credit](../../data/adr0009_zscore_v1/figures/P1_Fig1_two_stage_scale_vs_standard.png)

![Paper 1, Figure 18, standard against z-scored credit](../../data/adr0009_zscore_v1/figures/P1_Fig18_m2_visibility_axis_vs_standard.png)

### 3.2 Figure 1b: prestige weight $\delta$ in trendiness

`M0`'s heatmaps are the same under both credits (gate G-M0): harvest tilt
0.6°, alignment tilt 58.6°. `M1`, 40 seeds per point, 200 steps:

| Credit | Harvest $\delta = 0 / .5 / 1$ | Slope per $\delta$ | Corr $\delta = 0 / .5 / 1$ | Slope per $\delta$ |
| :--- | :---: | :---: | :---: | :---: |
| standard | `1.203 / 1.206 / 1.211` | `+0.009` | `+0.051 / +0.068 / +0.058` | `+0.005` |
| z-scores | `1.175 / 1.178 / 1.175` | `+0.006` | `+0.086 / +0.064 / +0.073` | `-0.012` |

$\delta$ stays inert. Harvest is 0.02–0.04 lower at every $\delta$.

![Paper 1, Figure 1b, standard against z-scored credit](../../data/adr0009_zscore_v1/figures/P1_Fig1b_attraction_heatmap_vs_standard.png)

### 3.3 Figure 2: ideal-merit loss and the entry rate (`M1`)

| Credit | Entry rate | Terminal loss $\delta = 1 / 0$ | Cumulative loss $\delta = 1 / 0$ |
| :--- | :--- | :---: | :---: |
| standard | `0.5×` | `0.0174 / 0.0173` | `2.879 / 2.881` |
| standard | `1×` | `0.0168 / 0.0166` | `2.738 / 2.754` |
| standard | `2×` | `0.0175 / 0.0175` | `2.919 / 2.919` |
| z-scores | `0.5×` | `0.0171 / 0.0174` | `2.882 / 2.893` |
| z-scores | `1×` | `0.0170 / 0.0168` | `2.769 / 2.750` |
| z-scores | `2×` | `0.0181 / 0.0180` | `2.943 / 2.923` |

No change beyond noise: the paired differences in cumulative loss lie
between $-0.005$ and $+0.030$, with SE from 0.010 to 0.025. In 200 steps,
selection has 2.5 generations to act.

![Paper 1, Figure 2, standard against z-scored credit](../../data/adr0009_zscore_v1/figures/P1_Fig2_welfare_loss_vs_standard.png)

### 3.4 Figures 3–6: `M0`

These figures are not compared here: their 363 runs equal `CONT11`'s
(gate G-M0). `CONT13` §3.4 redraws them from the z-scored suite's own
runs.

## 4. Paper 2, Section 4 (mutation SD 0.1, `random_cells`)

800 steps (10 generations), 15 seeds per arm.

### 4.1 Figure 3: selection by evaluator

| Landscape | Arm | $\bar{c}_{800}$ standard | $\bar{c}_{800}$ z-scores | Paired difference |
| :--- | :--- | :---: | :---: | :---: |
| `mgstd5` | `omega0_output` | `0.718 ± 0.127` | `0.758 ± 0.081` | `+0.040` (SE 0.029) |
| `mgstd5` | `peer_default` | `0.469 ± 0.231` | `0.290 ± 0.231` | `-0.179` (SE 0.067; 13 of 15) |
| `mgstd5` | `omega05_blend` | `0.531 ± 0.158` | `0.253 ± 0.069` | `-0.278` (SE 0.039; 15 of 15) |
| `mgstd5` | `omega1_vis` | `0.140 ± 0.048` | `0.091 ± 0.019` | `-0.049` (SE 0.011; 14 of 15) |
| `mgstd5` | `control` | `0.492 ± 0.050` | `0.492 ± 0.050` | `0` |
| `noisypr5` | `omega0_output` | `0.700 ± 0.087` | `0.755 ± 0.113` | `+0.056` (SE 0.038) |
| `noisypr5` | `peer_default` | `0.431 ± 0.256` | `0.178 ± 0.209` | `-0.253` (SE 0.062; 14 of 15) |
| `noisypr5` | `omega05_blend` | `0.537 ± 0.158` | `0.272 ± 0.075` | `-0.265` (SE 0.048; 14 of 15) |
| `noisypr5` | `omega1_vis` | `0.162 ± 0.100` | `0.091 ± 0.016` | `-0.071` (SE 0.025; 15 of 15) |
| `noisypr5` | `control` | `0.514 ± 0.042` | `0.514 ± 0.042` | `0` |

Share at or below 0.2, harvest and alignment at step 800:

| Landscape | Arm | Share $c \le 0.2$, standard / z | Harvest, standard / z | Corr$(P_{\text{van}}, M^*)$, standard / z |
| :--- | :--- | :---: | :---: | :---: |
| `mgstd5` | `omega0_output` | `0.05 / 0.01` | `3.601 / 3.605` | `+0.144 / +0.085` |
| `mgstd5` | `peer_default` | `0.27 / 0.52` | `3.380 / 3.050` | `+0.116 / +0.088` |
| `mgstd5` | `omega05_blend` | `0.19 / 0.47` | `3.461 / 3.187` | `+0.144 / +0.132` |
| `mgstd5` | `omega1_vis` | `0.71 / 0.85` | `2.783 / 2.125` | `+0.055 / -0.089` |
| `mgstd5` | `control` | `0.21 / 0.21` | `3.515 / 3.411` | `+0.145 / +0.152` |
| `noisypr5` | `omega0_output` | `0.03 / 0.02` | `2.984 / 3.026` | `+0.298 / +0.229` |
| `noisypr5` | `peer_default` | `0.35 / 0.72` | `2.770 / 2.161` | `+0.275 / +0.217` |
| `noisypr5` | `omega05_blend` | `0.16 / 0.43` | `2.864 / 2.640` | `+0.291 / +0.265` |
| `noisypr5` | `omega1_vis` | `0.68 / 0.85` | `2.216 / 1.607` | `+0.246 / +0.267` |
| `noisypr5` | `control` | `0.19 / 0.19` | `2.956 / 2.893` | `+0.291 / +0.255` |

- **The extremes move apart.** Each one-input evaluator now sees a wider
  input: log-SD 1 against 0.42 for output and 0.21 for visibility.
  - Output-only selection ends slightly higher; the paired gain is within
    two SE.
  - Pure visibility reaches 0.11 by step 270–300 and stays between 0.07
    and 0.11.
- **The middle falls.** The 50/50 planner was neutral under the standard
  (0.53–0.54) and now ends at 0.25–0.27. The peer view ends at 0.18–0.29.
  This is the balance effect of §1 on top of the stronger selection.
- **Harvest.** It falls wherever curiosity falls: by 10% (`mgstd5`) and 22%
  (`noisypr5`) under the peer view, and by 24% and 27% at $\omega = 1$.
- **Alignment.** Pure visibility on `mgstd5` turns Corr(prestige, ideal
  merit) negative: $+0.055 \to -0.089$.
- **Control.** It has the same curiosity path under both credits
  (inheritance off), but newcomers are placed on the supervisor's tile and
  supervisors are drawn on fitness. Placement alone moves harvest by
  $-0.10$ (SE 0.03) and $-0.06$ (SE 0.01).

![Paper 2, Section 4, Figure 3, standard against z-scored credit](../../data/adr0009_zscore_v1/figures/P2_Fig3_selection_bifurcation_vs_standard.png)

### 4.2 Figure 4: retention $\gamma$ at $\omega = 1$, and the tipping point $\omega^*$

| Landscape | Credit | $\bar{c}_{800}$ at $\omega = 1$, $\gamma = 0 / .5 / .933$ | $\omega^*$ |
| :--- | :--- | :---: | :---: |
| `mgstd5` | standard | `0.133 / 0.152 / 0.140` | `0.545` |
| `mgstd5` | z-scores | `0.093 / 0.090 / 0.091` | `0.372` |
| `noisypr5` | standard | `0.172 / 0.171 / 0.162` | `0.524` |
| `noisypr5` | z-scores | `0.098 / 0.093 / 0.091` | `0.393` |

- **Retention** still does not rescue a pure-visibility evaluator. All
  three retentions end at 0.09.
- **The tipping point** (the visibility weight at which $\bar{c}_{800}$
  crosses 0.5) falls by 0.13–0.17, near the 0.34 that §1's first-order
  argument gives. Under the standard, the same argument gives 0.50 against
  the measured 0.52–0.55.
- **The curve's shape.** It is flat up to $\omega = 0.2$ (0.67–0.77), then
  steep between 0.3 and 0.5.

![Paper 2, Section 4, Figure 4, standard against z-scored credit](../../data/adr0009_zscore_v1/figures/P2_Fig4_decay_and_tipping_vs_standard.png)

### 4.3 Figure 5: paradigm shock (+0.50 peak at $t = 400$)

| Landscape | Arm | $\bar{c}_{400}$, standard / z | Latency (steps), standard / z | Paired latency difference | Peak mass mined, standard / z |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `mgstd5` | `omega0_output` | `0.714 / 0.763` | `13.5 / 17.1` | +3.6, SE 4.4 | `0.673 / 0.674` |
| `mgstd5` | `control` | `0.491 / 0.491` | `17.1 / 27.3` | +10.2, SE 5.0 | `0.667 / 0.676` |
| `mgstd5` | `peer_default` | `0.512 / 0.418` | `27.3 / 39.7` | +12.4, SE 8.2 | `0.681 / 0.644` |
| `mgstd5` | `omega05_blend` | `0.546 / 0.347` | `22.1 / 28.8` | +6.7, SE 4.1 | `0.690 / 0.682` |
| `mgstd5` | `omega1_vis_g933` | `0.251 / 0.096` | `46.3 / 119.6` | +73.3, SE 20.6 | `0.630 / 0.519` |
| `mgstd5` | `omega1_vis_g0` | `0.187 / 0.096` | `58.9 / 134.3` | +75.4, SE 22.6 | `0.641 / 0.493` |
| `mgstd5` | `omega1_lottery` | `0.461 / 0.461` | `16.7 / 16.7` | identical | `0.682 / 0.682` |
| `noisypr5` | `omega0_output` | `0.624 / 0.712` | `9.0 / 9.3` | +0.3, SE 2.2 | `0.703 / 0.700` |
| `noisypr5` | `control` | `0.513 / 0.513` | `14.0 / 11.5` | -2.5, SE 2.6 | `0.707 / 0.702` |
| `noisypr5` | `peer_default` | `0.489 / 0.273` | `16.5 / 38.3` | +21.8, SE 8.6 | `0.726 / 0.631` |
| `noisypr5` | `omega05_blend` | `0.480 / 0.381` | `17.3 / 24.2` | +6.9, SE 5.8 | `0.709 / 0.708` |
| `noisypr5` | `omega1_vis_g933` | `0.280 / 0.094` | `32.7 / 93.6` | +60.9, SE 12.2 | `0.639 / 0.546` |
| `noisypr5` | `omega1_vis_g0` | `0.303 / 0.091` | `51.5 / 92.3` | +40.9, SE 15.0 | `0.631 / 0.562` |
| `noisypr5` | `omega1_lottery` | `0.531 / 0.531` | `12.7 / 12.7` | identical | `0.697 / 0.697` |

- **Pure visibility.** Its latency relative to output-only selection is
  7.0× (`mgstd5`) and 10.0× (`noisypr5`), against 3.4× and 3.6× under the
  standard. It also mines 0.52–0.55 of the new peak, against 0.63–0.64.
- **Peer view.** Latency rises on `noisypr5` (16.5 → 38.3 steps). On
  `mgstd5` the rise is within two SE.
- **Lottery.** It is identical under both credits, so it still brings
  latency down to about the control's: 16.7 against 27.3 on `mgstd5`, and
  12.7 against 11.5 on `noisypr5`.

![Paper 2, Section 4, Figure 5, standard against z-scored credit](../../data/adr0009_zscore_v1/figures/P2_Fig5_paradigm_shock_vs_standard.png)

## 5. Open points

- **Balance and strength are not separated here.** Pure z-scores change
  both the balance between the two inputs and the strength of selection.
  The N = 50 check of 2026-12-18 (log, fifth entry) separates them for
  `M1` (mean curiosity at generation 10, with refill):
  - 0.44 under the standard;
  - 0.28 with equal ranges at the standard's total spread;
  - 0.23 with pure z-scores.

  So most of the peer view's drop comes from the balance. Paper 2's arms
  were not rerun at equal ranges.
- **Which normalisation.** Settled later the same day: `ADR-0010` adopts
  pure z-scores, provisionally (Paul's ruling, Jakob's approval; Jakob to
  recheck).
- **Refill `off` was not run**, by Paul's ruling. `CONT11`'s `off` rows
  have no z-scored counterpart.
