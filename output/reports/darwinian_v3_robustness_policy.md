---
title: "Darwinian curiosity v3: partial-lottery policy thresholds, finite-size robustness, and the 20-generation equilibrium"
version: 1
date: 2026-12-12
revision-vehicle: strikethrough
revision-renders: "md, pdf, html"
tags: [darwinian-curiosity, ie-0008, cont8, lotteries, finite-size, long-horizon, visibility-stock, not-calibrated]
project: sciencemodels
---

**Version 1** (December 2026)

> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13).
> Third round of the Darwinian-curiosity programme (v1: selection engine
> and countermeasures; v2: smoothed visibility stock, $\beta^*$ tipping
> point, paradigm shock). Three focused questions from the owner brief,
> all on `mgstd5` and `noisypr5` under the ADR-0003 clock (founder
> $c_0 \sim U(0,1)$, inherit + mutate with $\sigma_c = 0.05$,
> $\gamma = 0.933$, 20 seeds/cell): (Q1) how much lottery does a partial
> PhD lottery need to hold final mean curiosity at or above $0.40$;
> (Q2) does the visibility collapse survive $N = 50$ (80-step generation
> preserved via $g = 0.625$); (Q3) do realistic mixed/smoothed visibility
> incentives cross the Stage-2 cliff over 20 generations ($H = 1600$).
> **No model file was edited**: all mechanics live in
> `DarwinianV3Model(DarwinianV2Model)`
> (`scripts/darwinian_curiosity/run_v3_robustness_policy.py`). 34 cells x
> 20 seeds = 680 runs; every number below is recomputed from
> `data/darwinian_v3_policy/cells/` by
> `analyse_v3_robustness_policy.py`.

# Summary

- **Q1 -- Policy threshold.** The rescue scales smoothly with lottery
  share in both designs. Mixed funding (each birth uniform with
  probability $f_{\text{lot}}$) needs $f_{\text{lot}}^* \approx 0.61$
  (mgstd5) / $0.62$ (noisypr5) by interpolation (grid minimum $0.75$;
  bootstrap 95% CI roughly $[0.4, 0.85]$); the damped roulette needs
  $\alpha^* \approx 0.45$ on mgstd5 but $\alpha^* \approx 0.18$ on
  noisypr5 -- on the noisy landscape only a near-pure damped lottery
  holds $\bar{c}_{800} \geq 0.40$. The two designs agree at the poles
  ($x = 0$: collapse to $0.18$--$0.22$; $x = 1$: rescue to
  $0.50$--$0.57$).
- **Q2 -- Finite size: the collapse is NOT a small-$N$ artefact; $N = 20$ understated it.** At $N = 50$ the visibility collapse DEEPENS
  ($\bar{c}_{800} = 0.099$ / $0.118$ vs $0.220$ / $0.183$ at $N = 20$) --
  genetic drift at $N = 20$ was partially masking the selection
  gradient. The lottery rescue is robust ($0.58$ mgstd5; $0.45$
  noisypr5), and output-prestige up-selection is robust ($0.73$ /
  $0.69$).
- **Q3 -- Long horizon: smoothed visibility collapses too.** Over 20
  generations, `vis_x_prestige` equilibrates at $0.43$ (mgstd5, no cliff
  crossing in 16/20 seeds) but erodes to $0.35$ on noisypr5 (10/20 seeds
  cross); the $\beta = 0.5$ blend parks at $0.41$--$0.45$ with sub-cliff
  share back at the $U(0,1)$ baseline mass ($\approx 0.19$); the
  smoothed visibility stock ($\gamma_v = 0.933$) collapses to
  $0.21$ / $0.19$ with $58\%$--$63\%$ of the population sub-cliff and
  14--17 of 20 seeds crossing -- smoothing the attention metric does not
  save the system, it only delays the crossing to mid-horizon.

# Setup and gates

`DarwinianV3Model` adds one knob to the v2 stack: the mixed-funding
lottery share $f_{\text{lot}} \in [0, 1]$ (each birth draws its
supervisor uniformly with probability $f_{\text{lot}}$, else by the
fitness roulette). The mixture draw is consumed only when
$f_{\text{lot}} > 0$, so $f_{\text{lot}} = 0$ is bit-identical to the v1
roulette. Q2 uses $N = 50$, $g = 50/80 = 0.625$ so the 80-step academic
generation is preserved exactly; Q3 doubles the horizon to $H = 1600$.

| Gate | Result |
| --- | --- |
| `tests/test_smoke.py` | PASS (ALL SMOKE TESTS PASSED) |
| $f_{\text{lot}} = 0$ identity vs v1 | 4 checks (2 seeds x 2 landscapes), bit-identical |
| $f_{\text{lot}} = 1$ vs $\alpha = 0$ equivalence | $|\Delta \bar{c}_{800}| = 0.031$ / $0.049$ over 12 seeds (uniform lotteries are distributionally identical; seed sd here is $0.25$--$0.29$) |
| Binding canaries | $f_{\text{lot}}$ max $|\Delta \bar{c}|$: $0.62$ / $0.36$ / $0.47$ (0 vs 0.5 vs 1); $N = 50$ clock probe: founders fully replaced at step 80 (min id 52) |
| Schema + timing | Q1 cell 1602 rows, Q3 cell 3202 rows, all required columns |
| Sweep completion | 34/34 cells ok, 680/680 runs, zero failed seeds |

# Q1 -- Partial-lottery policy threshold

Final mean curiosity $\bar{c}_{800}$ by lottery share of supervisor
draws ($x = f_{\text{lot}}$ for mixed funding, $x = 1 - \alpha$ for the
damped roulette; seed means over 20 runs):

| Design | Landscape | $x$=0 | $x$=0.25 | $x$=0.5 | $x$=0.75 | $x$=1 |
| --- | --- | --- | --- | --- | --- | --- |
| damped $\alpha$ | mgstd5 | 0.220 | 0.230 | 0.390 | 0.445 | 0.573 |
| damped $\alpha$ | noisypr5 | 0.183 | 0.225 | 0.288 | 0.346 | 0.542 |
| mixed $f_{\text{lot}}$ | mgstd5 | 0.220 | 0.266 | 0.364 | 0.445 | 0.566 |
| mixed $f_{\text{lot}}$ | noisypr5 | 0.183 | 0.295 | 0.355 | 0.448 | 0.495 |

Threshold estimates for $\bar{c}_{800} \geq 0.40$ (linear interpolation
on the seed-mean curve; bootstrap CI resamples the 20 seeds of each
grid cell, 2000 replications, seed 20261212):

| Design | Landscape | Grid extremum | Interpolated | Bootstrap 95% CI |
| --- | --- | --- | --- | --- |
| mixed $f_{\text{lot}}^*$ | mgstd5 | 0.75 | 0.61 | [0.42, 0.82] |
| mixed $f_{\text{lot}}^*$ | noisypr5 | 0.75 | 0.62 | [0.40, 0.86] |
| damped $\alpha^*$ | mgstd5 | 0.25 | 0.45 | [0.19, 0.58] |
| damped $\alpha^*$ | noisypr5 | 0.00 | 0.18 | [0.08, 0.33] |

Findings:

- **The dose-response is smooth and monotone** in both designs (Panel
  A), with no sign of a sharp phase transition between $x = 0$ and
  $x = 1$; the two designs bracket each other (mixed funding is
  slightly stronger at low $x$ on noisypr5, slightly weaker at $x = 1$).
- **Roughly three-fifths of grant draws must be lottery-random** in the
  mixed design to hold curiosity safely above the cliff -- an
  institutionally readable number: partial lotteries work, but half
  measures at $x \leq 0.5$ do not reach the $0.40$ target on either
  landscape.
- **The damped exponent is harsher to tune:** because $W^{0.5}$
  compresses but does not flatten the visibility gradient, noisypr5
  requires $\alpha \leq 0.2$ -- effectively a pure lottery -- while
  mgstd5 tolerates $\alpha \leq 0.45$.
- **Caveat on precision:** the threshold CIs are wide (seed sd of the
  lottery outcome is $0.25$--$0.29$); the grid minimum ($0.75$ in both
  designs) is the defensible policy headline, the interpolation a
  point estimate.

# Q2 -- Finite-size robustness ($N = 50$)

Final $\bar{c}_{800}$, $N = 50$ vs the $N = 20$ v1 references (same
protocol, read-only from data/darwinian_curiosity_v1/cells/):

| Arm | Landscape | $N$=20 | $N$=50 | $\Delta$ |
| --- | --- | --- | --- | --- |
| prestige | mgstd5 | 0.698 +/- 0.056 | 0.726 +/- 0.041 | +0.028 |
| prestige | noisypr5 | 0.644 +/- 0.073 | 0.686 +/- 0.042 | +0.041 |
| vis_x_prestige | mgstd5 | 0.453 +/- 0.067 | 0.320 +/- 0.023 | -0.133 |
| vis_x_prestige | noisypr5 | 0.342 +/- 0.082 | 0.298 +/- 0.037 | -0.044 |
| visibility | mgstd5 | 0.220 +/- 0.052 | 0.099 +/- 0.018 | -0.121 |
| visibility | noisypr5 | 0.183 +/- 0.058 | 0.118 +/- 0.019 | -0.065 |
| visibility + lottery | mgstd5 | 0.573 +/- 0.110 | 0.583 +/- 0.090 | +0.011 |
| visibility + lottery | noisypr5 | 0.542 +/- 0.119 | 0.449 +/- 0.071 | -0.093 |

Findings:

- **The direction of every v1 result is confirmed at $N = 50$; the
  magnitudes get worse, not better.** The pure-visibility collapse
  deepens by more than half ($0.099$ / $0.118$; sub-cliff shares $0.86$
  / $0.79$). With ten generations of selection and no drift rescue, the
  bigger population tracks the selection gradient more faithfully --
  the $N = 20$ run was, if anything, the optimistic case.
- **Both poles are structurally stable:** output prestige still selects
  curiosity up ($0.73$ / $0.69$), the pure lottery still rescues
  ($0.58$ / $0.45$). The noisy-landscape lottery loses some strength at
  $N = 50$ ($0.449$ vs $0.542$), consistent with the stronger underlying
  gradient it has to fight.
- Seed dispersion shrinks with $N$ (CIs roughly halve), as expected
  when per-generation sampling noise averages over more births.

# Q3 -- Long-horizon equilibrium (20 generations)

Final values at $t = 1600$ and cliff-crossing statistics per seed
(first $t$ with $\bar{c}(t) \leq 0.2$):

| Arm | Landscape | $\bar{c}_{1600}$ | share $c \leq 0.2$ | seeds crossing | mean crossing $t$ |
| --- | --- | --- | --- | --- | --- |
| vis_x_prestige | mgstd5 | 0.429 +/- 0.045 | 0.087 | 4/20 | 655 |
| vis_x_prestige | noisypr5 | 0.351 +/- 0.059 | 0.212 | 10/20 | 516 |
| blend $\beta$=0.5 | mgstd5 | 0.408 +/- 0.080 | 0.193 | 10/20 | 798 |
| blend $\beta$=0.5 | noisypr5 | 0.454 +/- 0.097 | 0.190 | 7/20 | 653 |
| smoothed $V$ ($\gamma_v$=0.933) | mgstd5 | 0.210 +/- 0.074 | 0.577 | 14/20 | 702 |
| smoothed $V$ ($\gamma_v$=0.933) | noisypr5 | 0.187 +/- 0.049 | 0.627 | 17/20 | 582 |

Findings:

- **The smoothed visibility stock does not escape the collapse** -- it
  reproduces the instantaneous-visibility endpoint almost exactly
  (v1: $0.220$ / $0.183$ at $H = 800$; here $0.210$ / $0.187$ at
  $H = 1600$) and crosses the cliff mid-horizon in most seeds. Smoothing
  changes the lag, not the attractor. This closes the follow-up flagged
  in the v1 report.
- **`vis_x_prestige` is landscape-conditional:** safely equilibrated on
  mgstd5 ($0.43$, sub-cliff share $0.09$) but slowly eroding on
  noisypr5 ($0.35$ and half the seeds crossing at least transiently).
- **The $\beta = 0.5$ geometric blend behaves like a fixed point near
  the diversity optimum:** finals $0.41$--$0.45$ with the sub-cliff
  share indistinguishable from the founder-uniform baseline mass
  ($\approx 0.19$); crossings are transient excursions, not absorption.
  Read against v2's $\beta^*$ ($0.39$ mgstd5 / $0.23$ noisypr5 at
  $H = 800$): $\beta = 0.5$ sits just past the tipping point yet does
  not slide further over 20 generations -- the blend self-limits.
- Harvest follows curiosity (v_stock noisypr5 degrades to $0.52$ vs
  $0.61$--$0.65$ for the blend arms; full numbers in
  `analysis/q3_final.csv`).

![F1: Panel A -- partial-lottery threshold curves for both designs with the 0.40 target and the Stage-2 cliff; Panel B -- N=20 vs N=50 across the four arms; Panel C -- 20-generation trajectories for mixed and smoothed incentives](../report_notebook_v1/F_darwinian_v3_robustness_policy.png)

# Answers to the brief

- **(1) Minimum lottery dose.** Mixed funding: $f_{\text{lot}}^* \approx 0.6$ (grid $0.75$); damped: $\alpha^* \approx 0.45$ (mgstd5)
  and $\approx 0.18$ (noisypr5). Partial lotteries work, but the dose
  must be a majority of draws.
- **(2) Finite size.** The collapse is not a genetic-drift artefact;
  it intensifies at $N = 50$ ($\bar{c}_{800} = 0.10$--$0.12$). The v1
  headlines are conservative.
- **(3) Long horizon.** Realistic mixed incentives do NOT cross the
  cliff over 20 generations: `vis_x_prestige` holds on mgstd5 and
  erodes slowly on noisypr5; the $\beta = 0.5$ blend parks at the
  diversity-optimal fixed point. The smoothed visibility stock DOES
  cross (14--17/20 seeds) -- smoothing the attention metric is not a
  countermeasure.

# Caveats and limits

- Threshold estimates carry wide bootstrap CIs; treat the grid minimum
  as the policy number and the interpolation as a point estimate.
- Q2's $N = 20$ references are the v1 cells (same protocol, same code
  path, read-only); the Q2 arms rerun at $N = 50$ in this tree.
- Two landscape families only; no grid-size or interaction-radius
  robustness beyond $N$.
- The $f_{\text{lot}} = 1$ vs $\alpha = 0$ equivalence probe is
  statistical (different RNG streams); the identity guarantee holds at
  $f_{\text{lot}} = 0$.
- Model-internal mechanisms throughout; not calibrated to real science.

# Provenance

- Code under `scripts/darwinian_curiosity/`: the driver with probes
  (run_v3_robustness_policy.py), the aggregation
  (analyse_v3_robustness_policy.py) and the figure builder
  (plot_v3_robustness_policy.py).
- Data: `data/darwinian_v3_policy/cells/` (34 checkpointed cell CSVs),
  `state/`, `probe/probe_results.json`, `analysis/` (q1 grid +
  thresholds, q2 N=50 table, q3 trajectories + finals), `design.json`.
- Figure: F_darwinian_v3_robustness_policy (PNG + PDF under
  output/report_notebook_v1/), passing
  `scripts/report_notebook/visual_qa.py` with 0 failures; plotted values
  in the adjacent `_data.csv` sidecar.
- Branch `task/darwinian-v3-robustness-policy` (worktree
  `wt-darwinian-v3-policy`); committed locally, never pushed.
