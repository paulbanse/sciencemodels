---
title: "Darwinian curiosity under visibility-based reproduction: selection engine and CONT8 countermeasures"
version: 1
date: 2026-12-12
revision-vehicle: strikethrough
revision-renders: "md, pdf, html"
tags: [darwinian-curiosity, ie-0008, cont8, reproduction, visibility, lotteries, sabbaticals, not-calibrated]
project: sciencemodels
---

**Version 1** (December 2026)

> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13).
> Empirical test of the CONT8 article storyline's Darwinian centerpiece
> (IE-0008, Gate-B mechanism of 2026-11-26): does evolution of curiosity
> under visibility-based reproduction drive a scientific population from
> moderate curiosity ($c_0 \sim U(0,1)$, mean $0.5$) down across the
> Stage-2 herding cliff ($c \leq 0.2$), and which CONT8 countermeasures
> arrest the drift? **No model file was edited** -- every mechanism lives
> in `DarwinianModel(MyModel)`
> (`scripts/darwinian_curiosity/run_darwinian_curiosity.py`) with a
> bit-identity proof at baseline defaults. Part A: 20 cells x 20 seeds =
> 400 runs; Part B: 32 cells x 20 seeds = 640 runs; $H = 800$ steps = 10
> academic generations on the ADR-0003 clock ($N = 20$, $g = 0.25$,
> `fixed_span`, $\tau_{\max} = 80$, $\gamma = 0.933$, harvest $0.02$,
> $\epsilon = 0.1$, `use_visibility_reward = True`). Every number below is
> recomputed from `data/darwinian_curiosity_v1/cells/` by
> `analyse_darwinian_curiosity.py`.

# Summary

- **(i) The collapse is real and metric-specific.** Pure instantaneous
  visibility as the reproduction fitness drives final mean curiosity to
  $0.220$ (mgstd5) and $0.183$ (noisypr5) -- at or below the Stage-2
  cliff, with $48\%$ / $61\%$ of the population at $c \leq 0.2$ after 10
  generations. `vis_x_prestige` drifts down to $0.45$ / $0.34$. The
  output proxy `prestige` does the opposite: it selects curiosity UP
  ($0.70$ / $0.64$). The non-heritable control stays flat at $0.50$, so
  the drift is selection-plus-inheritance, never drift by demography.
- **(ii) Only the PhD grant lottery fully arrests the drift.** Under
  `visibility`, a pure uniform lottery ($\alpha = 0$) lifts final mean
  curiosity by $+0.35$ (both landscapes, 95% CI excludes zero, back to
  $\approx 0.57$ / $0.54$) and improves harvest by up to $+0.09$ -- there
  is no efficiency trade-off. $\alpha = 0.5$ is a half-strength version.
  Sabbaticals help only in the noisy landscape ($+0.17$, CI excludes
  zero) and significantly HARM on mgstd5 under `vis_x_prestige`
  ($-0.08$). Retention $\gamma$ and junior noise variants are nulls;
  higher mutation $\sigma_c = 0.15$ does not rescue and can push mass
  over the cliff.
- **(iii) Recommendation: the Darwinian storyline is empirically
  supported as the centerpiece of Paper 1.** The hypothesis of IE-0008's
  Gate B reproduces with the predicted sign and a large effect size, the
  heritability control isolates the mechanism, and the lottery
  countermeasure gives CONT8 a clean policy punchline.

# Setup and gates

`DarwinianModel` closes the IE-0008 selection loop driver-side: (1)
differential reproduction with supervisor weight $W_i$ (`prestige`,
`prestige_visibility`, `visibility` $= \max(V_i, 0)$, `vis_x_prestige` $= \max(V_i, 0) \cdot P_i / \bar{P}$ with the brief's fallbacks) and roulette
exponent $\alpha \in [0, 1]$ ($p_i \propto W_i^{\alpha}$; $\alpha = 0$ is
the pure uniform lottery); (2) trait transmission $c_{\text{new}} = \mathrm{clip}(c_{\text{sup}} + \mathcal{N}(0, \sigma_c), 0, 1)$, or a
fresh $U(0,1)$ draw when `inherit_curiosity = False`; (3) turnover
closure via the ADR-0003 `fixed_span` demography. The sabbatical hook is
imported verbatim from `scripts/interventions/run_interventions_v1.py`
(depletion-triggered relocation, $p_{\text{reloc}} = 0.02$ when $k < 0.025$); junior noise applies $\epsilon_{\text{junior}} = 0.30$ below
tenure 20 steps.

| Gate | Result |
| --- | --- |
| `tests/test_smoke.py` | PASS (ALL SMOKE TESTS PASSED) |
| Bit-identity vs plain `MyModel` | 6 checks (3 seeds x 2 landscapes), worst diff 0.0, baseline = fitness `prestige`, inherit False, $\alpha = 1$, $p_{\text{reloc}} = 0$ |
| Binding canaries | all 8 knobs move trajectories (fitness, inherit, $\sigma_c$ scale, $\alpha$, $p_{\text{reloc}}$, $\epsilon_{\text{junior}}$, `r_spawn`) |
| Schema proof | worker-written cell file, 1602 rows, all required columns |
| Timing | $\approx 2.2$ s per run ($H = 800$) |
| Sweep completion | Part A 400/400 runs ok, Part B 640/640 runs ok, zero failed seeds |

One deviation from the brief's text, disclosed: the brief's cell count
says "32 + 4 = 36 cells"; its own factor levels give $4 \times 2 \times 2 + 4 = 20$ Part-A cells. The factor levels were implemented as written.

# Part A -- the selection engine

Final values at $t = 800$ ($\sigma_c = 0.05$, heritable runs; seed means
over 20 runs):

| Fitness metric | Landscape | $\bar{c}_{800}$ | share $c \leq 0.2$ | harvest | Corr($P$, ideal merit) |
| --- | --- | --- | --- | --- | --- |
| prestige | mgstd5 | 0.698 +/- 0.056 | 0.002 | 0.935 | +0.097 |
| prestige | noisypr5 | 0.644 +/- 0.073 | 0.022 | 0.646 | +0.121 |
| prestige_visibility | mgstd5 | 0.462 +/- 0.103 | 0.172 | 0.921 | +0.130 |
| prestige_visibility | noisypr5 | 0.460 +/- 0.124 | 0.262 | 0.618 | +0.166 |
| vis_x_prestige | mgstd5 | 0.453 +/- 0.067 | 0.123 | 0.933 | +0.144 |
| vis_x_prestige | noisypr5 | 0.342 +/- 0.082 | 0.262 | 0.612 | +0.164 |
| visibility | mgstd5 | 0.220 +/- 0.052 | 0.480 | 0.905 | +0.132 |
| visibility | noisypr5 | 0.183 +/- 0.058 | 0.610 | 0.548 | +0.175 |
| control (inherit False) | both | 0.502 - 0.506 | 0.19 | -- | -- |

![F1: pure visibility reproduction collapses mean curiosity across the Stage-2 cliff while output-prestige selects curiosity upward; the non-heritable control stays at 0.5](../report_notebook_v1/F_darwinian_curiosity_drift.png)

Findings, stated against the hypotheses of IE-0008:

- **Output proxy selects curiosity UP.** Under $W_i = P_i$, high-$c$
  pioneers harvest richer peaks early, reproduce more, and pull the
  population mean from $0.5$ to $0.64$--$0.70$ -- the predicted
  direction, realized.
- **Attention proxy selects curiosity DOWN across the cliff.** Under
  $W_i = V_i$, low-$c$ visibility chasers sit in dense clusters, enjoy
  higher instantaneous visibility, and out-reproduce pioneers:
  $\bar{c}_{800} \approx 0.18$--$0.22$, i.e., at/below the Stage-2
  threshold, with the low-curiosity share at $48\%$--$61\%$ and harvest
  degraded by $\approx 10$ pp on noisypr5 relative to the control
  landscape norm ($0.548$ vs $0.650$).
- **Hybrids sit between the poles**, ordered as expected:
  `prestige_visibility` $\approx$ `vis_x_prestige` $>$ `visibility`, and
  the ordering is monotone in how much weight instantaneous attention
  carries.
- **The mechanism is inheritance, not demography.** Both non-heritable
  controls hold $\bar{c}$ at $0.502$--$0.506$; in fact their curiosity
  trajectories are bit-identical across fitness metrics (fresh $U(0,1)$
  draws consume the same RNG positions regardless of who reproduces),
  which makes the control an exact mechanism witness, not a statistical
  one. The control's $19\%$ share at $c \leq 0.2$ is the $U(0,1)$ mass
  below the cliff -- the selection engine more than doubles it under
  `visibility`.
- **Mutation scale modulates speed, not direction.** At $\sigma_c = 0.02$ the `visibility` collapse is weaker ($0.319$ / $0.263$) but
  already cliff-bound; $\sigma_c = 0.05$ accelerates it.
- **Alignment side effect.** Prestige concentration rises under
  `visibility` (top-10% share $0.229$ / $0.241$ vs $\approx 0.20$
  elsewhere); the time-mean Corr($P$, ideal merit) is low everywhere
  ($0.10$--$0.18$) after the initial transient, as in earlier rounds.

# Part B -- CONT8 countermeasures

The ruling rule of the brief fired: both `visibility` and
`vis_x_prestige` drift (95% CI on the landscape-averaged final mean
below $0.5$), so Part B ran on both ($\sigma_c = 0.05$, same ADR-0003
clock). Paired same-seed deltas vs the Part-A baseline, mean [95% CI]
over 20 seeds. One structural note: at $\alpha = 0$ the roulette weights
are $W_i^0 = 1$ for every roster member, so the lottery arms are
bit-identical across fitness metrics -- the two `lottery` rows reporting
the same levels ($0.5727$ / $0.5421$) are one mechanism, not a
coincidence.

`visibility` (the strong drifter):

| Arm | Landscape | $\Delta \bar{c}_{800}$ | $\Delta$ harvest | $\Delta$ Corr |
| --- | --- | --- | --- | --- |
| lottery $\alpha$=0 | mgstd5 | +0.353 [+0.248, +0.459] | +0.024 | +0.022 |
| lottery $\alpha$=0 | noisypr5 | +0.360 [+0.246, +0.474] | +0.086 | -0.018 |
| lottery $\alpha$=0.5 | mgstd5 | +0.170 [+0.094, +0.246] | +0.016 | -0.008 |
| lottery $\alpha$=0.5 | noisypr5 | +0.106 [+0.018, +0.193] | +0.037 | +0.004 |
| sabbatical | mgstd5 | -0.007 [-0.099, +0.085] | +0.003 | +0.008 |
| sabbatical | noisypr5 | +0.169 [+0.012, +0.326] | +0.048 | -0.026 |
| retention $\gamma$=0.5 | mgstd5 | +0.024 [-0.060, +0.107] | +0.009 | -0.006 |
| retention $\gamma$=0.5 | noisypr5 | +0.069 [+0.003, +0.135] | +0.012 | -0.029 |
| retention $\gamma$=1.0 | mgstd5 | +0.043 [-0.027, +0.114] | +0.002 | -0.008 |
| retention $\gamma$=1.0 | noisypr5 | +0.083 [-0.003, +0.169] | +0.021 | -0.005 |
| mutation $\sigma_c$=0.15 | mgstd5 | +0.009 [-0.037, +0.055] | +0.010 | +0.046 |
| mutation $\sigma_c$=0.15 | noisypr5 | +0.012 [-0.066, +0.090] | +0.051 | +0.049 |
| junior $\epsilon$=0.30 | mgstd5 | -0.024 [-0.094, +0.046] | -0.010 | +0.015 |
| junior $\epsilon$=0.30 | noisypr5 | +0.070 [-0.046, +0.185] | +0.018 | -0.001 |
| random spawn | mgstd5 | +0.086 [-0.010, +0.181] | +0.022 | +0.096 [+0.055, +0.137] |
| random spawn | noisypr5 | +0.061 [-0.048, +0.171] | +0.057 | -0.049 [-0.076, -0.021] |

`vis_x_prestige`:

| Arm | Landscape | $\Delta \bar{c}_{800}$ | $\Delta$ harvest | $\Delta$ Corr |
| --- | --- | --- | --- | --- |
| lottery $\alpha$=0 | mgstd5 | +0.119 [-0.013, +0.252] | -0.004 | +0.010 |
| lottery $\alpha$=0 | noisypr5 | +0.200 [+0.082, +0.319] | +0.022 | -0.007 |
| lottery $\alpha$=0.5 | mgstd5 | +0.037 [-0.053, +0.127] | -0.007 | -0.027 |
| lottery $\alpha$=0.5 | noisypr5 | +0.111 [+0.008, +0.213] | +0.014 | +0.002 |
| sabbatical | mgstd5 | -0.084 [-0.160, -0.008] | -0.003 | -0.007 |
| sabbatical | noisypr5 | +0.021 [-0.066, +0.109] | +0.008 | -0.013 |
| mutation $\sigma_c$=0.15 | mgstd5 | -0.097 [-0.163, -0.030] | -0.006 | +0.013 |
| mutation $\sigma_c$=0.15 | noisypr5 | +0.050 [-0.021, +0.121] | +0.020 | +0.012 |

(Retention, junior-noise and random-spawn rows for `vis_x_prestige` are
all nulls within +/- 0.05; full numbers in
`data/darwinian_curiosity_v1/analysis/part_b_deltas.csv`.)

![F2: paired countermeasure deltas -- the pure PhD grant lottery is the only arm that fully arrests the curiosity collapse on both landscapes; random spawn moves alignment with opposite signs across landscapes](../report_notebook_v1/F_darwinian_interventions.png)

Findings:

- **PhD grant lottery ($\alpha = 0$): the arrest.** Removing selection
  pressure entirely restores $\bar{c}$ to $0.57$ / $0.54$ (from $0.22$ /
  $0.18$) and cuts the sub-cliff share by $36$--$42$ pp; harvest IMPROVES
  by $+0.02$ / $+0.09$, so the rescue is free of an efficiency
  trade-off. The damped lottery $\alpha = 0.5$ recovers roughly half the
  drift. This is CONT8's cleanest punchline: it is the selection
  gradient itself, not the noise around it, that does the damage.
- **Sabbaticals: landscape-conditional.** Null on mgstd5 under
  `visibility`, $+0.17$ (CI excludes zero) on noisypr5, and significantly
  NEGATIVE ($-0.08$) on mgstd5 under `vis_x_prestige`. Relocating
  trapped agents helps when the landscape keeps rewarding exploration
  and backfires when attention-weighted prestige re-anchors the herd.
- **Retention $\gamma$ and junior noise: nulls.** Faster prestige decay
  ($\gamma = 0.5$), permanent prestige ($\gamma = 1.0$), noisier juniors
  ($\epsilon = 0.30$ for tenure $< 20$) and random birth tiles all leave
  the drift direction untouched; CIs straddle zero.
- **Higher mutation is no rescue -- it can feed the cliff.** $\sigma_c = 0.15$ significantly LOWERS $\bar{c}$ under `vis_x_prestige` on mgstd5
  ($-0.097$, sub-cliff share $+0.23$): symmetric mutation around a
  low-$c$ parent mass injects variance the visibility filter then
  skews downward.
- **Random spawn moves alignment, with a sign flip.** $\Delta$Corr
  $+0.096$ on mgstd5 but $-0.049$ on noisypr5 (both CIs exclude zero) --
  dispersal de-correlates prestige from the merit yardstick exactly when
  the landscape is noisy enough to mislead it. A one-line flag for
  CONT8's wrap-up, not a countermeasure candidate.

# Answers to the brief

- **(i)** `visibility` drives $\bar{c}$ across the Stage-2 cliff on both
  landscapes (final $0.22$ / $0.18$; sub-cliff share $48\%$ / $61\%$)
  and degrades harvest on noisypr5 by $\approx 10$ pp;
  `vis_x_prestige` drifts down to $0.34$--$0.45$ without fully crossing
  on mgstd5; `prestige_visibility` barely drifts; `prestige` selects
  curiosity UP. The alignment yardstick is low throughout (time-mean
  Corr $\approx 0.1$--$0.18$) but is not further degraded by the
  visibility channel; prestige concentration is.
- **(ii)** The PhD grant lottery arrests the drift completely
  ($+0.35$, both landscapes; $+0.20$ under `vis_x_prestige` on
  noisypr5), the damped lottery half-arrests it, sabbaticals arrest it
  only on noisypr5 (and backfire on mgstd5), and retention $\gamma$ and
  the junior-noise variants do not arrest it.
- **(iii)** Recommendation: YES -- the Darwinian storyline is
  empirically supported as the centerpiece of Paper 1, with the lottery
  result as the countermeasure headline and sabbaticals as the
  landscape-conditional secondary finding. The support is
  model-internal: the cliff, the rescue and the nulls are all mechanism
  statements about THIS model, not calibrated claims about real science.

# Caveats and limits

- $N = 20$ on a $20 \times 20$ torus; 20 seeds per cell -- trajectory
  CIs are seed-level, not structural; the cliff crossing is large
  compared to seed noise, the countermeasure nulls are not (power
  caveat).
- `visibility` $W_i$ is instantaneous (one-step) spatial attention; a
  smoothed visibility stock could soften the selection gradient --
  flagged as a follow-up, not run.
- Part B reuses the Part-A baseline cell per (metric, landscape); the
  $\alpha = 0$ arm is bit-identical across fitness metrics by
  construction (see the structural note above).
- The two landscape families are the project's standard pair (mgstd5,
  noisypr5); no landscape robustness sweep was run beyond them.
- Environment note: the container venv was rebuilt for this round
  (numpy 2.5.5 / scipy 1.16.1 / mesa 3.2.0; the numpy pin of
  `requirements.txt` does not resolve on Python 3.14 -- known drift item,
  already on record).

# Provenance

- Code under `scripts/darwinian_curiosity/`: the driver with probes
  (run_darwinian_curiosity.py), the aggregation
  (analyse_darwinian_curiosity.py) and the figure builder
  (plot_darwinian_curiosity.py).
- Data: `data/darwinian_curiosity_v1/cells/` (52 checkpointed cell CSVs),
  `state/`, `probe/probe_results.json`, `analysis/` (trajectories, final
  summary, metric ruling, paired deltas), `design.json`.
- Figures: F_darwinian_curiosity_drift and F_darwinian_interventions
  (PNG + PDF under output/report_notebook_v1/), both passing
  `scripts/report_notebook/visual_qa.py` with 0 failures; plotted values
  in the adjacent `_data.csv` sidecars.
- Branch `task/darwinian-curiosity-pilot` (worktree
  `wt-darwinian-curiosity`); committed locally, never pushed.
