---
title: "Darwinian v3 - M2 bridge: does goal-matched collaboration buffer visibility-driven curiosity collapse?"
version: 1
date: 2026-12-12
revision-vehicle: strikethrough
revision-renders: "md, pdf, html"
tags: [darwinian-curiosity, tier-m2, dyadic, bridge, ie-0008, cont8, not-calibrated]
project: sciencemodels
---

**Version 1** (December 2026)

> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13).
> Bridge round between the Paper-1 Darwinian storyline
> (`darwinian_curiosity_v1`) and the Paper-2 collaboration tier (M2):
> does goal-matched collaboration (M2, $\lambda = 1$) slow or buffer the
> visibility-driven curiosity collapse, or does M2 leave the Darwinian
> drift unchanged -- which would confirm M2 belongs cleanly in Paper 2?
> **No model file was edited** -- the driver
> `scripts/darwinian_curiosity/run_v3_m2_bridge.py` reuses the
> probe-proven `DarwinianModel(MyModel)`. Grid: 3 collaboration arms x 2
> reproduction fitnesses x 2 landscapes = 12 cells x 20 seeds = 240
> runs, $H = 800$ steps = 10 generations on the ADR-0003 clock ($N = 20$,
> $g = 0.25$, `fixed_span`, $\tau_{\max} = 80$, $\gamma = 0.933$,
> $\sigma_c = 0.05$, inheritance on). Every number below is recomputed
> from `data/darwinian_v3_m2/cells/` by
> `analyse_plot_v3_m2_bridge.py`.

# Summary

- **Goal-matched collaboration BUFFERS the collapse -- it does not
  arrest it.** Under `visibility` reproduction, M2 with $\lambda = 1$
  lifts final mean curiosity from $0.22$ to $0.38$ (mgstd5, paired
  $\Delta = +0.16$) and from $0.18$ to $0.41$ (noisypr5,
  $\Delta = +0.23$); both 95% CIs exclude zero. The population is pulled off the
  Stage-2 cliff floor, but it still drifts downward from the $0.5$
  founder mean -- M2 absorbs roughly two-thirds of the collapse depth,
  not all of it.
- **Under `prestige` reproduction M2 is neutral.** All curiosity deltas
  are within $\pm 0.08$ with CIs straddling zero; the upward selection
  of the output proxy is unchanged.
- **Answer to the brief: the Paper-2 separation is NOT perfectly
  clean.** M2 does not leave the Darwinian drift unchanged under
  attention-based reproduction -- goal-matching interacts with the
  Paper-1 mechanism as a partial buffer. The interaction is one-sided:
  no effect under output-based reproduction. A cost attaches: on mgstd5
  under `visibility`, $\lambda = 1$ significantly LOWERS the harvested
  share ($-0.05$) and prestige-merit alignment ($-0.06$).

# Setup and gates

Collaboration arms (Tier-M2 configuration of the brief): **M1** dyadic
off; **M2 $\lambda = 0$** prestige-matching; **M2 $\lambda = 1$**
goal-matching, both with `dyadic_mode = "logit"`,
`dyadic_move_pull = 1.0`, `credit_sharing = "equal_split"` and the
model-default `newcomer` proposal regime every earlier M2 round used.
Reproduction fitnesses `prestige` and `visibility`; landscapes mgstd5
and noisypr5; Darwinian knobs at the pilot baseline ($\sigma_c = 0.05$,
inheritance on, $\alpha = 1$, $p_{\text{reloc}} = 0$).

| Gate | Result |
| --- | --- |
| `tests/test_smoke.py` | PASS (ALL SMOKE TESTS PASSED) |
| Bit-identity vs plain `MyModel` | 6 checks (3 seeds x 2 landscapes), worst diff 0.0, M1 baseline |
| Binding canaries | M2 arms move trajectories; $\lambda = 0$ vs $\lambda = 1$ differ; links form on 800--801 of 801 steps per M2 run |
| Schema proof | worker-written cell file, 1602 rows, all columns present |
| Timing | 2.3--2.9 s per run ($H = 800$) |
| Sweep completion | 240/240 runs ok, zero failed seeds |

# Results

Final mean curiosity at $t = 800$ (seed means over 20 runs):

| Arm | Fitness | mgstd5 | noisypr5 |
| --- | --- | --- | --- |
| M1 | prestige | 0.698 +/- 0.056 | 0.644 +/- 0.073 |
| M2 $\lambda$=0 | prestige | 0.698 +/- 0.055 | 0.726 +/- 0.062 |
| M2 $\lambda$=1 | prestige | 0.698 +/- 0.064 | 0.655 +/- 0.069 |
| M1 | visibility | 0.220 +/- 0.052 | 0.183 +/- 0.058 |
| M2 $\lambda$=0 | visibility | 0.313 +/- 0.091 | 0.375 +/- 0.121 |
| M2 $\lambda$=1 | visibility | 0.384 +/- 0.111 | 0.410 +/- 0.124 |

Paired same-seed deltas vs M1, mean [95% CI] over 20 seeds:

| Fitness | Landscape | Arm | $\Delta \bar{c}_{800}$ | $\Delta$ harvest | $\Delta$ Corr |
| --- | --- | --- | --- | --- | --- |
| prestige | mgstd5 | $\lambda$=0 | -0.001 [-0.083, +0.081] | +0.002 | -0.200 [-0.244, -0.156] |
| prestige | mgstd5 | $\lambda$=1 | +0.000 [-0.064, +0.065] | -0.000 | -0.029 [-0.061, +0.003] |
| prestige | noisypr5 | $\lambda$=0 | +0.081 [-0.020, +0.182] | +0.005 | -0.091 [-0.115, -0.068] |
| prestige | noisypr5 | $\lambda$=1 | +0.011 [-0.074, +0.096] | -0.003 | -0.008 [-0.030, +0.013] |
| visibility | mgstd5 | $\lambda$=0 | +0.093 [-0.021, +0.207] | -0.027 | -0.147 [-0.208, -0.087] |
| visibility | mgstd5 | $\lambda$=1 | +0.165 [+0.041, +0.288] | -0.054 [-0.103, -0.006] | -0.058 [-0.097, -0.020] |
| visibility | noisypr5 | $\lambda$=0 | +0.193 [+0.042, +0.343] | +0.035 | -0.110 [-0.147, -0.072] |
| visibility | noisypr5 | $\lambda$=1 | +0.228 [+0.082, +0.374] | +0.023 | -0.010 [-0.039, +0.020] |

Link stock at $t = 800$ (mean active links, M1 is zero by
construction): $\lambda = 1$ sustains $26.8$--$28.8$ links under
`visibility` and $8.8$--$9.0$ under `prestige`; $\lambda = 0$ sustains
$1.8$--$2.3$. Co-harvest teams fall from $\approx 14$--$17$ agents (M1
herd) to $\approx 8$--$12$ under M2.

![F: mean-curiosity trajectories by collaboration arm -- under visibility fitness the M1 herd crosses the Stage-2 cliff while goal-matching (lambda=1) holds the population near 0.4; under prestige fitness the arms coincide](../report_notebook_v1/F_darwinian_v3_m2_bridge.png)

# Interpretation

- **The buffer mechanism is plausible and measured, not asserted.**
  Goal-matching links agents by proximity-merit and pulls them into
  co-moving co-harvest teams ($\approx 27$ active links under
  `visibility`): a scientist's attention then flows through the team
  rather than the herd, so low-$c$ herd-sitting loses part of its
  reproductive edge. The herd itself measurably thins (teams of
  $10$--$12$ instead of $14$--$17$). Prestige-matching ($\lambda = 0$)
  forms too few links ($\approx 2$) to matter on mgstd5 and helps only
  on noisypr5, where prestige signals are noisy.
- **But the selection gradient still points down.** Under
  `visibility`, even $\lambda = 1$ ends at $0.38$--$0.41$, well below
  the $0.5$ founder mean: reproduction still favors the visible, M2
  only levies a tax on the advantage. Compare the pilot's PhD lottery,
  which removed the gradient itself ($+0.35$, back to $0.54$--$0.57$).
- **Neutrality under `prestige`.** With the output proxy there is
  nothing to buffer, and nothing happens -- the clean Paper-2 property
  holds exactly where the reproduction metric is not attention-based.
- **Costs.** Goal-matching under `visibility` on mgstd5 significantly
  lowers harvest ($-0.054$) and Corr($P$, ideal merit) ($-0.058$);
  prestige-matching lowers Corr($P$, ideal merit) in three of four
  cells (up to $-0.20$). Link-mediated attention de-couples prestige
  from the merit yardstick -- the same flag the pilot's random-spawn
  arm raised.

# Caveats and limits

- The buffer claim is a seed-level statement over 20 runs per cell; the
  two significant deltas are large ($\geq 0.16$) relative to their CIs,
  the nulls under `prestige` are not power-proofed.
- Only the brief's M2 configuration was run (pull $= 1.0$, equal-split
  credit, newcomer regime); other credit regimes or pull strengths may
  move the buffer size -- flagged as follow-up, not run.
- Landscapes limited to the project's standard pair; $N = 20$ on the
  $20 \times 20$ torus.

# Provenance

- Code under `scripts/darwinian_curiosity/`: the bridge driver
  (run_v3_m2_bridge.py, reusing the pilot's probe-proven
  `DarwinianModel`) and the analysis + figure builder
  (analyse_plot_v3_m2_bridge.py).
- Data: `data/darwinian_v3_m2/cells/` (12 checkpointed cell CSVs),
  `state/`, `probe/probe_results.json`, `analysis/` (trajectories,
  final summary, paired deltas), `design.json`.
- Figure: F_darwinian_v3_m2_bridge (PNG + PDF under
  output/report_notebook_v1/), passing the house visual QA
  (scripts/report_notebook/visual_qa.py) with 0 failures; plotted
  values in the adjacent `_data.csv` sidecar.
- Branch `task/darwinian-v3-m2-bridge` (worktree `wt-darwinian-v3-m2`);
  committed locally, never pushed.
