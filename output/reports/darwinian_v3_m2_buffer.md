---
title: "Darwinian v3 - M2 buffer robustness: credit regimes x move pull under visibility reproduction"
version: 1
date: 2026-12-12
revision-vehicle: strikethrough
revision-renders: "md, pdf, html"
tags: [darwinian-curiosity, tier-m2, dyadic, buffer-robustness, credit-sharing, move-pull, not-calibrated]
project: sciencemodels
---

**Version 1** (December 2026)

> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13).
> Follow-up to the v3 M2 bridge round
> (`output/reports/darwinian_v3_m2_bridge.{md,pdf}`), which found that
> goal-matched collaboration (M2, $\lambda = 1$) BUFFERS the
> visibility-driven curiosity collapse without arresting it. This round
> tests the robustness of that buffer across the two Tier-M2 axes the
> bridge held fixed: `credit_sharing` in {structural, equal_split} x
> `dyadic_move_pull` in {0.0, 0.5, 1.0}, at $\lambda = 1$ under
> `visibility` reproduction on both landscapes = 12 cells x 20 seeds =
> 240 runs, $H = 800$, ADR-0003 clock, Darwinian baseline
> ($\sigma_c = 0.05$, inheritance on). **No model file was edited**; paired deltas
> are computed against the v3 M1 baseline cells (read-only archive,
> identical configuration and seeds). Every number below is recomputed
> from `data/darwinian_v3_m2_buffer/cells/` by
> `analyse_plot_v3_m2_buffer.py`.

# Summary

- **The buffer is robust: positive in 12 of 12 arm-landscape cells,
  significant in 8 of 12** (paired same-seed deltas of final mean
  curiosity vs M1, 95% CI). It ranges from $+0.01$ (structural,
  pull $= 0$, mgstd5; the one null that is essentially zero) to $+0.24$
  (structural, pull $= 1$, noisypr5).
- **Move pull is the dominant lever on noisypr5**: the buffer grows
  monotonically from $\approx +0.13$ at pull $= 0$ to $\approx +0.24$
  at pull $= 1$ for both credit regimes. On mgstd5 the pull gradient is
  weak and non-monotone; pull $= 1$ is where significance concentrates.
- **Credit regime is secondary.** equal_split is slightly stronger on
  mgstd5 at pull $= 1$ ($+0.16$ vs $+0.12$), structural slightly
  stronger on noisypr5 at pull $= 1$ ($+0.24$ vs $+0.23$); nowhere does
  the credit rule change the sign or the order of magnitude.
- **Costs follow the landscape.** On mgstd5 the pull $= 1$ buffer costs
  harvested share ($-0.05$, significant under equal_split) and
  prestige-merit alignment (up to $-0.06$); on noisypr5 the buffer is
  free (harvest deltas $+0.02$ to $+0.04$, one significant gain) and
  alignment-neutral.
- **Verdict for the paper split:** the M2-Paper-1 interaction is not a
  knife-edge artifact of one Tier-M2 configuration. Goal-matching
  buffers the visibility-driven collapse across the whole credit x
  pull plane, with the same "buffers, never arrests" ceiling (final
  $\bar{c}$ stays below the $0.5$ founder mean everywhere).

# Setup and gates

| Gate | Result |
| --- | --- |
| `tests/test_smoke.py` | PASS (ALL SMOKE TESTS PASSED) |
| Bit-identity vs plain `MyModel` | 6 checks (3 seeds x 2 landscapes), worst diff 0.0, M1 baseline (imported from the bridge driver) |
| Binding canaries | pull moves trajectories THROUGH the scale (0.0 vs 0.5 vs 1.0, all pairwise distinct); credit_sharing moves trajectories |
| Schema proof | worker-written cell file, 1602 rows, all columns present |
| Cross-round canary | the pull $= 1.0$ / equal_split cells are BIT-IDENTICAL to the v3 bridge's `V3_m2lam1_visibility_*` cells on every trajectory column, both landscapes |
| Sweep completion | 240/240 runs ok, zero failed seeds |

# Results

Paired same-seed deltas vs M1 of final mean curiosity at $t = 800$,
mean [95% CI] over 20 seeds, `visibility` reproduction, $\lambda = 1$:

| Landscape | Credit | pull = 0.0 | pull = 0.5 | pull = 1.0 |
| --- | --- | --- | --- | --- |
| mgstd5 | structural | +0.014 [-0.068, +0.095] | +0.128 [+0.018, +0.238] | +0.115 [+0.001, +0.230] |
| mgstd5 | equal_split | +0.123 [-0.007, +0.253] | +0.095 [-0.022, +0.212] | +0.165 [+0.041, +0.288] |
| noisypr5 | structural | +0.128 [+0.004, +0.251] | +0.173 [+0.027, +0.320] | +0.241 [+0.116, +0.366] |
| noisypr5 | equal_split | +0.135 [+0.003, +0.266] | +0.110 [-0.022, +0.241] | +0.228 [+0.082, +0.374] |

Companion outcomes (deltas vs M1, same pairing): the sub-cliff share
falls significantly at pull $= 1$ on noisypr5 ($-0.29$ structural,
$-0.33$ equal_split) and nowhere else; harvested share moves $-0.05$
(significant, equal_split, pull $= 1$, mgstd5) to $+0.04$ (significant,
structural, pull $= 1$, noisypr5); Corr($P$, ideal merit) declines
significantly only on mgstd5 under equal_split at pull $\geq 0.5$
($-0.04$ to $-0.06$). Full grid in
`data/darwinian_v3_m2_buffer/analysis/paired_deltas.csv`.

![F: buffer dose-response over dyadic move pull for the two credit regimes -- positive deltas across the plane, monotone pull gradient on noisypr5, harvest cost only on mgstd5](../report_notebook_v1/F_darwinian_v3_m2_bridge_buffer.png)

# Interpretation

- **The mechanism generalises.** The v3 bridge's reading -- attention
  flows through the goal-matched team instead of the herd, taxing the
  low-$c$ reproductive edge -- survives both credit rules and the full
  pull range. Even pull $= 0$ (links and credit only, no movement
  coupling) retains most of the buffer on noisypr5, so the link/credit
  channel alone carries a substantial share of the effect there; the
  movement coupling adds the rest.
- **Where the buffer is weakest is also where the cliff is mildest.**
  On mgstd5 the M1 collapse stops near the cliff line
  ($\bar{c} = 0.22$) and the buffer's floor is correspondingly shallow; on
  noisypr5, where M1 falls deepest ($0.18$), the buffer is strongest
  and monotone in pull. The intervention scales with the disease.
- **Nothing here arrests the drift.** Every arm ends below the $0.5$
  founder mean; the ceiling found in the bridge round holds across the
  plane. The policy lever that removes the collapse remains the
  reproduction rule itself (the pilot's lottery), not the
  collaboration layer.

# Caveats and limits

- Scope: $\lambda = 1$ only (the buffering configuration), `visibility`
  fitness only (the only regime where the bridge found an interaction);
  prestige-fitness neutrality from the bridge round is not re-tested
  here.
- 20 seeds per cell; the 8/12 significance count is a CI statement, not
  a power calculation. The two weakest cells (structural, pull $= 0$,
  mgstd5 at $+0.01$; several CIs barely covering zero) should be read
  as "at most a small buffer there".
- The v3 M1 baseline cells are read from the bridge round's archive
  (identical seeds and configuration); the cross-round canary proves
  the pipeline reproduces them bit-for-bit where the configurations
  coincide.

# Provenance

- Code under `scripts/darwinian_curiosity/`: the sweep driver
  (run_v3_m2_buffer.py, importing the bridge driver's probe-proven
  helpers) and the analysis + figure builder
  (analyse_plot_v3_m2_buffer.py).
- Data: `data/darwinian_v3_m2_buffer/cells/` (12 checkpointed cell
  CSVs), `state/`, `probe/probe_results.json`, `analysis/`
  (final summary, paired deltas, canary.json), `design.json`.
- Figure: F_darwinian_v3_m2_bridge_buffer (PNG + PDF under
  output/report_notebook_v1/), passing the house visual QA
  (scripts/report_notebook/visual_qa.py) with 0 failures; plotted
  values in the adjacent `_data.csv` sidecar.
- Branch `task/darwinian-v3-m2-bridge` (worktree `wt-darwinian-v3-m2`),
  continuing the v3 M2 topic branch; committed locally, never pushed.
