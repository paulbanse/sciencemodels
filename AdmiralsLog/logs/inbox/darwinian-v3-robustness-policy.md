---
title: "Log inbox entry - Darwinian curiosity v3: robustness and policy (CONT8 / IE-0008)"
author: "Hermes Agent (statistics profile)"
date: "2026-12-12"
tags: [log-inbox, darwinian-curiosity, cont8, ie-0008, lotteries, finite-size, long-horizon]
project: "sciencemodels"
---

Fold into `AdmiralsLog/logs/2026-12.md` (append-only); then delete this
file from the inbox.

## 2026-12-12 --- Darwinian curiosity v3: partial-lottery thresholds, N=50 robustness, 20-generation equilibrium (branch `task/darwinian-v3-robustness-policy`)

**Summary.** Ran the v3 robustness + policy round in the worktree
`wt-darwinian-v3-policy`: `DarwinianV3Model(DarwinianV2Model)` adds the
mixed-funding lottery share f_lot (inert at 0; bit-identity to the v1
roulette proved, 4 checks). All probes green: smoke PASS; f_lot=1 vs
alpha=0 statistical equivalence (12 seeds, diffs 0.031/0.049 against a
seed sd of 0.25-0.29); f_lot binding; N=50 clock probe (g = 0.625
preserves the 80-step generation: founders fully replaced at step 80).
Sweep: 34 cells x 20 seeds = 680 runs, zero failures, checkpointed under
`data/darwinian_v3_policy/`.

**Headline results.** (Q1) The lottery rescue doses smoothly: mixed
funding needs f_lot* ~ 0.61/0.62 (mgstd5/noisypr5; grid minimum 0.75,
wide bootstrap CIs) to hold c_800 >= 0.40; the damped exponent needs
alpha* ~ 0.45 on mgstd5 but ~ 0.18 on noisypr5. Partial lotteries work
only as a MAJORITY of draws. (Q2) The collapse is NOT a small-N
artefact -- at N = 50 it DEEPENS (visibility: 0.099/0.118 vs
0.220/0.183 at N = 20): drift at N = 20 was masking the selection
gradient. Lottery rescue and prestige up-selection robust at N = 50.
(Q3) Over 20 generations: the smoothed visibility stock
(gamma_v = 0.933) collapses anyway (0.21/0.19, 58-63% sub-cliff,
14-17/20 seeds crossing) -- smoothing changes the lag, not the
attractor; vis_x_prestige holds on mgstd5 (0.43) but erodes on noisypr5
(0.35); the beta = 0.5 blend parks at 0.41-0.45 with sub-cliff share at
the U(0,1) baseline mass -- a self-limiting fixed point just past v2's
tipping point.

**Deliverables.** Report + PDF at
`output/reports/darwinian_v3_robustness_policy.{md,pdf}` (compile-here
PASS, 4 pages, overflow check clean); figure
`output/report_notebook_v1/F_darwinian_v3_robustness_policy.{png,pdf}`
(visual_qa 0 failures + vision audit; sidecar CSV adjacent); analysis
aggregates under `data/darwinian_v3_policy/analysis/`. Committed locally
on `task/darwinian-v3-robustness-policy` by pathspec; NOT pushed.
