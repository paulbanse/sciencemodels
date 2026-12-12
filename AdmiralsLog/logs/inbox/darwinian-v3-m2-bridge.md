---
title: "Log inbox entry - Darwinian v3 M2 bridge (CONT8 / Tier M2)"
author: "Hermes Agent (statistics profile)"
date: "2026-12-12"
tags: [log-inbox, darwinian-curiosity, tier-m2, dyadic, bridge]
project: "sciencemodels"
---

Fold into `AdmiralsLog/logs/2026-12.md` (append-only); then delete this
file from the inbox.

## 2026-12-12 --- Darwinian v3 M2 bridge executed (branch `task/darwinian-v3-m2-bridge`)

**Summary.** Ran the dispatched M2-bridge round in the worktree
`wt-darwinian-v3-m2`: `run_v3_m2_bridge.py` (no model file touched)
crosses the Darwinian curiosity engine with Tier M2 collaboration --
3 arms (M1 off; M2 logit prestige-matching lambda = 0; M2
goal-matching lambda = 1; pull = 1.0, equal-split credit, newcomer
regime) x 2 reproduction fitnesses (prestige, visibility) x 2
landscapes (mgstd5, noisypr5) = 12 cells x 20 seeds = 240 runs, H = 800
on the ADR-0003 clock. All probes green: smoke PASS; M1 baseline
bit-identical to plain `MyModel` (6 checks, worst 0.0); M2 binding
(lambda 0 vs 1 differ; links on 800--801 of 801 steps); schema + timing
proofs. 240/240 runs ok, zero failed seeds.

**Headline results.** Goal-matched collaboration BUFFERS but does not
arrest the visibility-driven collapse: under `visibility`, M2 lambda =
1 lifts final mean curiosity from 0.22 to 0.38 (mgstd5, paired delta
+0.165 [+0.041, +0.288]) and from 0.18 to 0.41 (noisypr5, +0.228
[+0.082, +0.374]) -- the population leaves the Stage-2 cliff floor yet
still drifts below the 0.5 founder mean (~two-thirds of the collapse
depth absorbed). Prestige-matching (lambda = 0) helps only on noisypr5
(+0.193). Under `prestige` reproduction M2 is neutral (all deltas
within +/- 0.08, CIs straddle zero). Costs: lambda = 1 under
visibility/mgstd5 significantly lowers harvest (-0.054) and Corr(P,
ideal merit) (-0.058); prestige-matching lowers alignment in 3 of 4
cells. Mechanism measured: lambda = 1 sustains ~27--29 active links and
thins the herd (co-harvest teams 10--12 vs 14--17 agents). **Answer to
the brief: M2 does NOT leave the Darwinian drift unchanged under
attention-based reproduction -- the clean Paper-2 separation needs a
one-sided qualification (interaction only under visibility fitness).**

**Deliverables.** Report + PDF at
`output/reports/darwinian_v3_m2_bridge.{md,pdf}` (compile-here PASS,
3 pages, overflow clean); figure
`output/report_notebook_v1/F_darwinian_v3_m2_bridge.{png,pdf}`
(visual_qa 0 failures, sidecar CSV adjacent); data under
`data/darwinian_v3_m2/` (12 cell CSVs + state + probe + analysis).
Committed locally on `task/darwinian-v3-m2-bridge` by pathspec; NOT
pushed.
