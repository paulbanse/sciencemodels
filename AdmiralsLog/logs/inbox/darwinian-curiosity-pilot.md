---
title: "Log inbox entry - Darwinian curiosity pilot (CONT8 / IE-0008)"
author: "Hermes Agent (statistics profile)"
date: "2026-12-12"
tags: [log-inbox, darwinian-curiosity, cont8, ie-0008]
project: "sciencemodels"
---

Fold into `AdmiralsLog/logs/2026-12.md` (append-only); then delete this
file from the inbox.

## 2026-12-12 --- Darwinian curiosity pilot executed (CONT8 / IE-0008, branch `task/darwinian-curiosity-pilot`)

**Summary.** Ran the dispatched Darwinian-curiosity pilot in the worktree
`wt-darwinian-curiosity`: `DarwinianModel(MyModel)` driver
(`scripts/darwinian_curiosity/`, no model file touched) closing the
IE-0008 Gate-B selection loop (fitness-weighted reproduction roulette,
bounded-Gaussian curiosity inheritance, ADR-0003 fixed-span turnover).
All probes green: `tests/test_smoke.py` PASS; bit-identity vs plain
`MyModel` (6 checks, 3 seeds x 2 landscapes, worst diff 0.0); 8 binding
canaries; schema + timing proofs. Part A: 20 cells x 20 seeds = 400 runs
(the brief's "32 + 4 = 36" count is arithmetically off; its stated
factor levels give 16 + 4 = 20, implemented as written, disclosed in the
report). Part B (both `visibility` and `vis_x_prestige` drift, so the
brief's two-metric clause fired): 32 cells x 20 seeds = 640 runs, H =
800. Zero failed seeds.

**Headline results.** (i) Pure `visibility` reproduction collapses mean
curiosity from 0.5 to 0.220 (mgstd5) / 0.183 (noisypr5) -- across the
Stage-2 cliff, with 48% / 61% of agents at c <= 0.2 and noisypr5 harvest
degraded ~10 pp; `vis_x_prestige` drifts to 0.45 / 0.34;
`prestige_visibility` to 0.46; output `prestige` selects curiosity UP
(0.70 / 0.64). Non-heritable controls stay at 0.50 (curiosity
trajectories bit-identical across fitness metrics -- an exact mechanism
witness). (ii) The pure PhD grant lottery (alpha = 0) is the only
countermeasure that fully arrests the drift (+0.35 mean curiosity, both
landscapes, CIs exclude zero; harvest improves, no trade-off);
alpha = 0.5 half-arrests; sabbaticals help only on noisypr5 (+0.17) and
backfire on mgstd5 under `vis_x_prestige` (-0.08); retention gamma and
junior-noise variants are nulls; higher mutation (sigma_c = 0.15) can
feed the cliff. (iii) Report recommends the Darwinian storyline as
Paper-1 centerpiece with the lottery as the policy headline.

**Deliverables.** Report + PDF at
`output/reports/darwinian_curiosity_v1.{md,pdf}` (compile-here PASS,
6 pages, overflow check clean); figures
`output/report_notebook_v1/F_darwinian_curiosity_drift.{png,pdf}` and
`F_darwinian_interventions.{png,pdf}` (visual_qa 0 failures, sidecar
CSVs adjacent); data under `data/darwinian_curiosity_v1/` (52
checkpointed cell CSVs + state + probe + analysis aggregates).
Committed locally on `task/darwinian-curiosity-pilot` by pathspec; NOT
pushed. Environment note: container venv rebuilt (numpy 2.5.5 /
scipy 1.16.1 / mesa 3.2.0 on Python 3.14; the numpy 2.3.2 pin does not
resolve there -- known requirements drift item).
