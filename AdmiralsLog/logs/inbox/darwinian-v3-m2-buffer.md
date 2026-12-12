---
title: "Log inbox entry - Darwinian v3 M2 buffer robustness sweep"
author: "Hermes Agent (statistics profile)"
date: "2026-12-12"
tags: [log-inbox, darwinian-curiosity, tier-m2, dyadic, buffer-robustness]
project: "sciencemodels"
---

Fold into `AdmiralsLog/logs/2026-12.md` (append-only); then delete this
file from the inbox.

## 2026-12-12 --- Darwinian v3 M2 buffer robustness executed (branch `task/darwinian-v3-m2-bridge`)

**Summary.** Owner follow-up to the v3 M2 bridge: is the lambda = 1
buffer robust across credit regimes and pull strengths?
`run_v3_m2_buffer.py` (no model file touched; imports the bridge
driver's probe-proven helpers) sweeps credit_sharing in {structural,
equal_split} x dyadic_move_pull in {0.0, 0.5, 1.0} at lambda = 1 under
`visibility` reproduction on both landscapes = 12 cells x 20 seeds =
240 runs, H = 800, ADR-0003 clock, written strictly to
`data/darwinian_v3_m2_buffer/`. Gates: smoke PASS; M1 bit-identity
(imported, worst 0.0); pull binds THROUGH the scale and credit binds;
schema ok; 240/240 runs ok. Cross-round canary: the pull = 1.0 /
equal_split cells are bit-identical to the v3 bridge's
V3_m2lam1_visibility_* cells on both landscapes.

**Headline results.** The buffer is robust: paired deltas of final
mean curiosity vs M1 are positive in 12/12 arm-landscape cells and
significant in 8/12, ranging from +0.01 (structural, pull = 0,
mgstd5 -- the near-null) to +0.24 (structural, pull = 1, noisypr5).
Move pull is the dominant lever on noisypr5 (monotone +0.13 -> +0.24
for both credit regimes); credit regime is secondary and never flips
sign or magnitude. Costs follow the landscape: on mgstd5 the pull = 1
buffer costs harvest (-0.05, significant, equal_split) and alignment
(up to -0.06); on noisypr5 it is free (+0.02 to +0.04 harvest) and
alignment-neutral. The "buffers, never arrests" ceiling holds
everywhere: every arm ends below the 0.5 founder mean. Verdict: the
M2-Paper-1 interaction is not a knife-edge artifact of one Tier-M2
configuration -- it deserves one qualified paragraph in Paper 1 rather
than a clean exile to Paper 2; the lever that REMOVES the collapse
remains the reproduction rule (the pilot's lottery).

**Deliverables.** Report + PDF at
`output/reports/darwinian_v3_m2_buffer.{md,pdf}` (compile-here PASS,
3 pages, overflow clean); figure
`output/report_notebook_v1/F_darwinian_v3_m2_bridge_buffer.{png,pdf}`
(visual_qa 0 failures, sidecar CSV adjacent); data under
`data/darwinian_v3_m2_buffer/` (12 cell CSVs + state + probe +
analysis incl. canary.json). Committed locally on
`task/darwinian-v3-m2-bridge` by pathspec; NOT pushed.
