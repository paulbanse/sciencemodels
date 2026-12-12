---
title: "Log inbox entry - Paper Darwinian v1 draft (CONT8 manuscript)"
author: "Hermes Agent (statistics profile)"
date: "2026-12-12"
tags: [log-inbox, paper-darwinian, cont8, manuscript]
project: "sciencemodels"
---

Fold into `AdmiralsLog/logs/2026-12.md` (append-only); then delete this
file from the inbox.

## 2026-12-12 --- Paper 1 manuscript draft `drafts/paper_darwinian_v1.md` v1.0 (branch `task/paper-darwinian-v1-draft`)

**Summary.** Authored the CONT8 Paper-1 manuscript in the worktree
`wt-paper-darwinian-v1`: "Selected Against Curiosity: How Reproduction
by Attention Drives Science Across the Herding Cliff --- and How a
Lottery Stops It", ~14 compiled pages, 7 main-text figures, HR-doc with
Revision Log, Abstract, and Section 8 Provenance / Figure-to-Artifact
Map. Structure per the dispatch: (1) intro on Paul's output-vs-
visibility hook with Smaldino & McElreath (2016) and John et al. (2023)
dialogue; (2) model + ADR-0003 Standard Simulation Protocol with the
threefold G / P_out / P_vis distinction and the 3-part Darwinian loop;
(3) static visibility cliff (two-stage scale + combined D5 spatial/
temporal composite); (4) endogenous collapse (bifurcation 0.70/0.64 up
vs 0.220/0.183 down; smoothed stock 0.325/0.229; beta* = 0.392 / 0.231;
paradigm-shock cost 2.7-7.4x latency, -16.6 / -14.6 pp mined); (5) the
lottery policy inversion (+0.35 arrest, zero trade-off; sabbaticals
terrain-conditional; retention/junior noise nulls; high mutation feeds
the cliff); (6) attraction-trias robustness (12/12 vertical, 5,400 runs)
+ refill/M2 boundary notes; (7) policy + limitations; (8) provenance.
Every number traced to the run archives cited; zero invented numbers.

**Deliverables and verification.**

- `drafts/paper_darwinian_v1.{md,pdf}`: compile-here PASS (pandoc /
  xelatex), 14 pages, 0 words past the right margin, all 7 figure
  embeds resolved; single aligned figure numbering (composite D5 image
  `prototypes/D5_combined_fig2.png` built so the 2a/2b pair counts as
  one embed; alt-text "Figure N:" prefixes stripped to avoid the v3.5
  duplicate-prefix quirk). md-style checker: only the 8 heading-
  numbering FAILs that the manuscript convention carries (v3.5 has 9);
  math parity, image paths, tables clean.
- `output/report_notebook_v1/F_darwinian_interventions_v2.{png,pdf}`:
  dot-and-whisker publication variant of the countermeasure figure (no
  connecting segments across categorical arms), `visual_qa.py` 0
  failures, sidecar CSV adjacent. Built by extending
  `scripts/darwinian_curiosity/plot_darwinian_curiosity.py`
  (`build_interventions_v2`); the v1 figure is untouched.
- `tests/test_smoke.py`: ALL SMOKE TESTS PASSED in the worktree
  (container: scipy 1.16.1 / numpy 2.5.5 / mesa 3.2.0 on Python 3.14;
  the macOS scipy-1.18.1 digest note from the v2 rounds does not apply
  here).
- Data access: the worktree's `data/darwinian_curiosity_v1` is a
  symlink to the ORIGINAL pilot archive in `wt-darwinian-curiosity`
  (the main-tree copy under `sciencemodels/data/` was emptied by a
  concurrent wave at ~21:35 -- flagged for the owner; v2 archives in
  the main tree are intact). No archive was overwritten; only the new
  figure artifact was written.

**Note for the Admiral.** The page count (14) sits just under the
brief's 15-20 target; the draft is deliberately tight. If more heft is
wanted, the natural additions are a fuller related-work section and an
appendix with the Part-A/Part-B summary tables. Committed locally on
`task/paper-darwinian-v1-draft` by pathspec; NOT pushed.
