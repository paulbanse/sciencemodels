---
title: "UE-0004 - Population size in the evolutionary curiosity loop"
author: "Paul (ruling), Claude (record)"
date: "2026-12-07"
tags: [unexplored, evolution, curiosity, population-size, drift, cont8]
project: "sciencemodels"
status: beneficial
---

- **Status:** beneficial (2026-12-14 — extensively verified in `evolution_v2` at $N \in \{20, 40, 50, 80\}$, `CONT9` refill screen, and `CONT10` at $N = 20$ vs. $N = 50$ across all 11 Paper 1 & Paper 2 figures, proving $N = 50$ sharply reduces drift and clarifies evolutionary selection; now lives in `ADR-0008`, `CONT9`, `CONT10`, `ADR-0007` §A.3, and `AdmiralsLog/workplan_2026_12.md`. Constant-density larger-grid separation remains a documented sub-question.)
- **Date:** 2026-12-07
- **Related:** `AdmiralsLog/proposals/P-0012-evolutionary-curiosity-selection.md`, `AdmiralsLog/contributions/CONT8-article-story.md`, `output/reports/evolution_v1.md`

## The unexplored path

The first look at the evolutionary curiosity loop (`evolution_v1`) keeps the
project's population of $N = 20$ scientists. Paul's ruling (2026-12-07): keep
$N = 20$ until the first results are seen, and question the choice afterwards.

Why the choice can matter:

- With $N = 20$ and one newcomer every 4 steps, random drift in the heritable
  curiosity trait is strong. A small population can lose curiosity by chance
  alone. The `drift_uniform` arm of `evolution_v1` (inheritance with a uniform
  supervisor draw, no selection) measures how large drift is at $N = 20$.
- Herding depends on density: 20 agents on a $20 \times 20$ torus is one agent
  per 20 tiles. A larger $N$ on the same grid changes how quickly clusters form.
  A larger grid at the same density changes how far apart the clusters are.

Candidate design: repeat the `evo_pxv` and `drift_uniform` arms at
$N \in \{40, 80\}$, both on the $20 \times 20$ grid and at constant density on a
larger grid. Keep $g = N / 80$ so a generation stays 80 steps. Cost: one step
costs roughly $N^2$ distance evaluations, because every agent scores its
candidate tiles against every other agent. $N = 80$ is therefore about $16\times$
slower per run than $N = 20$.
