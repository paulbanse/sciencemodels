---
title: "IE-0011 - Matthew-effect prestige-skewed credit allocation on shared tiles"
author: "Jakob Kapeller (ruling), Agent (record)"
date: "2026-12-14"
tags: [idea, matthew-effect, credit-allocation, prestige, inequality, sociology-of-science]
project: "sciencemodels"
status: idea
---

- **Status:** idea
- **Date:** 2026-12-14
- **Related:** `AdmiralsLog/decisions/ADR-0006-main-construct-definitions.md` (Module 2), `AdmiralsLog/ideas/IE-0010-team-synergy-and-collaborative-credit.md`, `AdmiralsLog/unexplored/UE-0002-strevens-priority-rule-harvest.md`

## The idea

In canonical `ADR-0006` (Module 2), scientists receive simple individual credit
equal to their own physical harvest ($v_a(t) = \Delta k_a(t)$). In real
scientific communities, however, co-located work or joint discovery on the same
problem often exhibits a **Mertonian Matthew effect**: senior, already
prestigious scientists capture a disproportionate share of the credit generated
on a shared tile.

Under **prestige-skewed credit allocation**, let $S_t$ be the set of scientists
working on tile $t$ at step $t$ (or the linked subset $L_t$ in Tier `M2`), and
let $K_{\text{pool}}(t) = \sum_{b \in S_t} \Delta k_b(t)$ be their combined
step harvest. Each scientist $a \in S_t$ receives credit:
$$v_a(t) \;=\; K_{\text{pool}}(t) \cdot \frac{(P_a + \varepsilon_P)^{\psi}}{\sum_{b \in S_t} (P_b + \varepsilon_P)^{\psi}}, \qquad \psi \ge 0.$$

## Limiting regimes & research interest

- $\psi = 0$: reduces to **equal split** among co-located scientists.
- $\psi = 1$: proportional to existing prestige (linear Matthew effect).
- $\psi \to \infty$: approaches a **status-based winner-take-all** rule
  (complementing Strevens's arrival-order priority rule in `UE-0002`).
- **Key hypothesis:** Unlike the current 100%-honest credit baseline (where
  proxy failure is purely spatial/attentional), $\psi > 0$ introduces a
  **direct credit-distortion channel**: even when a newcomer and an incumbent
  harvest the exact same rich tile, the incumbent absorbs the lion's share of
  credit, widening the tenure-confounded prestige gap (`gap_recent`,
  `top10pct_prestige_share`) and potentially weakening $\text{Corr}(P, M^*)$
  even at high curiosity.
