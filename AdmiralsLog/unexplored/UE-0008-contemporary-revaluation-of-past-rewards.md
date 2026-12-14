---
title: "UE-0008 - Judging past rewards from contemporary positions (retroactive / sleeping-beauty revaluation)"
author: "Jakob Kapeller (ruling), Agent (record)"
date: "2026-12-14"
tags: [unexplored, prestige, recognition, sleeping-beauties, spatial-provenance, retroactive-revaluation, adr-0006]
project: "sciencemodels"
status: unexplored
---

- **Status:** unexplored
- **Date:** 2026-12-14
- **Related:** `AdmiralsLog/decisions/accepted/ADR-0006-main-construct-definitions.md` (Module 2), `docs/merit_and_reward_constructs.md`, `drafts/figures/reward_prestige_hierarchy.tex`

## The unexplored path

Under `ADR-0006` Module 2 (accepted 2026-12-14), perceived / peer-filtered
prestige follows **Path 1 (flow-filtered at publication time, then
accumulated)**: each harvest $v_a(\tau)$ is translated into perceived
recognition $r^{\text{perc}}_a(\tau)$ using visibility at the time $\tau$ the
harvest occurred, and then accumulated into $P^{\text{perc},\gamma}_a(t)$ via
the linear memory recurrence $P(t) = \gamma P(t - 1) + r(t)$.

This record parks the complementary **Path 2 (contemporary revaluation of past
rewards)**, in which a scientist's *past* harvests are continuously re-judged
from the **contemporary spatial distribution of the community** at step $t$.

### Two Concrete Formulations

1. **Flavor 2a — Spatial-provenance revaluation (topic-specific "sleeping beauties" & fading fads):**
   Store **where** (and optionally when) each past harvest was earned, either
   as a per-agent decay-weighted spatial harvest matrix
   $$H^{(\gamma)}_a(x, y;\, t) \;=\; \gamma\, H^{(\gamma)}_a(x, y;\, t - 1) + v_a(t)\,\mathbf{1}\big[\text{pos}_a(t) = (x, y)\big]$$
   (generalizing Tier `M2`'s `harvest_profile` at `sciencemodels/model.py:479`)
   or as an explicit event ledger $\{(t_\tau, p_\tau, v_a(\tau))\}$.
   At step $t$, evaluate every historical tile $p = (x, y)$ where agent $a$
   accumulated past output using **contemporary** community visibility
   $V_{a, p}(t)$ of tile $p$ at step $t$:
   $$P^{\text{reval},\gamma}_a(t) \;=\; \sum_{p \in \text{Grid}} \frac{1}{N - 1} \sum_{a' \neq a} \big(\tilde{H}^{(\gamma)}_a(p;\, t)\big)^{\beta_{a'}} \cdot \big(V_{a, p}(t)\big)^{1 - \beta_{a'}} \quad \text{(or weighted sum } \sum_p H^{(\gamma)}_a(p; t)\, V_{a,p}(t)^{1-\bar{\beta}}\text{)}.$$
   - *Sociological meaning:* **Sleeping beauties and paradigm shifts.** A
     pioneer who harvested an obscure frontier peak $p_\tau$ years ago earns
     retroactive prestige *if and when* the scientific community later migrates
     toward $p_\tau$. Conversely, harvests earned in a temporary fad cluster
     lose perceived value once the community abandons that region.
   - *Code cost:* Larger architectural change — requires storing a persistent
     $L^2$-element spatial harvest tensor per agent (updated on every farm and
     decayed every step for $\gamma < 1$) and evaluating contemporary spatial
     visibility across all nonzero historical tiles ($O(N \cdot |\text{supp}(H_a)|)$
     per step).

2. **Flavor 2b — Agent-position halo revaluation (lighter spotlight variant):**
   Filter an already-accumulated objective stock $\tilde{P}^{\text{obj},\gamma}_a(t)$
   through the scientist's *current* position visibility $V_{a,\text{pos}_a}(t)$
   (or a smoothed visibility stock $V_{\text{stock}, a}(t)$):
   $$P^{\text{halo},\gamma}_a(t) \;=\; \frac{1}{N - 1}\sum_{a' \neq a} \big(\tilde{P}^{\text{obj},\gamma}_a(t)\big)^{\beta_{a'}} \cdot \big(V_{a,\text{pos}_a}(t)\big)^{1 - \beta_{a'}}.$$
   - *Sociological meaning:* Models a **current-spotlight halo** (moving into
     a trendy field magnifies your entire past CV immediately, regardless of
     where those papers were written). Cheaper to compute than Flavor 2a, but
     less faithful to topic-level scientific rediscovery.

## Why parked

`ADR-0006` Module 2 adopts Path 1 (publication-time peer filtering accumulated
via linear memory) because it keeps the canonical $2 \times 2$ prestige matrix
algebraically uniform, lightweight, and free of spatial-ledger overhead. Flavor
2a in particular is an ideal future extension once the refill modes (`ADR-0005`
modes 4–5: `periodic_peak` and `potential_landscape`) create genuine
multi-paradigm migrations where sleeping-beauty dynamics can emerge.
