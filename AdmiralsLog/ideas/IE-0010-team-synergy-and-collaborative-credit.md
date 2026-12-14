---
title: "IE-0010 - Team-production synergy and collaborative equal-split credit pooling"
author: "Jakob Kapeller (ruling), Agent (record)"
date: "2026-12-14"
tags: [idea, harvest, team-synergy, credit-sharing, equal-split, collaboration]
project: "sciencemodels"
status: idea
---

- **Status:** idea
- **Date:** 2026-12-14
- **Related:** `AdmiralsLog/decisions/ADR-0006-main-construct-definitions.md` (Module 2), `docs/merit_and_reward_constructs.md`, `AdmiralsLog/ideas/IE-0011-matthew-effect-prestige-skewed-credit.md`, `AdmiralsLog/unexplored/UE-0002-strevens-priority-rule-harvest.md`

## The idea

In canonical `ADR-0006` (Module 2), physical harvesting is strictly independent
and mildly rivalrous ($\Delta k_a = h \cdot M^I_{\text{pos}_a}$ sequentially,
with simple individual accumulation $v_a = \Delta k_a$): there is no
team-production multiplier when multiple scientists work the same tile, and no
credit pooling in the core model.

This idea pairs two complementary mechanisms for modeling **genuine
collaborative science** in a future extension (outside the canonical core):

1. **Team-production synergy (co-located harvest multiplier):**
   When $m \ge 2$ scientists (or linked collaborators $L_p$ in Tier `M2`)
   co-occupy tile $t$, joint epistemic output scales super-additively up to an
   optimal team size (or saturates with diminishing returns), e.g.:
   $$\Delta K_{\text{team}}(t) \;=\; \Big(1 - (1 - h)^{m^{\alpha_{\text{syn}}}}\Big)\, M^I_t \qquad (\alpha_{\text{syn}} > 1 \text{ synergy, capped at } M^I_t),$$
   or a concave team-efficiency factor $s(m) = 1 + \kappa_{\text{syn}}\ln m$
   applied to per-capita extraction rate $h_{\text{eff}} = \min(h \cdot s(m), h_{\max})$.
2. **Collaborative equal-split credit pooling (wedded from Module 2 Option A / Tier `M2`):**
   Pool total harvested credit among co-located collaborators (declared links
   $L_p$ in Tier `M2`, as already prototyped in
   `MyModel._redistribute_equal_split()` at `sciencemodels/model.py:640-675`,
   or all co-located peers on tile $t$) and credit each member the equal split:
   $$v_a(t) \;=\; \frac{1}{|L_p|} \sum_{b \in L_p} \Delta k_b(t).$$

## Theoretical motivation & trade-off

- **Why wed synergy and equal-split together:** Without production synergy,
  `equal_split` merely averages away intra-step shuffle luck among co-located
  linked agents (`2%` second-order effect). With team synergy, clustering onto
  a shared frontier problem carries a *real epistemic upside* — sharpening the
  central normative tension of the model between **productive collaboration**
  (synergistic co-work on rich tiles) and **wasteful herding** (crowding onto
  depleted tiles for visibility alone).
- **Why parked outside canonical `ADR-0006`:** Canonical Module 2 keeps simple
  individual accumulation so that every proxy-failure effect in the base model
  is cleanly isolated without confounding from team-production assumptions.
