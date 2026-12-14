---
title: "IE-0012 - Stochastic harvest extraction and explicit publication gate (file-drawer & peer-review filter)"
author: "Jakob Kapeller (request), Antigravity (formalization)"
date: "2026-12-14"
tags: [idea, stochastic-harvest, publication-gate, file-drawer, peer-review, prestige-skew, randomness]
project: "sciencemodels"
status: idea
---

- **Status:** idea (parked outside canonical `ADR-0006` / `ADR-0007` core; queued for co-Admiral discussion alongside `P-0016` and `IE-0010`/`IE-0011`)
- **Date:** 2026-12-14
- **Related:** `AdmiralsLog/decisions/accepted/ADR-0006-main-construct-definitions.md` (Module 2 §2.1), `AdmiralsLog/decisions/accepted/ADR-0005-canonical-refill-modes.md`, `AdmiralsLog/proposals/P-0016-making-delta-matter.md`, `AdmiralsLog/ideas/IE-0010-team-synergy-and-collaborative-credit.md`, `AdmiralsLog/ideas/IE-0011-matthew-effect-prestige-skewed-credit.md`, `AdmiralsLog/unexplored/UE-0002-strevens-priority-rule-harvest.md`

---

## 1. Motivation

In the canonical model (`ADR-0006` Module 2.1), every scientist on tile $t$ deterministically extracts exactly $\Delta k_{a,t} = h \cdot M^I_t$ (`h = 0.02`) on every step, and 100% of that harvest is immediately credited as visible scientific output $v_a(t) = \Delta k_{a,t}$. Two side effects follow directly from this determinism:

1. **Artificially smooth careers & near-equal prestige:** In closed cohorts (`M0`, Paper 1 Fig. 6), top-10% prestige stays locked near `0.11–0.13` (`CV(P_van) ≈ 0.12`), far flatter than real Lotka-like scientific productivity distributions — which in turn is a primary reason why prestige weighting $\delta$ inside trendiness $T_{a,t}$ barely diverges from unweighted visibility (`P-0016`).
2. **No distinction between *research discovery* and *publication success*:** In real science, private findings do not automatically become public credit. Research is lumpy and stochastic, and **peer review / journal gatekeeping** acts as a stochastic filter: unpublished results stay in the **file drawer**, generating neither prestige nor social visibility.

---

## 2. Mechanism A — Stochastic Harvest Extraction

Replace fixed deterministic extraction $\Delta k_{a,t} = h \cdot M^I_{\text{pos}_a}$ with a mean-preserving random extraction rate $h_{a,t} \in [0, h_{\max}]$ such that $\mathbb{E}[h_{a,t}] = h$:

- **Variant A1 — Continuous multiplicative luck:**
  $$h_{a,t} = \text{clip}\!\big(h \cdot \zeta_{a,t},\; 0,\; h_{\max}\big), \qquad \zeta_{a,t} \sim \text{LogNormal}\!\left(-\tfrac{1}{2}\sigma_h^2,\, \sigma_h^2\right) \;\text{ or }\; \text{Beta-scaled},$$
  adding continuous research luck while keeping average depletion speed identical to the baseline.
- **Variant A2 — Lumpy / breakthrough discovery (Bernoulli-jump harvest):**
  $$h_{a,t} = \begin{cases} h / p_{\text{hit}}, & \text{with probability } p_{\text{hit}} \in (0, 1], \\ 0, & \text{with probability } 1 - p_{\text{hit}}, \end{cases}$$
  modeling discrete breakthroughs (e.g., $p_{\text{hit}} = 0.20 \implies$ 1 breakthrough every 5 steps = 2.5 years, harvesting $10\%$ of the tile at once).
- **Stock conservation (`ADR-0005`):** Because tile depletion subtracts the *realized* $\Delta k_{a,t} = h_{a,t} M^I_{\text{pos}_a}$, stock-conserving refills (`random_cells`, `gaussian_neighbour`, `potential_landscape`) continue to conserve $K_{\text{tot}} = 1.0$ identically.

---

## 3. Mechanism B — Explicit Publication Gate (Visibility & Credit Filter)

Decouple **attempted discovery** $\Delta k^{\text{att}}_{a,t}$ from **published / credited output** $v_a(t)$ via an explicit publication indicator $I^{\text{pub}}_{a,t} \sim \text{Bernoulli}(p^{\text{pub}}_{a,t})$:

$$v_a(t) \;=\; I^{\text{pub}}_{a,t} \cdot \Delta k^{\text{att}}_{a,t}.$$

Only when $I^{\text{pub}}_{a,t} = 1$ does the harvest become publicly visible and enter the canonical `ADR-0006` / `ADR-0007` $2 \times 2$ prestige matrix ($r^{\text{obj}}_a, r^{\text{perc}}_a$) and selection fitness $W_a$. Three increasingly rich institutional rules for $p^{\text{pub}}_{a,t}$:

1. **B1 — Pure reviewer lottery:** Constant $p^{\text{pub}}_{a,t} \equiv p_0 \in (0, 1)$. Pure recognition noise / file-drawer luck.
2. **B2 — Quality / significance threshold (publication bias):**
   $$p^{\text{pub}}_{a,t} = \sigma\!\Big(s \cdot \big(\tfrac{\Delta k^{\text{att}}_{a,t}}{h \bar{k}} - \tau\big)\Big),$$
   so large frontier findings pass peer review readily while incremental harvests on depleted tiles disproportionately land in the file drawer.
3. **B3 — Status- and visibility-biased peer review (editorial halo):**
   $$p^{\text{pub}}_{a,t} = \sigma\!\big(\alpha_0 + \alpha_1 \tilde{q}_{a,t} + \alpha_2 \tilde{V}_a(t) + \alpha_3 \tilde{P}_a(t)\big),$$
   where reviewers favor either *hot/crowded topics* ($\alpha_2 > 0$, visibility bias in editorial selection) or *high-prestige authors* ($\alpha_3 > 0$, single-blind Matthew effect).

### Epistemic Accounting Choice When Publication Fails ($I^{\text{pub}}_{a,t} = 0$)

Two distinct interpretations of a failed publication should be kept explicit when prototyping:

- **Re-discoverable file drawer (recommended default):** Unpublished work remains invisible to the scientific community, so the tile's public knowledge stock $M^I_t$ is **not** depleted — another scientist (or the same scientist later) can still discover and publish it (aligning with Strevens-style public-record priority, `UE-0002`).
- **Depleted file drawer (sunk/private waste):** The tile *is* depleted even on rejection, modeling non-reproducible effort or privately locked findings that still exhaust local opportunity.

---

## 4. Expected Interactions with Existing Model Layers

- **Realistic prestige inequality & `P-0016` ($\delta$ sensitivity):** Both lumpy stochastic harvest (A2) and publication filtering (B1–B3) naturally lift `CV(P)` far above `M0`'s deterministic `0.12` floor, testing whether genuine prestige skew activates $\delta$ inside `ADR-0006` without changing the visibility geometry.
- **Evolutionary selection (Paper 2 / `ADR-0007` §A.2):** Under **B3** (visibility-biased peer review, $\alpha_2 > 0$), even an *output-only* selection regime ($\omega = 0$) could inherit indirect visibility selection *through the journal gate* — providing an institutional micro-foundation for why $\omega > 0$ emerges endogenously in real science (directly complementing Smaldino & McElreath 2016).
- **Phase-2 exact mean guard (`P-0014`):** If $p_{\text{hit}}$ or $p^{\text{pub}}$ is very small on a small cohort ($N = 20$), occasional steps may have $\bar{v}(t) = 0$; the `ADR-0006` / `P-0014` zero-guard ($\tilde{v}_a = 0$ when $\bar{v} = 0$) already handles this cleanly without division by zero.
