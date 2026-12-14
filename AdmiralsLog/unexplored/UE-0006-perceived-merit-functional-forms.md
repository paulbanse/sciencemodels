---
title: "UE-0006 - Functional-form and spatial-aggregation alternatives for perceived tile merit (M^P, T, V)"
author: "Jakob Kapeller (rulings), Agent (record)"
date: "2026-12-14"
tags: [unexplored, perceived-merit, functional-forms, cobb-douglas, ces, gravity-kernel, sensitivity]
project: "sciencemodels"
status: explored
---

- **Status:** explored (report delivered; disposition pending)
- **Date:** 2026-12-14
- **Related:** `AdmiralsLog/decisions/ADR-0006-main-construct-definitions.md`, `docs/merit_and_reward_constructs.md`, `docs/conceptual_degrees_of_freedom.md`, `drafts/figures/perceived_merit_hierarchy.tex`
- **Spawned:** `output/reports/perceived_merit_forms_v1.md`; `scripts/perceived_merit_forms/` (`run_perceived_merit_forms.py`, `analyse_perceived_merit_forms.py`)

## The unexplored path

Under `ADR-0006` (Module 1, rulings 2026-12-14), the canonical specification of
perceived tile merit $M^P_{a,t}$ uses **two-stage Cobb--Douglas** tradeoffs
for both $\beta$ and $\delta$ on top of **globalized-centroid** visibility
($V_{a,t} = (\bar{d}_{\text{global}}+1)/(d_{\text{own}}+1)$ and
$\Pi_{a,t} = (\bar{d}_{\text{global}}+1)/(d_{\text{own},P}+1)$):
$$M^P_{a,t} = \big(\tilde{M}^I_{a,t}\big)^{\beta} \cdot \big(T_{a,t}\big)^{1-\beta}, \qquad T_{a,t} = V_{a,t}^{\,1-\delta} \cdot \Pi_{a,t}^{\,\delta}.$$

To test whether headline mechanisms of `sciencemodels` (the Stage-1 plateau /
Stage-2 herding cliff, verticality of contours in $(\beta, \delta)$, the
relational wedge $\Delta r$, and Darwinian curiosity collapse) are structural
properties of scientific search rather than artifacts of Cobb--Douglas
curvature or global-centroid averaging, the following **seven alternative
specifications** are parked here for a dedicated helper exploration sweep.

### Parked Alternatives

1. **Legacy Linear Distance Blend (current pre-`ADR-0006` interior-$w$ rule):**
   $$d_{\text{eff}}(w) = (1 - w)\, d_{\text{own}}(a, t) + w\, d_{\text{own},P}(a, t), \qquad T^{\text{lin-dist}}_{a,t} = \frac{\bar{d}_{\text{global}} + 1}{d_{\text{eff}}(w) + 1}.$$
   Corresponds to a weighted *arithmetic* mean of shifted distances $(d+1)$
   (equivalently, a weighted *harmonic* mean of $V_{a,t}$ and $\Pi_{a,t}$),
   whereas canonical `ADR-0006` takes the weighted *geometric* mean
   $(d_{\text{own}}+1)^{1-\delta}(d_{\text{own},P}+1)^\delta$. Identical to
   canonical at endpoints $\delta = w \in \{0, 1\}$; differs on interior
   values $\delta \in (0, 1)$.

2. **Pairwise Local Gravity Pull (Mean of Inverses vs. Globalized Centroid):**
   Replace globalized-centroid distance averaging with pairwise inverse torus
   distance $V_{t,a'} = 1 / (d_{\text{torus}}(t, \text{pos}_{a'}) + 1)$
   averaged *after* inversion:
   $$V^{\text{grav}}_{a,t} = \frac{1}{N - 1}\sum_{a' \neq a} \frac{1}{\big(d_{\text{torus}}(t,\text{pos}_{a'}) + 1\big)^{\phi}}, \qquad \Pi^{\text{grav}}_{a,t} = \frac{\sum_{a' \neq a} \tilde{P}_{a'}\, / (d_{\text{torus}}(t,\text{pos}_{a'}) + 1)^{\phi}}{\sum_{a' \neq a} \tilde{P}_{a'}}$$
   (baseline $\phi = 1$, plus sharper local decay $\phi = 2$).
   *Conceptual stake (Jensen's inequality):* Globalized centroid averages
   distances *before* inverting, pulling scientists toward the population's
   single center of mass (blurring multiple clusters and flattening the effect
   of $\delta$). Local gravity lets distinct eminent clusters pull locally,
   directly testing whether $\delta$ becomes a first-order lever.

3. **Weighted Arithmetic Mean (Linear / Perfect Substitutes, $\rho = 1$):**
   $$M^P_{a,t} = \beta\,\tilde{M}^I_{a,t} + (1 - \beta)\,T_{a,t}, \qquad T_{a,t} = (1 - \delta)\,V_{a,t} + \delta\,\Pi_{a,t}.$$
   Matches the commented-out additive rule in `sciencemodels/agents.py:204`.
   Unlike Cobb--Douglas (where global normalizers cancel), additive utility is
   **scale-sensitive** and must be tested under both (a) **global-mean
   normalization** ($x / \bar{x}$) and (b) **local 5-tile min-max
   normalization** ($(x - \min_5)/(\max_5 - \min_5)$). Tests whether the sharp
   Stage-2 cliff softens when high intrinsic merit linearly compensates for
   low trendiness.

4. **CES (Constant Elasticity of Substitution) Family ($\rho \in (-\infty, 1]$):**
   $$M^P_{a,t} = \Big(\beta\,\big(\tilde{M}^I_{a,t}\big)^{\rho} + (1 - \beta)\,\big(T_{a,t}\big)^{\rho}\Big)^{1/\rho}, \qquad \rho \in \{-2,\, -1,\, 0,\, 0.5,\, 1\}.$$
   Unifies Leontief ($\rho \to -\infty$), Cobb--Douglas ($\rho \to 0$), and
   Weighted Mean ($\rho = 1$) along a single continuous curvature axis,
   pinning down whether multiplicative complementarity ($\rho \le 0$) is
   necessary for herding collapse.

5. **Leontief / Weakest-Link (Perfect Complements / Veto Rule, $\rho \to -\infty$):**
   $$M^P_{a,t} = \min\!\left(\frac{\tilde{M}^I_{a,t}}{\beta},\; \frac{T_{a,t}}{1 - \beta}\right) \qquad (\beta \in (0, 1)).$$
   Captures non-compensatory behavior where scientists reject tiles that fall
   short on *either* epistemic promise or community relevance.

6. **Brightest-Star / Extremal Trendiness (Max-Star Kernel):**
   $$T^{\max}_{a,t} = \max_{a' \neq a} \left(\frac{1}{d_{\text{torus}}(t, \text{pos}_{a'}) + 1}\right)^{1-\delta} \tilde{P}_{a'}^{\,\delta} \quad \text{or} \quad \max_{a' \neq a} \frac{\tilde{P}_{a'}^{\,\delta}}{d_{\text{torus}}(t, \text{pos}_{a'}) + 1}.$$
   Tests whether chasing the single nearest/most-eminent star (rather than
   averaging across all $N - 1$ peers) breaks multi-cluster stability or
   elevates $\delta$ to a first-order determinant of alignment.

7. **Softmax / Logit Choice Rule (Probabilistic Choice over the 5 Tiles):**
   Retain canonical `ADR-0006` Cobb--Douglas $M^P_{a,t}$, but replace
   deterministic greedy $\arg\max$ (`best > current`) with Boltzmann choice
   $P(t) \propto \exp(\ln M^P_{a,t} / \tau)$ across $t \in \{\text{pos}_a\} \cup \mathcal{N}_4$.
   Separates functional-form effects in valuation from deterministic lock-in
   effects in the move rule.

### Comparison Scorecard (Recommended Outputs When Pursued)

Evaluate every alternative across a common $(\beta, \delta)$ grid (e.g.
$\{0.0, 0.2, \dots, 1.0\} \times \{0.0, 0.5, 1.0\}$) on smooth (`mgstd5`) and
rough (`noisypr5`) terrains under both `M0` (closed cohort) and `M1`
(`ADR-0003` turnover) along four output families:

1. **Epistemic Goal ($G$):** `percentage_knowledge_harvested`, speed milestones
   (`harvested_10_step`, `harvested_25_step`), `explored_percentage`, mean
   `ideal_Merit` ($\overline{M^*}$), and `ideal_merit_cum`.
2. **Proxy Alignment & Equity:** $\text{Corr}(P_{\text{out}}, M^*)$,
   $\text{Corr}(P_{\text{van}}, M^*)$, $\text{Corr}(P_{\text{out}}, M_{\text{local}})$,
   relational wedge $\Delta r$, and `top10pct_prestige_share`.
3. **Spatial & Behavioral Signature:** `agent_avg_distance` ($\bar{d}_{\text{global}}$),
   max single-tile occupancy share (collapse index), effective occupied tiles
   $N_{\text{occ}}$, and step-level **move rate**.
4. **Phase-Transition Geometry:** Estimated Stage-2 cliff $\beta^*$ (50%
   harvest drop relative to $\beta = 1$) and **OLS contour tilt angle** in
   $(\beta, \delta)$ space.

## Why parked

Module 1 of `ADR-0006` locks in the two-stage Cobb--Douglas + globalized-centroid
specification as the canonical baseline so we can complete Module 2 (reward and
prestige generation) and Module 3 (selection and evaluation) without branching
the model prematurely. Once the core construct definitions are settled, this
record provides a ready-made blueprint for a focused sensitivity/robustness
sweep (Helper Prompt B).

## Outcome (2026-12-14)

The sweep was executed as specified above; the report and the reproducible
driver sit at the paths named under `Spawned:`.  The canonical baseline
reproduces plain `MyModel` bit-for-bit at the `delta = 0` and `delta = 1`
endpoints, so the comparison is anchored to the live model rather than to a
re-implementation.  Disposition (move to `beneficial/` or `dismissed/`) waits
for the owner's reading of the report.
