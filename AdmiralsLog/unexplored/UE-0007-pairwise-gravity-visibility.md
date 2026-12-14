---
title: "UE-0007 - Return to pairwise local gravity visibility (1/(d+1)^phi) vs. globalized centroid"
author: "Jakob Kapeller (ruling), Agent (record)"
date: "2026-12-14"
tags: [unexplored, visibility, gravity-kernel, spatial-aggregation, jensen-inequality, adr-0006]
project: "sciencemodels"
status: unexplored
---

- **Status:** unexplored (initial probe evidence from `UE-0006` sweep recorded below; kept open for external evaluation)
- **Date:** 2026-12-14
- **Related:** `AdmiralsLog/decisions/accepted/ADR-0006-main-construct-definitions.md` (Module 1), `AdmiralsLog/unexplored/UE-0006-perceived-merit-functional-forms.md`, `output/reports/perceived_merit_forms_v1.md`, `docs/merit_and_reward_constructs.md`

## The unexplored path

Under `ADR-0006` Module 1 (ruling 2026-12-14), canonical visibility uses the
**globalized centroid** formulation consistently:
$$V_{a,t} = \frac{\bar{d}_{\text{global}} + 1}{d_{\text{own}}(a, t) + 1}, \qquad \Pi_{a,t} = \frac{\bar{d}_{\text{global}} + 1}{d_{\text{own},P}(a, t) + 1},$$
which averages torus distances *before* inverting. This preserves exact
endpoint bit-identity with historical sweeps and keeps `Scientist.visibility`
uniform across movement, recognition, and Darwinian fitness arms.

This dedicated record preserves the **pairwise local gravity** alternative so
it is not lost if we later revisit spatial clustering or prestige pull:

$$V_{t,a'} = \frac{1}{\big(d_{\text{torus}}(t, \text{pos}_{a'}) + 1\big)^{\phi}} \qquad (\phi = 1 \text{ baseline; } \phi = 2 \text{ sharp local kernel}),$$
aggregated *after* inversion into:
$$V^{\text{grav}}_{a,t} = \frac{1}{N - 1} \sum_{a' \neq a} V_{t,a'}, \qquad \Pi^{\text{grav}}_{a,t} = \frac{\sum_{a' \neq a} \tilde{P}_{a'}\, V_{t,a'}}{\sum_{a' \neq a} \tilde{P}_{a'}}, \qquad T^{\text{grav}}_{a,t} = \big(V^{\text{grav}}_{a,t}\big)^{1 - \delta} \big(\Pi^{\text{grav}}_{a,t}\big)^{\delta}.$$

## Why it matters theoretically

1. **Jensen's inequality (local pull vs. global centroid):** Because
   $d \mapsto (d + 1)^{-\phi}$ is strictly convex, averaging *after* inversion
   gives nearby peers exponentially stronger leverage than distant ones. Under
   globalized-centroid averaging, two distant clusters pull an intermediate
   agent toward the empty midpoint between them; under pairwise gravity, each
   cluster creates its own local basin of attraction, allowing **multi-cluster
   coexistence** (multiple schools/paradigms).
2. **Making $\delta$ a first-order lever:** Under globalized-centroid
   averaging, once agents cluster near a single center of mass, $d_{\text{own}}$
   and $d_{\text{own},P}$ nearly coincide — explaining why OLS contours in
   $(\beta, \delta)$ are nearly vertical ($0.2^\circ\text{–}1.3^\circ$). Under
   pairwise local gravity, a small eminent cluster can out-pull a larger
   low-prestige crowd, directly testing whether prestige weighting ($\delta$)
   shifts from second-order to first-order.
3. **Code consistency note:** Pairwise $1/(d + 1)$ already appears in Tier `M2`
   `Scientist.partner_proximity()` (`sciencemodels/agents.py:120-140`) for
   declared links. Adopting it globally would unify visibility and partner
   proximity into a single inverse-distance kernel (at the cost of breaking
   bit-identity with historical centroid baselines).

## Initial Empirical Evidence from `UE-0006` Sweep (2026-12-14)

Both gravity variants (`cd_gravity_phi1`, $\phi = 1$; `cd_gravity_phi2`, $\phi = 2$) were benchmarked directly against canonical `ADR-0006` globalized-centroid (`cd_centroid`) across 720 runs per arm (18 $(\beta, \delta)$ cells $\times$ 2 terrains $\times$ 2 tiers $\times$ 10 seeds, `H = 200`, `ADR-0003` clock) in `output/reports/perceived_merit_forms_v1.md` (model-internal, not calibrated):

| Metric (scope) | Canonical `cd_centroid` | Gravity $\phi = 1$ | Gravity $\phi = 2$ | Diagnostic Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Harvest** (grid mean) | `0.381` | `0.383` | `0.342` | $\phi=1$ matches canonical; sharper $\phi=2$ loses `-10%` harvest |
| **$\text{Corr}(P_{\text{out}}, M^*)$** (grid / main cell) | `+0.112` / `+0.011` | `+0.121` / `+0.032` | `+0.123` / `+0.045` | Mild alignment gain across both $\phi$ |
| **$\text{Corr}(P_{\text{van}}, M^*)$** (main cell `mgstd5 M1`) | `+0.074` | `+0.128` | `+0.136` | Stronger recency-prestige tracking under local gravity |
| **Relational wedge $\Delta r$** (grid mean) | `+0.010` | **`+0.107`** | **`+0.152`** | **10–15$\times$ larger relational wedge** (biggest structural divergence!) |
| **Move rate** (grid / main cell) | `0.535` / `0.621` | `0.432` / `0.493` | `0.311` / `0.325` | Stronger local cluster stickiness |
| **Collapse index / $N_{\text{occ}}$** (main cell) | `0.586` / `6.40` | `0.651` / `4.05` | `0.741` / `2.20` | Steeper local wells compress occupied tiles rather than dispersing |
| **Cliff $\beta^*$** (`mgstd5 M1` / `noisypr5 M1`) | `0.12` / `0.13` | `0.11` / `0.13` | `0.18` / `0.24` | $\phi=1$ unchanged; $\phi=2$ shifts cliff rightward |
| **Contour tilt** (`mgstd5` & `noisypr5`, `M0`/`M1`) | `89.3–90.0°` | `88.5–89.3°` | `86.0–89.6°` | **Hypothesis falsified:** $(\beta, \delta)$ contours stay nearly vertical! |

### Evaluation Notes for External Review

1. **Original tilt hypothesis partially falsified:** Contrary to the prior expectation that local gravity would make $\delta$ a strong first-order lever on harvest, both $\phi = 1$ and $\phi = 2$ remain within $4^\circ$ of vertical (`86.0–89.6°`). Only extremal star-chasing (`max_star` in `UE-0006`) tilted contours materially (`77.2–85.5°`).
2. **Unexpected substantive effect — massive relational-wedge amplification:** Local gravity magnifies the grid-mean relational wedge $\Delta r = \text{Corr}(P_{\text{out}}, M_{\text{local}}) - \text{Corr}(P_{\text{out}}, M^*)$ from `+0.010` (canonical) to `+0.107` ($\phi = 1$) and `+0.152` ($\phi = 2$), while cutting mobility and tightening local spatial lock-in ($N_{\text{occ}}$ drops from `6.40` to `4.05` / `2.20`).
3. **Why kept parked (not disposed):** Confirms `ADR-0006`'s choice of globalized centroid as canonical, while flagging `cd_gravity` as a high-value sensitivity lever specifically if a future study focuses on **local-consensus lock-in ($\Delta r$)** or multi-peak (`mg6`) / paradigm-refill (`ADR-0005`) landscapes not yet tested here.
