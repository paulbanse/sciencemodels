---
title: "ADR-0006 - Main theoretical construct definitions: Perceived Tile Merit (Module 1) and Reward & Prestige Generation (Module 2)"
author: "Jakob Kapeller"
date: "2026-12-14"
tags: [adr, constructs, perceived-merit, intrinsic-merit, visibility, trendiness, prestige, reward, cobb-douglas]
project: "sciencemodels"
---

- **Status:** accepted (ruled 2026-12-14)
- **Date:** 2026-12-14
- **Supersedes:** ad-hoc construct naming (`novelty`, `visibility`, `visibility_used`, `reward`, `prestige_weight_in_visibility`), legacy linear distance blending (`d_eff(w)`), unnormalized `prestige_visibility`, and erroneous `prestige_accrual="post_tile"` in `sciencemodels/agents.py`
- **Related:** `IDEA.md`, `docs/merit_and_reward_constructs.md`, `docs/conceptual_degrees_of_freedom.md`, `drafts/figures/step_anatomy.tex`, `drafts/figures/perceived_merit_hierarchy.tex`, `drafts/figures/reward_prestige_hierarchy.tex`, `AdmiralsLog/unexplored/UE-0006-perceived-merit-functional-forms.md`, `AdmiralsLog/unexplored/UE-0007-pairwise-gravity-visibility.md`, `AdmiralsLog/unexplored/UE-0008-contemporary-revaluation-of-past-rewards.md`, `AdmiralsLog/ideas/IE-0010-team-synergy-and-collaborative-credit.md`, `AdmiralsLog/ideas/IE-0011-matthew-effect-prestige-skewed-credit.md`, `AdmiralsLog/bugs/BUG-0007-stale-typology-gate-and-clock-copy.md`, `output/reports/perceived_merit_forms_v1.md`, `AdmiralsLog/decisions/accepted/ADR-0003-time-scale-anchoring.md`, `AdmiralsLog/decisions/accepted/ADR-0005-canonical-refill-modes.md`
- **Spawned:** Module 1 implementation in `sciencemodels/agents.py` + `tests/test_perceived_merit.py` (completed & verified 2026-12-14); Module 2 implementation in `sciencemodels/agents.py`, `sciencemodels/model.py`, `tests/test_prestige_generation.py`, and `docs/merit_and_reward_constructs.md` v1.3 (completed 2026-12-14); `UE-0006` 8,640-run validation sweep (`output/reports/perceived_merit_forms_v1.md`); `UE-0007`, `UE-0008`, `IE-0010`, `IE-0011`; future `ADR-0007` covering downstream selection fitness ($W_a$), dyadic utility ($U_{ij}$), and external evaluation benchmarks ($M_{\text{local}}, M^*$)

## Context

The code-and-manuscript audit in `docs/merit_and_reward_constructs.md` showed
that the codebase and drafts accumulated informal, overlapping labels
("novelty", "visibility", "reward", "merit", "prestige"), mixed incompatible
functional forms (linear distance blending vs. Cobb--Douglas), retained an
erroneous `"post_tile"` accrual toggle, and contained a $\sim 3{,}000\times$
scale distortion inside `prestige_visibility`.

This ADR establishes the **binding canonical definitions** for the two core
agent-level theoretical construct modules of `sciencemodels`:

- **Module 1 — Perceived Tile Merit ($M^I_t, \hat{M}^I_{a,t}, V_{a,t}, \Pi_{a,t}, T_{a,t}, M^P_{a,t}$):**
  Implemented in `sciencemodels/agents.py`, verified by `tests/test_smoke.py`
  and `tests/test_perceived_merit.py`, and empirically stress-tested against 11
  alternatives across 8,640 runs in `output/reports/perceived_merit_forms_v1.md`.
- **Module 2 — Reward & Prestige Generation ($\Delta k_a, v_a, r^{\text{obj}}_a, r^{\text{perc}}_a$, canonical $2 \times 2$ prestige stock matrix $P^{(m,\gamma)}_a$):**
  Settled on 2026-12-14 (Path 1 flow-filtered-then-accumulated; Path 2
  contemporary revaluation parked in `UE-0008`).

Downstream constructs (intergenerational selection fitness $W_a$, Tier `M2`
dyadic collaborator utility $U_{ij}$, and external evaluation benchmarks
$M_{\text{local}}, M^*$) are deliberately separated into a future **`ADR-0007`**
so this accepted ADR remains self-contained and free of undecided placeholders.

---

## Module 1 — Perceived Tile Merit ($M^P_{a,t}$)

Visual diagram: `drafts/figures/perceived_merit_hierarchy.tex` (`.pdf`).

Let $S$ denote the set of living scientists ($|S| = N \ge 2$), $a \in S$ the
focal scientist, $t \in \{\text{pos}_a\} \cup \mathcal{N}_4(\text{pos}_a)$ a
candidate tile in the 5-tile von Neumann neighborhood on the $n \times n$
torus, and $a' \in S \setminus \{a\}$ the peers.

### 1.1 True Intrinsic Merit ($M^I_t$) and Perceived Intrinsic Merit ($\hat{M}^I_{a,t}$)

- **True intrinsic merit** $M^I_t$ is the **amount of harvestable knowledge
  remaining** on tile $t$ at evaluation time:
  $$M^I_t \;=\; k_t \;\ge\; 0.$$
  *(Under multiplicative depletion $k_t \leftarrow (1 - h)k_t$, total remaining
  harvestable knowledge on tile $t$ equals $\sum_{m=0}^\infty h(1-h)^m k_t =
  k_t$; the single-step extraction $h k_t$ is strictly proportional by $h$.)*
- **Perceived intrinsic merit** $\hat{M}^I_{a,t}$ separates the focal
  scientist's currently occupied tile from neighboring candidates: focal agent
  $a$ observes the exact value on their own occupied tile $t = \text{pos}_a$,
  and forms a noisy multiplicative estimate on the 4 von Neumann neighbors:
  $$\hat{M}^I_{a,t} \;=\; \begin{cases} M^I_t, & t = \text{pos}_a \quad\text{(exact value)}, \\[6pt] \max\!\Big(0,\; M^I_t \cdot \big(1 + \epsilon_a\,\eta_{a,t}\big)\Big), & t \in \mathcal{N}_4(\text{pos}_a),\quad \eta_{a,t} \stackrel{\text{i.i.d.}}{\sim} U(-1, 1), \end{cases}$$
  with baseline $\epsilon_a = 0.1$ and defensive lower clamp at $0$ (inert at
  $\epsilon_a < 1$; prevents negative bases raised to fractional exponents
  under crowding-noise extensions).
- **Dimensionless normalized form** (cancels identically across the 5 candidate
  tiles under Cobb--Douglas; retained for scale-comparable reporting and
  `UE-0006` alternatives):
  $$\tilde{M}^I_{a,t} \;=\; \frac{\hat{M}^I_{a,t}}{\bar{k}},$$
  where $\bar{k}$ is the population reference tile knowledge.

### 1.2 Globalized-Centroid Visibility ($V_{a,t}$) and Prestige-Weighted Visibility ($\Pi_{a,t}$)

Canonical visibility uses the **globalized centroid** formulation consistently
(pairwise local gravity pull is parked in `UE-0007`).

Let $d_{\text{torus}}\big((x_1,y_1),(x_2,y_2)\big) = \min(|x_2-x_1|, n-|x_2-x_1|) + \min(|y_2-y_1|, n-|y_2-y_1|)$
be Manhattan distance on the $n \times n$ torus, and let $\bar{d}_{\text{global}}$
be the cohort mean pairwise torus distance from the end of step $t - 1$
(`model.agent_avg_distance`).

- **Peer prestige weight interface** (supplied by Module 2 §2.5):
  $$\tilde{P}_{a'} \;=\; \begin{cases} \dfrac{P_{a'} + \varepsilon_P}{\bar{P} + \varepsilon_P}, & \bar{P} > 0, \\[8pt] 1, & \bar{P} = 0, \end{cases}$$
  with canonical stock $P_{a'} = P^{\text{obj},\text{van}}_{a'}$ and
  $\varepsilon_P = 0$ (explicit $\bar{P} = 0$ fallback $\tilde{P}_{a'} \equiv 1$;
  because scalar normalization cancels identically in the weighted average
  $d_{\text{own},P}$, passing raw `prestige_vanishing` weights at
  $\varepsilon_P = 0$ preserves exact bit-identity with historical runs).
- **Mean unweighted and prestige-weighted peer distances from tile $t$:**
  $$d_{\text{own}}(a, t) \;=\; \frac{1}{N - 1} \sum_{a' \neq a} d_{\text{torus}}(t, \text{pos}_{a'}), \qquad d_{\text{own},P}(a, t) \;=\; \frac{\sum_{a' \neq a} \tilde{P}_{a'}\, d_{\text{torus}}(t, \text{pos}_{a'})}{\sum_{a' \neq a} \tilde{P}_{a'}}.$$
- **Globalized-centroid unweighted visibility ($V_{a,t}$) and prestige-weighted
  visibility ($\Pi_{a,t}$):**
  $$V_{a,t} \;=\; \frac{\bar{d}_{\text{global}} + 1}{d_{\text{own}}(a, t) + 1}, \qquad \Pi_{a,t} \;=\; \frac{\bar{d}_{\text{global}} + 1}{d_{\text{own},P}(a, t) + 1}.$$
  After moving, `Scientist.visibility` stores the unweighted globalized-centroid
  visibility $V_{a,\text{pos}_a}$.

### 1.3 Trendiness ($T_{a,t}$, Option T1 — Cobb--Douglas)

Trendiness combines $V_{a,t}$ and $\Pi_{a,t}$ via a **pure Cobb--Douglas**
tradeoff governed by $\delta \in [0, 1]$ (replacing the legacy linear distance
blend $d_{\text{eff}}(w)$, parked in `UE-0006`):
$$T_{a,t} \;=\; V_{a,t}^{\,1 - \delta} \cdot \Pi_{a,t}^{\,\delta} \;=\; \frac{\bar{d}_{\text{global}} + 1}{\big(d_{\text{own}}(a, t) + 1\big)^{1 - \delta} \cdot \big(d_{\text{own},P}(a, t) + 1\big)^{\delta}}.$$

**Properties & numerical verification:**
- Endpoints $\delta = 0$ ($T_{a,t} = V_{a,t}$) and $\delta = 1$
  ($T_{a,t} = \Pi_{a,t}$) return $V_{a,t}$ and $\Pi_{a,t}$ directly in code,
  guaranteeing **exact bit-identity** against pre-ADR-0006 smoke digests
  (verified by `tests/test_perceived_merit.py` and `UE-0006` gates, worst
  difference `0.0`).
- When $\bar{P} = 0$, $\Pi_{a,t} = V_{a,t}$ exactly; at interior
  $\delta \in (0, 1)$, IEEE-754 evaluation of $V^{1-\delta}V^{\delta}$ may
  differ from $V$ by $\le 1$ ULP (negligible for movement).
- Across 8,640 runs (`output/reports/perceived_merit_forms_v1.md`), replacing
  the legacy linear distance blend with Cobb--Douglas $T_{a,t}$ is grid-neutral
  (mean harvest `0.381` vs. `0.381`, tilt `89.3–90.0°`) and strictly improves
  main-cell alignment (`Corr(P_out, M*)` `+0.011` vs. `-0.020`).

### 1.4 Perceived Tile Merit ($M^P_{a,t}$) and Movement Rule

Perceived merit of candidate tile $t$ for focal agent $a$ combines perceived
intrinsic merit and trendiness via a Cobb--Douglas tradeoff governed by
$\beta \in [0, 1]$ (in standard practice, agent curiosity $\beta = c_a$):
$$M^P_{a,t} \;=\; \big(\tilde{M}^I_{a,t}\big)^{\beta} \cdot \big(T_{a,t}\big)^{1 - \beta}.$$
*(Optional Tier `M2` partner pull $1 + \mu_{\text{pull}}\pi_a(t)$ multiplies
$M^P_{a,t}$ as a separate dyadic coupling layer when active. Legacy
`use_distance=False` stays an isolated compatibility fallback outside canonical
$M^P_{a,t}$.)*

Agent $a$ chooses $t^* = \arg\max_{t \in \{\text{pos}_a\} \cup \mathcal{N}_4(\text{pos}_a)} M^P_{a,t}$
and moves to $t^*$ if and only if $M^P_{a,t^*} > M^P_{a,\text{pos}_a}$ (strict
improvement; ties stay).

> **Symbol hygiene note for `ADR-0007`:** In `drafts/paper_darwinian_v1.md` and
> `scripts/darwinian_curiosity/run_v2_smoothed_and_beta.py`, $\beta$ currently
> denotes the visibility weight inside Darwinian reproduction (`beta_blend`,
> opposite direction to curiosity $\beta = c_a$). Rename that reproduction blend
> parameter (e.g., $\omega$ or $\theta$) in `ADR-0007` and future manuscripts.

---

## Module 2 — Reward & Prestige Generation ($v_a, r_a, P_a$)

Visual diagram: `drafts/figures/reward_prestige_hierarchy.tex` (`.pdf`).

### 2.1 Physical Harvest & Extraction Flow ($\Delta k_a(t)$)

- **Canonical extraction flow:** Working on post-move tile $\text{pos}_a$
  extracts a fixed proportion $h = 0.02$ of true intrinsic merit $M^I_{\text{pos}_a}$
  and depletes the tile multiplicatively:
  $$\Delta k_a(t) \;=\; h \cdot M^I_{\text{pos}_a}, \qquad M^I_{\text{pos}_a} \;\leftarrow\; (1 - h)\,M^I_{\text{pos}_a}.$$
  Extraction is independent and sequential (`shuffle_do`, zero team-production
  synergy in the canonical core; team synergy is parked in `IE-0010`).
- **Removal of erroneous `"post_tile"` toggle:** The legacy toggle
  `prestige_accrual = "post_tile"` (which credited remaining tile value
  $(1 - h)M^I_{\text{pos}_a}$, $49\times$ larger than harvested output) is
  classified as an **implementation error** and shall be deleted (or rejected
  with an explicit deprecation error) in the Module 2 code alignment pass.

### 2.2 Individual Credit Allocation ($v_a(t)$)

- **Canonical credit rule:** Simple individual accumulation directly from the
  scientist's own physical harvest:
  $$v_a(t) \;=\; \Delta k_a(t) \;=\; h \cdot M^I_{\text{pos}_a}.$$
- **Parked credit-allocation extensions (outside canonical core):**
  - Collaborative equal-split pooling wedded with team synergy: `IE-0010`.
  - Matthew-effect prestige-skewed credit split: `IE-0011`.
  - Strevens arrival-order priority (winner-take-all): `UE-0002`.

### 2.3 Dual Recognition Flows: Objective ($r^{\text{obj}}_a$) vs. Perceived / Peer-Filtered ($r^{\text{perc}}_a$)

Every harvest step $t$ generates **two instantaneous recognition flows**
(Path 1 ruling, 2026-12-14: visibility filters output at publication time,
then accumulates into career stocks; Path 2 contemporary revaluation of past
rewards from spatial provenance is parked in `UE-0008`):

1. **Objective output flow ($r^{\text{obj}}_a(t)$):**
   $$r^{\text{obj}}_a(t) \;=\; v_a(t).$$
   Unfiltered epistemic discovery credit.

2. **Perceived / peer-filtered recognition flow ($r^{\text{perc}}_a(t)$):**
   Translates objective output into peer-perceived credit on a matched $O(1)$
   scale (eliminating the legacy $\sim 3{,}000\times$ distortion where raw
   $v_a \sim 5\times 10^{-5}$ was mixed with $O(1)$ visibility):
   $$\tilde{v}_a(t) \;=\; \begin{cases} \dfrac{v_a(t)}{\bar{v}(t)}, & \bar{v}(t) > 0, \\[6pt] 0, & \bar{v}(t) = 0, \end{cases} \qquad r^{\text{perc}}_a(t) \;=\; \frac{1}{N - 1} \sum_{a' \neq a} \big(\tilde{v}_a(t)\big)^{\beta_{a'}} \cdot \big(V_{a,\text{pos}_a}(t)\big)^{1 - \beta_{a'}},$$
   where $\bar{v}(t) = h \cdot \bar{k}$ (population reference harvest flow),
   $\beta_{a'} = c_{a'}$ is peer $a'$'s curiosity, and $V_{a,\text{pos}_a}(t)$
   is focal agent $a$'s **globalized-centroid visibility** (consistent with
   Module 1).

### 2.4 Canonical $2 \times 2$ Prestige Stock Matrix ($P^{(m,\gamma)}_a(t)$)

All four canonical prestige stocks initialize at **zero birth endowment**
($P^{(m,\gamma)}_a(0) = 0$) and evolve under one unified linear memory law:
$$P^{(m,\gamma)}_a(t) \;=\; \gamma\, P^{(m,\gamma)}_a(t - 1) + r^{(m)}_a(t), \qquad m \in \{\text{obj},\, \text{perc}\}, \quad \gamma \in \big\{1,\; \gamma_{\text{van}}\big\},$$
with canonical decay retention $\gamma_{\text{van}} = 0.5^{1/10} \approx 0.9330$
(10-step / 5-year half-life per `ADR-0003`):

| Recognition Flow $\backslash$ Memory | **Lifetime / Cumulative ($\gamma = 1$)** | **Active / Vanishing ($\gamma = 0.5^{1/10} \approx 0.933$)** |
| :--- | :--- | :--- |
| **Objective Output** ($r^{\text{obj}}_a(t) = v_a(t)$) | **$P^{\text{obj},\text{cum}}_a$** (`prestige`) — lifetime objective output | **$P^{\text{obj},\text{van}}_a$** (`prestige_vanishing`) — active recency-weighted output *(feeds Module 1 $\Pi_{a,t}$)* |
| **Perceived / Peer-Filtered** ($r^{\text{perc}}_a(t)$) | **$P^{\text{perc},\text{cum}}_a$** (`prestige_visibility`, normalized) — lifetime perceived recognition | **$P^{\text{perc},\text{van}}_a$** (`prestige_visibility_vanishing`, **new 4th cell**) — active recency-weighted perceived recognition |

### 2.5 Coupling Interface Back to Module 1 ($\tilde{P}_{a'} \to \Pi_{a,t}$)

- **Canonical stock feeding $\Pi_{a,t}$:** Active recency-weighted objective
  prestige $P_{a'} = P^{\text{obj},\text{van}}_{a'}$ (`prestige_vanishing`).
- **Canonical zero-guard floor:** $\varepsilon_P = 0$ with explicit
  $\bar{P} = 0 \implies \tilde{P}_{a'} \equiv 1$ fallback.

---

## Implementation Status & Enforcement

1. **Module 1 (implemented & verified 2026-12-14):** Landed in
   `sciencemodels/agents.py` (`true_intrinsic_merit`, `perceived_intrinsic_merit`,
   `centroid_visibility`, `tile_trendiness`, `perceived_tile_merit`, with
   `compute_all_rewards` as thin wrapper) and verified by `tests/test_smoke.py`
   and `tests/test_perceived_merit.py` (exact bit-identity at $\delta \in \{0, 1\}$).
   Pre-existing typology copy drift is tracked separately as `BUG-0007`.
2. **Module 2 (implemented 2026-12-14):** Landed in
   `sciencemodels/agents.py` and `sciencemodels/model.py`:
   - `prestige_accrual="post_tile"` now raises a clear `ValueError` citing
     Module 2.1; only `"harvested"` is accepted and the dead branch is gone
     from `Scientist.step()`.
   - The perceived flow is scale-normalized by
     $\bar{v}(t) = h\bar{k}(t)$, with an exact `0.0` return when
     $\bar{v} \le 0$. `prestige_visibility` values moved intentionally from
     the broken raw scale; the two Module 1 smoke digests were updated
     explicitly (`c625cd…`/`f8ebc7…` → `f04619…`/`5afd44…`), while the
     objective `prestige`/`prestige_vanishing` stocks and movement trajectory
     stayed bit-identical.
   - The 4th stock `prestige_visibility_vanishing`
     ($P^{\text{perc},\text{van}}_a$) is initialized to exactly `0.0` and
     updated with the other three cells in `increase_prestige()`.
   - `entry_prestige_stock` and `dyadic_visibility_stock` accept the new
     stock; no new model datacollector reporters were added, so
     `io.build_report()` and the pinned report-key set stay stable.
   - Verified by `tests/test_smoke.py`, `tests/test_perceived_merit.py` and
     the new `tests/test_prestige_generation.py`.
   - `docs/merit_and_reward_constructs.md` re-anchored to v1.3;
     `scripts/cdf_reanchor/reanchor_cdf_refs.py` reports the remaining
     pre-existing catalogue drift (55 re-anchored, 50 moved-module, 83 failed
     checks) as a separate maintenance item, not a Module 2 regression.
3. **Future `ADR-0007`:** Downstream selection fitness ($W_a$, including
   renaming Darwinian `beta_blend`), Tier `M2` dyadic collaborator utility
   ($U_{ij}$), and external evaluation benchmarks ($M_{\text{local}}, M^*$).
