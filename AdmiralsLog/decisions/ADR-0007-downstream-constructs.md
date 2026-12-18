---
title: "ADR-0007 - Downstream constructs: Selection Fitness, Dyadic Utility, and External Evaluation (draft)"
author: "Jakob Kapeller"
date: "2026-12-14"
tags: [adr, constructs, selection, fitness, entry-stock, prestige-vanishing, dyadic, evaluation, ideal-merit]
project: "sciencemodels"
---

- **Status:** in development (Module A §§A.1–A.2, `P-0014` Phase-2 synchronization, Module B `B2`/`B3`, and Module C anchored 2026-12-14; only §A.3 joint consolidation & `B4` remain open for co-Admiral Paul before closing `ADR-0007`)
- **Date:** 2026-12-14
- **Supersedes:** default `entry_prestige_stock="prestige"` for canonical Tier `M1` runs (historical replay via explicit kwarg), separate ad-hoc `beta_blend` / `v_stock` fitness definitions, and raw (unnormalized-$V$) visibility input inside `prestige_visibility` once accepted and aligned
- **Related:** `IDEA.md`, `AdmiralsLog/decisions/accepted/ADR-0006-main-construct-definitions.md`, `AdmiralsLog/decisions/accepted/ADR-0008-standard-evolutionary-run.md`, `AdmiralsLog/decisions/accepted/ADR-0005-canonical-refill-modes.md`, `AdmiralsLog/decisions/accepted/ADR-0004-two-admirals-co-command.md`, `AdmiralsLog/decisions/accepted/ADR-0003-time-scale-anchoring.md`, `AdmiralsLog/proposals/P-0013-adr0007-downstream-constructs.md`, `AdmiralsLog/proposals/P-0014-synchronize-reference-flow-and-equal-split.md`, `AdmiralsLog/proposals/P-0015-evolution-extensions.md`, `AdmiralsLog/proposals/P-0012-evolutionary-curiosity-selection.md`, `AdmiralsLog/contributions/CONT9-refill-screen-and-standard-procedure.md`, `AdmiralsLog/contributions/CONT10-updated-key-figures-v2.md`, `output/reports/pvis_renorm_check_v1.md`, `docs/merit_and_reward_constructs.md`
- **Spawned:** - *(implementation pass & 3rd companion TikZ plate `drafts/figures/selection_dyadic_eval_hierarchy.tex` once accepted)*

## Context

Accepted `ADR-0006` (2026-12-14) locked in the agent-internal construct loop
(Module 1: Perceived Tile Merit $M^I, \hat{M}^I, V, \Pi, T, M^P$; Module 2:
Reward & canonical $2 \times 2$ Prestige Stock Matrix $P^{(m,\gamma)}$).
Triggered by `P-0013`, this ADR develops the binding canonical definitions for
the three **downstream system-level layers** that consume `ADR-0006`'s stocks:

- **Module A — Intergenerational Selection & Reproduction Fitness ($W_a$):**
  Tier `M1` default `prestige_vanishing` (§A.1) and the unified Flow-First
  recognition/fitness operator (§A.2) **anchored (2026-12-14)**; mutation SD &
  evolution-codebase consolidation (§A.3) **open for co-Admiral Paul**.
- **Module B — Tier `M2` Dyadic Collaborator Utility ($U_{ij}$):**
  Active peer-view status stock ($\gamma = 0.933$, `B2`) and pre-dyadic
  `current_local_merit` refresh (`B3`) **anchored (2026-12-14)**;
  `dyadic_visibility_stock` rename deferred; spatial closeness documentation
  (`B4`) **open for co-Admiral Paul**.
- **Module C — External Evaluation Benchmarks ($M_{\text{local}}, M^*$, 4-stock reporters & flow metrics):**
  **Anchored (2026-12-14)** — promotion of symmetric `prestige_visibility_vanishing`
  reporters, `cumulative_harvest_flow`, `UE-0006` spatial/behavioral
  diagnostics, and `docs/conceptual_degrees_of_freedom.md` catalogue sync.

---

## Module A — Intergenerational Selection & Reproduction Fitness ($W_a$)

### A.1 Canonical Tier `M1` Recruitment Stock [Anchored 2026-12-14]

- **Ruling:** Active recency-weighted objective prestige **$P^{\text{obj},\text{van}}$
  (`prestige_vanishing`, $\gamma_{\text{van}} = 0.5^{1/10} \approx 0.933$,
  5-year half-life per `ADR-0003`)** is anchored as the **canonical default
  reputation stock for Tier `M1` supervisor recruitment**
  (`entry_prestige_stock = "prestige_vanishing"`).
- **Conceptual rationale:**
  1. **Single active-reputation stock across the core:** Movement trendiness
     $\Pi_{a,t}$ (`ADR-0006` Module 1 §2.5) *already* uses `prestige_vanishing`.
     Anchoring `prestige_vanishing` for PhD recruitment as well means one clean
     behavioral rule governs both peer attraction and mentorship: scientists
     orient toward and recruit based on active recent output (5-year window,
     matching standard grant/hiring track records).
  2. **Eliminates artificial tenure confounding:** Removes the mechanical
     incumbency bias of undiscounted lifetime `prestige` ($P^{\text{obj},\text{cum}}$),
     where an inactive elder sitting on an exhausted tile out-recruits an active
     frontier pioneer purely through career length.
- **Historical continuity & sensitivity:** Cumulative `prestige`
  ($P^{\text{obj},\text{cum}}$) remains supported as an explicit
  `entry_prestige_stock="prestige"` option for lifetime-incumbency sensitivity
  tests and exact replay of historical Phase-1 archives (`paper_sketch_v1.md`,
  `adr0003_remeasure_v1.md`).

### A.2 Unified Recognition & Selection Fitness Operator [Anchored 2026-12-14]

Rather than maintaining separate ad-hoc Cobb--Douglas blends (`prestige_visibility`,
`beta_blend`, and `v_stock`), selection fitness and peer-filtered recognition
are unified into **one canonical Flow-First Cobb--Douglas operator** in which
only the interpretation of the output-weight exponent $\{\theta_e\}$ changes
(peer group vs. social planner):

$$r_a(t;\,\{\theta_e\}) \;=\; \frac{1}{|E|}\sum_{e \in E} \big(\tilde{v}_a(t)\big)^{\theta_e} \cdot \big(\tilde{V}_a(t)\big)^{1 - \theta_e}, \qquad W^{(\gamma)}_a(t) \;=\; \gamma\, W^{(\gamma)}_a(t - 1) + r_a(t;\,\{\theta_e\}), \qquad W^{(\gamma)}_a(0) = 0.$$

**Five anchored rulings (2026-12-14):**
1. **Order of operations — Flow-First:** Mix normalized flow $\tilde{v}_a(t)$
   and visibility $\tilde{V}_a(t)$ at every step $t$, then accumulate into a
   career stock via linear memory $\gamma$ (strictly consistent with accepted
   `ADR-0006` Module 2 Path 1; Path 2 retroactive revaluation stays parked in
   `UE-0008`).
2. **Visibility & output normalization — Phase-2 exact contemporaneous means (`P-0014` adopted 2026-12-14):**
   During Phase 1, each agent moves, records post-move visibility
   $V_{a,\text{pos}_a}(t)$, extracts $v_a(t) = h \cdot M^I_{\text{pos}_a}$, and
   updates objective stocks (`prestige`, `prestige_vanishing`, keeping
   intra-step `prestige_vanishing` peer weighting intact). At the start of
   Phase 2 (after `equal_split` pooling if active, and strictly before planner
   evaluation and demographic births), compute exact contemporaneous cohort
   means:
   $$\bar{v}(t) = \frac{1}{N}\sum_{b \in S} v_b(t), \qquad \bar{V}(t) = \frac{1}{N}\sum_{b \in S} V_{b,\text{pos}_b}(t),$$
   and normalize:
   $$\tilde{v}_a(t) = \begin{cases} \dfrac{v_a(t)}{\bar{v}(t)}, & \bar{v}(t) > 0, \\[4pt] 0, & \bar{v}(t) = 0, \end{cases} \qquad \tilde{V}_a(t) = \begin{cases} \dfrac{V_{a,\text{pos}_a}(t)}{\bar{V}(t)}, & \bar{V}(t) > 0, \\[4pt] 1, & \bar{V}(t) = 0. \end{cases}$$
   This guarantees exact unit means $\overline{\tilde{v}}(t) = \overline{\tilde{V}}(t) = 1.0$
   from **step 1 onward**, removes the Jensen's-inequality upward drift of raw
   $V$, eliminates the 1-agent intra-step lag and $2\%$ $(1 - h)$ offset in
   $\bar{k}$, and restores exact `structural`-vs.-`equal_split` bit-identity.

   > **Superseded for new runs by `ADR-0010` (2026-12-18, provisional;
   > Jakob to recheck; added by Paul's session).** The two inputs are now
   > log z-scores across the cohort,
   > $\tilde{v}_a = \exp\big((\ln v_a - \overline{\ln v}) / \mathrm{sd}(\ln v)\big)$
   > and likewise $\tilde{V}_a$ (geometric mean 1, log-SD 1). The
   > contemporaneous Phase-2 timing above is kept. See
   > `AdmiralsLog/decisions/accepted/ADR-0010-zscored-credit-inputs.md`.
3. **Open exponent interpretation (Default = Peer View):**
   - **Canonical default — Endogenous Peer View:** $E = S \setminus \{a\}$,
     $\theta_{a'} = c_{a'}$ (each peer evaluates focal agent $a$ through their
     own curiosity).
   - **Exogenous Social-Planner / Institutional View:** constant
     $\theta_e \equiv \theta_{\text{plan}} = 1 - \omega$ with institutional
     visibility share $\omega \in [0, 1]$ ($\omega = 0 \implies$ pure active
     output; $\omega = 1 \implies$ pure smoothed visibility; $\omega \in (0, 1) \implies$
     continuous institutional blend).
4. **Canonical decay speed — Positive decay ($\gamma = \gamma_{\text{van}} = 0.5^{1/10} \approx 0.933$):**
   Anchors the active 5-year half-life (`ADR-0003`) as canonical default
   (matching movement $\Pi_{a,t}$ in `ADR-0006` and Tier `M1` recruitment in
   §A.1), while $\gamma = 1$ (cumulative) and $\gamma = 0$ (instantaneous flow)
   remain special limiting cases of the same operator.

**Resulting special cases unified under one equation:**
- Peer view + $\gamma = \gamma_{\text{van}}$ *(canonical evolutionary default)* $\implies$ mean-$\tilde{V}$-normalized **`prestige_visibility_vanishing`** ($P^{\text{perc},\text{van}}$).
- Social planner $\omega = 0$ ($\theta \equiv 1$) + $\gamma = \gamma_{\text{van}}$ $\implies$ flow-normalized **`prestige_vanishing`** ($P^{\text{obj},\text{van}}$).
- Social planner $\omega = 1$ ($\theta \equiv 0$) + $\gamma = \gamma_{\text{van}}$ $\implies$ mean-normalized **`v_stock`** ($\gamma_v = 0.5^{1/10}$).
- Social planner $\omega \in (0, 1)$ + $\gamma = \gamma_{\text{van}}$ $\implies$ continuous institutional blend generalizing `beta_blend` with active 5-year memory.

**Mixed-lottery selection law (applies on top of $W^{(\gamma)}_a$):**
$$p_a \;=\; (1 - f_{\text{lot}})\,\frac{\big(W^{(\gamma)}_a\big)^{\alpha}}{\sum_{j \in S} \big(W^{(\gamma)}_j\big)^{\alpha}} \;+\; \frac{f_{\text{lot}}}{N}.$$

### A.3 Open Items in Module A (Joint Co-Admiral Reconciliation with `ADR-0008` & `P-0015`, `ADR-0004`)

- Paul accepted `ADR-0008` (2026-12-14, `b4656d0`), fusing `scripts/darwinian_curiosity/`
  into `scripts/evolution/SelectionModel` with standard baseline $N = 50$,
  `random_cells`, mutation SD $\sigma_c = 0.10$, and $U(0, 1)$ founders, and
  parking Jakob's extensions (curvature $\alpha$, mixed lottery $f_{\text{lot}}$,
  blended fitness $\omega$, smoothed visibility, sabbaticals, paradigm shock,
  `M2` bridge) in `P-0015-evolution-extensions.md`.
- Remaining joint alignment before closing `ADR-0007`: reconcile `ADR-0008`'s
  `SelectionModel` defaults (`entry_prestige_stock`, $\sigma_c = 0.10$, and the
  `P-0015` extension dispositions) with §A.1 (`prestige_vanishing`) and §A.2's
  unified Flow-First operator (note `CONT10` independently confirms how sharply
  `N = 50` strengthens evolutionary results).

---

## Module B — Tier `M2` Dyadic Collaborator Utility ($U_{ij}$) [B2 & B3 Anchored]

- **Functional form (`B1`, recommended):** Retain
  $U_{ij} = (1 - \lambda)\tilde{S}_j + \lambda\sqrt{\tilde{C}_{ij}\tilde{M}_j}$
  (min-max normalized inputs; avoids $0^\lambda$ collapse on worst-ranked
  candidates).
- **Canonical status stock wiring (`B2`, anchored 2026-12-14):**
  - Default $\tilde{S}_j$: the unified §A.2 **active peer-view stock** at
    positive decay $\gamma = \gamma_{\text{van}} = 0.5^{1/10} \approx 0.933$
    (mean-$\tilde{V}$-normalized `prestige_visibility_vanishing`, $P^{\text{perc},\text{van}}$),
    aligning Tier `M2` onto the same active 5-year reputation timescale as
    movement $\Pi_{a,t}$, Tier `M1` recruitment (§A.1), and evolutionary
    selection (§A.2). Cumulative `prestige_visibility` ($\gamma = 1$) remains
    available as a historical-replay comparison arm.
  - Parameter rename (`dyadic_visibility_stock` $\to$ `dyadic_status_stock`)
    **deferred for now** (owner ruling 2026-12-14).
- **Pre-dyadic `current_local_merit` refresh (`B3`, anchored 2026-12-14):**
  Refresh `agent.current_local_merit = agent.local_merit(agent.pos)` for all
  living agents strictly **before** `metrics.dyadic_step(self)` executes in
  `end_loop_update()`, eliminating both the 1-step stale-position lag on
  existing agents and the spurious `0.0` local-merit score on step-$t$
  newborns.
- **Open item in Module B (for co-Admiral Paul):** `B4` — decide whether to
  keep and explicitly document the three distinct spatial closeness transforms
  across layers (globalized-centroid ratio $V_{a,t}$ in movement/recognition,
  pairwise partner pull $1/(d+1)$ in Tier `M2` movement, and linear `"grid"`
  closeness $1 - d/n$ in dyadic candidate utility $U_{ij}$), or unify any of
  them before closing `ADR-0007`.

---

## Module C — External Evaluation Benchmarks & Standard Reporters [Anchored 2026-12-14]

- **Global benchmark $M^*$ (`ideal_Merit`) & `ideal_merit_cum` (`C1`):** Sorted-to-sorted
  1-step greedy planner shortfall ($\le 0$, site-averaged, strictly pre-birth
  so step-$t$ newborns stay `NaN` per `BUG-0006`).
- **Local benchmark $M_{\text{local}}$ & relational wedge $\Delta r$ (`C2`):** 5-tile
  post-harvest von Neumann mean; $\Delta r(P) = \text{Corr}(P, M_{\text{local}}) - \text{Corr}(P, M^*)$.
- **Symmetric 4-stock reporting & catalogue sync (`C3`, promoted 2026-12-14):**
  Add `prestige_visibility_vanishing` reporters (`mean_visibility_vanishing_prestige`
  and `Corr_prestige_visibility_vanishing_{local_merit, ideal_merit}`) to
  `datacollector` / `correlation_reporter` and add the 4th stock to
  `docs/conceptual_degrees_of_freedom.md` during one coordinated schema &
  anchor pass upon `ADR-0007` acceptance.
- **Stock-conserving flow metrics (`C4`, promoted 2026-12-14):**
  Standardize `cumulative_harvest_flow` (and `harvest_success = cumulative_harvest_flow / initial_mass`
  so depletable `off` and stock-conserving `random_cells` share one comparable
  scale) plus late-window flow rate (`ADR-0005`).
- **Spatial & behavioral diagnostics (`C5`, promoted 2026-12-14):**
  Standardize `collapse_index` (max co-located agent share), effective occupied
  tiles $N_{\text{occ}}$, and step-level `move_rate` (`UE-0006`) across core
  recalculation and reporting harnesses.

---

## Implementation Notes (To Be Finalized Upon Acceptance)

- Switching default `entry_prestige_stock` from `"prestige"` to
  `"prestige_vanishing"` will intentionally update `M1` default smoke anchors
  (historical `"prestige"` tests remain verifiable via explicit kwarg).
- Any edit to `MyModel._init_agents`, `__generate_new_agents`, or
  `_spawn_one_from_roulette` will trigger `scripts/typology/typology_layers.py::source_canary()`
  (AST structural check added in `BUG-0007`), signaling the required sync of
  the typology subclass.
