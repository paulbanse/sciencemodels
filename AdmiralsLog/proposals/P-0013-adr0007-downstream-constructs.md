---
title: "P-0013 - Develop ADR-0007: Canonical downstream constructs (Selection Fitness, Dyadic Utility, and External Evaluation)"
author: "Jakob Kapeller (request), Agent (proposal)"
date: "2026-12-14"
tags: [proposal, strategic, operative, adr-0007, constructs, selection, fitness, dyadic, evaluation, ideal-merit]
project: "sciencemodels"
status: open
---

- **Status:** open. Module A was partly ruled by Paul on 2026-12-14 (A4,
  A5 and the selection curvature; see "Rulings of 2026-12-14" below), and
  Jakob's concurrence is pending under `ADR-0004`. Modules B and C await
  rulings before `ADR-0007` is drafted.
- **Class:** strategic / operative
- **Date:** 2026-12-14
- **Spark:** Acceptance of `ADR-0006` (2026-12-14), which canonized the agent-internal loop (Module 1: Perceived Tile Merit $M^I, \hat{M}^I, V, \Pi, T, M^P$; Module 2: Reward & $2 \times 2$ Prestige Matrix $v_a, r^{\text{obj}}, r^{\text{perc}}, P^{(m,\gamma)}$) and deliberately handed off the three system-level layers that consume those stocks to a dedicated `ADR-0007`.
- **Outcome target:** Binding `ADR-0007` covering (A) Intergenerational Selection Fitness $W_a$, (B) Tier `M2` Dyadic Collaborator Utility $U_{ij}$, and (C) External Evaluation Benchmarks ($M_{\text{local}}, M^*$, alignment & flow metrics), accompanied by a companion TikZ architecture plate (`drafts/figures/selection_dyadic_eval_hierarchy.tex`) and a clean code/documentation alignment pass.
- **Ruling:** partial. Paul, 2026-12-14:
  - the two evolution lines are fused into `scripts/evolution/` (A5,
    executed);
  - standard procedure: $N = 50$, mutation SD 0.1, $U(0, 1)$ founders,
    `random_cells` refill as the provisional standard (A4; `CONT9` §3,
    binding as `ADR-0008`);
  - selection curvature is not a model parameter, and the extensions are
    parked in `P-0015`;
  - junior perception noise is removed from the paradigm;
  - `paper_darwinian_v1` is the main storyline, and
    `drafts/article_latex_files/` is legacy.

  Jakob's concurrence is pending (`ADR-0004`). Everything else is pending.
- **Related:** `AdmiralsLog/decisions/accepted/ADR-0006-main-construct-definitions.md`, `AdmiralsLog/decisions/accepted/ADR-0005-canonical-refill-modes.md`, `AdmiralsLog/decisions/accepted/ADR-0004-two-admirals-co-command.md`, `AdmiralsLog/decisions/accepted/ADR-0003-time-scale-anchoring.md`, `AdmiralsLog/proposals/P-0010-dyadic-link-dissolution-and-shift-gate.md`, `AdmiralsLog/proposals/P-0012-evolutionary-curiosity-selection.md`, `AdmiralsLog/ideas/IE-0008-metric-for-reproduction.md`, `docs/merit_and_reward_constructs.md`, `drafts/paper_darwinian_v1.md`, `drafts/paper_sketch_v1.md`, `AdmiralsLog/contributions/CONT9-refill-screen-and-standard-procedure.md`
- **Spawned:** `AdmiralsLog/proposals/P-0015-evolution-extensions.md` (2026-12-14, the extensions parked from Module A); `AdmiralsLog/decisions/accepted/ADR-0008-standard-evolutionary-run.md` and `BASELINE` in `scripts/evolution/evolution_model.py` (2026-12-14, A4); *(will spawn `ADR-0007` upon adoption)*

---

## Context and Motivation

`ADR-0006` cleanly unified the agent-internal half of `sciencemodels` (how a
scientist values candidate tiles, moves, harvests, and builds the canonical
$2 \times 2$ prestige stock matrix). However, the three **downstream layers**
that read from `ADR-0006` still exhibit notation collisions, parallel
driver implementations, timing quirks, and reporting asymmetries:

1. **Symbol collision on $\beta$:** Under `ADR-0006`, $\beta \in [0, 1]$
   governs the epistemic-vs.-trendiness tradeoff ($\beta = c_a$, higher $\beta$
   = more curiosity). In `drafts/paper_darwinian_v1.md` and
   `scripts/darwinian_curiosity/run_v2_smoothed_and_beta.py`, $\beta$ currently
   denotes the *visibility share* inside Darwinian reproduction
   (`beta_blend`: $W_a = \tilde{P}_a^{1-\beta}\tilde{V}_a^\beta$), pointing in
   the exact opposite direction.
2. **Two parallel evolutionary code lines:** As documented in the 2026-12-14
   merge log (`AdmiralsLog/logs/2026-12.md`), `scripts/darwinian_curiosity/`
   and `scripts/evolution/` evolved in parallel with different fitness defaults,
   mutation SDs (`0.02 / 0.05` vs. `0.10`), and refill couplings.
   *Resolved 2026-12-14 (Paul).* The two lines had already been shown to be
   one model on the `prestige_visibility` arm (log, 2026-12-14, sixth
   entry). The new check `check_darwinian_fusion.py` extends this to every
   Part A arm. `scripts/darwinian_curiosity/` is fused into
   `scripts/evolution/` and deleted; commit `499a930` holds it. Its
   extensions are parked in `P-0015`. The defaults are ruled (A4).
3. **New normalized $2 \times 2$ prestige stocks need downstream wiring:**
   `ADR-0006` Module 2 fixes the $\sim 3{,}000\times$ scale distortion inside
   `prestige_visibility` and adds the 4th stock `prestige_visibility_vanishing`
   ($P^{\text{perc},\text{van}}_a$). Both Module A (supervisor selection) and
   Module B (Tier `M2` status matching) need an explicit ruling on which cell
   of the $2 \times 2$ matrix they read by default.
4. **Tier `M2` naming, functional form, and 1-step lag:** `metrics.py:128`
   calls Tier `M2`'s status term `dyadic_visibility_stock` even though it reads
   a prestige stock; `dyadic_step()` runs on `model.py:697` before
   `current_local_merit` refreshes at `model.py:726` (introducing an unruled
   1-step lag and `0.0` score for step-$t$ newborns); and three distinct
   spatial closeness transforms coexist across layers.
5. **Stock-vs.-flow evaluation hygiene:** Primary correlation tables mix
   lifetime cumulative stocks ($P^{\text{obj},\text{cum}}$, confounded by tenure
   under `M1`) with single-step shortfalls ($M^*$), and stock-conserving
   refills (`ADR-0005` modes 2–5) render `percentage_knowledge_harvested`
   degenerate unless paired with mandatory flow metrics.

This proposal lays out a structured, decision-by-decision agenda for
**`ADR-0007`** across **three modules (A, B, C)** so the Admirals can rule
cleanly on each item before drafting the binding ADR.

---

## Module A — Intergenerational Selection & Reproduction Fitness ($W_a$)

*Governs who recruits newcomers in Tier `M1` (`MyModel.__generate_new_agents`)
and evolutionary curiosity selection (`CONT8` / `P-0012`).*

### Proposed Canonical Architecture

Unify all supervisor-roulette variants under a single **Cobb–Douglas fitness
and mixed-lottery selection law**:

$$W_a(\omega) \;=\; \big(\tilde{P}_a\big)^{1 - \omega} \cdot \big(\tilde{V}_a\big)^{\omega}, \qquad p_a \;=\; (1 - f_{\text{lot}})\,\frac{W_a(\omega)^{\,\alpha}}{\sum_{j \in S} W_j(\omega)^{\,\alpha}} \;+\; \frac{f_{\text{lot}}}{N},$$

where:
- **$\omega \in [0, 1]$** replaces the colliding Darwinian `beta_blend`
  parameter: $\omega = 0$ is pure prestige selection, $\omega = 1$ is pure
  visibility selection, $\omega = 0.5$ is equal geometric blend (proportional
  to `vis_x_prestige` / `prestige_x_visibility` under $\alpha = 1$).
- **$\tilde{P}_a = P_a / \bar{P}$** (fallback $1$ if $\bar{P} = 0$) is a
  mean-normalized prestige stock drawn from `ADR-0006`'s $2 \times 2$ matrix.
- **$\tilde{V}_a = V_a / \bar{V}$** (fallback $1$ if $\bar{V} = 0$) is
  mean-normalized attention / visibility.
- **$\alpha \ge 0$** is selection curvature ($\alpha = 1$ proportional
  roulette; $\alpha = 0.5$ concave damping; $\alpha = 0$ pure lottery).
- **$f_{\text{lot}} \in [0, 1]$** is the mixed-funding lottery share.
- *Ruling (Paul, 2026-12-14).* Selection curvature is not an important
  parameter of the model. The canonical law fixes $\alpha = 1$ and
  $f_{\text{lot}} = 0$. The pure lottery stays in the paradigm as the
  `uniform` supervisor rule ($\alpha = 0$, equivalently
  $f_{\text{lot}} = 1$). Damped roulettes and partial lotteries are
  extensions (`P-0015` E1, E2).
- *Correction (2026-12-14).* The first bullet says that $\omega = 0.5$ is
  proportional to `vis_x_prestige` / `prestige_x_visibility` under
  $\alpha = 1$. It is not: $W_a(0.5) = (\tilde{P}_a\tilde{V}_a)^{1/2}$,
  while `prestige_x_visibility` draws in proportion to
  $\tilde{P}_a\tilde{V}_a$, which is $\omega = 0.5$ only at $\alpha = 2$.
  Jakob's v3 ran the two as separate arms with different results
  (`P-0015` E3).
- *(Note: as observed in `P-0012` note 3, scalar mean-normalization cancels
  out of $p_a$ at $\omega \in \{0, 0.5, 1\}$, and guarantees scale invariance
  for every interior $\omega \in (0, 1)$.)*

### Decisions Needed for Module A

| ID | Decision Item | Recommended Default | Alternatives / Notes |
| :--- | :--- | :--- | :--- |
| **A1** | **Rename Darwinian blend weight** | Rename `beta_blend` $\beta \to \omega$ (code param `fitness_visibility_weight` / `omega`) | Eliminates collision with `ADR-0006`'s curiosity $\beta = c_a$ across papers and scripts. *2026-12-14:* `beta_blend` is no longer in the code; it is parked as `P-0015` E3. The rename applies to the paper now, and to the knob if E3 is ported. |
| **A2** | **Canonical prestige stock $P_a$ in $W_a$** | `prestige` ($P^{\text{obj},\text{cum}}$) for `M1` historical continuity, with `prestige_vanishing` ($P^{\text{obj},\text{van}}$) and normalized `prestige_visibility` / `prestige_visibility_vanishing` as named options | Decide whether evolutionary canonical default should shift to active $P^{\text{obj},\text{van}}$ (no tenure confounding) or stay $P^{\text{obj},\text{cum}}$. Note: with normalized $P^{\text{perc}}$ (ADR-0006 Module 2), test whether the `prestige_visibility` Darwinian arm drifts differently than under the old $3{,}000\times$-distorted formula! |
| **A3** | **Attention input $V_a$ (instantaneous vs. stock)** | Allow both instantaneous globalized-centroid $V_{a,\text{pos}_a}$ (default, $\gamma_v = 0$) and smoothed stock $V_{\text{stock},a}(t) = \gamma_v V_{\text{stock},a}(t-1) + V_{a,\text{pos}_a}$ with canonical $\gamma_v = \gamma_{\text{van}} = 0.5^{1/10}$ | Keeps `v_stock` clean and anchored to the `ADR-0003` 5-year half-life rather than ad-hoc decay factors. *2026-12-14:* the fused engine uses the instantaneous $V_a$ only. The smoothed stock is parked as `P-0015` E4. |
| **A4** | **Curiosity heritability & mutation** | $c_{\text{new}} = \text{clip}(c_{\text{sup}} + \eta, 0, 1)$, $\eta \sim \mathcal{N}(0, \sigma_c^2)$ | Reconcile canonical $\sigma_c$ across the two evolution lines (`0.02 / 0.05` in `darwinian_curiosity` vs. `0.10` in `scripts/evolution/`) and canonical founder curiosity distribution ($U(0,1)$ vs. low-$c$ start). **Ruled (Paul, 2026-12-14):** $\sigma_c = 0.1$, founders $U(0, 1)$, $N = 50$, refill `random_cells` ($m = 1$) as the provisional standard (the refill mode is otherwise undetermined). Binding as `ADR-0008`, and held in `BASELINE` (`scripts/evolution/evolution_model.py`); the grounds are in `CONT9`. Noisier PhDs, meaning SD above 0.1, are `P-0015` E6. |
| **A5** | **Evolution codebase consolidation (`ADR-0004`)** | Consolidate `scripts/darwinian_curiosity/` and `scripts/evolution/` into one shared canonical evolution subclass (or core hook in `MyModel` alongside `ADR-0005` refill modes) | Joint co-Admiral decision (`ADR-0004`): also settles the two minor apparent disagreements flagged in the 2026-12-14 merge log via a matched comparison run. **Executed (Paul, 2026-12-14):** one folder, `scripts/evolution/`, with `SelectionModel` as the engine. `scripts/darwinian_curiosity/` is deleted; commit `499a930` holds it, and `legacy_darwinian.py` loads it for checks. Disagreements: the `prestige_visibility` one is mostly $N$ (refill screen); the noisier-PhD one is still open (`P-0015` E6). |


### Rulings of 2026-12-14 (Paul) and their execution

These rulings bind under `ADR-0004`. Each one that departs from Jakob's line
is flagged below for his review.

1. **Junior perception noise is removed from the paradigm.**
   - It is gone from the code (it lived only in Jakob's drivers) and from
     the step-anatomy plate (`drafts/figures/step_anatomy.tex`).
   - Three of Jakob's documents still mention it, all with renders that come
     from his pipeline. They are to drop it at their next revision:
     - `drafts/paper_darwinian_v1.md` (abstract, §1, §5 table and text);
     - `docs/merit_and_reward_constructs.md` (§1 step table, §2.2
       subclass list);
     - `output/reports/darwinian_curiosity_v1.md`, a generated report that
       stays as produced.
2. **The visibility arms are the same in both implementations.**
   `scripts/evolution/check_darwinian_fusion.py` ran Jakob's 20 Part A cells
   x 20 seeds against `SelectionModel`, comparing curiosities and the
   knowledge map after every one of 800 steps:
   - **400/400 pairs identical**, every arm: `prestige`,
     `prestige_visibility`, `visibility`, `vis_x_prestige`, and both
     controls;
   - the current core reproduces his `visibility` endpoints exactly: 0.220
     on `mgstd5` and 0.183 on `noisypr5`;
   - **flag: `prestige_visibility` has changed definition** (`ADR-0006`
     Module 2), and it shows. On Jakob's Part A protocol ($N = 20$, no refill, mutation SD 0.05, the same 20 seeds), the current code reproduces his archived `prestige`, `vis_x_prestige` and `visibility` end points to the third decimal. It moves `prestige_visibility` from 0.462 to 0.469 (`mgstd5`) and from 0.460 to **0.404** (`noisypr5`); the share at or below the cliff falls from 0.262 to 0.182 (`scripts/evolution/check_darwinian_fusion.py`, `data/evolution_fusion_check/summary.json`). Every stored result that
     selects on it predates the change, including `paper_darwinian_v1`
     §4.1 (0.46 / 0.46) and `refill_screen_v1`. Item A2 should be ruled on
     the current definition.

   The first pass found one tie rule that differed. For `vis_x_prestige` at
   the set-up spawn, before anyone has visibility, Jakob's code takes the
   first researcher, while `SelectionModel` drew uniformly.
   - Even so, the final mean curiosity of the 70 divergent pairs differed
     by only $-0.034$ to $0.000$ per cell, each within one standard error.
   - `zero_weight_pick="first"` now reproduces his fallbacks for that rule
     too.
   - The default `"uniform"` path is unchanged, and no stored run used
     `"first"` with that rule.
3. **Selection curvature is not a model parameter.** The extensions
   (curvature, partial lottery, blended fitness, smoothed visibility,
   sabbaticals, noisier PhDs, random birth tile, the $t = 400$ shock, the
   `M2` bridge) are parked in `P-0015`. The pure lottery stays in the model
   as `uniform`.
4. **Standard procedure** (A4): $N = 50$, mutation SD 0.1, $U(0, 1)$
   founders, `random_cells` refill as the provisional standard.
   - It is binding as `ADR-0008`, with its grounds in `CONT9`.
   - It departs from the protocol of `paper_darwinian_v1` ($N = 20$, SD 0.02
     and 0.05, no refill).
5. **Manuscripts.** `drafts/paper_darwinian_v1` is the main storyline.
   `drafts/article_latex_files/` is legacy and may be deleted after about
   ten days. Its figure scripts stay, because live scripts import their
   helpers.
6. **One folder** (A5).
   - `scripts/darwinian_curiosity/` is deleted; commit `499a930` holds it,
     and `scripts/evolution/legacy_darwinian.py` loads it for the checks.
   - `scripts/evolution/README.md` maps Jakob's fitness names to
     `SelectionModel`.

**Flagged for Jakob (`ADR-0004`):**
- the deletion of his folder;
- junior noise leaving the paradigm;
- his extensions parked as `P-0015`;
- the standard procedure replacing his paper's protocol;
- `paper_darwinian_v1` needing a rerun or historical labels (`P-0015`,
  "What depends on the rulings").

---

## Module B — Dyadic Collaborator Utility & Network Layer ($U_{ij}$, Tier `M2`)

*Governs collaborator scoring, mutual link formation/dissolution, and partner
movement pull (`sciencemodels/metrics.py:119-247`, `agents.py:120-140, 208-226`).*

### Current Live Specification

For proposer $i$ evaluating candidate $j \ne i$:
$$U_{ij} \;=\; (1 - \lambda)\,\tilde{S}_j \;+\; \lambda\,\sqrt{\tilde{C}_{ij}\,\tilde{M}_j}, \qquad U_{ii} = 0,$$
where $\tilde{S}_j$ is min-max normalized status (`dyadic_visibility_stock`,
default `prestige_visibility`), $\tilde{C}_{ij}$ is closeness (`"grid"`
$1 - d_{\text{torus}}/n$ or `"profile_overlap"` cosine similarity), and
$\tilde{M}_j$ is min-max normalized `current_local_merit`. Declared links
multiply candidate tile merit by $1 + \mu_{\text{pull}}\,\pi_i(t)$ with
$\pi_i(t) = \frac{1}{|L_i|}\sum_{j \in L_i} \frac{1}{d_{\text{torus}}(t, \text{pos}_j) + 1}$.

### Decisions Needed for Module B

| ID | Decision Item | Recommended Default | Alternatives / Notes |
| :--- | :--- | :--- | :--- |
| **B1** | **Functional form of $U_{ij}$** | **Retain** $(1-\lambda)\tilde{S}_j + \lambda\sqrt{\tilde{C}_{ij}\tilde{M}_j}$ as canonical for Tier `M2` | Min-max normalization maps the lowest candidate to $0.0$; a pure Cobb–Douglas $\tilde{S}_j^{1-\lambda}(\tilde{C}_{ij}\tilde{M}_j)^{\lambda/2}$ would zero out any candidate who is worst on *either* status or merit. Keeping the linear-plus-geometric form avoids $0^\lambda$ collapse and preserves Tier `M2` archives; a Cobb–Douglas variant with ratio normalization can be parked as a `UE` if desired. |
| **B2** | **Status stock $\tilde{S}_j$ & parameter naming** | Rename `dyadic_visibility_stock` $\to$ `dyadic_status_stock` (keep legacy alias); choose canonical default from `ADR-0006`'s $2 \times 2$ matrix (`prestige_visibility_vanishing` or normalized `prestige_visibility`) | Fixes the naming confusion where a prestige stock was labeled "visibility_stock", and aligns Tier `M2` with the scale-normalized `ADR-0006` Module 2 stocks. |
| **B3** | **1-step lag on `current_local_merit`** | **Fix the ordering** in `end_loop_update()` (refresh `current_local_merit` *before* `dyadic_step()` runs) — OR explicitly canonize the 1-step lag alongside `model.links` | Currently `dyadic_step()` (`model.py:697`) runs before `current_local_merit` refreshes (`model.py:726`), giving step-$t$ newborns `0.0` local merit even if spawned on a rich peak. Fixing the ordering makes `M2` cleaner for Paper 2, at the cost of re-anchoring `M2` smoke checks; canonizing the lag preserves bit-identity. |
| **B4** | **Reconcile spatial closeness transforms** | Formally document and keep distinct: (i) globalized-centroid $V_{a,t}$ (`ADR-0006`), (ii) linear `"grid"` closeness $1 - d/n$ (bounded $[0,1]$ for $U_{ij}$), and (iii) inverse-distance partner pull $1/(d+1)$ (`agents.py:137`) | Prevents reviewers from mistaking intentional domain-matched scalings for accidental inconsistency. Option: test replacing $1 - d/n$ with $1/(d+1)$ inside `"grid"` closeness for consistency with `partner_proximity`. |
| **B5** | **Link dissolution & `P-0010` bridge** | Canonize current mutual-bar rule ($U_{ij} \ge \bar{u}_i \land U_{ji} \ge \bar{u}_j$; dissolve on strict `<`) as Tier `M2` baseline, explicitly linking post-project hazard dissolution to `P-0010` | Clean separation between baseline `M2` (`ADR-0007`) and dynamic project-lifecycle extensions (`P-0010`). |

---

## Module C — External Evaluation Benchmarks ($M_{\text{local}}, M^*$, Alignment & Flow Reporters)

*Governs the reward-independent external goal $G$ and diagnostic yardsticks
used to evaluate the simulated scientific community (`sciencemodels/metrics.py`).*

### Decisions Needed for Module C

| ID | Decision Item | Recommended Default | Alternatives / Notes |
| :--- | :--- | :--- | :--- |
| **C1** | **Global planner benchmark $M^*$ (`ideal_Merit`) & `ideal_merit_cum`** | Canonize sorted-to-sorted 1-step greedy planner shortfall ($\ell_k = a_{(k)} - g_{(k)} \le 0$, averaged per occupied tile, evaluated against `previous_knowledge` strictly **before** Phase 5 births so step-$t$ newborns stay `NaN` per `BUG-0006`) | Tighten manuscript prose (`paper_darwinian_v1.md:183-185`) so $M^*$ is always described accurately as the sorted-to-sorted harvest shortfall ($\le 0$), never loosely as "planner harvest on worked tiles." |
| **C2** | **Local-consensus benchmark $M_{\text{local}}$ & relational wedge $\Delta r$** | Canonize 5-tile post-harvest von Neumann mean $M_{\text{local}}(p)$ and relational wedge $\Delta r(P) = \text{Corr}(P, M_{\text{local}}) - \text{Corr}(P, M^*)$ | Clearly separates *global epistemic optimality* ($M^*$) from *local neighborhood richness* ($M_{\text{local}}$). |
| **C3** | **Canonical stock-vs.-flow alignment reporting set** | Require every standard experiment report to pair: (1) lifetime alignment $\text{Corr}(P^{\text{obj},\text{cum}}, M^*)$, (2) tenure-deconfounded active alignment $\text{Corr}(P^{\text{obj},\text{van}}, M^*)$, (3) cumulative-vs.-cumulative $\text{Corr}(P^{\text{obj},\text{cum}}, \sum M^*)$, and (4) perceived-stock alignment $\text{Corr}(P^{\text{perc},\text{van}}, M^*)$ | Eliminates ambiguity over whether misalignment reflects spatial herding or pure tenure confounding under `M1`, and exercises the full `ADR-0006` $2 \times 2$ prestige matrix. |
| **C4** | **Macro epistemic goal $G$ under depletable vs. refill landscapes (`ADR-0005`)** | Standardize `cumulative_harvest_flow` ($\sum \Delta k$) and windowed late-horizon flow rate as mandatory macro $G$ metrics alongside `percentage_knowledge_harvested` (depletable baseline only) and `explored_percentage` | Directly enforces `ADR-0005`'s measurement rule so depletable and stock-conserving refill experiments share one unified output schema. |
| **C5** | **Spatial & behavioral standard reporters** | Promote `UE-0006`'s spatial/behavioral diagnostic trio — **collapse index** (max single-tile share), **effective occupied tiles** $N_{\text{occ}}$, and **step-level move rate** — into core `datacollector` / `metrics.py` (guarded so legacy smoke digests stay intact or cleanly re-anchored) | `UE-0006` showed these three diagnostics cleanly separate herding collapse, multi-cluster splitting, and boundary freezing across mechanisms. |

---

## Companion Deliverables & Implementation Sequence

If adopted, `P-0013` executes in **four clean steps**:

1. **Co-Admiral Rulings:** Walk through items **A1–A5**, **B1–B5**, and **C1–C5** (marking any deferred variants as `UE` or `IE` records rather than leaving TBD placeholders).
2. **Draft & Accept `ADR-0007`:** Write `AdmiralsLog/decisions/accepted/ADR-0007-downstream-constructs.md` cleanly complementing `ADR-0006`.
3. **Companion TikZ Plate (3rd plate of the suite):** Author and compile `drafts/figures/selection_dyadic_eval_hierarchy.tex` (`.pdf`), matching `perceived_merit_hierarchy.pdf` and `reward_prestige_hierarchy.pdf` to complete the visual architecture of `sciencemodels` (plus updating `step_anatomy.tex` if B3 changes Phase 6/8 ordering).
4. **Helper Alignment Pass:** Implement the accepted `ADR-0007` code/reporting changes with plain-assert unit tests (`ADR-0002`), re-anchor `docs/merit_and_reward_constructs.md`, and run `scripts/cdf_reanchor/reanchor_cdf_refs.py`.
