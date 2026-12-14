---
title: "P-0014 - Synchronize reference flow (k_bar / v_bar) to eliminate the 1-agent lag and structural-vs-equal_split rift"
author: "Jakob Kapeller (request), Agent (proposal)"
date: "2026-12-14"
tags: [proposal, operative, reference-flow, equal-split, timing, prestige-visibility, adr-0006]
project: "sciencemodels"
status: adopted
---

- **Status:** adopted (ruled 2026-12-14: Phase-2 exact contemporaneous means for both $\bar{v}(t)$ and $\bar{V}(t)$, unifying Option 2 with `ADR-0007` §A.2)
- **Class:** operative
- **Date:** 2026-12-14
- **Spark:** Post-commit audit of `ADR-0006` Module 2 (`a326a97` / `e0970b2`, 2026-12-14), which surfaced a timing rift in `perceived_recognition_flow()` caused by `avg_current_agent_knowledge` ($\bar{k}$) mutating mid-step with a 1-agent lag — forcing `tests/test_smoke.py:281-294` to exclude `prestige_visibility` reporters from the Path B off-mode bit-identity check.
- **Outcome target:** Eliminate both (a) the 1-agent intra-step lag in `avg_current_agent_knowledge` and (b) the timing divergence between `credit_sharing="structural"` and `credit_sharing="equal_split"`, while also supplying an exact step-1-valid cohort mean $\bar{V}(t)$ for `ADR-0007` §A.2's mean-normalized visibility $\tilde{V}_a(t)$.
- **Ruling:** Adopted 2026-12-14 (Jakob Kapeller): **Phase-2 synchronous exact contemporaneous means (Option 2 extended to $\bar{v}(t)$ and $\bar{V}(t)$)**. During Phase 1, each agent moves, stores post-move visibility $V_{a,\text{pos}_a}(t)$, harvests $v_a(t) = h \cdot M^I_{\text{pos}_a}$, and updates objective stocks (`prestige`, `prestige_vanishing`, keeping intra-step `prestige_vanishing` peer weighting intact). At the start of Phase 2 (after `equal_split` pooling if active, and before planner evaluation and demographic births), compute exact contemporaneous cohort means $\bar{v}(t) = \frac{1}{N}\sum_{b\in S} v_b(t)$ and $\bar{V}(t) = \frac{1}{N}\sum_{b\in S} V_{b,\text{pos}_b}(t)$ and credit all perceived / unified recognition stocks using $\tilde{v}_a(t) = v_a(t)/\bar{v}(t)$ and $\tilde{V}_a(t) = V_{a,\text{pos}_a}(t)/\bar{V}(t)$ (exact unit mean `1.0` from step 1 onward, zero shuffle bias, zero `equal_split` rift, zero $1-h$ offset).
- **Related:** `AdmiralsLog/decisions/accepted/ADR-0006-main-construct-definitions.md` (Module 2 §2.3), `AdmiralsLog/decisions/ADR-0007-downstream-constructs.md` (§A.2), `AdmiralsLog/proposals/P-0013-adr0007-downstream-constructs.md`, `sciencemodels/agents.py:113-140, 408-427`, `sciencemodels/model.py:466-498, 650-735`, `tests/test_smoke.py:281-294`
- **Spawned:** `AdmiralsLog/decisions/ADR-0007-downstream-constructs.md` (§A.2 synchronization rule)

---

## Problem Statement (Exact Code Anatomy)

Under `ADR-0006` Module 2, `Scientist.perceived_recognition_flow(value)`
(`sciencemodels/agents.py:127-132`) normalizes harvest flow by the population
reference flow:
$$\bar{v}(t) \;=\; h \cdot \bar{k} \;=\; \texttt{model.harvest} \cdot \texttt{model.avg\_current\_agent\_knowledge}.$$

Two pre-existing timing quirks in `MyModel.farm()` and `Scientist.step()` now
interact with $\bar{v}(t)$:

1. **1-agent intra-step lag (`model.py:497` vs. `agents.py:412`):**
   `MyModel.farm(pos, agent)` calls `self.update_knowledge()` at line 497
   *before* `Scientist.step()` updates `self.last_tile_knowledge = k_after` at
   line 412. Consequently, $\bar{k}$ always lags the focal agent's own harvest
   by one turn (and after the last agent in step $t$ finishes, `update_knowledge()`
   is not called again until agent 1 of step $t+1$ farms).
2. **Structural-vs.-`equal_split` timing rift (`agents.py:415-427` vs. `model.py:705-708`):**
   - Under `credit_sharing = "structural"`, `increase_prestige()` runs
     **mid-step in Phase 1** for each agent sequentially. Agent 1 divides
     $v_1(t)$ by a mostly step-$(t-1)$ $\bar{k}$, whereas Agent $N$ divides
     $v_N(t)$ by a mostly step-$t$ (more depleted) $\bar{k}$ — introducing an
     unintended shuffle-order drift into $r^{\text{perc}}_a(t)$.
   - Under `credit_sharing = "equal_split"`, `increase_prestige()` is buffered
     to **Phase 2** (`_redistribute_equal_split()`), so every agent divides by
     the *end-of-step* $\bar{k}$. Because Phase-1 $\bar{k}$ and Phase-2
     $\bar{k}$ differ, `credit_sharing="equal_split"` with `dyadic_mode="off"`
     no longer reproduces `"structural"` on `prestige_visibility` reporters
     (`tests/test_smoke.py:281-294`).
3. **Post-harvest vs. pre-harvest factor ($1 - h$):**
   `last_tile_knowledge` stores post-harvest knowledge $(1 - h)k_{\text{before}}$,
   so $h \cdot \bar{k}$ systematically understates the cohort's actual mean
   harvest $h \cdot \bar{k}_{\text{before}}$ by a constant $2\%$ factor ($1-h = 0.98$).

---

## Proposed Options

### Option 1 (Recommended for Minimalism & Symmetry) — Step-Boundary Snapshot $\bar{k}$ (Matching $\bar{d}_{\text{global}}$)

Freeze `avg_current_agent_knowledge` ($\bar{k}$) as a **step-boundary cohort
snapshot**, updated **once per step** in `end_loop_update()` (Phase 8, right
alongside `agent_avg_distance` $\bar{d}_{\text{global}}$ at `model.py:725`,
and initialized at `__init__` from founders' initial tiles), removing the
mid-step `self.update_knowledge()` call from `farm()` (`model.py:497`).

- **Exact guarantees:**
  1. **Zero structural-vs.-`equal_split` rift:** Every agent in step $t$ —
     whether credited in Phase 1 (`"structural"`) or Phase 2 (`"equal_split"`)
     — divides $v_a(t)$ by the **exact same** step-$(t-1)$ reference flow
     $\bar{v}(t) = h\,\bar{k}(t - 1)$. Full off-mode bit-identity returns
     across **all** columns in `tests/test_smoke.py` (the `VIS_KEYS` exclusion
     can be deleted!).
  2. **Zero intra-step shuffle bias in $r^{\text{perc}}_a(t)$:** Agent 1 and
     Agent $N$ share the identical reference scale $\bar{v}(t)$.
  3. **Architectural symmetry:** Both global normalizers ($\bar{k}$ and
     $\bar{d}_{\text{global}}$) now follow the exact same Phase-8 snapshot
     lifecycle (`step_anatomy.pdf`).
  4. **Zero movement or objective-prestige change:** $\bar{k}$ cancels out of
     Cobb–Douglas movement $M^P_{a,t}$, and objective `prestige` /
     `prestige_vanishing` never read $\bar{k}$ — so objective stocks and
     movement trajectories stay **100% bit-identical** to all pinned anchors.
  5. **Minor performance win:** Removes $N$ redundant `np.mean` calls per step.

### Option 2 (Mathematically Pure Contemporaneous Normalization) — Exact Step-$t$ Mean Harvest Flow $\bar{v}(t)$

Record each agent's step-$t$ harvest $v_a(t)$ during Phase 1, then compute the
exact contemporaneous cohort mean harvest flow at the start of Phase 2:
$$\bar{v}(t) \;=\; \frac{1}{N} \sum_{b \in S} v_b(t),$$
and credit `prestige_visibility` and `prestige_visibility_vanishing` in Phase 2
using $\tilde{v}_a(t) = v_a(t) / \bar{v}(t)$ (while objective `prestige` and
`prestige_vanishing` still update immediately in Phase 1 so `prestige_vanishing`
intra-step peer weighting stays bit-identical, OR update all four stocks
synchronously if Phase-2 objective accrual is preferred).

- **Advantages over Option 1:**
  - Eliminates both the 1-step lag *and* the $2\%$ $(1 - h)$ post-harvest
    offset: $\frac{1}{N}\sum_{a \in S} \tilde{v}_a(t) = 1.0$ **identically** on
    every step $t$.
- **Trade-off vs. Option 1:**
  - Slightly larger refactor (splits Phase-1 objective accrual from Phase-2
    perceived accrual, or changes `increase_prestige` signature/timing),
    whereas Option 1 is a **3-line change** in `model.py` that keeps
    `increase_prestige()` completely unified.

---

## Comparison Matrix

| Criterion | Option 1 (Phase-8 Snapshot $\bar{k}$) | Option 2 (Phase-2 Exact $\bar{v}(t)$) |
| :--- | :---: | :---: |
| Eliminates 1-agent lag in $\bar{k}$ | Yes | Yes |
| Restores exact `equal_split` off-mode bit-identity | Yes | Yes |
| Eliminates shuffle-order drift in $\bar{v}(t)$ | Yes | Yes |
| Keeps `increase_prestige()` unified in one place | **Yes (3-line change)** | Splits obj vs. perc (or defers all 4) |
| Removes $2\%$ $(1-h)$ pre/post-harvest factor | No (constant 0.98) | **Yes ($\overline{\tilde{v}} \equiv 1.0$)** |
| Preserves objective stocks & movement bit-identically | **Yes (100%)** | Yes (if objective stays Phase 1) |

## Recommendation

Adopt **Option 1** as the clean, minimal operative fix (it mirrors
`agent_avg_distance` cleanly, touches only `model.py` + smoke digest refresh,
and keeps `increase_prestige()` unified). If exact unit-mean $\overline{\tilde{v}} \equiv 1.0$
is preferred for manuscript equations, adopt **Option 2** instead and document
the Phase-2 perceived-credit timing in `step_anatomy.tex`.
