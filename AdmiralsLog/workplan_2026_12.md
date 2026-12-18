---
title: "Workplan (December 2026): Closing ADR-0007, Reconciling ADR-0008, Updated Key Figures 2.0 (CONT10), and Next Research Tracks"
author: "Jakob Kapeller & Antigravity"
date: "2026-12-14"
version: 2.3
tags: [workplan, adr-0006, adr-0007, adr-0008, p-0014, p-0015, p-0016, cont9, cont10, ie-0012, paul-todos, sciencemodels]
project: "sciencemodels"
---

**Version 2.3** (18 December 2026 — notes the core port of `ADR-0010`; v2.2 of the same day added the reminder for co-Admiral Jakob on `ADR-0010`; v2.1 of 14 December aligned post-rebase with `ADR-0008`, `CONT9`, `P-0015`; supersedes `AdmiralsLog/archive/workplan_2026_11.md`)

This workplan consolidates the project state after accepting `ADR-0004`–`ADR-0006` and `ADR-0008`, adopting `P-0014`, anchoring Modules A (`§A.1`–`§A.2`), B (`B2`–`B3`), and C (`C1`–`C5`) of `ADR-0007`, completing both `CONT9` (Paul's refill screen) and the 10,612-run **Updated Key Figures 2.0 (`CONT10`)** recalculation across $N = 20$ vs. $N = 50$ and `off` vs. `random_cells`, and filing `P-0015`, `P-0016`, and `IE-0010`–`IE-0012`.

---

# 1. Completed Foundations Since November 2026

- **Binding Architecture (`decisions/accepted/`):**
  - `ADR-0004`: Two-Admirals co-command (Jakob Kapeller & Paul Banse).
  - `ADR-0005`: Five canonical stock-conserving refill modes (`off`, `random_cells`, `gaussian_neighbour`, `periodic_peak`, `potential_landscape`).
  - `ADR-0006`: Canonical core constructs — Module 1 (two-stage Cobb–Douglas $M^P_{a,t}$, globalized-centroid $V_{a,t}, \Pi_{a,t}$, Cobb–Douglas $T_{a,t} = V^{1-\delta}\Pi^\delta$) and Module 2 (harvested extraction $\Delta k = h M^I$, normalized peer-filtered flow $r^{\text{perc}}$, symmetric $2 \times 2$ prestige matrix $P^{(m,\gamma)}$) — implemented in `sciencemodels/` (`a326a97`, `e0970b2`) and visualized in `drafts/figures/{step_anatomy,perceived_merit_hierarchy,reward_prestige_hierarchy}.pdf`.
  - `ADR-0008`: Standard simulation procedure for the evolutionary selection line (Paul, 2026-12-14, `b4656d0`): fused `scripts/evolution/SelectionModel`, $N = 50$ (`g = 0.625`), `random_cells`, $\sigma_c = 0.10$, $U(0, 1)$ founders, junior noise removed; backed by `CONT9` refill screen and `P-0015` parked extensions.
- **Anchored Downstream Layer (`ADR-0007` in development + `P-0014` adopted):**
  - Module A `§A.1` (`entry_prestige_stock = "prestige_vanishing"`), `§A.2` (unified Flow-First Cobb–Douglas recognition/fitness operator at $\gamma = 0.933$, open exponent default = Peer View vs. Social Planner $\theta = 1 - \omega$), and adopted `P-0014` (Phase-2 synchronous exact cohort means $\bar{v}(t), \bar{V}(t)$).
  - Module B `B2` (active peer-view `prestige_visibility_vanishing` for `M2`) & `B3` (pre-dyadic `current_local_merit` refresh).
  - Module C `C1`–`C5` (symmetric 4-stock reporters, `docs/conceptual_degrees_of_freedom.md` sync, standardized `cumulative_harvest_flow` / `harvest_success = total_harvest / initial_mass`, and `UE-0006` spatial diagnostics).
- **Updated Key Figures 2.0 (`CONT10`):** 10,612 isolated runs (`5,306` at $N = 20$ + `5,306` at $N = 50$, `0` failures, `random_cells` stock error $\le 6.88 \times 10^{-15}$) recalculating Paper 1 (Figs. 1, 1b, 2–6, 18) and Paper 2 Sec. 4 (Figs. 3–5), compiled as `AdmiralsLog/contributions/CONT10-updated-key-figures-v2.{md,pdf}` with paired $N = 20$ / $N = 50$ plates for every figure.
- **Record Hygiene (2026-12-14):** All 7 logged bugs (`BUG-0001`–`BUG-0007`) resolved; `IE-0003` & `IE-0008` moved to `ideas/embraced/`; `UE-0004` moved to `unexplored/beneficial/`; superseded `workplan_2026_11.{md,pdf}` archived.

---

# 2. Next To-Dos for Co-Admiral Paul

Items queued specifically for co-Admiral Paul's review and joint rulings (`ADR-0004`):

1. **Close `ADR-0007` (`AdmiralsLog/decisions/ADR-0007-downstream-constructs.md`) — Two Remaining Open Points:**
   - **`§A.3` (Reconciliation with `ADR-0008` & `P-0015`):** Reconcile Paul's accepted `ADR-0008` defaults (`SelectionModel`, $N = 50$, `random_cells`, $\sigma_c = 0.10$, $U(0, 1)$ founders, `entry_prestige_stock`) and the parked extensions in `P-0015-evolution-extensions.md` with `ADR-0007` `§A.1` (`prestige_vanishing`) and `§A.2` (unified Flow-First operator).
   - **Module B `B4` (Spatial Closeness Transforms):** Decide whether to retain and explicitly document the three distinct spatial closeness transforms across layers (globalized-centroid $V_{a,t}$, pairwise partner pull $1/(d+1)$, and linear `"grid"` closeness $1 - d/n$) or unify any of them before closing `ADR-0007`.
   - **Final Sign-Off:** Confirm the anchored modules (`§A.1`–`§A.2` + `P-0014`, `B2`–`B3`, `C1`–`C5`) so `ADR-0007` can move to `decisions/accepted/` and trigger the single coordinated implementation pass in `sciencemodels/`.
2. **Review Updated Key Figures 2.0 (`AdmiralsLog/contributions/CONT10-updated-key-figures-v2.pdf`):**
   - Compare $N = 20$ vs. $N = 50$ and `off` vs. `random_cells` across all 11 recalculated figures — in particular:
     - **`P2_Fig3` (`peer_default` vs. $\omega = 1$):** At $N = 20$, `peer_default` stays nearly flat (`0.496` `mgstd5 off`), whereas at $N = 50$ it clearly drifts downward to `0.316 ± 0.200` (`43%` sub-cliff, below fixed $\omega = 0.5$ `0.371`) once $\bar{c}(t)$ crosses below $1 - \omega^*$, while $\omega = 1$ collapses cleanly to `0.108–0.139` (`-25%` `random_cells` harvest).
     - **`P2_Fig4` & `P2_Fig5`:** At $N = 50$, all decay speeds $\gamma \in \{0, 0.5, 0.933\}$ collapse tightly to `0.10–0.15`, $\omega^*$ forms a crisp monotonic curve (`0.37 / 0.40` `off`, `0.47 / 0.51` `random_cells`), and the relative paradigm-shock latency penalty of $\omega = 1$ widens to `3.4×–7.3×` (fully rescued by `f_lot = 1`).
   - Note how `CONT10` independently reinforces `ADR-0008`'s $N = 50$ baseline and provides the first post-`ADR-0006` / post-`ADR-0007` check across `random_cells` flagged in `ADR-0008` Consequences.
3. **Weigh In on `P-0016` ("Making $\delta$ Matter"):**
   - Review `AdmiralsLog/proposals/P-0016-making-delta-matter.md` (`Corr(V, Pi) = 0.996–0.999` diagnosis of Figure 1b's verticality) and decide whether to:
     - keep linear centroid $\delta$-invariance as a clean robustness finding (**Option A**), or
     - run the proposed 2D Figure 1b comparison plate testing convex superstar weights (**Option B**), pairwise local gravity `UE-0007` (**Option C**, `+12%–35%` harvest shift at $\xi = 0.8$), and/or cumulative-elder spatial wedges (**Option D**).
4. **Look Into the New Ideas (`IE-0010`, `IE-0011`, `IE-0012`):**
   - **`IE-0012` (Stochastic Harvest & Publication Gate):** Random / lumpy harvest extraction + explicit peer-review / file-drawer gate where harvest only becomes visible and credited if publication succeeds (including editorial visibility/status bias and natural generation of prestige skew feeding `P-0016`).
   - **`IE-0010` (Team Synergy & Collaborative Credit)** and **`IE-0011` (Matthew-Effect Prestige-Skewed Credit):** Decide whether either should stay parked for follow-up papers or be scoped into a future proposal.
5. **Article Storyline & Joint Extension Rulings (`P-0001`, `P-0012`, `P-0015`, `CONT8`, `UE-0005`):**
   - Jointly rule on `P-0015` extensions (`E1`–`E9`: port / historical / drop) and align Paper 1 (`drafts/paper_sketch_v1.md`) with Paper 2 (`CONT8`, `drafts/paper_darwinian_v1.md`), incorporating the `CONT10` figures once `ADR-0007` closes.

---

# 2b. Reminder for Co-Admiral Jakob (added 2026-12-18, Paul's session)

1. **Recheck the z-scored credit (`ADR-0010`, accepted provisionally on 2026-12-18).** You approved the z-scoring (as Paul reported), so this is a recheck, not a pending ruling. The points to look at are in `AdmiralsLog/decisions/accepted/ADR-0010-zscored-credit-inputs.md`, "For the recheck":
   - pure z-scores change both the balance between output and visibility and the strength of selection; equal-range z-scores would change only the balance;
   - the neutral judge ($c^* = 0.51 \to 0.66$) and the planner's tipping point ($\omega^* = 0.52$–$0.55 \to 0.37$–$0.39$);
   - the zero convention;
   - the port to `sciencemodels/` (*done 2026-12-18, v2.3*): `MyModel(credit_inputs="logz1")` is the core default; the earlier per-agent credit stays available as `credit_inputs="adr0006"`, bit for bit.

   The figures under `ADR-0010` are `CONT13` (all eleven `CONT11` figures); the side-by-side with the earlier credit is `CONT12`. `ADR-0007` §A.2 carries a dated pointer to `ADR-0010`.
2. **`P-0016` recomputed** under the current `M1` (`ADR-0009`), the z-scored credit, $N = 50$ and `random_cells`: see `P-0016` §4 before ruling on Options A–D.

---

# 3. Ordered Post-`ADR-0007` Implementation & Research Queue

1. **Core Implementation Pass (`sciencemodels/` + `tests/`):** Immediately upon `ADR-0007` acceptance:
   - Implement `ADR-0007` Modules A (`§A.1`–`§A.2` + `P-0014` Phase-2 exact cohort means), B (`B2`–`B3`), and C (`C1`–`C5`) in `sciencemodels/agents.py`, `sciencemodels/model.py`, and `sciencemodels/metrics.py`.
   - Remove the temporary `VIS_KEYS` exclusion in `tests/test_smoke.py:281-294`, refresh smoke anchors, and verify `scripts/typology/typology_layers.py::source_canary()` (`BUG-0007`).
   - Sync `docs/conceptual_degrees_of_freedom.md` and `docs/merit_and_reward_constructs.md` code anchors in one pass; build the 3rd companion TikZ plate `drafts/figures/selection_dyadic_eval_hierarchy.tex`.
   - Move `ADR-0007` to `decisions/accepted/` and move `P-0013` and `P-0014` to `proposals/executed/`.
   - *Note (v2.3, 2026-12-18, Paul's session):* one piece of this pass is in the core since the `ADR-0010` port: the Phase-2 crediting of the perceived stocks `prestige_visibility(_vanishing)` with contemporaneous cohort inputs (`credit_inputs="logz1"`, or `"lvl"` for the `§A.2` ratios). The rest of the pass (the `§A.1` entry default, the fitness stock and evaluator modes, `B2`–`B3`, `C1`–`C5`) is still open.
2. **Optional `P-0016` Prototype Plate:** If co-Admirals want visual comparison of Options A–D on Figure 1b before ruling on $\delta$, run the compact 10-seed 2D prototype sweep (`off` + `random_cells`).
3. **Optional `IE-0012` Exploratory Probe:** If stochastic harvest + publication gate looks promising for either paper (e.g., generating realistic prestige inequality or modeling editorial visibility bias), scope a dedicated proposal (`P-0017`).
4. **Companion Research Tracks (Lower Priority / Parallel):**
   - `P-0008` (Path D v2: stock-level epistemic destruction & normalized superstar counterforce, `typology_v2`).
   - `P-0010` (Path B v3: post-project link dissolution hazard & shift-based Gate 2 evaluation).
   - `UE-0001`–`UE-0003`, `UE-0005`–`UE-0008` (parked strategic explorations; `UE-0006` & `UE-0007` held open pending `P-0016`).

---

# 4. Live Governance & Repository Checklist

| Area | Open / Active Records | Notes |
| :--- | :--- | :--- |
| **Proposed ADRs** | `ADR-0007` (`in development`) | Only `§A.3` (reconciliation with `ADR-0008` & `P-0015`) & `B4` remain open |
| **Open Proposals** | `P-0001`, `P-0008`, `P-0010`, `P-0012`, `P-0013`, `P-0014` (adopted, pending core), `P-0015`, `P-0016` | `P-0013` & `P-0014` move to `executed/` after core `ADR-0007` pass |
| **Active Ideas** | `IE-0005`, `IE-0006`, `IE-0010`, `IE-0011`, `IE-0012` | `IE-0003` & `IE-0008` moved to `embraced/` (2026-12-14) |
| **Active Unexplored** | `UE-0001`, `UE-0002`, `UE-0003`, `UE-0005`, `UE-0006`, `UE-0007`, `UE-0008` | `UE-0004` moved to `beneficial/` (2026-12-14) |
| **Repo & Env Gaps** | Branch/PR merge policy (`jokoexplore` $\to$ `main`, owner-pushed only); exact `joblib`/`pandas` pins in `requirements.txt` | Per `IDEA.md` |

---

# Revision Log

- **Version 2.3** (18 December 2026, Paul's session) — §2b item 1 and §3 item 1 note the port of `ADR-0010` to `sciencemodels/` (eighth log entry of 2026-12-18). Nothing else changed.
- **Version 2.2** (18 December 2026, Paul's session) — Added §2b, the reminder for co-Admiral Jakob to recheck the z-scored credit of `ADR-0010` (accepted provisionally with his approval) and to read `P-0016` §4 (recomputed). Nothing else changed.
- **Version 2.1** (14 December 2026) — Post-rebase alignment: renumbered Jakob's Updated Key Figures 2.0 `CONT9 -> CONT10` and Making $\delta$ Matter `P-0015 -> P-0016`, incorporated Paul's upstream `ADR-0008`, `CONT9`, and `P-0015`, and synced all register counters (`ADR-0009, CONT11, P-0017`).
- **Version 2.0** (14 December 2026) — Supersedes `AdmiralsLog/archive/workplan_2026_11.md` (v1.2). Incorporates accepted `ADR-0004`–`ADR-0006`, adopted `P-0014`, anchored `ADR-0007` Modules A–C, `CONT10` (10,612-run $N = 20$ vs. $N = 50$ recalculation), `P-0016` ("Making $\delta$ matter"), `IE-0010`–`IE-0012`, record moves (`IE-0003`, `IE-0008`, `UE-0004`), and a dedicated **Next To-Dos for Co-Admiral Paul** section.
