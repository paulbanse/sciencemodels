---
title: "Merit, Perception, Reward, and Fitness Constructs in sciencemodels: Complete Code Audit and Causal Analysis"
version: 1.3
date: 2026-12-14
tags: [sciencemodels, merit, reward, visibility, prestige, fitness, causal-grammar, proxy-failure, code-audit, adr-0006]
project: sciencemodels
revision-vehicle: strikethrough
revision-renders: "md, pdf, html"
---

**Version 1.3** (December 2026) — accepted `ADR-0006` Modules 1 and 2 implemented and line-anchored: two-stage Cobb--Douglas with globalized-centroid visibility ($M^I, \hat{M}^I, V, \Pi, T, M^P$), harvested-only credit, and the canonical $2 \times 2$ prestige stock matrix (objective/perceived $\times$ cumulative/vanishing) with scale-normalized peer-filtered recognition.
**Version 1.2** (December 2026) — Module 1 alignment pass.
**Version 1.1** (December 2026)
**Version 1.0** (December 2026)
**Addendum 2026-12-18** (Paul's session) — `ADR-0010` note in §3.3: the core's perceived credit now takes log z-scored inputs by default (`credit_inputs="logz1"`); the per-agent formula of §3.3 is the legacy `credit_inputs="adr0006"` path. Line anchors below are those of v1.3.

> **Purpose and Provenance.** This document provides an exhaustive, line-anchored technical and conceptual reference for every construct of **tile knowledge / true intrinsic merit ($M^I_t$)**, **perceived intrinsic merit ($\hat{M}^I_{a,t}$)**, **globalized-centroid visibility ($V_{a,t}, \Pi_{a,t}$)**, **trendiness ($T_{a,t}$)**, **perceived tile merit ($M^P_{a,t}$)**, **harvest credit**, **the canonical $2 \times 2$ prestige stock matrix**, **dyadic collaborator utility**, and **intergenerational reproduction fitness** implemented across the `sciencemodels` codebase and its experiment drivers. Every formula and line reference was verified directly against the live working tree after the `ADR-0006` Module 1/2 code alignment and cross-checked against both live manuscripts: `drafts/paper_darwinian_v1.md` (v1.1, the current `CONT8` Darwinian centerpiece draft) and `drafts/paper_sketch_v1.md` (v3.5, the static-baseline archive). Canonical master construct definitions are in `AdmiralsLog/decisions/accepted/ADR-0006-main-construct-definitions.md` (Modules 1 and 2 accepted; downstream constructs deferred to `ADR-0007`), with functional-form alternatives in `AdmiralsLog/unexplored/UE-0006-perceived-merit-functional-forms.md`. All numerical statements remain **model-internal and not calibrated** (owner ruling, 2026-11-13).

---

# Executive Summary

In models of scientific credit, a single informal word — "merit" or "reward" — often conflates fundamentally distinct quantities: what a scientist *perceives* before moving, what they *extract* when working, what the *community credits* them with, how *visible* they are to peers, who *reproduces* their academic lineage, and how an *external observer* evaluates epistemic efficiency.

The causal power of `sciencemodels` rests on keeping these layers **architecturally separate**. Across the core package (`sciencemodels/agents.py`, `sciencemodels/model.py`, `sciencemodels/metrics.py`) and the driver-side subclasses (`scripts/darwinian_curiosity/`, `scripts/interventions/`, `scripts/typology/`), the model distinguishes:

1. **Five tile-knowledge and merit constructs** (Section 2): standing tile stock $k_{xy}(t)$, noisy ex-ante perceived novelty $\hat{k}_i(p)$, population reference knowledge $\bar{k}$, post-harvest 5-tile neighborhood value $M_{\text{local}}(p)$, and the external, reward-independent greedy-planner shortfall $G = M^*$ (`ideal_Merit`).
2. **Five distinct reward and selection payoff layers** (Section 3): ex-ante Cobb–Douglas movement utility $R_i(p)$, ex-post physical harvest flow and credit pooling $v_i(t)$, the canonical $2 \times 2$ prestige stock matrix updated simultaneously on every harvest ($P^{\text{obj,cum}}$, $P^{\text{obj,van}}$, $P^{\text{perc,cum}}$, $P^{\text{perc,van}}$), Tier `M2` dyadic partner-choice utility $U_{ij}$, and intergenerational supervisor-roulette fitness $W_i$.

Auditing the live code side-by-side with the manuscripts also uncovered **five subtle code-vs-draft discrepancies and mathematical invariances** (Section 4) — most notably that `Scientist.visibility` stored on the agent is **always unweighted headcount proximity** $V^{\text{unw}}_i$ ($d_{\text{own}}$) even when movement uses prestige-weighted proximity $d_{\text{own},P}$, and that both global normalizers ($\bar{k}$ and $\bar{d}_{\text{global}}+1$) cancel algebraically out of every Cobb–Douglas movement decision. Section 5 explains how these exact architectural choices shape the causal mechanism behind static proxy failure, the Darwinian curiosity collapse, the low tipping point ($\beta^* \approx 0.23\text{–}0.39$), and the PhD-lottery policy inversion.

---

# 1. Anatomy of One Simulation Step: Exact Execution Order

Because several constructs depend on snapshots (`previous_knowledge`, `agent_avg_distance`, `current_local_merit`, `model.links`), the exact **within-step timing** is essential for interpreting what each formula actually reads.

Inside `MyModel.step()` (`sciencemodels/model.py:750-756`), each simulation step $t$ executes in the following strict order:

| Phase | Method & Anchor | Operations & State Reads/Writes |
| :--- | :--- | :--- |
| **0. Pre-step hooks** *(subclasses only)* | `DarwinianModel.step` (`run_darwinian_curiosity.py:342-352`), `InterventionsModel.step` (`run_interventions_v1.py:197-200`) | Updates junior perception noise `a.epsilon` (if `epsilon_junior` active); executes sabbatical relocation `_sabbatical_relocate()` for agents on tiles with $k < 0.025$ (if `p_reloc > 0`). |
| **1. Asynchronous agent loop** *(shuffled order)* | `temp.shuffle_do("step")` (`model.py:750-756`) $\to$ `Scientist.step()` (`agents.py:376-436`) | For each scientist $i$ sequentially: **(a)** reads standing knowledge $k_{\text{pos}_i}$ (noise-free) and noisy $k_p(1+\epsilon_i\eta_{i,p})$ on 4 von Neumann neighbors (`agents.py:198-227`); **(b)** computes movement reward $R_i(p)$ via `compute_all_rewards()` using current `agent_avg_distance` (from step $t-1$), current `avg_current_agent_knowledge`, peers' current positions & `prestige_vanishing`, and previous step's `model.links` (`agents.py:322-351`); **(c)** moves if `best_reward - total_current_reward > 0` and stores **unweighted** `self.visibility` (`agents.py:376-407`); **(d)** records `knowledge_before = compute_knowledge(self.pos)` and calls `model.farm(self.pos, self)` (depletes tile $k \leftarrow (1-h)k$, updates `harvest_profile` if `profile_overlap`, calls `update_knowledge()`, `model.py:486-497`); **(e)** increments `self.age += 0.5` (`ADR-0003`) and updates `self.last_tile_knowledge = k_after` (`agents.py:410-412`); **(f)** accrues the harvested flow $v_i(t) = h k_{\text{before}}$ (only `"harvested"`; `"post_tile"` is rejected at construction per `ADR-0006` Module 2.1), either immediately via `increase_prestige(v)` (`"structural"`) or buffered in `_pending_prestige` (`"equal_split"`, `agents.py:413-421`). |
| **2. Equal-split pooling** *(if active)* | `end_loop_update()` $\to$ `_redistribute_equal_split()` (`model.py:655-690, 704-708`) | Pools buffered `_pending_prestige` among linked co-located agents on each tile and calls `increase_prestige(pool)` before planner evaluation and dyadic scoring. Under `ADR-0006` Module 2 this updates all four prestige cells. |
| **3. Smoothed visibility stock** *(v2 subclass only)* | `DarwinianV2Model.end_loop_update()` (`run_v2_smoothed_and_beta.py:135-145`) | Updates $V_{\text{stock},i}(t) = \gamma_v V_{\text{stock},i}(t-1) + \max(V^{\text{unw}}_i(t), 0)$ for all living agents **before** supervisor reproduction runs. |
| **4. External planner evaluation** | `updateIdealMerit()` $\to$ `metrics.update_ideal_merit()` (`model.py:710`, `metrics.py:53-107`) | Evaluates all active agents against `previous_knowledge` (snapshot from end of step $t-1$), assigns `ideal_Merit` and accumulates `ideal_merit_cum`, then overwrites `previous_knowledge = knowledge.copy()`. Runs **before** births/retirements so step-$t$ newborns stay `np.nan` (`BUG-0006`). |
| **5. Demographic reproduction & turnover** | `__generate_new_agents()` (`model.py:572-632, 711`; overridden in `DarwinianModel` / `DarwinianV3Model`) | Draws $\lfloor t g \rfloor - \lfloor (t-1) g \rfloor$ supervisors by roulette $p_i \propto W_i^\alpha$ (or mixed-funding lottery $f_{\text{lot}}$), spawns newcomers on supervisor's tile (or `r_spawn`) with all four prestige stocks `0.0`, `ideal_Merit = np.nan`, `ideal_merit_cum = 0.0`, `current_local_merit = 0`. Retires oldest agent(s) under `fixed_span` (or `tenure >= tau_max` under `age_hazard_*`). |
| **6. Dyadic partner choice** *(Tier `M2` only)* | `metrics.dyadic_step()` (`model.py:712-713`, `metrics.py:201-247`) | Computes $U_{ij}$ from current `dyadic_visibility_stock`, closeness $C_{ij}$, and `current_local_merit` *(note: before Phase 8 refreshes `current_local_merit`!)*; forms and dissolves declared links in `model.links`. |
| **7. Refill / new questions** *(if active)* | `_generate_new_questions()` (`model.py:688-695, 714`) | Refills depleted occupied tiles (legacy `new_questions=True`) or executes subclass refill rule (`ADR-0005` / `InterventionsModel` / `refill_gaussian`). |
| **8. Macro stats, local merit & teams** | `end_loop_update()` (`model.py:715-748`) | Recomputes `explored_percentage`, `agent_avg_distance` ($\bar{d}_{\text{global}}$), `percentage_knowledge_harvested`, refreshes `agent.current_local_merit = local_merit(agent.pos)` for all agents, computes co-location `teams` (`metrics.compute_teams`), collects `datacollector` rows, and updates milestone step goals. |

Two structural consequences jump immediately from this execution table:
- **Asynchronous intra-step interaction:** Because Phase 1 runs agents in shuffled order (`shuffle_do`), an agent who moves early in step $t$ depletes their tile by $2\%$ before a co-located peer farms it later in the same step, and also shifts their own position and `prestige_vanishing` before later movers evaluate distances in the same step.
- **Clean separation of birth and evaluation:** Because Phase 4 (`updateIdealMerit`) runs *before* Phase 5 (`__generate_new_agents`), step-$t$ newborns are not erroneously scored as if they had farmed during step $t$; they retain `ideal_Merit = np.nan` and are excluded by `_finite_pair_vectors()` (`metrics.py:340-353`) until step $t+1$.

---

# 2. Complete Inventory of Tile Knowledge and Perceived Merit Constructs

Every notion of "how valuable or meritorious a tile/position is" in the repository maps to one of **five distinct constructs**.

## 2.1 Standing Tile Knowledge / True Intrinsic Merit: $M^I_t = k_{xy}(t)$

> **Canonical symbol (`ADR-0006`, accepted):** True intrinsic merit $M^I_t$ is defined as the remaining harvestable stock $k_t$ on tile $t$ (`compute_knowledge(t)`). Under multiplicative depletion $k_t \leftarrow (1-h)k_t$, total harvest remaining on tile $t$ equals $\sum_{m=0}^\infty h(1-h)^m k_t = k_t$.

- **Code location:** `grid.properties["knowledge"].data[x, y]` initialized in `MyModel._init_grid()` (`sciencemodels/model.py:68-121`), read via `MyModel.compute_knowledge(pos)` (`model.py:483-485`), mutated by `MyModel.farm(pos, agent)` (`model.py:486-490`).
- **Initialization & normalization:** Raw landscape values $k^{\text{raw}}_{xy}$ are generated on a $20 \times 20$ torus (`sciencemodels/landscapes.py`) — canonical terrains are `mgstd5` (`multipleGaussians`, 2 peaks, $\sigma = 5$), `mg6` / `MultG6` (6 peaks, $\sigma = 5$), `noisypr5` / `Noisy2` (`noisyGaussian`, $U(0,1) + 5 \cdot G(x,y)$), and `randominit` ($U(0,1)$). Two normalization rules exist (`model.py:105-113`):
  - **Canonical (`knowledge_normalization = "share"`):**
    $$k_{xy}(0) \;=\; \frac{k^{\text{raw}}_{xy}}{\sum_{u,v} k^{\text{raw}}_{uv}}, \qquad \text{so} \qquad \sum_{x,y} k_{xy}(0) \;=\; 1.0.$$
    With $400$ tiles, the mean initial tile carries $k_{xy}(0) = 0.0025$.
  - **Legacy (`knowledge_normalization = "minmax"`):**
    $$k_{xy}(0) \;=\; 0.05 + 0.95 \cdot \frac{k^{\text{raw}}_{xy} - k^{\text{raw}}_{\min}}{k^{\text{raw}}_{\max} - k^{\text{raw}}_{\min}} \;\in\; [0.05,\, 1.00].$$
    *(Note: `model.py:121` always sets `self.total_initial_knowledge = np.float64(1.0)` after the normalization loop — exact for `"share"`, though legacy `"minmax"` would not sum to 1.0; all canonical post-Path-0 runs use `"share"`.)*
- **Depletion law:** Each time an agent farms tile $(x, y)$, standing knowledge decays multiplicatively:
  $$k_{xy} \;\leftarrow\; (1 - h)\, k_{xy}, \qquad h = 0.02.$$
  If $m$ agents occupy tile $(x, y)$ during step $t$, each extracts $2\%$ of what remains when their turn arrives, leaving $(1 - h)^m k_{xy}$ at the end of the step.

## 2.2 Ex-Ante Perceived Intrinsic Merit (Perceived Tile Novelty): $\hat{M}^I_{a,t}$ ($\hat{k}_i(p)$)

> **Canonical symbol (`ADR-0006`, accepted):** Perceived intrinsic merit $\hat{M}^I_{a,t}$ maps true intrinsic merit $M^I_t$ through the perception filter: exact ($M^I_t$) when occupied by focal agent $a$, and noisy ($M^I_t(1+\epsilon_a\eta_{a,t})$) on uninhabited neighboring tiles. See `ADR-0006` for the code-alignment note on peer-occupied neighbor tiles and lower clamping ($\hat{M}^I_{a,t} \ge 0$).

- **Code location:** `Scientist.perceived_intrinsic_merit()` (`sciencemodels/agents.py:207-227`) and the candidate loop in `Scientist.step()` (`agents.py:331-345`).
- **Choice set:** The 5-tile von Neumann neighborhood — the agent's current tile $\text{pos}_i$ plus the 4 orthogonal torus neighbors $\mathcal{N}_4(\text{pos}_i)$ (`moore=False, include_center=False`).
- **Formula (asymmetric perception / `stay_bias`):**
  $$\hat{k}_i(p) \;=\; \begin{cases} k_p, & p = \text{pos}_i \quad\text{(current tile: noise-free)}, \\[6pt] k_p \cdot \big(1 + \epsilon_i\,\eta_{i,p}\big), & p \in \mathcal{N}_4(\text{pos}_i), \quad \eta_{i,p} \stackrel{\text{i.i.d.}}{\sim} U(-1, 1). \end{cases}$$
- **Baseline noise level:** $\epsilon_i = 0.1$ (`10%` relative misperception on neighboring tiles), redrawn independently per neighbor per step.
- **Important statistical property (often misunderstood):** Evaluating the current tile noise-free and 4 neighbors with i.i.d. $U(-1,1)$ noise is frequently described informally as a "status-quo bias." In fact, because the agent takes the **maximum** over the 4 noisy draws, the expected maximum of 4 i.i.d. $U(-1,1)$ random variables is:
  $$\mathbb{E}\!\left[\max_{m \in \{1,2,3,4\}} \eta_m\right] \;=\; -1 + 2 \cdot \frac{4}{4+1} \;=\; +0.60.$$
  On locally flat terrain ($k_p \equiv k_{\text{pos}_i}$ and equal visibility), neighbor perception noise therefore gives the best perceived neighbor an **expected $+6\%$ upward bias** ($+0.6\epsilon$ at $\epsilon = 0.1$), producing a mild *pro-exploration kick* rather than inertia! True status-quo inertia comes from the strict inequality `best_reward - total_current_reward > 0` (`agents.py:393`) when $\epsilon = 0$ or $c_i = 0$, or when steep visibility wells pin the current tile well above $+6\%$.
- **Subclass extensions modifying $\epsilon_i$ at this single site:**
  1. **Junior perception noise** (`DarwinianModel.step()`, `scripts/darwinian_curiosity/run_darwinian_curiosity.py:343-349`):
     $$\epsilon_i(t) \;=\; \begin{cases} \epsilon_{\text{junior}} \;(= 0.30), & \text{tenure}_i < 20 \text{ steps (10 yr)}, \\ \epsilon \;(= 0.10), & \text{tenure}_i \ge 20 \text{ steps}. \end{cases}$$
  2. **Typology destruction & counterforce** (`TypologyScientist`, `scripts/typology/typology_layers.py:148-162, 193-196`):
     $$\epsilon_{\text{eff},i}(p) \;=\; \underbrace{\frac{\epsilon}{1 + \kappa\, P_{\text{sup},i}}}_{\text{counterforce (mentor quality)}} \cdot \underbrace{m_p^{\,\gamma}}_{\text{destruction (tile crowding)}},$$
     where $m_p \ge 0$ is the number of agents standing on candidate tile $p$ at evaluation time, and $P_{\text{sup},i}$ is the supervisor's `entry_prestige_stock` at agent $i$'s birth (`None` for founders, for whom $\kappa$ is inert). Two disclosed boundary properties follow from the literal formula when $\gamma = 1$: (i) an empty candidate tile ($m_p = 0$) receives $\epsilon_{\text{eff}} = 0$ (perfect perception); (ii) on heavily crowded tiles ($m_p \gtrsim 11$ at $\epsilon = 0.1$), $1 + \epsilon_{\text{eff}}\eta$ can turn negative, yielding `NaN` when raised to a fractional power $c_i$, which silently fails `total_reward > best_reward` and blocks entry onto the overcrowded tile (the crowded-field annealing effect documented in `output/reports/typology_v1.md`).

## 2.3 Population Reference Tile Knowledge: $\bar{k}$

- **Code location:** `MyModel.avg_current_agent_knowledge` updated by `MyModel.update_knowledge()` (`sciencemodels/model.py:466-468`) from `Scientist.last_tile_knowledge` (`sciencemodels/agents.py:410-413`).
- **Formula:**
  $$\bar{k} \;=\; \frac{1}{|S|} \sum_{a \in S} k^{\text{post}}_{\text{last}(a)},$$
  where $k^{\text{post}}_{\text{last}(a)}$ is the **post-harvest remaining tile knowledge** on the last tile agent $a$ farmed (at initialization, `a.last_tile_knowledge = k_coords(0)`, `model.py:153`).
- **Intra-step timing lag:** In `Scientist.step()` (`agents.py:408-413`), `self.model.farm(self.pos, self)` calls `self.update_knowledge()` (`model.py:497`) *three lines before* `self.last_tile_knowledge` is overwritten with the new post-harvest tile value. Thus $\bar{k}$ lags the focal agent's own update by one agent-step.
- **Algebraic cancellation (key invariance):** Inside `compute_all_rewards()` (`agents.py:302-320`), $\bar{k}$ enters only as $(\hat{k}_i(p)/\bar{k})^{c_i}$. Because $\bar{k}$ is constant across all 5 candidate tiles evaluated by agent $i$ during a single call to `step()`, the positive factor $\bar{k}^{-c_i}$ cancels identically out of every pairwise comparison $R_i(p_1) > R_i(p_2)$. Consequently, **neither $\bar{k}$ nor its 1-agent lag affects movement under Cobb–Douglas** (nor under `use_distance=False` for $c_i > 0$). It would affect movement only under the commented-out additive utility (`agents.py:347-350`), where $\bar{k}$ acts as a scale-matching normalizer between knowledge and visibility.

## 2.4 Local Merit (Neighborhood Value): $M_{\text{local}}(p)$

- **Code location:** `metrics.local_merit(model, pos)` (`sciencemodels/metrics.py:35-50`), delegated via `Scientist.local_merit()` (`agents.py:373-374`), stored on `agent.current_local_merit` at init (`model.py:154`) and end of step (`model.py:740-741`).
- **Formula:** Mean **post-harvest** remaining standing knowledge over the 5-tile von Neumann cross centered on $p$:
  $$M_{\text{local}}(p) \;=\; \frac{1}{5} \left( k_p(t) + \sum_{q \in \mathcal{N}_4(p)} k_q(t) \right).$$
- **Two distinct roles:**
  1. **Reporting (local-consensus yardstick):** Feeds `Corr_prestige_local_merit`, `Corr_prestige_vanishing_local_merit`, and `Corr_prestige_visibility_local_merit` (`model.py:437, 439, 441`). In `paper_sketch_v1.md`, the difference $\Delta r = \mathrm{corr}(P^{\text{obj,cum}}, M_{\text{local}}) - \mathrm{corr}(P^{\text{obj,cum}}, M^*)$ defines the **relational wedge**: how much better prestige tracks local neighborhood value than global epistemic optimality.
  2. **Active dynamics in Tier `M2`:** Enters collaborator utility $U_{ij}$ (`metrics.py:155, 175-176`) as the min-max normalized merit factor $\tilde{M}_j$. *(Timing catch: see Section 4.5 — `dyadic_step` runs on `model.py:712` before `current_local_merit` is refreshed on `model.py:741`, introducing a 1-step lag in `M2`.)*

## 2.5 Ideal Merit (External Planner Benchmark): $G = M^*$ and `ideal_merit_cum`

- **Code location:** `metrics.update_ideal_merit(model)` (`sciencemodels/metrics.py:53-107`), called once per step inside `MyModel.end_loop_update()` (`model.py:710`) before demographic births/retirements.
- **Exact algorithm:** Operates on the **step-start** knowledge grid `temp_knowledge_map = grid.properties["previous_knowledge"].data` (which holds the knowledge state at the end of step $t-1$):
  1. **Actual step-$t$ harvests:** Groups all $N_t = |\texttt{model.agents}|$ active agents by their post-movement tile $\text{pos}_a$. If $r = 0, 1, \dots, m_p - 1$ agents stack on tile $p$, assigns the $r$-th slot the sequential harvest $a_k = h \cdot (1 - h)^r \cdot k^{\text{prev}}_p$. Sorts all $N_t$ actual harvests descending: $a_{(1)} \ge a_{(2)} \ge \dots \ge a_{(N_t)}$.
  2. **1-step greedy planner harvests:** Allocates $N_t$ planner slots sequentially, each time choosing $p^* = \arg\max_p k^{\text{temp}}_p$, recording $g_k = h \cdot k^{\text{temp}}_{p^*}$, and depleting $k^{\text{temp}}_{p^*} \leftarrow (1 - h)\,k^{\text{temp}}_{p^*}$. Sorts descending: $g_{(1)} \ge g_{(2)} \ge \dots \ge g_{(N_t)}$.
  3. **Sorted-to-sorted deficit pairing:** For each rank $k \in \{1, \dots, N_t\}$, computes the non-positive shortfall
     $$\ell_k \;=\; a_{(k)} - g_{(k)} \;\le\; 0,$$
     where $\ell_k = 0$ indicates that rank-$k$ harvest matches the 1-step greedy optimum, and more negative values indicate larger epistemic loss.
  4. **Site-level averaging:** For every occupied tile $p$, averages $\ell_k$ across all agents sitting on $p$:
     $$M^*_i(t) \;\equiv\; \texttt{ideal\_Merit}_i(t) \;=\; \frac{1}{|S_p|} \sum_{a \in S_p} \ell_{\text{rank}(a)} \;\le\; 0,$$
     so co-located agents receive identical `ideal_Merit` (eliminating arbitrary tie-breaking order among co-located agents).
  5. **Career accumulation & snapshot advance:** Accumulates `a.ideal_merit_cum += a.ideal_Merit`, then overwrites `previous_knowledge = knowledge.copy()`.
  6. **Newborn exclusion (`BUG-0006`):** Every newborn is initialized with `self.ideal_Merit = np.nan` (`agents.py:62`) and `a.ideal_merit_cum = 0.0` (`model.py:566, 599`). Because `update_ideal_merit` runs *before* `__generate_new_agents`, step-$t$ newborns remain `NaN` during `datacollector.collect(self)` and are excluded from `correlation_reporter` via `_finite_pair_vectors()` (`metrics.py:340-353`).
- **Role:** Purely an **external, reward-independent evaluation yardstick** ($G = M^*$). No agent movement, prestige accrual, dyadic score, or reproduction weight ever reads `ideal_Merit`.

## 2.6 Summary Comparison of All Merit & Knowledge Constructs

| Construct | Variable | Grid state read | Spatial scope | Noise | Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Standing tile knowledge | `knowledge[x, y]` | Live (mid-step mutating) | 1 tile | None | Physical epistemic stock |
| Perceived tile novelty | $\hat{k}_i(p)$ | Live at agent $i$'s turn | 1 tile (evaluated on 5) | None on center; $\epsilon_i U(-1,1)$ on 4 neighbors | Movement input |
| Population reference knowledge | `avg_current_agent_knowledge` ($\bar{k}$) | Post-harvest (`last_tile_knowledge`, 1-agent lag) | Cohort mean | None | Movement denominator *(cancels out)* & reporter |
| Local merit | `current_local_merit` ($M_{\text{local}}$) | Post-harvest (end-of-step; 1-step lag in `M2`) | 5-tile von Neumann cross | None | Reporting ($\Delta r$) & Tier `M2` partner utility |
| Ideal merit | `ideal_Merit` ($M^*$) | Step-start (`previous_knowledge`) | Global $20\times 20$ planner vs. cohort rank | None | External goal $G$ (reporting only) |

---

# 3. Complete Inventory of Rewards, Credit Stocks, and Selection Payoffs

What is loosely called "the reward" in fact spans **five distinct layers** in the codebase:

## 3.1 Layer A — Ex-Ante Perceived Tile Merit / Movement Reward: $M^P_{a,t}$ ($R_i(p)$)

> **Canonical target specification (`ADR-0006` Module 1, rulings 2026-12-14; diagram in `drafts/figures/perceived_merit_hierarchy.tex`):**
> $$M^P_{a,t} = \big(\tilde{M}^I_{a,t}\big)^{\beta}\cdot \big(T_{a,t}\big)^{1-\beta}, \qquad T_{a,t} = V_{a,t}^{\,1-\delta}\cdot \Pi_{a,t}^{\,\delta} = \frac{\bar{d}_{\text{global}} + 1}{(d_{\text{own}}(a,t)+1)^{1-\delta}(d_{\text{own},P}(a,t)+1)^{\delta}},$$
> using **globalized-centroid visibility** $V_{a,t} = (\bar{d}_{\text{global}}+1)/(d_{\text{own}}+1)$ and $\Pi_{a,t} = (\bar{d}_{\text{global}}+1)/(d_{\text{own},P}+1)$ consistently, with $\beta = c_a$ in standard practice and the peer-prestige stock supplied by `ADR-0006` Module 2 ($P^{\text{obj,van}}$).
>
> **Implementation status (Module 1 landed):** `Scientist.centroid_visibility()` (`agents.py:229-271`) and `Scientist.tile_trendiness()` (`agents.py:273-300`) now implement $V_{a,t}$, $\Pi_{a,t}$ and the Cobb--Douglas $T_{a,t}$; endpoints $\delta \in \{0, 1\}$ are bit-identical to the legacy switches. The legacy interior-$w$ linear distance blend and the local-gravity alternatives are parked in `UE-0006` (driver-side arms in `scripts/perceived_merit_forms/`).

- **Code location:** `Scientist.compute_all_rewards(pos, novelty)` (`sciencemodels/agents.py:322-351`), `_compute_visibility()` (`agents.py:173-174`), `partner_proximity()` (`agents.py:176-197`), and `_apply_move_pull()` (`agents.py:353-372`).
- **Canonical Cobb–Douglas specification (`use_distance = True`):**
  $$R_i(p) \;=\; \left(\frac{\hat{k}_i(p)}{\bar{k}}\right)^{c_i} \cdot T_i(p)^{\,1 - c_i} \cdot \Big(1 + \mu_{\text{pull}}\, \pi_i(p)\Big),$$
  where $c_i \in [0, 1]$ is scientist $i$'s curiosity (and $\xi_i = 1 - c_i$ is their visibility weight), and $T_i(p)$ is the canonical ADR-0006 Module 1 trendiness below.
- **Visibility / peer-proximity component ($V, \Pi, T$):**
  Let $d_{pj} = d_{\text{torus}}(p, \text{pos}_j)$ be the Manhattan distance on the $n \times n$ torus (`agents.py:89-103`):
  $$d_{\text{torus}}\big((x_1,y_1),(x_2,y_2)\big) \;=\; \min(|x_2-x_1|,\, n - |x_2-x_1|) + \min(|y_2-y_1|,\, n - |y_2-y_1|).$$
  From candidate tile $p$, two peer-distance summaries are computed over all other living scientists $j \ne i$:
  - **Unweighted headcount mean distance:**
    $$d_{\text{own}}(p) \;=\; \frac{1}{|S|-1} \sum_{j \ne i} d_{\text{torus}}(p, \text{pos}_j).$$
  - **Recency-prestige-weighted mean distance:**
    $$d_{\text{own},P}(p) \;=\; \begin{cases} \dfrac{\sum_{j \ne i} P^{\text{obj,van}}_j\, d_{\text{torus}}(p, \text{pos}_j)}{\sum_{j \ne i} P^{\text{obj,van}}_j}, & \text{if } \sum_{j \ne i} P^{\text{obj,van}}_j > 0, \\[10pt] d_{\text{own}}(p), & \text{if } \sum_{j \ne i} P^{\text{obj,van}}_j = 0. \end{cases}$$
    *(Crucial detail: the peer weights are `prestige_vanishing` $P^{\text{obj,van}}_j$, **not** cumulative `prestige` $P_j$ — `agents.py:258-268`.)*
  - **Globalized-centroid visibility and trendiness (`agents.py:229-300`):**
    $$V_i(p) = \frac{\bar{d}_{\text{global}} + 1}{d_{\text{own}}(p) + 1}, \qquad \Pi_i(p) = \frac{\bar{d}_{\text{global}} + 1}{d_{\text{own},P}(p) + 1}, \qquad T_i(p) = V_i(p)^{1-\delta}\,\Pi_i(p)^{\delta},$$
    where $\bar{d}_{\text{global}} = \texttt{model.agent\_avg\_distance}$ is the population mean pairwise torus distance computed at the end of the previous step (`model.py:725-734`). $\delta$ is `prestige_weight_in_visibility` when set; otherwise `use_visibility_reward = False` selects $\delta = 0$ and `True` selects $\delta = 1$, bit-identically. Interior $\delta$ takes the geometric mean (the legacy linear distance blend is parked in `UE-0006`).
- **Tier `M2` dyadic partner pull (`_apply_move_pull`, `agents.py:353-372`):**
  Active only when `dyadic_mode != "off"` and $\mu_{\text{pull}} = \texttt{dyadic\_move\_pull} > 0$:
  $$\pi_i(p) \;=\; \begin{cases} \dfrac{1}{|L_i|} \sum_{j \in L_i} \dfrac{1}{d_{\text{torus}}(p, \text{pos}_j) + 1}, & L_i \ne \emptyset, \\[8pt] 0, & L_i = \emptyset, \end{cases}$$
  where $L_i$ is the set of agents linked to $i$ in `model.links` from the end of step $t-1$ (sorted by `unique_id` for bit-reproducible summation, `model.py:634-653`). A co-located partner contributes $1.0$, scaling the tile reward up by $(1 + \mu_{\text{pull}})$.
- **No-distance fallback (`use_distance = False`, `agents.py:332-335`):**
  $$R_i(p) \;=\; c_i \cdot \frac{\hat{k}_i(p)}{\bar{k}} \cdot \Big(1 + \mu_{\text{pull}}\,\pi_i(p)\Big), \qquad V^{\text{unw}}_i = 0.0.$$
  Notice the parametrization shift: curiosity becomes a linear multiplier instead of an exponent. For any $c_i > 0$, $c_i/\bar{k}$ cancels in tile comparisons; at $c_i = 0$, $R_i \equiv 0$ everywhere and agents freeze in place.
- **Dead / commented alternative (`agents.py:347-350`):** Additive utility $R = c_i (\hat{k}/\bar{k}) + (1 - c_i) V$ — documented in `docs/conceptual_degrees_of_freedom.md`, never executed.
- **Movement decision rule (`agents.py:386-397`):** Strict improvement — scientist $i$ moves to $p^* = \arg\max_{p \in \{\text{pos}_i\} \cup \mathcal{N}_4} R_i(p)$ if and only if $R_i(p^*) - R_i(\text{pos}_i) > 0$; ties stay on $\text{pos}_i$.

## 3.2 Layer B — Ex-Post Harvest Flow and Credit Pooling: $v_i(t)$

- **Code location:** `MyModel.farm()` (`model.py:486-497`), `Scientist.step()` (`agents.py:408-421`), and `MyModel._redistribute_equal_split()` (`model.py:655-690`).
- **Physical extraction:** After moving (or staying), agent $i$ extracts $\Delta k_i(t) = h \cdot k_{\text{before}}(\text{pos}_i)$ with $h = 0.02$. Co-located agents farm independently and sequentially — there is **no team-production multiplier** anywhere in the codebase.
- **Accrual base (`prestige_accrual`, `agents.py:413-421`):**
  $$v_i(t) \;=\; h \cdot k_{\text{before}}(\text{pos}_i), \qquad \texttt{prestige\_accrual = "harvested"}.$$
  The legacy `"post_tile"` toggle credited the remaining post-harvest tile value $(1 - h)k_{\text{before}}$ (about $49\times$ the harvested flow). `ADR-0006` Module 2.1 classifies it as an **implementation error**: `MyModel.__init__` (`model.py:249-259`) now raises a `ValueError` for `"post_tile"` and accepts only `"harvested"`.
- **Credit sharing (`credit_sharing`, Tier `M2`):**
  - `"structural"` (default): $v_i(t)$ is credited immediately via `self.increase_prestige(v_i(t))`.
  - `"equal_split"`: buffers $v_i(t)$ in `self._pending_prestige` and `self._pending_tile = self.pos`. At the start of `end_loop_update()` (`model.py:704-708`), on each tile $p$, let $L_p$ be the subset of co-located agents who share at least one declared link in `model.links` with another agent on tile $p$. If $|L_p| \ge 2$, every agent $i \in L_p$ is credited the pooled average:
    $$v_i(t) \;=\; \frac{1}{|L_p|} \sum_{a \in L_p} v_a(t),$$
    while unlinked agents on the same tile keep their individual flow.

## 3.3 Layer C — The Canonical $2 \times 2$ Prestige Stock Matrix (`increase_prestige(v)`)

- **Code location:** `Scientist.objective_recognition_flow()` (`agents.py:105-111`), `Scientist.perceived_recognition_flow()` (`agents.py:113-140`), and `Scientist.increase_prestige()` (`agents.py:142-172`). All four stocks start at exactly `0.0` at birth (zero endowment transfer from supervisors; `agents.py:52-56`). Every credit $v = v_i(t)$ produces two recognition flows and advances all four cells under one memory law.

**The two recognition flows (ADR-0006 Module 2.3):**

1. **Objective output flow $r^{\text{obj}}_i(t)$:**
   $$r^{\text{obj}}_i(t) \;=\; v_i(t).$$
   Unfiltered epistemic discovery credit.
2. **Perceived / peer-filtered flow $r^{\text{perc}}_i(t)$:**
   $$\tilde{v}_i(t) \;=\; \begin{cases} \dfrac{v_i(t)}{\bar{v}(t)}, & \bar{v}(t) > 0, \\[6pt] 0, & \bar{v}(t) = 0, \end{cases} \qquad \bar{v}(t) \;=\; h\,\bar{k}(t),$$
   $$r^{\text{perc}}_i(t) \;=\; \frac{1}{|S| - 1} \sum_{a \ne i} \big(\tilde{v}_i(t)\big)^{c_a} \cdot \big(V^{\text{unw}}_i(t)\big)^{1 - c_a}.$$
   The normalizer $\bar{k} = \texttt{model.avg\_current\_agent\_knowledge}$ is the population reference tile knowledge (`model.py:466-468`); at step 1 it is initialized from the founders' initial tiles (`model.py:123-154, 466-468`). A zero or negative $\bar{v}$ returns exactly `0.0` (`agents.py:130-131`). The normalization puts raw harvest ($\sim 10^{-5}$) on the same $O(1)$ scale as visibility, eliminating the legacy distortion in which the lowest-curiosity peer dominated numerically (Section 4.3).

> **`ADR-0010` note (2026-12-18, added in Paul's session; provisional, Jakob to recheck).** The core's default is now `credit_inputs="logz1"`. The step credits only the two objective cells (`Scientist.credit_harvest`). `MyModel._credit_perceived_cohort` then credits the two perceived cells once per step for the whole cohort, after equal-split pooling and before entry, retirement and the dyadic scores. Its inputs are log z-scores across the cohort, $\tilde{x}_i = \exp\big((\ln v_i - \overline{\ln v})/\mathrm{sd}(\ln v)\big)$ and likewise $\tilde{X}_i$ for $V^{\text{unw}}_i$ (zero entries stay 0), and $r^{\text{perc}}_i = \frac{1}{|S|-1}\sum_{a \ne i} \tilde{x}_i^{\,c_a}\,\tilde{X}_i^{\,1-c_a}$. `credit_inputs="lvl"` uses $v_i/\bar{v}$ and $V_i/\bar{V}$ at the end of the step instead (`ADR-0007` §A.2 with `P-0014`). The per-agent formula above is kept, bit for bit, under `credit_inputs="adr0006"`. The objective stocks and movement are the same under all three values (`tests/test_prestige_generation.py` check 7).

**The four canonical cells (ADR-0006 Module 2.4):**

| Recognition flow $\backslash$ memory | Cumulative ($\gamma = 1$) | Vanishing ($\gamma = \gamma_{\text{van}}$) |
| :--- | :--- | :--- |
| **Objective** $r^{\text{obj}}_i$ | $P^{\text{obj,cum}}_i$ (`prestige`): $P_i(t) = P_i(t-1) + r^{\text{obj}}_i(t)$ | $P^{\text{obj,van}}_i$ (`prestige_vanishing`): $P_{\text{van},i}(t) = \gamma P_{\text{van},i}(t-1) + r^{\text{obj}}_i(t)$ |
| **Perceived** $r^{\text{perc}}_i$ | $P^{\text{perc,cum}}_i$ (`prestige_visibility`): $P^{\text{perc}}_i(t) = P^{\text{perc}}_i(t-1) + r^{\text{perc}}_i(t)$ | $P^{\text{perc,van}}_i$ (`prestige_visibility_vanishing`, **new 4th cell**): $P^{\text{perc,van}}_i(t) = \gamma P^{\text{perc,van}}_i(t-1) + r^{\text{perc}}_i(t)$ |

Here $\gamma = \texttt{vanishing\_factor\_for\_prestige} \in [0, 1]$ is a **retention multiplier** (not a decay rate): $\gamma = 1$ disables forgetting; the canonical `ADR-0003` value $\gamma = 0.5^{1/10} \approx 0.933$ gives a 10-step / 5-year half-life (pre-ADR value $0.9$).

**Properties and anchors:**
- **Objective bit-identity:** `prestige` and `prestige_vanishing` keep the exact pre-Module-2 arithmetic and values. `tests/test_prestige_generation.py` pins the canary objective report digest and the full objective/movement trajectory SHA-256 against the pre-edit tree.
- **Intentional perceived renormalization:** `prestige_visibility` and the new `prestige_visibility_vanishing` move from the old raw scale to the normalized scale. The two pinned smoke digest constants (test_smoke check 14a and `tests/test_perceived_merit.py`) were updated from `c625cd…`/`f8ebc7…` to `f04619…`/`5afd44…`; the objective/movement anchors did not move.
- **Reporters:** no new `MyModel` datacollector reporters were added. `build_report()` (`io.py:25-54`) includes model-level collectors and public plain attributes, so adding one would have moved the pinned smoke digests for no analytical need. The fourth stock is available directly as `Scientist.prestige_visibility_vanishing` and is accepted by `entry_prestige_stock` and `dyadic_visibility_stock` (`model.py:262-303`).
- **Selection interface:** `entry_prestige_stock` admits `prestige`, `prestige_vanishing`, `prestige_visibility`, and `prestige_visibility_vanishing` (`model.py:262-271`); `dyadic_visibility_stock` admits the same four plus `"entry"` (`model.py:297-307`).

## 3.4 Layer D — Dyadic Collaborator Utility: $U_{ij}$ (Tier `M2`)

- **Code location:** `metrics.compute_dyadic_scores(model)` and `metrics.dyadic_step(model)` (`sciencemodels/metrics.py:119-247`).
- **Formula:** For proposer $i$ evaluating candidate $j \ne i$:
  $$U_{ij} \;=\; (1 - \lambda)\,\tilde{V}_j \;+\; \lambda\,\sqrt{\tilde{C}_{ij}\,\tilde{M}_j}, \qquad U_{ii} = 0,$$
  where $\lambda = \texttt{dyadic\_lambda} \in [0, 1]$ interpolates between pure status matching ($\lambda = 0$) and epistemic/spatial goal matching ($\lambda = 1$):
  - $\tilde{V}_j$: min-max normalized over all living agents (`[0, 1]`, or `0.5` if degenerate) of `dyadic_visibility_stock` (`metrics.py:128-136`). Default is **`prestige_visibility`** (the normalized perceived cumulative stock $P^{\text{perc,cum}}_j$); alternatives are `"prestige"`, `"prestige_vanishing"`, `"prestige_visibility_vanishing"`, or `"entry"` (delegating to `entry_prestige_stock`).
  - $\tilde{M}_j$: min-max normalized `current_local_merit` ($M_{\text{local},j}$).
  - $\tilde{C}_{ij}$: closeness matrix (`metrics.py:157-174`):
    - `"grid"` (default): $\tilde{C}_{ij} = 1 - d_{\text{torus}}(\text{pos}_i, \text{pos}_j) / \text{size}$ (note: on a $20\times 20$ torus the maximum Manhattan distance is $20 = \text{size}$, so $\tilde{C}_{ij} \in [0, 1]$).
    - `"profile_overlap"`: cosine similarity of cumulative flow-weighted `harvest_profile` vectors ($400$-dimensional vectors accumulating $h \cdot k_{\text{before}}$ on every tile farmed by each agent, `model.py:492-496`).
- **Link formation and dissolution (`metrics.py:181-247`):**
  - Each agent $k$'s acceptance bar $\bar{u}_k$ is the score of $k$'s best current link if linked, or $k$'s mean candidate score $\frac{1}{n-1}\sum_{m \ne k} U_{km}$ if solo.
  - Under `dyadic_proposal_regime = "newcomer"` (or `"universal"`), proposers pick a candidate $j$ via softmax logit $P(j) \propto \exp(U_{ij}/\epsilon)$ (`dyadic_mode = "logit"`) or deterministic argmax (`"threshold"`). A link $\{i, j\}$ forms iff $U_{ij} \ge \bar{u}_i$ **and** $U_{ji} \ge \bar{u}_j$.
  - Existing links dissolve if $U_{ij} < \bar{u}_i$ or $U_{ji} < \bar{u}_j$ (strict inequality; ties persist).

## 3.5 Layer E — Intergenerational Reproduction Fitness: $W_i$

When a new scientist is recruited ($\lfloor t g \rfloor - \lfloor (t-1) g \rfloor$ births per step; canonical $g = 0.25$ under `ADR-0003`), a supervisor $i$ is drawn by roulette with probability $p_i \propto W_i^{\,\alpha}$ (or mixed-funding lottery $p_i = f_{\text{lot}}/N + (1-f_{\text{lot}}) W_i / \sum_j W_j$).

| Variant | Driver & Anchor | Exact fitness weight $W_i$ | Input stock read |
| :--- | :--- | :--- | :--- |
| **Base `MyModel`** | `model.py:543-552, 572-592` | $W_i = \texttt{getattr}(i, \texttt{entry\_prestige\_stock})$ (default `prestige`) | any of the four canonical stocks: `prestige`, `prestige_vanishing`, `prestige_visibility`, `prestige_visibility_vanishing` |
| **Static interventions** | `InterventionsModel` (`run_interventions_v1.py:161-162`) | $p_i \propto W_i^{\,\alpha}$, $\alpha \in \{1.0, 0.5, 0.0\}$ | `entry_prestige_stock` |
| **Darwinian `prestige`** | `DarwinianModel` (`run_darwinian_curiosity.py:218-219`) | $W_i = P_i$ | Cumulative output prestige $P_{\text{out},i}$ |
| **Darwinian `prestige_visibility`** | `DarwinianModel` (`run_darwinian_curiosity.py:220-221`) | $W_i = P^{\text{perc,cum}}_i$ | Hybrid peer-perceived prestige stock |
| **Darwinian `visibility`** | `DarwinianModel` (`run_darwinian_curiosity.py:223-225`) | $W_i = \max(V^{\text{unw}}_i,\, 0)$ | **Unweighted** instantaneous `a.visibility` |
| **Darwinian `vis_x_prestige`** | `DarwinianModel` (`run_darwinian_curiosity.py:226-234`) | $W_i = \max(V^{\text{unw}}_i,\, 0) \cdot (P_i / \bar{P})$ *(fallback to $V^{\text{unw}}_i$ if $\bar{P}=0$ or $\sum W_i = 0$)* | Unweighted `a.visibility` $\times$ mean-normalized $P_{\text{out},i}$ |
| **Darwinian `v_stock`** (v2) | `DarwinianV2Model` (`run_v2_smoothed_and_beta.py:140-152`) | $V_{\text{stock},i}(t) = \gamma_v V_{\text{stock},i}(t-1) + \max(V^{\text{unw}}_i(t), 0)$, $W_i = V_{\text{stock},i}$; $\gamma_v \in \{0.0, 0.5, 0.933\}$ | Exponentially smoothed unweighted `a.visibility` (0 at birth) |
| **Darwinian `beta_blend`** (v2) | `DarwinianV2Model` (`run_v2_smoothed_and_beta.py:153-173`) | $W_i(\beta) = \tilde{P}_i^{\,1-\beta}\,\tilde{V}_i^{\,\beta}$ where $\tilde{P}_i = P_i/\bar{P}$, $\tilde{V}_i = \max(V^{\text{unw}}_i, 0)/\overline{V^{\text{unw}}}$ (fallback $1.0$ when mean $=0$) | Continuous geometric blend of $P_{\text{out},i}$ and unweighted `a.visibility` |
| **Policy dampers** (v1 / v3) | `DarwinianModel` (`run_darwinian_curiosity.py:235-238`), `DarwinianV3Model` (`run_v3_robustness_policy.py:133-145`) | **Damped exponent:** $p_i \propto W_i^{\,\alpha}$ ($\alpha = 0$ gives uniform $1/N$ since $0^0 = 1$ in Python). **Mixed-funding share:** draw uniformly with prob $f_{\text{lot}}$, else from roulette with prob $1 - f_{\text{lot}}$. | Applied on top of any $W_i$ above |

## 3.6 Master Construct-to-Mechanism Matrix

| Construct | Movement (`step`) | Harvest & Accrual | Dyadic Links (`M2`) | Supervisor Entry (`M1` / Darwinian) | Evaluation / Reporting |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $\hat{k}_i(p)$ (noisy novelty) | **Primary input** | — | — | — | — |
| $\bar{k}$ (`avg_current_agent_knowledge`) | Denominator *(cancels)* | — | — | — | Reporter only |
| $d_{\text{own},P}$ / $V_{\text{eff}}(w)$ | **Primary social input** | — | — | — | Swept in Fig. 7 / Fig. 1b |
| $V^{\text{unw}}_i$ (`a.visibility`, $w=0$) | Only when $w=0$ | **Feeds `prestige_visibility`** | Indirectly via `prestige_visibility` | **Direct fitness $W_i$** in all Darwinian visibility arms | Stored on agent |
| $\Delta k_i = h k_{\text{before}}$ | — | **Accrual base** (`harvested`) | Cosine `harvest_profile` | — | Macro harvest share |
| $P^{\text{obj,cum}}_i$ (`prestige`) | — | Updated by $+r^{\text{obj}}_i$ | Optional stock; assortativity | Default `M1` & Darwinian `prestige` / `beta_blend` | Primary proxy for `Corr`, `top10`, `gap_recent` |
| $P^{\text{obj,van}}_i$ (`prestige_vanishing`) | **Peer weight in $d_{\text{own},P}$** | Updated by $\gamma P^{\text{obj,van}} + r^{\text{obj}}_i$ | Optional stock | Optional `entry_prestige_stock` | Robustness `Corr` |
| $P^{\text{perc,cum}}_i$ (`prestige_visibility`) | — | Updated by $+r^{\text{perc}}_i$ (normalized) | **Default $\tilde{V}_j$ stock** | Optional `entry_prestige_stock`; Darwinian `prestige_visibility` arm | Robustness `Corr` |
| $P^{\text{perc,van}}_i$ (`prestige_visibility_vanishing`) | — | Updated by $\gamma P^{\text{perc,van}} + r^{\text{perc}}_i$ | Optional stock | Optional `entry_prestige_stock`; Darwinian `pvis_van` arm | Robustness `Corr` |
| $M_{\text{local},i}$ (`current_local_merit`) | — | — | **Merit factor $\tilde{M}_j$** (1-step lag) | — | Local-consensus `Corr` & wedge $\Delta r$ |
| $M^*_i$ (`ideal_Merit`) | — | — | — | — | **External Goal $G$** (`Corr`, `ideal_merit_cum`) |

---

# 4. Code-vs-Manuscript Audit: Five Subtle Catches and Invariances

Inspecting the live package alongside `drafts/paper_darwinian_v1.md` (v1.1) and `drafts/paper_sketch_v1.md` (v3.5) surfaced five important subtleties — none of which invalidate any empirical result, but all of which should be understood cleanly and (where prose blurs them) tightened before submission.

## 4.1 Catch 1 (Most Important): `a.visibility` Is Always Unweighted $d_{\text{own}}$, Even When Movement Uses $d_{\text{own},P}$

In `Scientist.centroid_visibility()` and `Scientist.tile_trendiness()` (`sciencemodels/agents.py:229-300`):
- The unweighted headcount visibility $V$ is computed from $d_{\text{own}}$; the prestige-weighted visibility $\Pi$ is computed from $d_{\text{own},P}$.
- Trendiness $T = V^{1-\delta}\Pi^{\delta}$ is the movement-facing social component (`tile_trendiness`, `agents.py:273-300`).
- `compute_all_rewards()` returns the **unweighted** $V$ alongside $M^P$ (`agents.py:322-351`), and `Scientist.step()` stores that $V$ into `self.visibility` (`agents.py:393-397`).

**Downstream consequence:**
- **Movement** operates under prestige-weighted proximity $d_{\text{own},P}$ (default `use_visibility_reward = True`).
- **`prestige_visibility` accrual** (`agents.py:113-172`) and **every Darwinian visibility fitness arm** (`visibility`, `vis_x_prestige`, `v_stock`, `beta_blend`) read `a.visibility` — which is **strictly unweighted headcount proximity** $V^{\text{unw}}_i = (\bar{d}_{\text{global}}+1)/(d_{\text{own}}+1)$!

**Manuscript status:**
- `drafts/paper_sketch_v1.md:66,95` states this accurately (*"the reported `visibility` and the movement reward thus carry, respectively, unweighted headcount proximity and eminence-weighted peer attention"*).
- `drafts/paper_darwinian_v1.md:190-197` and `669-671` blur it, writing in Section 7: *`"visibility" throughout is the prestige-weighted proximity rule d_{own,P}`*. That is true for movement, **not** for $W_i = V_i$.
- **Substantive impact:** Positive for the scientific argument! Because `a.visibility` carries literally zero prestige weighting, the `visibility` reproduction arm is a **100% pure, output-free attention benchmark** — there is zero stealth output-prestige leakage inside $W_i$. And Figure 7's 12/12 vertical heatmaps already prove that movement itself is invariant to $w \in [0,1]$. Still, tightening §2.1 and §7 of `paper_darwinian_v1.md` prevents a code-auditing referee from spotting a prose-code discrepancy.

## 4.2 Catch 2: Both Global Normalizers ($\bar{k}$ and $\bar{d}_{\text{global}} + 1$) Cancel Algebraically Out of Movement

Because neither $\bar{k} = \texttt{avg\_current\_agent\_knowledge}$ nor $\bar{d}_{\text{global}} = \texttt{agent\_avg\_distance}$ varies across the 5 candidate tiles evaluated inside a single `Scientist.step()`, the ratio of movement utilities between any two candidate tiles $p_1, p_2$ reduces exactly to:

$$\frac{R_i(p_1)}{R_i(p_2)} \;=\; \left(\frac{\hat{k}_i(p_1)}{\hat{k}_i(p_2)}\right)^{c_i} \cdot \left(\frac{d_{\text{eff}}(p_2; w) + 1}{d_{\text{eff}}(p_1; w) + 1}\right)^{1 - c_i} \cdot \frac{1 + \mu_{\text{pull}}\,\pi_i(p_1)}{1 + \mu_{\text{pull}}\,\pi_i(p_2)}.$$

**Implications:**
1. `avg_current_agent_knowledge` ($\bar{k}$) — including its 1-agent intra-step update lag (`model.py:497` vs. `agents.py:412`) — is **completely inert for movement** under Cobb–Douglas.
2. Movement is purely **scale-invariant in absolute tile knowledge**: multiplying the entire landscape by any positive constant (e.g. changing total stock or uniform proportional decay) leaves every movement choice strictly unchanged (except where depletion thresholds like sabbatical $k < 0.025$ or refill triggers bind).
3. Inside the Darwinian reproduction roulette at step $t$, $\bar{d}_{\text{global}} + 1$ is constant across all agents evaluated in step $t$, so the selection ratio $W_i / W_j$ reduces to $(d_{\text{own},j} + 1)/(d_{\text{own},i} + 1)$ (pure inverse-distance centrality).

## 4.3 Catch 3 (Resolved in Module 2): The Legacy `prestige_visibility` Scale Distortion

Before the Module 2 alignment, `increase_prestige()` (`agents.py:100-106` in the pre-edit tree) credited `prestige_visibility` with the **raw** harvest flow:
$$\Delta P^{\text{perc,cum}}_i(t) \;=\; \frac{1}{|S|-1} \sum_{a \ne i} v_i(t)^{\,c_a} \cdot \big(V^{\text{unw}}_i(t)\big)^{1 - c_a}.$$
Under canonical `"share"` + `"harvested"`, a typical harvest flow was $v_i(t) = 0.02 \times 0.0025 \approx 5 \times 10^{-5}$, whereas $V^{\text{unw}}_i(t) \sim O(1)$. A low-curiosity peer therefore contributed $v_i^{0.1} V_i^{0.9} \approx 0.37$, while a high-curiosity peer contributed about $1.3 \times 10^{-4}$ — a **~3,000$\times$ distortion** in which the lowest-curiosity peers dominated the mean numerically.

**Resolution (ADR-0006 Module 2.3):** the canonical recognition flow normalizes the harvest by the population reference flow before applying the peer filter:
$$\tilde{v}_i(t) = \frac{v_i(t)}{\bar{v}(t)}, \qquad \bar{v}(t) = h\,\bar{k}(t), \qquad r^{\text{perc}}_i(t) = \frac{1}{|S|-1} \sum_{a \ne i} \tilde{v}_i(t)^{\,c_a} \, V^{\text{unw}}_i(t)^{\,1 - c_a}.$$
With $\tilde{v}_i \sim O(1)$, the peer-curiosity exponent acts on a scale-comparable quantity; multiplying all tile knowledge by a positive constant leaves $r^{\text{perc}}_i$ unchanged (`tests/test_prestige_generation.py` check 3). The old distortion is therefore removed by construction, not by reweighting the peer mean.

## 4.4 Catch 4: Asymmetric Perception Noise (`stay_bias`) Is Mildly Pro-Movement, Not Pure Inertia

As derived in Section 2.2, keeping $\text{pos}_i$ noise-free while drawing 4 independent $U(-1, 1)$ perturbations on neighbors gives $\mathbb{E}[\max_4 \eta] = +0.60$. Thus, when `epsilon = 0.1` and neighboring tiles have similar knowledge and distance, perception noise nudges agents to step outward rather than freezing them in place. The strict-improvement threshold (`best_reward > total_current_reward`) produces stay inertia only when noise is turned off or when the visibility gradient pulls strictly inward toward an already-occupied cluster.

## 4.5 Catch 5: Three Minor Prose / Timing Items to Track

1. **One-step lag in Tier `M2` `current_local_merit`:** In `MyModel.end_loop_update()` (`model.py:704-747`), `metrics.dyadic_step(self)` runs at line 712, whereas `agent.current_local_merit = agent.local_merit(agent.pos)` runs at line 741. Partner choice in Tier `M2` therefore evaluates candidates using step $t-1$'s `current_local_merit` (and `0.0` for step-$t$ newborns spawned at line 711). This is consistent with the 1-step lag already disclosed for `model.links` in `partner_proximity()` (`agents.py:176-197`), and worth disclosing explicitly in Paper 2 (`M2`).
2. **Shorthand phrasing of $M^*$ in `paper_darwinian_v1.md:183-185`:** The draft calls $M^*$ *"the knowledge a one-step greedy planner would have harvested on the tiles a scientist works."* More accurately, $M^*$ is the **sorted-to-sorted harvest shortfall** (actual harvest minus 1-step greedy-optimal harvest, $\le 0$, averaged per occupied tile), where values closer to $0$ signify higher planner alignment.
3. **Stale normalization note in `paper_sketch_v1.md:71`:** Line 71 still writes $\sum_{x,y} k_{xy}(0) \approx 2.0$ on `MultG2`, whereas canonical `"share"` normalization pins $\sum_{x,y} k_{xy}(0) = 1.0$ (`model.py:105-121`).

---

# 5. How These Constructs Shape the Causal Setup of the Model

Mapping the codebase back onto the proxy-pattern causal grammar (`context/Hunting_Proxy_Patterns.md`: Global Goal $G$, Proxies $P$, Aligned Action $A$, Proxy-Oriented Action $AP_F$, Distraction, Destruction, Counterforce) reveals *why* these specific definitions produce every headline finding of the project.

## 5.1 Separating Goal, Movement Utility, Harvest Credit, and Reproduction Fitness

The model avoids the central circularity trap of many science ABMs — where "success" is defined only by the community's own internal score — by decoupling four channels:

```text
  Ex-ante perception       Movement choice         Physical harvest        External Goal G
  k_hat_i(p) (noisy)  -->  R_i(p) (Cobb-Douglas)   dk = h * k_before  -->  M* (ideal_Merit)
  d_eff(p; w)         -->  trades k_hat vs V_eff    (100% honest)          [never read by agents]
                                    |                      |
                                    v                      v
                           Stored visibility        Prestige stocks
                           V_unw_i (d_own)          P_obj,cum, P_obj,van, P_perc,cum, P_perc,van
                                    |                      |
                                    +----------+-----------+
                                               |
                                               v
                                     Supervisor fitness W_i
                                   (intergenerational selection)
```

Because **physical harvesting is 100% honest** ($P^{\text{obj,cum}}$ accumulates exact extracted knowledge $\Delta k_i = h k_{\text{before}}$, with zero gaming, p-hacking, or fabrication), **proxy failure in `sciencemodels` is purely structural and relational**:

- **Aligned action ($A$):** Following the noisy knowledge gradient $\hat{k}_i(p)$ toward unmined peaks (high $c_i$). This raises both $G = M^*$ and realized flow $\Delta k_i$ (hence $P^{\text{obj,cum}}$).
- **Proxy-oriented action ($AP_F$):** Following peer proximity $V_{\text{eff}}(p; w)$ toward dense clusters (high $\xi_i = 1 - c_i$). This raises $P_{\text{vis}} = V^{\text{unw}}_i$ immediately while neglecting unvisited peaks and accelerating local depletion ($k \leftarrow (1-h)^m k$).

## 5.2 Static Proxy Failure: Why the Cobb–Douglas Ratio Creates a Sharp Two-Stage Kink

From the movement ratio in Section 4.2, an agent steps from tile $p_0$ to neighbor $p_1$ if and only if:
$$c_i \ln\!\left(\frac{\hat{k}_i(p_1)}{\hat{k}_i(p_0)}\right) + (1 - c_i) \ln\!\left(\frac{d_{\text{eff}}(p_0; w) + 1}{d_{\text{eff}}(p_1; w) + 1}\right) \;>\; 0.$$
This log-linear tradeoff explains three core static findings directly:

1. **The Stage-1 plateau ($\xi \le 0.5$) and Stage-2 cliff ($\xi^* \in [0.6, 0.8]$):** On a smooth Gaussian slope (`mgstd5`), moving one tile uphill produces a modest proportional gain in $k$, whereas stepping into a tight cluster cuts $d_{\text{eff}} + 1$ sharply (especially when $d_{\text{eff}}$ approaches $0$). At moderate $\xi = 1 - c$, the knowledge term still breaks clusters once a tile depletes, keeping aggregate harvest near its plateau (Stage 1: distraction reshuffles *who* sits where, attenuating $\text{Corr}(P^{\text{obj,cum}}, M^*)$, without destroying total output). Past $\xi^* \in [0.6, 0.8]$, however, the denominator compression $(d_{\text{eff}} + 1)^{-1}$ overpowers the depleted local knowledge gradient — creating a self-trapping gravitational well in which all $N=20$ agents collapse onto a single tile while unvisited corners remain rich (Stage 2: collapse of output and alignment together).
2. **Why raw proximity dominates prestige weighting (12/12 vertical `(xi, w)` heatmaps):** Once agents cluster spatially, the prestige-weighted center of mass ($d_{\text{own},P}$, $w=1$) and the headcount center of mass ($d_{\text{own}}$, $w=0$) sit in almost the same neighborhood. The log-ratio of distances is therefore driven almost entirely by the exponent $\xi = 1 - c$, not by the peer-weight mix $w$ inside $d_{\text{eff}}(w)$ — explaining OLS contour tilts of $0.22^\circ\text{–}1.33^\circ$ across all three landscapes.
3. **Why intergenerational entry (`M1`) opens the relational wedge $\Delta r$:** Under `M0` (closed cohort), `prestige` $P^{\text{obj,cum}}$ reflects only personal early discoveries; mixed $c_i \sim U(0,1)$ cohorts let high-$c$ pioneers claim uncrowded peaks ($m=1$), producing a $2.3\times$ alignment boost (`paper_sketch_v1.md` §3.2). Under `M1`, two wedges enter simultaneously: (i) **tenure confounding** (older incumbents hold large accumulated $P^{\text{obj,cum}}$ stocks even after their local peak depletes, while newcomers start at $0$), and (ii) **spatial inheritance** (newcomers spawn on high-$P^{\text{obj,cum}}$ supervisors' partially mined tiles). Because $M_{\text{local}}$ averages the 5-tile cross around an incumbent's peak (which decays slowly on smooth terrain) while $M^*$ benchmarks against the global unvisited frontier, $\text{Corr}(P^{\text{obj,cum}}, M_{\text{local}})$ stays positive longer than $\text{Corr}(P^{\text{obj,cum}}, M^*)$.

## 5.3 The Darwinian Bifurcation and Why the Tipping Point Sits Well Below 50/50 ($\beta^* \approx 0.23\text{–}0.39$)

When curiosity becomes heritable ($c_{\text{new}} = \mathrm{clip}(c_{\text{sup}} + \eta, 0, 1)$) under stationary turnover (`fixed_span`), the expected single-generation change in mean curiosity obeys the Price-equation covariance relation:
$$\Delta \bar{c} \;\propto\; \mathrm{Cov}\!\left(\frac{W_i}{\bar{W}},\; c_i\right).$$

The exact definitions of $P^{\text{obj,cum}}$ and $V^{\text{unw}}$ make the sign of this covariance completely transparent:

- **Under output-prestige reproduction ($W_i = P_{\text{out},i}$):** High-$c$ agents leave depleted crowds, locate fresh peaks with high $k_{\text{before}}$, and harvest unshared flows $h k_{\text{before}}$. Low-$c$ herders pile onto exhausted tiles and harvest minuscule flows. Thus $\mathrm{Cov}(P_{\text{out},i}, c_i) > 0$, selecting curiosity **upward** ($\bar{c}_{800} \to 0.70 / 0.64$).
- **Under pure visibility reproduction ($W_i = V^{\text{unw}}_i$):** Low-$c$ agents actively minimize $d_{\text{own}}$ and sit in dense clusters where $V^{\text{unw}}_i = (\bar{d}_{\text{global}}+1)/(d_{\text{own},i}+1)$ is maximized, while high-$c$ pioneers wander to distant frontier peaks with large $d_{\text{own}}$ and low $V^{\text{unw}}_i$. Because `a.visibility` has **zero output content**, $\mathrm{Cov}(V^{\text{unw}}_i, c_i) < 0$ unconditionally — selecting curiosity **downward across the Stage-2 cliff** ($\bar{c}_{800} \to 0.220 / 0.183$, and even deeper to $0.099 / 0.118$ at $N=50$ where genetic drift weakens).
- **Why selection tips against curiosity at $\beta^* = 0.39$ (`mgstd5`) and $0.23$ (`noisypr5`) — far below $\beta = 0.5$:**
  In $W_i(\beta) = \tilde{P}_i^{\,1-\beta}\,\tilde{V}_i^{\,\beta}$, the two fitness advantages have **asymmetric persistence**:
  1. **Output advantage is self-eroding:** Every harvest depletes the pioneer's peak by $(1-h)$, peaks eventually run dry across the $H = 800$ horizon, and 80-step retirement periodically wipes out high-$P^{\text{obj,cum}}$ pioneers — compressing the cross-sectional variance of $\tilde{P}_i$ and weakening $\mathrm{Cov}(\tilde{P}_i, c_i)$.
  2. **Attention advantage is self-reinforcing:** Low-$c$ herders stay persistently close to peers, and every time a herder reproduces, their newborn spawns *directly on their tile*, further shrinking $d_{\text{own}}$ and boosting $\tilde{V}_i$ for the entire cluster! Smoothing attention into a 5-year stock ($V_{\text{stock}}$, $\gamma_v = 0.933$) therefore cannot prevent collapse (crossing the cliff completely by $H = 1600$): herders remain clustered across steps while pioneers enjoy only transient bursts.
  3. **Why noisy terrain tips earlier ($\beta^* = 0.23$ vs. $0.39$):** On `noisypr5`, random background spikes dilute the pioneer's harvest lead over herders (shrinking $\mathrm{Cov}(\tilde{P}_i, c_i)$) while leaving spatial cluster centrality ($\mathrm{Cov}(\tilde{V}_i, c_i)$) intact.

## 5.4 Why the Policy Inversion Follows Mechanically

The construct separation explains the sharp contrast between static and evolutionary policy verdicts:

- **Why metric re-indexing ($\gamma$, $w$, `entry_prestige_stock`) fails in both worlds:** Re-weighting peer prestige ($w$) leaves the Cobb–Douglas spatial attraction well untouched (Section 5.2); changing $\gamma$ only shifts the memory of `prestige_vanishing` without removing the negative covariance $\mathrm{Cov}(V^{\text{unw}}_i, c_i) < 0$.
- **Why sabbaticals work statically but degrade evolutionarily:** Moving a trapped agent off a tile with $k < 0.025$ breaks physical lock-in *within a career* (huge static payoff when $c$ is fixed at $0.1$). In the Darwinian model, however, relocating a low-$c$ agent does not change their heritable $c_i$ — and if relocated onto a rich tile under `vis_x_prestige`, they briefly earn higher prestige and reproduce *more* low-$c$ offspring, explaining why sabbaticals backfire on clean terrain under `vis_x_prestige`.
- **Why PhD grant lotteries invert from inert (static) to uniquely effective (evolutionary):** In the static model, curiosity $c$ is fixed across the cohort, so setting $\alpha = 0$ changes only *who* spawns a clone of the same fixed $c$ (zero effect on spatial herding). In the evolutionary model, setting $\alpha = 0$ (or $f_{\text{lot}} \ge 0.62$) directly drives $\mathrm{Cov}(W_i^\alpha, c_i) \to 0$, extinguishing the negative selection gradient at its source and restoring both $\bar{c} \approx 0.55$ and paradigm-shift adaptability at zero efficiency cost.
- **Why Tier `M2` goal-matched collaboration ($\lambda = 1$) buffers without arresting:** Multiplying movement utility by $1 + \mu_{\text{pull}}\pi_i(p)$ pulls scientists toward high-$M_{\text{local}}$ declared partners rather than pure crowds, partially taxing the herd's centrality advantage ($+0.165\text{–}+0.228$ on $\bar{c}_{800}$ across 12/12 cells), yet as long as reproduction still runs on $W_i = V^{\text{unw}}_i$, the underlying negative selection gradient survives.

---

# 6. Referee-Readiness Checklist (Methodological Questions & Exact Answers)

| Likely referee question | Exact code-backed answer |
| :--- | :--- |
| *"Does your visibility fitness $W_i$ secretly include output prestige via $d_{\text{own},P}$?"* | **No.** `Scientist.visibility` (`agents.py:331-345, 386-397`) always stores **unweighted** headcount proximity $d_{\text{own}}$. Prestige weighting $d_{\text{own},P}$ acts only inside movement (`tile_trendiness`), and Figure 7 proves movement is invariant to $w \in [0, 1]$ across all 12/12 landscape $\times$ tier panels. *(Action: align wording in `paper_darwinian_v1.md` §2.1 & §7.)* |
| *"Why does `ideal_Merit` pair harvests sorted-to-sorted instead of comparing every agent to the single best tile?"* | Comparing $N$ agents to the single global maximum tile penalizes an optimal spread of $N$ pioneers across $N$ distinct top tiles. Sorted-to-sorted pairing against a 1-step greedy $N$-slot allocation with identical $(1-h)$ depletion scores a planner-optimal cohort at exactly $0.0$ for every agent, while site-level averaging eliminates arbitrary ordering among co-located peers (`metrics.py:53-107`). |
| *"Does normalizing $\hat{k}$ by $\bar{k}$ create hidden global information in local search?"* | **No.** Under Cobb–Douglas, $\bar{k}^{-c_i}$ and $(\bar{d}_{\text{global}}+1)^{1-c_i}$ are strictly positive constants across all 5 candidate tiles in a step and cancel identically out of `best_reward > total_current_reward`. Agents act purely on local proportional knowledge ratios and local distance ratios. |
| *"Why accrue prestige from harvested flow ($h k_{\text{before}}$) instead of tile standing stock?"* | Under `"harvested"` (canonical since Path 0), cumulative objective prestige $P^{\text{obj,cum}}$ is dimensionally identical to total knowledge actually extracted by the scientist — preventing an agent from accumulating $49\times$ inflated credit merely by sitting on a tile without extracting it. `ADR-0006` Module 2.1 removes the legacy `"post_tile"` toggle as an implementation error; `MyModel.__init__` now raises a `ValueError` for it. |
| *"Does the 1-step lag in `M2` `current_local_merit` or `model.links` affect Paper 1?"* | **No** for Paper 1's core results (`M0`/`M1` and Darwinian v1/v2/v3 run with `dyadic_mode = "off"`). In the `M2` robustness bridge (Section 6 of `paper_darwinian_v1.md`) and Paper 2, both `model.links` (read by `partner_proximity`) and `current_local_merit` (read by `dyadic_step`) carry a clean, deterministic 1-step lag. |

---

# 7. Revision Log & Audited Sources

## Audited Files (Commit `45bbc03`, Branch `jokoexplore`)

- `sciencemodels/agents.py` (lines 1–286)
- `sciencemodels/model.py` (lines 1–899)
- `sciencemodels/metrics.py` (lines 1–353)
- `scripts/darwinian_curiosity/run_darwinian_curiosity.py` (lines 1–350)
- `scripts/darwinian_curiosity/run_v2_smoothed_and_beta.py` (lines 1–300)
- `scripts/darwinian_curiosity/run_v3_robustness_policy.py` (lines 1–250)
- `scripts/interventions/run_interventions_v1.py` (lines 1–250)
- `scripts/typology/typology_layers.py` (lines 135–220)
- `docs/conceptual_degrees_of_freedom.md` (v6.0)
- `drafts/paper_darwinian_v1.md` (v1.1)
- `drafts/paper_sketch_v1.md` (v3.5)

## Revision Log

| Version | Date | Scope |
| :--- | :--- | :--- |
| 1.0 | 2026-12-14 | Initial expansive technical and causal catalogue of all tile-merit, perception, movement-reward, harvest-credit, prestige-stock, dyadic-utility, and Darwinian-fitness constructs; full code-vs-manuscript audit (5 catches) and referee-readiness checklist. |
| 1.1 | 2026-12-14 | Initial alignment with proposed `ADR-0006` perceived tile merit symbols ($M^I_t$, $\hat{M}^I_{a,t}$, $V$, $T_{a,t}$, $M^P_{a,t}$) and linked TikZ diagrams. |
| 1.2 | 2026-12-14 | Updated to `ADR-0006-main-construct-definitions.md` (`in development`): locked Module 1 to globalized-centroid visibility ($V_{a,t}, \Pi_{a,t}$) + two-stage Cobb--Douglas ($M^P_{a,t}, T_{a,t}$); moved legacy linear distance blend and local gravity/CES/linear/softmax alternatives to `UE-0006`. |
| 1.3 | 2026-12-14 | `ADR-0006` Modules 1 and 2 accepted and implemented: harvested-only credit (`post_tile` removed), canonical $2 \times 2$ prestige stock matrix with scale-normalized peer-filtered recognition, new `prestige_visibility_vanishing` stock, and live code anchors re-checked after the code pass. |
