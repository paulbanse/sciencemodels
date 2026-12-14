---
title: "P-0016 - Making delta matter: Diagnosing and activating the prestige-vs-popularity weight inside Tile Trendiness (Figure 1b)"
author: "Jakob Kapeller (request), Antigravity (analysis & proposal)"
date: "2026-12-14"
tags: [proposal, strategic, operative, delta, trendiness, attraction-trias, gravity, superstar, fig1b, adr-0006]
project: "sciencemodels"
status: open
---

- **Status:** open (awaiting co-Admiral ruling on whether to keep $\delta$-invariance as a robustness finding or activate $\delta$ via one of Options B–D)
- **Class:** strategic / operative
- **Date:** 2026-12-14
- **Spark:** Recalculated Paper 1 Figure 1b (`AdmiralsLog/contributions/CONT10-updated-key-figures-v2.md`, 2026-12-14) confirmed that under canonical `ADR-0006` Cobb--Douglas trendiness $T_{a,t} = V_{a,t}^{1-\delta}\,\Pi_{a,t}^{\delta}$, harvest contours remain strictly vertical across $\delta \in [0, 1]$ (`0.39°–1.38°` tilt at both $N = 20$ and $N = 50$, under both `off` and `random_cells`), raising the question of what $\delta$ actually changes and whether the baseline setup should be adjusted so $\delta$ exerts a substantive effect.
- **Outcome target:** Either (1) explicitly endorse $\delta$-invariance under linear centroid visibility as a substantive robustness result, or (2) adopt a clean, theoretically grounded specification in which $\delta$ distinguishes blind crowd herding ($\delta = 0$) from star-following informational cascades or gerontocratic lock-in ($\delta = 1$).
- **Related:** `AdmiralsLog/decisions/accepted/ADR-0006-main-construct-definitions.md` (Module 1 §§2.2–2.3), `AdmiralsLog/contributions/CONT10-updated-key-figures-v2.md` (§3.2), `AdmiralsLog/contributions/CONT4-inert-and-invariant-degrees-of-freedom.md`, `AdmiralsLog/unexplored/UE-0006-perceived-merit-functional-forms.md`, `AdmiralsLog/unexplored/UE-0007-pairwise-gravity-visibility.md`, `AdmiralsLog/ideas/IE-0011-matthew-effect-prestige-skewed-credit.md`, `sciencemodels/agents.py:229-300`
- **Spawned:** — *(optional 2D Figure 1b comparison plate if co-Admirals wish to inspect Options B–D visually before any `ADR-0006` amendment)*

---

## 1. Mechanistic Diagnosis: Why $\delta$ Is Nearly Inert Today

Under accepted `ADR-0006` Module 1 (`sciencemodels/agents.py:229-300`), $\delta \in [0, 1]$ mixes unweighted centroid visibility $V_{a,t}$ with prestige-weighted centroid visibility $\Pi_{a,t}$:
$$T_{a,t} = V_{a,t}^{1-\delta}\,\Pi_{a,t}^{\delta}, \qquad V_{a,t} = \frac{\bar{d}_{\text{global}}+1}{\frac{1}{N-1}\sum_{a'} d(t,a') + 1}, \qquad \Pi_{a,t} = \frac{\bar{d}_{\text{global}}+1}{\frac{\sum_{a'} P_{a'}\, d(t,a')}{\sum_{a'} P_{a'}} + 1}.$$

A direct decision-level diagnostic on `mgstd5` ($\xi = 0.6$, `H = 200`, `ADR-0007` driver; **model-internal, not calibrated**) reveals why $\delta$ barely moves aggregate outcomes:

| Setup | $\text{CV}(P_{\text{van}})$ | Top-10% $P_{\text{van}}$ | Median $\lvert\Pi - V\rvert / V$ | $\text{Corr}(V, \Pi)$ across 5 tiles | Decisions where $\arg\max V \neq \arg\max \Pi$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `M0`, `N = 20` | `0.116` | `0.117` | `0.13%` | **`0.9989`** | `6.7%` (`8/120`) |
| `M1`, `N = 20` | `0.423` | `0.150` | `3.05%` | **`0.9958`** | `10.8%` (`13/120`) |
| `M0`, `N = 50` | `0.182` | `0.132` | `3.96%` | **`0.9993`** | **`0.0%`** (`0/300`) |
| `M1`, `N = 50` | `0.396` | `0.154` | `4.23%` | **`0.9960`** | **`2.3%`** (`7/300`) |

Four interlocking causes keep $V_{a,t}$ and $\Pi_{a,t}$ virtually colinear ($r > 0.995$):

1. **Near-equal `prestige_vanishing` in `M0` + linear weighting:** Under slow depletion (`h = 0.02`) and closed cohorts (`M0`), prestige stays near the `0.10` equality floor (`CV = 0.12–0.18`), so normalized peer weights $P_{a'}/\bar{P} \approx 1$ make $d_{\text{own},P} \approx d_{\text{own}}$.
2. **Mentor–trainee spatial co-location in `M1`:** Turnover raises `CV(P_van)` to `0.40–0.42`, but that dispersion is largely tenure-driven (rookies start at `0`), and newcomers spawn directly on their supervisor's tile. Reweighting co-located members of the same cluster by $P_{a'}$ barely shifts its centroid.
3. **Global centroid averaging dilutes local "stars":** Inverting *after* averaging across all $N-1$ peers (`1 / (avg_d + 1)`) means a single nearby superstar moves $d_{\text{own},P}$ by only a fraction of a tile, washing out local star pull.
4. **Magnitude cancellation & symmetric terrain:** Dividing by $\sum P_{a'}$ cancels prestige scale completely, so $\delta$ only acts when *high-prestige stars* sit in a **different spatial direction** than *the crowd*. On homogeneous 2-peak `mgstd5`, both occupy the same two hills.

---

## 2. Candidate Options & Exploratory Probe Evidence

An isolated 6-seed diagnostic probe (`N = 20`, `H = 200`, `refill = off`; **model-internal, not calibrated**) tested how strongly $\delta = 0 \to \delta = 1$ shifts harvest $H$ and time-mean alignment $\text{Corr}(P_{\text{out}}, M^*)$ across candidate levers:

| Mechanism ($\delta = 0 \to \delta = 1$) | $\xi = 0.4$: $\Delta H$ / $\Delta\text{Corr}$ | $\xi = 0.8$: Harvest $H$ ($\delta = 0 \to 1$) | $\xi = 0.8$: $\text{Corr}(P_{\text{out}}, M^*)$ |
| :--- | :---: | :---: | :---: |
| **0. Baseline** (`M1`, `mgstd5`, centroid, $\eta = 1$) | `+0.000` / `+0.012` | `0.579 -> 0.580` (`+0.002`) | `+0.068 -> +0.065` (`-0.004`) |
| **1. Convex star centroid $P_{\text{van}}^6$** (`M1`, `mgstd5`) | `-0.002` / `-0.005` | `0.579 -> 0.606` (`+0.027`) | `+0.068 -> +0.086` (`+0.017`) |
| **2. Convex star centroid $P_{\text{van}}^6$** (`M0`, `noisypr5`) | `+0.003` / **`-0.120`** | `0.229 -> 0.207` (`-0.022`) | **`+0.382 -> +0.165` (`-0.217`)** |
| **3. Top-20% stars centroid** (`M0`, `mg6`) | `-0.006` / **`-0.103`** | `0.277 -> 0.296` (`+0.018`) | **`+0.213 -> +0.129` (`-0.084`)** |
| **4. Pairwise gravity** ($\kappa = 2$, $\eta = 1$, `M1`, `mgstd5`) | `-0.000` / `+0.010` | **`0.366 -> 0.409` (`+11.7%`)** | `+0.112 -> +0.132` (`+0.019`) |
| **5. Pairwise gravity** ($\kappa = 2$, $\eta = 3$, `M1`, `mgstd5`) | `+0.002` / `+0.012` | **`0.366 -> 0.419` (`+14.8%`)** | **`+0.112 -> +0.069` (`-0.043`)** |
| **6. Pairwise gravity** ($\kappa = 2$, $\eta = 3$, `M1`, `mg6`) | `+0.011` / `-0.026` | **`0.154 -> 0.186` (`+20.8%`)** | **`+0.175 -> +0.119` (`-0.056`)** |
| **7. Pairwise gravity** ($\kappa = 2$, $\eta = 3$, `M1`, `noisypr5`) | `+0.008` / `-0.037` | **`0.106 -> 0.143` (`+34.9%`)** | `+0.102 -> +0.096` (`-0.006`) |

### Option A — Retain Canonical `ADR-0006` Linear Centroid (Null / Robustness Framing)

- **Mechanism:** Keep $V_{a,t}$ and $\Pi_{a,t}$ unchanged; frame Figure 1b's verticality as an intentional **structural result** (*without extreme superstar skew or local gravity, popularity-chasing and prestige-chasing behave identically — only the aggregate social weight $\xi = 1 - \beta$ drives proxy failure*).
- **Pros:** Zero code churn; preserves exact continuity with `ADR-0006`, `CONT4`, and `CONT10`; drops $\delta$ as a nuisance parameter in Paper 1.
- **Cons:** Leaves $\delta$ visually inert in Figure 1b and throughout Paper 1.

### Option B — Convex "Superstar / Elite" Weighting inside Centroid $\Pi_{a,t}$ (Minimal `ADR-0006` Extension)

- **Mechanism:** Replace linear $P_{a'}$ inside $d_{\text{own},P}$ with convex star weights $w_{a'} = P_{a'}^{\eta}$ ($\eta \in [3, 6]$) or top-$k$ elite filtering (e.g., top 10%–20% of peers — "following field leaders rather than the average scientist").
- **Effect:** Minimal change to `centroid_visibility()`; breaks the `CV = 0.12` compression and opens a substantial **`-0.08` to `-0.22` alignment drop** on multi-peak/noisy grids (`mg6`, `noisypr5`), though harvest shifts on `mgstd5` stay modest (`+0.027`) because centroid averaging still dilutes local proximity.

### Option C — Local / Pairwise Gravity Visibility (`UE-0007`, Strongest Harvest & Alignment Lever)

- **Mechanism:** Replace global centroid averaging with inverse-distance gravity:
  $$V_{a,t}^{\text{grav}} = \frac{1}{N-1}\sum_{a' \neq a} \frac{1}{(d(t,a') + 1)^{\kappa}}, \qquad \Pi_{a,t}^{\text{grav}} = \frac{\sum_{a' \neq a} P_{a'}^{\eta}\,(d(t,a') + 1)^{-\kappa}}{\sum_{a' \neq a} P_{a'}^{\eta}}, \qquad \kappa = 2, \; \eta \in \{1, 3\}.$$
- **Effect:** Makes $\delta$ bite **even at linear $\eta = 1$ on plain `mgstd5`** (`+11.7%` harvest at $\xi = 0.8$), rising to **`+14.8%`–`+34.9%`** at $\eta = 3$ across all three landscapes while lowering merit alignment by `-0.043` to `-0.056`.
- **Substantive meaning:** Turns Figure 1b into a genuine 2D theoretical contrast between **blind crowd herding ($\delta = 0$)** and **star-following informational cascades ($\delta = 1$)**, where following high-prestige scientists acts as an epistemic cue toward richer peaks (higher harvest) even as it compresses merit alignment.
- **Trade-off:** Departs from `ADR-0006`'s globalized-centroid canonical form (`UE-0007` would be promoted) and requires re-anchoring `M0`/`M1` baseline curves (note baseline harvest at $\xi = 0.8$ shifts under gravity because local pull sharpens clustering).

### Option D — Induce a Spatial Wedge Between Stars/Elders and the Crowd

Complementary levers that separate *where prestige lives* from *where the crowd sits* (can be combined with Option B or C):

1. **Cumulative / slow-decay `prestige` inside $\Pi_{a,t}$:** Weighting $\Pi_{a,t}$ by cumulative `prestige` ($\gamma = 1$) instead of active `prestige_vanishing` pulls $\delta = 1$ agents toward **entrenched elders sitting on already-depleted old peaks** while younger explorers move to the frontier — testing **gerontocratic lock-in** directly.
2. **Stronger endogenous prestige skew:** Higher depletion rate $h$ or Matthew-effect credit sharing (`IE-0011`) widens `CV(P)` beyond `0.12`.
3. **Heterogeneous cohorts & multi-peak Figure 1b terrain:** Evaluating Figure 1b on `mg6` or `noisypr5` (and/or heterogeneous curiosity $c_i \sim U(0,1)$) separates high-$P$ pioneers from low-$P$ herds rather than collapsing both onto two identical Gaussian hills.

---

## 3. Proposed Next Step (If Option B, C, or D Is of Interest)

Before modifying `ADR-0006` or `sciencemodels/`, run a compact **2D Figure 1b prototype sweep** (10 seeds, $6 \times 5$ $(\xi, \delta)$ grid, `M1_fixed`, `mgstd5` + `noisypr5`, `off` + `random_cells`) contrasting four side-by-side plates:
1. Baseline `ADR-0006` linear centroid ($\eta = 1$, `prestige_vanishing`),
2. Option B: Convex star centroid ($\eta = 6$, `prestige_vanishing`),
3. Option C: Pairwise gravity ($\kappa = 2, \eta = 3$, `prestige_vanishing`),
4. Option D: Cumulative-elder star pull ($\eta = 4$, cumulative `prestige`),

reporting OLS tilt from vertical, $\Delta H(\delta: 0 \to 1)$, $\Delta\text{Corr}(P_{\text{out}}, M^*)$, and `collapse_index` so both co-Admirals can visually judge whether activating $\delta$ enriches the paper enough to amend `ADR-0006`.
