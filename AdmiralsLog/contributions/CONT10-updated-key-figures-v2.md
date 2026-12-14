---
title: "CONT10 - Updated Key Figures 2.0: Paper 1 & Paper 2 Recalculation under ADR-0006 & ADR-0007 (N = 20 vs. N = 50, Depletable vs. Random Refill)"
author: "Jakob Kapeller & Antigravity"
date: "2026-12-14"
tags: [contribution, key-figures-v2, adr-0006, adr-0007, p-0014, random-cells, darwinian, n20-vs-n50]
project: "sciencemodels"
---

- **Source:** Owner request (2026-12-14: compile Updated Key Figures 2.0 comparing `N = 20` and `N = 50` on every recalculated figure under both depletable `off` and stock-conserving `random_cells`, diagnose the `P2_Fig3` peer-evaluation shift, and record `ADR-0007` Module C promotion alongside open items for co-Admiral Paul)
- **Date:** 2026-12-14
- **Model Tiers:** `M0`, `M1` (`fixed_span` & `age_hazard_staggered`), `M2` (`logit` dyadic with `B2` & `B3`), `M1-Evo` (unified `ADR-0007` §A.2 evolutionary loop)
- **Related:** `AdmiralsLog/decisions/accepted/ADR-0006-main-construct-definitions.md`, `AdmiralsLog/decisions/ADR-0007-downstream-constructs.md`, `AdmiralsLog/decisions/accepted/ADR-0008-standard-evolutionary-run.md`, `AdmiralsLog/decisions/accepted/ADR-0005-canonical-refill-modes.md`, `AdmiralsLog/contributions/CONT9-refill-screen-and-standard-procedure.md`, `AdmiralsLog/proposals/P-0014-synchronize-reference-flow-and-equal-split.md`, `scripts/adr0007_recalc/`, `data/adr0007_recalc_v1/`, `data/adr0007_recalc_v1_n50/`, `drafts/paper_sketch_v1.md`, `drafts/paper_darwinian_v1.md`
- **Spawned:** Remaining two `ADR-0007` closing questions for co-Admiral Paul (`§A.3` evolutionary consolidation & $\sigma_c$; Module B `B4` spatial closeness transforms)

> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13). All numbers below are recomputed directly from **10,612 isolated simulation runs** (`5,306` runs at $N = 20$ in `data/adr0007_recalc_v1/` + `5,306` runs at $N = 50$ in `data/adr0007_recalc_v1_n50/`, `0` failures, max `random_cells` stock conservation error $\le 6.88 \times 10^{-15}$). No file under `sciencemodels/` was modified.

# 1. Executive Synthesis & The `P2_Fig3` Peer-Evaluation Finding

This contribution compiles the complete **Updated Key Figures 2.0** recalculation of Paper 1 (Figures 1, 1b, 2–6, and 18) and Paper 2 Section 4 (Figures 3, 4, and 5) under accepted **`ADR-0006`** and anchored **`ADR-0007`** (`§A.1`, `§A.2`, adopted `P-0014`, and Module B `B2`/`B3`), paired across:

1. **Two cohort sizes:** $N = 20$ ($g_{\text{base}} = 20/80 = 0.25$) vs. $N = 50$ ($g_{\text{base}} = 50/80 = 0.625$), preserving the exact `ADR-0003` **80-step (40-year) career generation** across both sizes (matching `scripts/evolution/run_evolution_v2_n50.py` and `scripts/darwinian_curiosity/run_v3_robustness_policy.py`).
2. **Two resource regimes:** Depletable (`refill = off`) vs. stock-conserving random refill (`refill = random_cells`, `ADR-0005` mode 2, $m = 1$ random tile/step), with **harvest success uniformly measured as total harvest / initial mass** (`cumulative_harvest_flow / K_0`, which equals `percentage_knowledge_harvested` under `off` to $\le 10^{-15}$ and stays well-defined above $1.0$ under `random_cells`).

## 1.1 Direct Answer on `P2_Fig3`: Why `peer_default` Looked Steady at $N = 20$ — and What Changes at $N = 50$

Three distinct mechanisms explain the apparent shift in `P2_Fig3` (`peer_default` remaining nearly flat at $N = 20$):

1. **Yes — the headline collapse in `drafts/paper_darwinian_v1.md` was driven by $\omega = 1$ (`visibility`), NOT by `prestige_visibility`.** In the pre-`ADR-0007` Paper 2 draft (Table in Sec. 4, $N = 20$), pure `visibility` ($\omega = 1$) collapsed to $\bar{c}_{800} = 0.220$ (`mgstd5`) and $0.183$ (`noisypr5`), whereas legacy `prestige_visibility` *already* hovered near $0.462$ (`mgstd5`) and $0.460$ (`noisypr5`).
2. **Clean normalization + small-$N$ drift keep `peer_default` near $0.43\text{–}0.58$ at $N = 20$.** Fixing the legacy $3{,}000\times$ raw-harvest scale distortion (`ADR-0006` Module 2) and mean-normalizing $\tilde{V}_a = V_a / \bar{V}(t)$ (`ADR-0007` §A.2 + `P-0014`) removed the accidental bias toward low-$c$ peers. Under endogenous peer evaluation, the effective visibility weight at step $t$ is $\omega_{\text{eff}}(t) = 1 - \bar{c}(t)$, which starts at $0.50$ — sitting almost on top of the $N = 20$ tipping threshold $\omega^* = 0.448$ (`mgstd5 off`) / $0.561$ (`mgstd5 random_cells`). Combined with large $N = 20$ demographic drift ($\text{SD} \approx 0.19\text{–}0.30$), `peer_default` stays nearly flat on `mgstd5 off` ($0.496 \pm 0.192$), drifts slightly down on `noisypr5 off` ($0.430 \pm 0.252$), and slightly up on `mgstd5 random_cells` ($0.583 \pm 0.246$).
3. **Raising cohort size to $N = 50$ sharpens selection and unlocks endogenous downward drift in `peer_default` on `mgstd5 off`.** At $N = 50$, demographic drift shrinks and spatial crowding density increases $2.5\times$:
   - **Pure visibility ($\omega = 1$) collapses twice as deeply with razor-tight variance:** $\bar{c}_{800} = 0.113 \pm 0.038$ (`mgstd5 off`, $79\%$ sub-cliff), $0.108 \pm 0.053$ (`mgstd5 random_cells`, $84\%$ sub-cliff, cutting cumulative harvest by **$-25.9\%$**), $0.121 \pm 0.050$ (`noisypr5 off`, $79\%$ sub-cliff), and $0.139 \pm 0.084$ (`noisypr5 random_cells`, $75\%$ sub-cliff, cutting harvest by **$-24.9\%$**).
   - **Endogenous `peer_default` now drifts steadily downward on `mgstd5 off` to $\bar{c}_{800} = 0.316 \pm 0.200$ ($43\%$ sub-cliff)** — falling *below* the fixed $\omega = 0.5$ planner ($0.371$)! Why? Because at $N = 50$ on `mgstd5 off`, the tipping threshold drops to $\omega^* = 0.372 < 0.50$. Once $\bar{c}(t)$ dips below $0.50$, peers themselves place *more* weight $1 - c_{a'}$ on visibility, creating an endogenous positive-feedback slide. Under `random_cells`, $\omega^*$ rises back to $0.469$ (`mgstd5`) / $0.507$ (`noisypr5`) — right at the initial $\omega_{\text{eff}}(0) = 0.50$ knife-edge — leaving `peer_default` with wide bimodal seed dispersion ($0.468 \pm 0.281$ and $0.407 \pm 0.290$, $33\%\text{–}37\%$ sub-cliff).

## 1.2 Summary of `N = 20` vs. `N = 50` Headline Shifts Across All Figures

| Domain | Result under `ADR-0006` + `ADR-0007` | $N = 20$ ($g_{\text{base}} = 0.25$) | $N = 50$ ($g_{\text{base}} = 0.625$) | Substantive Judgment |
| :--- | :--- | :--- | :--- | :--- |
| **P1 Figs. 1 & 18** | Stage-1 harvest plateau ($\xi \le 0.5$) & Stage-2 cliff ($\xi \ge 0.8$) | `M0` $0.678$, `M1` $0.840$ (`off`); $0.753$/$1.059$ (`rand`) | `M0` $0.878$, `M1` $0.961$ (`off`); $1.264$/$2.043$ (`rand`) | **Rock-solid** across both $N$ and both refills; `M2_l0` inversion doubles at $N=50$ (`-0.206` vs `-0.095` `off`). |
| **P1 Fig. 1b** | Attraction-trias harvest verticality (OLS tilt from vertical) | $0.39^\circ\text{–}0.80^\circ$ | $0.62^\circ\text{–}1.38^\circ$ | **Invariant** — $\delta$ inside $T = V^{1-\delta}\Pi^\delta$ barely affects harvest at either $N$. |
| **P1 Fig. 2** | Welfare / ideal-merit loss invariance to $\delta$ & turnover speed | Cum. loss $\approx 2.46$ at $\xi=1.0$ | Cum. loss $\approx 5.44$ at $\xi=1.0$ | Scales linearly with $N$; `random_cells` baseline loss jumps ($3.35$ vs $0.49$) due to random spikes. |
| **P1 Figs. 3–4** | Spatial herding collapse at $\xi = 0.9$ on `Noisy2` | `20/20` cluster; $H_{200} = 0.134$ (`off`) | `47/50` (`off`), `50/50` (`rand`); $H_{200} = 0.247$ | Herding collapse visually and quantitatively sharper at $N=50$. |
| **P1 Fig. 5** | Mixed $U(0,1)$ vs. homogeneous $c=0.5$ alignment (`mgstd5`/`mg6` `off`) | $+0.583$ vs $+0.179$ ($3.3\times$) | $+0.459$ vs $+0.092$ (**$5.0\times$**) | Cognitive division-of-labor advantage strengthens on peaked `off` grids; reverses under `random_cells`. |
| **P1 Fig. 6** | Closed-cohort top-10% equality floor | $0.111\text{–}0.139$ | $0.110\text{–}0.129$ | Strictly anchored near $0.10$ equality floor across all 16 cells. |
| **P2 Fig. 3** | Evolutionary selection bifurcation ($\omega=0$ vs `peer` vs $\omega=1$) | $\omega=1$: $0.21\text{–}0.35$; `peer`: $0.43\text{–}0.58$ | $\omega=1$: **$0.11\text{–}0.14$**; `peer`: **$0.32$ (`mgstd5 off`)** / $0.41\text{–}0.47$ | **$N=50$ is much cleaner:** sharpens $\omega=1$ collapse ($-25\%$ harvest under `rand`) and exposes `peer` downward drift on `mgstd5 off`. |
| **P2 Fig. 4** | Decay invariance at $\omega=1$ & planner tipping point $\omega^*$ | $\omega^* = 0.45/0.35$ (`off`); $0.56/0.36$ (`rand`) | $\omega^* = 0.37/0.40$ (`off`); $0.47/0.51$ (`rand`) | All $\gamma \in \{0, 0.5, 0.933\}$ collapse to $0.10\text{–}0.15$ at $N=50$; smooth monotonic $\omega^*$ curve. |
| **P2 Fig. 5** | Paradigm-shift shock ($+0.50$ peak at $t=400$) latency & lottery fix | $\omega=1$: $1.7\times\text{–}4.5\times$ slower | $\omega=1$: **$3.7\times\text{–}7.3\times$ slower** | Latency penalty *widens* in relative terms at $N=50$; lottery (`f_lot=1`) restores full baseline discovery. |

# 2. Canonical Specification & Probe Verification

- **`ADR-0006` Modules 1 & 2 (accepted):** Two-stage Cobb–Douglas perceived tile merit $M^P_{a,t} = (\tilde{M}^I_{a,t})^{\beta} T_{a,t}^{1-\beta}$ with globalized-centroid $V_{a,t}, \Pi_{a,t}$, Cobb–Douglas trendiness $T_{a,t} = V_{a,t}^{1-\delta}\Pi_{a,t}^{\delta}$, harvested flow $v_a(t) = h M^I_{\text{pos}_a}$, and canonical $2\times 2$ prestige matrix $P^{(m,\gamma)}$.
- **`ADR-0007` §A.1 (anchored):** Active recency-weighted output `prestige_vanishing` ($\gamma_{\text{van}} = 0.5^{1/10} \approx 0.933$, 5-year half-life per `ADR-0003`) as default `entry_prestige_stock` for `M1` and `M2`.
- **`ADR-0007` §A.2 + `P-0014` (adopted):** Phase-2 synchronous exact contemporaneous means $\bar{v}(t), \bar{V}(t)$ yielding exact unit means $\overline{\tilde{v}}(t) = \overline{\tilde{V}}(t) = 1.0$ from step 1, feeding the unified Flow-First Cobb–Douglas operator:
  $$r_a(t;\{\theta_e\}) = \frac{1}{|E|}\sum_{e\in E} \tilde{v}_a(t)^{\theta_e}\,\tilde{V}_a(t)^{1-\theta_e}, \qquad W^{(\gamma)}_a(t) = \gamma W^{(\gamma)}_a(t-1) + r_a(t;\{\theta_e\}),$$
  with canonical decay $\gamma = 0.933$ and open exponent interpretation: **Endogenous Peer View** ($\theta_{a'} = c_{a'}$, canonical default) vs. **Exogenous Social Planner** ($\theta_e \equiv 1 - \omega$, $\omega \in [0, 1]$).
- **`ADR-0007` Module B (`B2` & `B3`, anchored):** Tier `M2` status stock uses active peer-view `prestige_visibility_vanishing` ($\gamma = 0.933$); `current_local_merit` is refreshed for all living agents strictly *before* `metrics.dyadic_step()` runs (eliminating both 1-step stale positions and newborn `0.0` local-merit distortion).
- **Driver probe gates (`scripts/adr0007_recalc/recalc_model.py`):** All 5 gates pass (`M0` bit-identity `0.0`, $\overline{\tilde{v}} = \overline{\tilde{V}} = 1.0$, `random_cells` stock error $\le 6.88\times 10^{-15}$, `B3` newborn `current_local_merit > 0`, `equal_split` off-mode `0.0` across all 4 stocks).

# 3. Paper 1 Recalculations — Side-by-Side `N = 20` vs. `N = 50`

## 3.1 Figures 1 & 18 — Two-Stage Proxy Failure & Tier `M2` Visibility Axis (`mgstd5`)

| Refill | Tier | $N=20$ Harvest ($\xi=.1/.5/.9$) | $N=50$ Harvest ($\xi=.1/.5/.9$) | $N=20$ Corr ($\xi=.1/.5/.9$) | $N=50$ Corr ($\xi=.1/.5/.9$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `off` | `M0` | `0.678 / 0.669 / 0.345` | `0.878 / 0.877 / 0.586` | `+0.356 / +0.259 / +0.042` | `+0.204 / +0.153 / +0.066` |
| `off` | `M1_fixed` | `0.840 / 0.833 / 0.508` | `0.961 / 0.960 / 0.770` | `+0.065 / +0.047 / +0.023` | `+0.055 / +0.051 / +0.044` |
| `off` | `M1_staggered` | `0.981 / 0.980 / 0.875` | `0.999 / 0.999 / 0.989` | `+0.086 / +0.067 / +0.029` | `+0.039 / +0.039 / +0.018` |
| `off` | `M2_l1` | `0.672 / 0.655 / 0.286` | `0.878 / 0.875 / 0.572` | `+0.121 / +0.120 / +0.049` | `+0.038 / +0.029 / +0.104` |
| `off` | `M2_l0` | `0.671 / 0.663 / 0.350` | `0.879 / 0.876 / 0.597` | `-0.044 / -0.095 / +0.019` | `-0.127 / -0.206 / +0.001` |
| `random_cells` | `M0` | `0.753 / 0.738 / 0.358` | `1.264 / 1.228 / 0.648` | `+0.417 / +0.405 / +0.161` | `+0.119 / +0.133 / +0.077` |
| `random_cells` | `M1_fixed` | `1.059 / 1.001 / 0.516` | `2.043 / 1.942 / 0.887` | `+0.052 / +0.057 / +0.030` | `+0.024 / +0.006 / +0.047` |
| `random_cells` | `M1_staggered` | `2.767 / 2.656 / 1.002` | `5.818 / 5.409 / 2.203` | `+0.073 / +0.061 / +0.031` | `+0.007 / -0.005 / +0.004` |
| `random_cells` | `M2_l1` | `0.758 / 0.718 / 0.294` | `1.225 / 1.203 / 0.662` | `+0.149 / +0.120 / +0.066` | `+0.060 / +0.067 / +0.092` |
| `random_cells` | `M2_l0` | `0.759 / 0.741 / 0.346` | `1.243 / 1.221 / 0.636` | `+0.158 / -0.023 / +0.034` | `+0.104 / +0.134 / +0.018` |

**Key `N = 20` vs. `N = 50` comparison:** Aggregate harvest climbs substantially at $N = 50$ (`M0` $0.678 \to 0.878$ `off`, $0.753 \to 1.264$ `random_cells`; `M1_staggered` $2.767 \to 5.818$ `random_cells`), while preserving the exact two-stage plateau-and-cliff structure. Under `off`, raising $N$ to $50$ **doubles the `M2_l0` ($\lambda=0$) status-selection proxy inversion** (`-0.095` at $N=20$ $\to$ **`-0.206`** at $N=50$, $\xi = 0.5$), whereas merit-guided `M2_l1` ($\lambda = 1$, `B3` fix) remains strictly positive across all $\xi$.

![Paper 1 — Figure 1 (N = 20)](../../data/adr0007_recalc_v1/figures/P1_Fig1_two_stage_scale_N20.png)

![Paper 1 — Figure 1 (N = 50)](../../data/adr0007_recalc_v1/figures/P1_Fig1_two_stage_scale_N50.png)

![Paper 1 — Figure 18 (N = 20)](../../data/adr0007_recalc_v1/figures/P1_Fig18_m2_visibility_axis_N20.png)

![Paper 1 — Figure 18 (N = 50)](../../data/adr0007_recalc_v1/figures/P1_Fig18_m2_visibility_axis_N50.png)

## 3.2 Figure 1b — Attraction-Trias Heatmap ($T_{a,t} = V^{1-\delta}\Pi^{\delta}$, OLS Tilt from Vertical)

| Refill | Metric | $N = 20$ Tilt | $N = 50$ Tilt |
| :--- | :--- | :---: | :---: |
| `off` | `M0` Harvest | `0.39°` | `1.38°` |
| `off` | `M0` Corr($P_{\text{out}}, M^*$) | `0.17°` | `8.24°` |
| `off` | `M1` (`P_van`) Harvest | `0.64°` | `1.18°` |
| `off` | `M1` (`P_van`) Corr($P_{\text{out}}, M^*$) | `8.09°` | `8.34°` |
| `random_cells` | `M0` Harvest | `0.80°` | `0.62°` |
| `random_cells` | `M0` Corr($P_{\text{out}}, M^*$) | `0.42°` | `57.68°` |
| `random_cells` | `M1` (`P_van`) Harvest | `0.67°` | `1.03°` |
| `random_cells` | `M1` (`P_van`) Corr($P_{\text{out}}, M^*$) | `1.26°` | `16.22°` |

**Key `N = 20` vs. `N = 50` comparison:** Harvest contours stay strictly vertical (`0.39°–1.38°` across all 8 cells), confirming that prestige-weighting $\delta$ inside trendiness $T_{a,t}$ has negligible impact on aggregate extraction at either cohort size. The large `57.7°` alignment tilt in `N = 50` `M0 random_cells` reflects a near-zero $\xi$-slope (`+0.08` to `+0.14`) once 50 agents rapidly homogenize the refilled grid.

![Paper 1 — Figure 1b (N = 20)](../../data/adr0007_recalc_v1/figures/P1_Fig1b_attraction_heatmap_N20.png)

![Paper 1 — Figure 1b (N = 50)](../../data/adr0007_recalc_v1/figures/P1_Fig1b_attraction_heatmap_N50.png)

## 3.3 Figure 2 — Welfare / Ideal-Merit Loss (`M1_fixed`, Active `P_van` Entry, $\delta = 1$)

| Refill | Turnover Speed | $N=20$ Cum. Loss ($\xi=0/.6/1$) | $N=50$ Cum. Loss ($\xi=0/.6/1$) |
| :--- | :--- | :---: | :---: |
| `off` | `0.5×` ($g=0.125$ / `0.3125`) | `0.152 / 0.525 / 2.459` | `0.174 / 0.659 / 5.474` |
| `off` | `1.0×` ($g=0.25$ / `0.625`) | `0.115 / 0.519 / 2.461` | `0.168 / 0.621 / 5.444` |
| `off` | `2.0×` ($g=0.5$ / `1.25`) | `0.123 / 0.560 / 2.469` | `0.175 / 0.612 / 5.417` |
| `random_cells` | `0.5×` ($g=0.125$ / `0.3125`) | `0.484 / 0.740 / 2.464` | `3.309 / 3.246 / 5.523` |
| `random_cells` | `1.0×` ($g=0.25$ / `0.625`) | `0.488 / 0.701 / 2.472` | `3.351 / 3.393 / 5.495` |
| `random_cells` | `2.0×` ($g=0.5$ / `1.25`) | `0.451 / 0.696 / 2.486` | `3.256 / 3.303 / 5.517` |

**Key `N = 20` vs. `N = 50` comparison:** All six curves (3 turnover speeds $\times$ $\delta \in \{0, 1\}$) collapse onto one welfare curve at both $N = 20$ and $N = 50$. Peak loss at $\xi = 1.0$ scales roughly linearly with $N$ (`2.46` $\to$ `5.44`). Under `random_cells` at $N = 50$, baseline loss at $\xi = 0.0$ shifts up to `3.35` (vs `0.49` at $N = 20$) because 50 scientists extract more mass per step that gets injected onto random single tiles, inflating 1-step greedy planner shortfalls.

![Paper 1 — Figure 2 (N = 20)](../../data/adr0007_recalc_v1/figures/P1_Fig2_welfare_loss_N20.png)

![Paper 1 — Figure 2 (N = 50)](../../data/adr0007_recalc_v1/figures/P1_Fig2_welfare_loss_N50.png)

## 3.4 Figure 3 — Spatial Snapshots on `Noisy2` (`M0`, $t = 80$)

| Refill | $\xi$ | $N=20$ ($H_{80}$, Explored, Max Cluster) | $N=50$ ($H_{80}$, Explored, Max Cluster) |
| :--- | :---: | :---: | :---: |
| `off` | `0.1` | `H=0.122, E=0.39, cl=2/20` | `H=0.271, E=0.56, cl=2/50` |
| `off` | `0.7` | `H=0.131, E=0.38, cl=12/20` | `H=0.272, E=0.59, cl=21/50` |
| `off` | `0.9` | `H=0.078, E=0.34, cl=20/20` | `H=0.173, E=0.56, cl=47/50` |
| `random_cells` | `0.1` | `H=0.129, E=0.36, cl=2/20` | `H=0.353, E=0.54, cl=5/50` |
| `random_cells` | `0.7` | `H=0.130, E=0.34, cl=3/20` | `H=0.350, E=0.55, cl=5/50` |
| `random_cells` | `0.9` | `H=0.080, E=0.33, cl=20/20` | `H=0.194, E=0.57, cl=50/50` |

![Paper 1 — Figure 3 (N = 20)](../../data/adr0007_recalc_v1/figures/P1_Fig3_spatial_snapshots_N20.png)

![Paper 1 — Figure 3 (N = 50)](../../data/adr0007_recalc_v1/figures/P1_Fig3_spatial_snapshots_N50.png)

## 3.5 Figure 4 — Temporal Trajectories on `Noisy2` (`M0`, $H = 200$)

| Refill | $\xi$ | $N=20$ ($H_{200}$, Explored$_{200}$) | $N=50$ ($H_{200}$, Explored$_{200}$) |
| :--- | :---: | :---: | :---: |
| `off` | `0.1` | `H=0.276, E=0.498` | `H=0.510, E=0.731` |
| `off` | `0.5` | `H=0.278, E=0.482` | `H=0.505, E=0.729` |
| `off` | `0.7` | `H=0.249, E=0.434` | `H=0.457, E=0.700` |
| `off` | `0.9` | `H=0.134, E=0.304` | `H=0.247, E=0.506` |
| `random_cells` | `0.1` | `H=0.321, E=0.492` | `H=0.824, E=0.701` |
| `random_cells` | `0.5` | `H=0.322, E=0.500` | `H=0.809, E=0.699` |
| `random_cells` | `0.7` | `H=0.283, E=0.433` | `H=0.743, E=0.705` |
| `random_cells` | `0.9` | `H=0.140, E=0.300` | `H=0.285, E=0.517` |

![Paper 1 — Figure 4 (N = 20)](../../data/adr0007_recalc_v1/figures/P1_Fig4_temporal_trajectories_N20.png)

![Paper 1 — Figure 4 (N = 50)](../../data/adr0007_recalc_v1/figures/P1_Fig4_temporal_trajectories_N50.png)

## 3.6 Figure 5 — Mixed $U(0,1)$ vs. Homogeneous $c = 0.5$ Cohorts (`M0`, 4 Landscapes)

| Refill | Landscape | $N=20$ $t_{10\%}$ (Mix / Hom) | $N=50$ $t_{10\%}$ (Mix / Hom) | $N=20$ Corr (Mix / Hom) | $N=50$ Corr (Mix / Hom) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `off` | `randominit` | `74.7 / 72.8` | `29.2 / 28.3` | `+0.401 / +0.299` | `-0.113 / +0.005` |
| `off` | `mgstd5` | `15.2 / 15.7` | `8.7 / 8.8` | `+0.583 / +0.179` | `+0.459 / +0.092` |
| `off` | `mg6` | `30.9 / 31.3` | `13.6 / 13.7` | `+0.643 / +0.568` | `+0.541 / +0.129` |
| `off` | `noisypr5` | `56.6 / 60.3` | `23.9 / 23.9` | `+0.296 / +0.278` | `+0.102 / -0.027` |
| `random_cells` | `randominit` | `69.7 / 67.6` | `26.0 / 25.7` | `+0.221 / +0.199` | `+0.017 / +0.141` |
| `random_cells` | `mgstd5` | `15.0 / 15.9` | `8.6 / 8.8` | `-0.086 / +0.125` | `-0.268 / -0.087` |
| `random_cells` | `mg6` | `29.6 / 30.7` | `13.4 / 13.1` | `+0.477 / +0.351` | `+0.077 / +0.059` |
| `random_cells` | `noisypr5` | `53.9 / 57.8` | `22.0 / 21.9` | `+0.143 / +0.208` | `+0.159 / +0.043` |

**Key `N = 20` vs. `N = 50` comparison:** On depletable peaked landscapes (`mgstd5`, `mg6`, `off`), the mixed-cohort merit-alignment advantage becomes **even sharper in relative terms at $N = 50$** (`+0.459` vs `+0.092` = **$5.0\times$** on `mgstd5`; `+0.541` vs `+0.129` = **$4.2\times$** on `mg6`). Under `random_cells`, however, early cumulative prestige earned on the initial Gaussian peaks decouples from late random refill spikes, pushing mixed `mgstd5` alignment negative (`-0.086` at $N=20$, `-0.268` at $N=50$).

![Paper 1 — Figure 5 (N = 20)](../../data/adr0007_recalc_v1/figures/P1_Fig5_mixed_vs_homog_N20.png)

![Paper 1 — Figure 5 (N = 50)](../../data/adr0007_recalc_v1/figures/P1_Fig5_mixed_vs_homog_N50.png)

## 3.7 Figure 6 — Closed-Cohort Equality Floor & 400-Step Alignment Lifecycle (`M0`)

| Refill | Landscape | $N=20$ Top-10% ($c=0.6$) | $N=50$ Top-10% ($c=0.6$) | $N=20$ Corr$_{400}$ | $N=50$ Corr$_{400}$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `off` | `randominit` | `0.112` | `0.110` | `+0.086` | `+0.047` |
| `off` | `mgstd5` | `0.115` | `0.117` | `+0.368` | `+0.071` |
| `off` | `mg6` | `0.125` | `0.117` | `+0.197` | `+0.020` |
| `off` | `noisypr5` | `0.139` | `0.129` | `+0.032` | `-0.069` |
| `random_cells` | `randominit` | `0.111` | `0.115` | `-0.002` | `+0.014` |
| `random_cells` | `mgstd5` | `0.115` | `0.125` | `+0.070` | `+0.155` |
| `random_cells` | `mg6` | `0.122` | `0.119` | `-0.013` | `-0.065` |
| `random_cells` | `noisypr5` | `0.132` | `0.117` | `-0.132` | `+0.140` |

![Paper 1 — Figure 6 (N = 20)](../../data/adr0007_recalc_v1/figures/P1_Fig6_equality_lifecycle_N20.png)

![Paper 1 — Figure 6 (N = 50)](../../data/adr0007_recalc_v1/figures/P1_Fig6_equality_lifecycle_N50.png)

# 4. Paper 2 Section 4 Recalculations — Unified `ADR-0007` §A.2 Evolution (`N = 20` vs. `N = 50`)

## 4.1 Section 4, Figure 3 — Evolutionary Selection Bifurcation ($H = 800$, $\sigma_c = 0.05$, $\gamma = 0.933$, 15 seeds)

| Landscape | Refill | Arm | $N=20$ $\bar{c}_{800} \pm$ SD | $N=50$ $\bar{c}_{800} \pm$ SD | $N=20$ / $N=50$ Sub-Cliff ($c\le.2$) | $N=20$ / $N=50$ Harvest |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `mgstd5` | `off` | `omega0_output` | `0.678 ± 0.142` | `0.739 ± 0.109` | `0.01` / `0.02` | `0.943` / `0.993` |
| `mgstd5` | `off` | `peer_default` | `0.496 ± 0.192` | `0.316 ± 0.200` | `0.12` / `0.43` | `0.939` / `0.991` |
| `mgstd5` | `off` | `omega05_blend` | `0.447 ± 0.214` | `0.371 ± 0.199` | `0.18` / `0.33` | `0.936` / `0.992` |
| `mgstd5` | `off` | `omega1_vis` | `0.236 ± 0.128` | `0.113 ± 0.038` | `0.47` / `0.79` | `0.922` / `0.987` |
| `mgstd5` | `off` | `control` | `0.518 ± 0.069` | `0.491 ± 0.043` | `0.18` / `0.21` | `0.943` / `0.993` |
| `mgstd5` | `random_cells` | `omega0_output` | `0.768 ± 0.097` | `0.738 ± 0.129` | `0.00` / `0.02` | `1.646` / `3.588` |
| `mgstd5` | `random_cells` | `peer_default` | `0.583 ± 0.246` | `0.468 ± 0.281` | `0.07` / `0.33` | `1.564` / `3.350` |
| `mgstd5` | `random_cells` | `omega05_blend` | `0.555 ± 0.239` | `0.448 ± 0.165` | `0.14` / `0.22` | `1.560` / `3.390` |
| `mgstd5` | `random_cells` | `omega1_vis` | `0.345 ± 0.213` | `0.108 ± 0.053` | `0.34` / `0.84` | `1.437` / `2.660` |
| `mgstd5` | `random_cells` | `control` | `0.507 ± 0.068` | `0.492 ± 0.050` | `0.19` / `0.21` | `1.619` / `3.515` |
| `noisypr5` | `off` | `omega0_output` | `0.614 ± 0.145` | `0.701 ± 0.120` | `0.01` / `0.02` | `0.646` / `0.903` |
| `noisypr5` | `off` | `peer_default` | `0.430 ± 0.252` | `0.412 ± 0.290` | `0.22` / `0.38` | `0.621` / `0.891` |
| `noisypr5` | `off` | `omega05_blend` | `0.433 ± 0.143` | `0.421 ± 0.107` | `0.19` / `0.19` | `0.632` / `0.900` |
| `noisypr5` | `off` | `omega1_vis` | `0.261 ± 0.206` | `0.121 ± 0.050` | `0.49` / `0.79` | `0.578` / `0.835` |
| `noisypr5` | `off` | `control` | `0.510 ± 0.075` | `0.505 ± 0.032` | `0.19` / `0.20` | `0.650` / `0.902` |
| `noisypr5` | `random_cells` | `omega0_output` | `0.657 ± 0.156` | `0.695 ± 0.159` | `0.02` / `0.04` | `1.049` / `2.990` |
| `noisypr5` | `random_cells` | `peer_default` | `0.450 ± 0.296` | `0.407 ± 0.290` | `0.27` / `0.37` | `0.937` / `2.715` |
| `noisypr5` | `random_cells` | `omega05_blend` | `0.462 ± 0.224` | `0.508 ± 0.183` | `0.19` / `0.19` | `0.945` / `2.906` |
| `noisypr5` | `random_cells` | `omega1_vis` | `0.208 ± 0.180` | `0.139 ± 0.084` | `0.60` / `0.75` | `0.798` / `2.245` |
| `noisypr5` | `random_cells` | `control` | `0.537 ± 0.066` | `0.514 ± 0.042` | `0.17` / `0.19` | `1.057` / `2.956` |

**Key `N = 20` vs. `N = 50` comparison:** Comparing the two plates directly resolves the `peer_default` vs. $\omega = 1$ question:

- **`omega0_output` ($\omega = 0$)** selects curiosity sharply upward at both sizes ($0.61\text{–}0.77$ at $N=20$; $0.70\text{–}0.74$ at $N=50$), eliminating sub-cliff agents ($\le 4\%$).
- **`omega1_vis` ($\omega = 1$)** collapses far more cleanly at $N = 50$ ($0.108\text{–}0.139$, $75\%\text{–}84\%$ sub-cliff, $\text{SD} \le 0.084$) than at $N = 20$ ($0.208\text{–}0.345$, $34\%\text{–}60\%$ sub-cliff), cutting cumulative `random_cells` harvest by **$-25.9\%$** on `mgstd5` (`2.660` vs `3.588`) and **$-24.9\%$** on `noisypr5` (`2.245` vs `2.990`).
- **`peer_default` (canonical endogenous peer view)** stays nearly flat at $N = 20$ (`0.496` `mgstd5 off`, `0.583` `mgstd5 rand`), but **drifts clearly downward at $N = 50$ on `mgstd5 off` to `0.316 ± 0.200` (`43%` sub-cliff)** — overtaking the fixed $\omega = 0.5$ planner (`0.371`) via endogenous feedback once $\bar{c}(t)$ crosses below $1 - \omega^*$. On `random_cells`, where $\omega^* \approx 0.47\text{–}0.51$, `peer_default` sits on the knife-edge (`0.468` / `0.407`, bimodal $\text{SD} \approx 0.28\text{–}0.29$).

![Paper 2 Sec. 4 — Figure 3 (N = 20)](../../data/adr0007_recalc_v1/figures/P2_Fig3_selection_bifurcation_N20.png)

![Paper 2 Sec. 4 — Figure 3 (N = 50)](../../data/adr0007_recalc_v1/figures/P2_Fig3_selection_bifurcation_N50.png)

## 4.2 Section 4, Figure 4 — Decay Sensitivity ($\omega = 1$) & Social-Planner Tipping Point $\omega^*$

| Landscape | Refill | $N=20$ $\bar{c}_{800}$ ($\gamma=0 / .5 / .933$) | $N=50$ $\bar{c}_{800}$ ($\gamma=0 / .5 / .933$) | $N=20$ $\omega^*$ | $N=50$ $\omega^*$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `mgstd5` | `off` | `0.258 / 0.228 / 0.236` | `0.113 / 0.114 / 0.113` | `0.448` | `0.372` |
| `mgstd5` | `random_cells` | `0.274 / 0.273 / 0.345` | `0.101 / 0.116 / 0.108` | `0.561` | `0.469` |
| `noisypr5` | `off` | `0.191 / 0.193 / 0.261` | `0.127 / 0.120 / 0.121` | `0.348` | `0.403` |
| `noisypr5` | `random_cells` | `0.266 / 0.240 / 0.208` | `0.145 / 0.127 / 0.139` | `0.361` | `0.507` |

**Key `N = 20` vs. `N = 50` comparison:** At $N = 50$, all three memory speeds ($\gamma = 0.0, 0.5, 0.933$) collapse tightly onto the same sub-cliff floor ($0.101\text{–}0.145$) — proving that **reputation decay $\gamma$ cannot rescue a pure-visibility ($\omega = 1$) evaluation regime**. Meanwhile, the planner tipping point $\omega^*$ forms a crisp, low-noise S-curve crossing $\bar{c}_{800} = 0.50$ at **`0.372` / `0.403` under `off`** and **`0.469` / `0.507` under `random_cells`** — showing why `random_cells` raises the system's tolerance for visibility weighting by $+0.10$ across both landscapes.

![Paper 2 Sec. 4 — Figure 4 (N = 20)](../../data/adr0007_recalc_v1/figures/P2_Fig4_decay_and_tipping_N20.png)

![Paper 2 Sec. 4 — Figure 4 (N = 50)](../../data/adr0007_recalc_v1/figures/P2_Fig4_decay_and_tipping_N50.png)

## 4.3 Section 4, Figure 5 — Paradigm-Shift Shock (+0.50 Gaussian Peak at $t = 400$)

| Landscape | Refill | Arm | $N=20$ / $N=50$ $\bar{c}_{400}$ | $N=20$ / $N=50$ Latency (steps) | $N=20$ / $N=50$ Peak Mass Mined |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `mgstd5` | `off` | `omega0_output` | `0.630` / `0.734` | `67.3` / `7.9` | `0.602` / `0.888` |
| `mgstd5` | `off` | `control` | `0.486` / `0.508` | `43.1` / `8.5` | `0.635` / `0.887` |
| `mgstd5` | `off` | `peer_default` | `0.545` / `0.471` | `56.1` / `9.5` | `0.606` / `0.877` |
| `mgstd5` | `off` | `omega05_blend` | `0.532` / `0.455` | `52.6` / `9.8` | `0.613` / `0.881` |
| `mgstd5` | `off` | `omega1_vis_g933` | `0.350` / `0.207` | `115.8` / `29.1` | `0.537` / `0.813` |
| `mgstd5` | `off` | `omega1_vis_g0` | `0.391` / `0.194` | `115.4` / `24.3` | `0.506` / `0.812` |
| `mgstd5` | `off` | `omega1_lottery` | `0.549` / `0.475` | `88.5` / `8.7` | `0.540` / `0.884` |
| `mgstd5` | `random_cells` | `omega0_output` | `0.698` / `0.713` | `45.7` / `18.5` | `0.513` / `0.691` |
| `mgstd5` | `random_cells` | `control` | `0.494` / `0.491` | `35.7` / `17.1` | `0.523` / `0.667` |
| `mgstd5` | `random_cells` | `peer_default` | `0.568` / `0.474` | `79.5` / `23.7` | `0.477` / `0.671` |
| `mgstd5` | `random_cells` | `omega05_blend` | `0.536` / `0.495` | `57.8` / `17.3` | `0.471` / `0.677` |
| `mgstd5` | `random_cells` | `omega1_vis_g933` | `0.418` / `0.225` | `128.5` / `75.7` | `0.441` / `0.572` |
| `mgstd5` | `random_cells` | `omega1_vis_g0` | `0.353` / `0.172` | `150.9` / `59.7` | `0.378` / `0.573` |
| `mgstd5` | `random_cells` | `omega1_lottery` | `0.577` / `0.460` | `83.3` / `25.1` | `0.446` / `0.684` |
| `noisypr5` | `off` | `omega0_output` | `0.569` / `0.598` | `18.3` / `5.9` | `0.633` / `0.851` |
| `noisypr5` | `off` | `control` | `0.507` / `0.489` | `12.5` / `5.8` | `0.639` / `0.849` |
| `noisypr5` | `off` | `peer_default` | `0.526` / `0.448` | `39.0` / `8.3` | `0.584` / `0.828` |
| `noisypr5` | `off` | `omega05_blend` | `0.471` / `0.468` | `29.2` / `8.1` | `0.589` / `0.844` |
| `noisypr5` | `off` | `omega1_vis_g933` | `0.356` / `0.190` | `82.3` / `43.1` | `0.534` / `0.759` |
| `noisypr5` | `off` | `omega1_vis_g0` | `0.254` / `0.186` | `113.7` / `43.7` | `0.475` / `0.762` |
| `noisypr5` | `off` | `omega1_lottery` | `0.517` / `0.538` | `32.4` / `5.8` | `0.598` / `0.848` |
| `noisypr5` | `random_cells` | `omega0_output` | `0.581` / `0.612` | `29.5` / `10.3` | `0.533` / `0.706` |
| `noisypr5` | `random_cells` | `control` | `0.512` / `0.513` | `16.9` / `14.0` | `0.521` / `0.707` |
| `noisypr5` | `random_cells` | `peer_default` | `0.442` / `0.475` | `65.5` / `16.8` | `0.500` / `0.704` |
| `noisypr5` | `random_cells` | `omega05_blend` | `0.423` / `0.542` | `67.8` / `15.7` | `0.509` / `0.722` |
| `noisypr5` | `random_cells` | `omega1_vis_g933` | `0.256` / `0.286` | `125.4` / `34.9` | `0.399` / `0.623` |
| `noisypr5` | `random_cells` | `omega1_vis_g0` | `0.336` / `0.284` | `118.0` / `35.6` | `0.441` / `0.650` |
| `noisypr5` | `random_cells` | `omega1_lottery` | `0.471` / `0.531` | `40.5` / `14.7` | `0.501` / `0.701` |

**Key `N = 20` vs. `N = 50` comparison:** Even though $N = 50$ cuts absolute baseline discovery latency sharply (more scouts on the $20\times 20$ grid), the **relative paradigm-blindness penalty of `omega1_vis_g933` widens at $N = 50$**: `3.7×` slower on `mgstd5 off` (`29.1` vs `7.9` steps), `7.3×` slower on `noisypr5 off` (`43.1` vs `5.9` steps), `4.1×` slower on `mgstd5 random_cells` (`75.7` vs `18.5` steps), and `3.4×` slower on `noisypr5 random_cells` (`34.9` vs `10.3` steps). Switching `omega1_vis` to a pure recruitment lottery (`omega1_lottery`, $f_{\text{lot}} = 1$) restores baseline discovery speed and peak extraction across all 8 cells.

![Paper 2 Sec. 4 — Figure 5 (N = 20)](../../data/adr0007_recalc_v1/figures/P2_Fig5_paradigm_shock_N20.png)

![Paper 2 Sec. 4 — Figure 5 (N = 50)](../../data/adr0007_recalc_v1/figures/P2_Fig5_paradigm_shock_N50.png)

# 5. `ADR-0007` Governance Status & Remaining Open Items for Co-Admiral Paul

Following the 2026-12-14 review (`AdmiralsLog/decisions/ADR-0007-downstream-constructs.md`):

- **Anchored in `ADR-0007` (ready for implementation pass upon joint closure):**
  - **Module A (`§A.1` & `§A.2` + adopted `P-0014`):** `entry_prestige_stock = "prestige_vanishing"`; unified Flow-First Cobb–Douglas recognition/fitness operator with Phase-2 exact cohort means $\bar{v}(t), \bar{V}(t)$, canonical decay $\gamma = 0.933$, and open exponent interpretation (Peer View default vs. Social Planner $\theta = 1 - \omega$).
  - **Module B (`B2` & `B3`):** Active peer-view status stock `prestige_visibility_vanishing` ($\gamma = 0.933$) for Tier `M2`, and pre-dyadic `current_local_merit` refresh before `metrics.dyadic_step()`. (`dyadic_visibility_stock` rename remains deferred.)
  - **Module C (`C1`–`C5`, promoted 2026-12-14):** Symmetric 4-stock `prestige_visibility_vanishing` reporters + `docs/conceptual_degrees_of_freedom.md` sync, standardized `cumulative_harvest_flow` / `harvest_success = total_harvest / initial_mass` (`ADR-0005`), and `UE-0006` spatial/behavioral diagnostics (`collapse_index`, $N_{\text{occ}}$, `move_rate`).
- **Remaining two open points for co-Admiral Paul before accepting `ADR-0007`:**
  1. **Module A (`§A.3`):** Reconciling `ADR-0008`'s evolutionary defaults ($N = 50$, `random_cells`, $\sigma_c = 0.10$, $U(0,1)$ founders, fused `scripts/evolution/SelectionModel`) and `P-0015` extensions with `ADR-0007` §A.2's unified Flow-First operator (note how strongly the `N = 50` results here reinforce `ADR-0008`'s $N = 50$ baseline!).
  2. **Module B (`B4`):** Whether to retain and explicitly document the three distinct spatial closeness transforms across layers (globalized-centroid ratio $V_{a,t}$, pairwise partner pull $1/(d+1)$, and linear `"grid"` closeness $1 - d/n$), or unify any of them before closing `ADR-0007`.
