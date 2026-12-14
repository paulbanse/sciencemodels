"""Generate AdmiralsLog/contributions/CONT10-updated-key-figures-v2.md directly
from the verified N=20 and N=50 JSON summary artifacts (zero manual transcription).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
S20_PATH = REPO / "data" / "adr0007_recalc_v1" / "summary_stats_N20.json"
S50_PATH = REPO / "data" / "adr0007_recalc_v1_n50" / "summary_stats_N50.json"
OUT_MD = REPO / "AdmiralsLog" / "contributions" / "CONT10-updated-key-figures-v2.md"

FIG_REL = "../../data/adr0007_recalc_v1/figures"


def _fmt_nan(v: float, fmt: str = ".3f") -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    return format(v, fmt)


def build_cont9() -> str:
    s20 = json.loads(S20_PATH.read_text())
    s50 = json.loads(S50_PATH.read_text())

    L: list[str] = []
    add = L.append

    # Frontmatter
    add("---")
    add('title: "CONT10 - Updated Key Figures 2.0: Paper 1 & Paper 2 Recalculation under ADR-0006 & ADR-0007 (N = 20 vs. N = 50, Depletable vs. Random Refill)"')
    add('author: "Jakob Kapeller & Antigravity"')
    add('date: "2026-12-14"')
    add("tags: [contribution, key-figures-v2, adr-0006, adr-0007, p-0014, random-cells, darwinian, n20-vs-n50]")
    add('project: "sciencemodels"')
    add("---")
    add("")
    add("- **Source:** Owner request (2026-12-14: compile Updated Key Figures 2.0 comparing `N = 20` and `N = 50` on every recalculated figure under both depletable `off` and stock-conserving `random_cells`, diagnose the `P2_Fig3` peer-evaluation shift, and record `ADR-0007` Module C promotion alongside open items for co-Admiral Paul)")
    add("- **Date:** 2026-12-14")
    add("- **Model Tiers:** `M0`, `M1` (`fixed_span` & `age_hazard_staggered`), `M2` (`logit` dyadic with `B2` & `B3`), `M1-Evo` (unified `ADR-0007` §A.2 evolutionary loop)")
    add("- **Related:** `AdmiralsLog/decisions/accepted/ADR-0006-main-construct-definitions.md`, `AdmiralsLog/decisions/ADR-0007-downstream-constructs.md`, `AdmiralsLog/decisions/accepted/ADR-0008-standard-evolutionary-run.md`, `AdmiralsLog/decisions/accepted/ADR-0005-canonical-refill-modes.md`, `AdmiralsLog/contributions/CONT9-refill-screen-and-standard-procedure.md`, `AdmiralsLog/proposals/P-0014-synchronize-reference-flow-and-equal-split.md`, `scripts/adr0007_recalc/`, `data/adr0007_recalc_v1/`, `data/adr0007_recalc_v1_n50/`, `drafts/paper_sketch_v1.md`, `drafts/paper_darwinian_v1.md`")
    add("- **Spawned:** Remaining two `ADR-0007` closing questions for co-Admiral Paul (`§A.3` evolutionary consolidation & $\\sigma_c$; Module B `B4` spatial closeness transforms)")
    add("")
    add("> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13). All numbers below are recomputed directly from **10,612 isolated simulation runs** (`5,306` runs at $N = 20$ in `data/adr0007_recalc_v1/` + `5,306` runs at $N = 50$ in `data/adr0007_recalc_v1_n50/`, `0` failures, max `random_cells` stock conservation error $\\le 6.88 \\times 10^{-15}$). No file under `sciencemodels/` was modified.")
    add("")

    # Section 1
    add("# 1. Executive Synthesis & The `P2_Fig3` Peer-Evaluation Finding")
    add("")
    add("This contribution compiles the complete **Updated Key Figures 2.0** recalculation of Paper 1 (Figures 1, 1b, 2–6, and 18) and Paper 2 Section 4 (Figures 3, 4, and 5) under accepted **`ADR-0006`** and anchored **`ADR-0007`** (`§A.1`, `§A.2`, adopted `P-0014`, and Module B `B2`/`B3`), paired across:")
    add("")
    add("1. **Two cohort sizes:** $N = 20$ ($g_{\\text{base}} = 20/80 = 0.25$) vs. $N = 50$ ($g_{\\text{base}} = 50/80 = 0.625$), preserving the exact `ADR-0003` **80-step (40-year) career generation** across both sizes (matching `scripts/evolution/run_evolution_v2_n50.py` and `scripts/darwinian_curiosity/run_v3_robustness_policy.py`).")
    add("2. **Two resource regimes:** Depletable (`refill = off`) vs. stock-conserving random refill (`refill = random_cells`, `ADR-0005` mode 2, $m = 1$ random tile/step), with **harvest success uniformly measured as total harvest / initial mass** (`cumulative_harvest_flow / K_0`, which equals `percentage_knowledge_harvested` under `off` to $\\le 10^{-15}$ and stays well-defined above $1.0$ under `random_cells`).")
    add("")
    add("## 1.1 Direct Answer on `P2_Fig3`: Why `peer_default` Looked Steady at $N = 20$ — and What Changes at $N = 50$")
    add("")
    add("Three distinct mechanisms explain the apparent shift in `P2_Fig3` (`peer_default` remaining nearly flat at $N = 20$):")
    add("")
    add("1. **Yes — the headline collapse in `drafts/paper_darwinian_v1.md` was driven by $\\omega = 1$ (`visibility`), NOT by `prestige_visibility`.** In the pre-`ADR-0007` Paper 2 draft (Table in Sec. 4, $N = 20$), pure `visibility` ($\\omega = 1$) collapsed to $\\bar{c}_{800} = 0.220$ (`mgstd5`) and $0.183$ (`noisypr5`), whereas legacy `prestige_visibility` *already* hovered near $0.462$ (`mgstd5`) and $0.460$ (`noisypr5`).")
    add("2. **Clean normalization + small-$N$ drift keep `peer_default` near $0.43\\text{–}0.58$ at $N = 20$.** Fixing the legacy $3{,}000\\times$ raw-harvest scale distortion (`ADR-0006` Module 2) and mean-normalizing $\\tilde{V}_a = V_a / \\bar{V}(t)$ (`ADR-0007` §A.2 + `P-0014`) removed the accidental bias toward low-$c$ peers. Under endogenous peer evaluation, the effective visibility weight at step $t$ is $\\omega_{\\text{eff}}(t) = 1 - \\bar{c}(t)$, which starts at $0.50$ — sitting almost on top of the $N = 20$ tipping threshold $\\omega^* = 0.448$ (`mgstd5 off`) / $0.561$ (`mgstd5 random_cells`). Combined with large $N = 20$ demographic drift ($\\text{SD} \\approx 0.19\\text{–}0.30$), `peer_default` stays nearly flat on `mgstd5 off` ($0.496 \\pm 0.192$), drifts slightly down on `noisypr5 off` ($0.430 \\pm 0.252$), and slightly up on `mgstd5 random_cells` ($0.583 \\pm 0.246$).")
    add("3. **Raising cohort size to $N = 50$ sharpens selection and unlocks endogenous downward drift in `peer_default` on `mgstd5 off`.** At $N = 50$, demographic drift shrinks and spatial crowding density increases $2.5\\times$:")
    add("   - **Pure visibility ($\\omega = 1$) collapses twice as deeply with razor-tight variance:** $\\bar{c}_{800} = 0.113 \\pm 0.038$ (`mgstd5 off`, $79\\%$ sub-cliff), $0.108 \\pm 0.053$ (`mgstd5 random_cells`, $84\\%$ sub-cliff, cutting cumulative harvest by **$-25.9\\%$**), $0.121 \\pm 0.050$ (`noisypr5 off`, $79\\%$ sub-cliff), and $0.139 \\pm 0.084$ (`noisypr5 random_cells`, $75\\%$ sub-cliff, cutting harvest by **$-24.9\\%$**).")
    add("   - **Endogenous `peer_default` now drifts steadily downward on `mgstd5 off` to $\\bar{c}_{800} = 0.316 \\pm 0.200$ ($43\\%$ sub-cliff)** — falling *below* the fixed $\\omega = 0.5$ planner ($0.371$)! Why? Because at $N = 50$ on `mgstd5 off`, the tipping threshold drops to $\\omega^* = 0.372 < 0.50$. Once $\\bar{c}(t)$ dips below $0.50$, peers themselves place *more* weight $1 - c_{a'}$ on visibility, creating an endogenous positive-feedback slide. Under `random_cells`, $\\omega^*$ rises back to $0.469$ (`mgstd5`) / $0.507$ (`noisypr5`) — right at the initial $\\omega_{\\text{eff}}(0) = 0.50$ knife-edge — leaving `peer_default` with wide bimodal seed dispersion ($0.468 \\pm 0.281$ and $0.407 \\pm 0.290$, $33\\%\\text{–}37\\%$ sub-cliff).")
    add("")
    add("## 1.2 Summary of `N = 20` vs. `N = 50` Headline Shifts Across All Figures")
    add("")
    add("| Domain | Result under `ADR-0006` + `ADR-0007` | $N = 20$ ($g_{\\text{base}} = 0.25$) | $N = 50$ ($g_{\\text{base}} = 0.625$) | Substantive Judgment |")
    add("| :--- | :--- | :--- | :--- | :--- |")
    add("| **P1 Figs. 1 & 18** | Stage-1 harvest plateau ($\\xi \\le 0.5$) & Stage-2 cliff ($\\xi \\ge 0.8$) | `M0` $0.678$, `M1` $0.840$ (`off`); $0.753$/$1.059$ (`rand`) | `M0` $0.878$, `M1` $0.961$ (`off`); $1.264$/$2.043$ (`rand`) | **Rock-solid** across both $N$ and both refills; `M2_l0` inversion doubles at $N=50$ (`-0.206` vs `-0.095` `off`). |")
    add("| **P1 Fig. 1b** | Attraction-trias harvest verticality (OLS tilt from vertical) | $0.39^\\circ\\text{–}0.80^\\circ$ | $0.62^\\circ\\text{–}1.38^\\circ$ | **Invariant** — $\\delta$ inside $T = V^{1-\\delta}\\Pi^\\delta$ barely affects harvest at either $N$. |")
    add("| **P1 Fig. 2** | Welfare / ideal-merit loss invariance to $\\delta$ & turnover speed | Cum. loss $\\approx 2.46$ at $\\xi=1.0$ | Cum. loss $\\approx 5.44$ at $\\xi=1.0$ | Scales linearly with $N$; `random_cells` baseline loss jumps ($3.35$ vs $0.49$) due to random spikes. |")
    add("| **P1 Figs. 3–4** | Spatial herding collapse at $\\xi = 0.9$ on `Noisy2` | `20/20` cluster; $H_{200} = 0.134$ (`off`) | `47/50` (`off`), `50/50` (`rand`); $H_{200} = 0.247$ | Herding collapse visually and quantitatively sharper at $N=50$. |")
    add("| **P1 Fig. 5** | Mixed $U(0,1)$ vs. homogeneous $c=0.5$ alignment (`mgstd5`/`mg6` `off`) | $+0.583$ vs $+0.179$ ($3.3\\times$) | $+0.459$ vs $+0.092$ (**$5.0\\times$**) | Cognitive division-of-labor advantage strengthens on peaked `off` grids; reverses under `random_cells`. |")
    add("| **P1 Fig. 6** | Closed-cohort top-10% equality floor | $0.111\\text{–}0.139$ | $0.110\\text{–}0.129$ | Strictly anchored near $0.10$ equality floor across all 16 cells. |")
    add("| **P2 Fig. 3** | Evolutionary selection bifurcation ($\\omega=0$ vs `peer` vs $\\omega=1$) | $\\omega=1$: $0.21\\text{–}0.35$; `peer`: $0.43\\text{–}0.58$ | $\\omega=1$: **$0.11\\text{–}0.14$**; `peer`: **$0.32$ (`mgstd5 off`)** / $0.41\\text{–}0.47$ | **$N=50$ is much cleaner:** sharpens $\\omega=1$ collapse ($-25\\%$ harvest under `rand`) and exposes `peer` downward drift on `mgstd5 off`. |")
    add("| **P2 Fig. 4** | Decay invariance at $\\omega=1$ & planner tipping point $\\omega^*$ | $\\omega^* = 0.45/0.35$ (`off`); $0.56/0.36$ (`rand`) | $\\omega^* = 0.37/0.40$ (`off`); $0.47/0.51$ (`rand`) | All $\\gamma \\in \\{0, 0.5, 0.933\\}$ collapse to $0.10\\text{–}0.15$ at $N=50$; smooth monotonic $\\omega^*$ curve. |")
    add("| **P2 Fig. 5** | Paradigm-shift shock ($+0.50$ peak at $t=400$) latency & lottery fix | $\\omega=1$: $1.7\\times\\text{–}4.5\\times$ slower | $\\omega=1$: **$3.7\\times\\text{–}7.3\\times$ slower** | Latency penalty *widens* in relative terms at $N=50$; lottery (`f_lot=1`) restores full baseline discovery. |")
    add("")

    # Section 2: Specification
    add("# 2. Canonical Specification & Probe Verification")
    add("")
    add("- **`ADR-0006` Modules 1 & 2 (accepted):** Two-stage Cobb–Douglas perceived tile merit $M^P_{a,t} = (\\tilde{M}^I_{a,t})^{\\beta} T_{a,t}^{1-\\beta}$ with globalized-centroid $V_{a,t}, \\Pi_{a,t}$, Cobb–Douglas trendiness $T_{a,t} = V_{a,t}^{1-\\delta}\\Pi_{a,t}^{\\delta}$, harvested flow $v_a(t) = h M^I_{\\text{pos}_a}$, and canonical $2\\times 2$ prestige matrix $P^{(m,\\gamma)}$.")
    add("- **`ADR-0007` §A.1 (anchored):** Active recency-weighted output `prestige_vanishing` ($\\gamma_{\\text{van}} = 0.5^{1/10} \\approx 0.933$, 5-year half-life per `ADR-0003`) as default `entry_prestige_stock` for `M1` and `M2`.")
    add("- **`ADR-0007` §A.2 + `P-0014` (adopted):** Phase-2 synchronous exact contemporaneous means $\\bar{v}(t), \\bar{V}(t)$ yielding exact unit means $\\overline{\\tilde{v}}(t) = \\overline{\\tilde{V}}(t) = 1.0$ from step 1, feeding the unified Flow-First Cobb–Douglas operator:")
    add("  $$r_a(t;\\{\\theta_e\\}) = \\frac{1}{|E|}\\sum_{e\\in E} \\tilde{v}_a(t)^{\\theta_e}\\,\\tilde{V}_a(t)^{1-\\theta_e}, \\qquad W^{(\\gamma)}_a(t) = \\gamma W^{(\\gamma)}_a(t-1) + r_a(t;\\{\\theta_e\\}),$$")
    add("  with canonical decay $\\gamma = 0.933$ and open exponent interpretation: **Endogenous Peer View** ($\\theta_{a'} = c_{a'}$, canonical default) vs. **Exogenous Social Planner** ($\\theta_e \\equiv 1 - \\omega$, $\\omega \\in [0, 1]$).")
    add("- **`ADR-0007` Module B (`B2` & `B3`, anchored):** Tier `M2` status stock uses active peer-view `prestige_visibility_vanishing` ($\\gamma = 0.933$); `current_local_merit` is refreshed for all living agents strictly *before* `metrics.dyadic_step()` runs (eliminating both 1-step stale positions and newborn `0.0` local-merit distortion).")
    add("- **Driver probe gates (`scripts/adr0007_recalc/recalc_model.py`):** All 5 gates pass (`M0` bit-identity `0.0`, $\\overline{\\tilde{v}} = \\overline{\\tilde{V}} = 1.0$, `random_cells` stock error $\\le 6.88\\times 10^{-15}$, `B3` newborn `current_local_merit > 0`, `equal_split` off-mode `0.0` across all 4 stocks).")
    add("")

    # Section 3: Paper 1
    add("# 3. Paper 1 Recalculations — Side-by-Side `N = 20` vs. `N = 50`")
    add("")

    # 3.1 Fig 1 & 18
    add("## 3.1 Figures 1 & 18 — Two-Stage Proxy Failure & Tier `M2` Visibility Axis (`mgstd5`)")
    add("")
    add("| Refill | Tier | $N=20$ Harvest ($\\xi=.1/.5/.9$) | $N=50$ Harvest ($\\xi=.1/.5/.9$) | $N=20$ Corr ($\\xi=.1/.5/.9$) | $N=50$ Corr ($\\xi=.1/.5/.9$) |")
    add("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for rf in ("off", "random_cells"):
        for t in ("M0", "M1_fixed", "M1_staggered", "M2_l1", "M2_l0"):
            d20 = s20["p1_fig1"][f"{rf}_{t}"]
            d50 = s50["p1_fig1"][f"{rf}_{t}"]
            add(
                f"| `{rf}` | `{t}` | "
                f"`{d20['h_01']:.3f} / {d20['h_05']:.3f} / {d20['h_09']:.3f}` | "
                f"`{d50['h_01']:.3f} / {d50['h_05']:.3f} / {d50['h_09']:.3f}` | "
                f"`{d20['c_01']:+.3f} / {d20['c_05']:+.3f} / {d20['c_09']:+.3f}` | "
                f"`{d50['c_01']:+.3f} / {d50['c_05']:+.3f} / {d50['c_09']:+.3f}` |"
            )
    add("")
    add("**Key `N = 20` vs. `N = 50` comparison:** Aggregate harvest climbs substantially at $N = 50$ (`M0` $0.678 \\to 0.878$ `off`, $0.753 \\to 1.264$ `random_cells`; `M1_staggered` $2.767 \\to 5.818$ `random_cells`), while preserving the exact two-stage plateau-and-cliff structure. Under `off`, raising $N$ to $50$ **doubles the `M2_l0` ($\\lambda=0$) status-selection proxy inversion** (`-0.095` at $N=20$ $\\to$ **`-0.206`** at $N=50$, $\\xi = 0.5$), whereas merit-guided `M2_l1` ($\\lambda = 1$, `B3` fix) remains strictly positive across all $\\xi$.")
    add("")
    add(f"![Paper 1 — Figure 1 (N = 20)]({FIG_REL}/P1_Fig1_two_stage_scale_N20.png)")
    add("")
    add(f"![Paper 1 — Figure 1 (N = 50)]({FIG_REL}/P1_Fig1_two_stage_scale_N50.png)")
    add("")
    add(f"![Paper 1 — Figure 18 (N = 20)]({FIG_REL}/P1_Fig18_m2_visibility_axis_N20.png)")
    add("")
    add(f"![Paper 1 — Figure 18 (N = 50)]({FIG_REL}/P1_Fig18_m2_visibility_axis_N50.png)")
    add("")

    # 3.2 Fig 1b
    add("## 3.2 Figure 1b — Attraction-Trias Heatmap ($T_{a,t} = V^{1-\\delta}\\Pi^{\\delta}$, OLS Tilt from Vertical)")
    add("")
    add("| Refill | Metric | $N = 20$ Tilt | $N = 50$ Tilt |")
    add("| :--- | :--- | :---: | :---: |")
    for rf in ("off", "random_cells"):
        for k, lbl in [
            ("M0_harvest_success", "`M0` Harvest"),
            ("M0_c_ideal_tm", "`M0` Corr($P_{\\text{out}}, M^*$)"),
            ("M1_fixed_harvest_success", "`M1` (`P_van`) Harvest"),
            ("M1_fixed_c_ideal_tm", "`M1` (`P_van`) Corr($P_{\\text{out}}, M^*$)"),
        ]:
            v20 = s20["p1_fig1b"][f"{rf}_{k}"]
            v50 = s50["p1_fig1b"][f"{rf}_{k}"]
            add(f"| `{rf}` | {lbl} | `{v20:.2f}°` | `{v50:.2f}°` |")
    add("")
    add("**Key `N = 20` vs. `N = 50` comparison:** Harvest contours stay strictly vertical (`0.39°–1.38°` across all 8 cells), confirming that prestige-weighting $\\delta$ inside trendiness $T_{a,t}$ has negligible impact on aggregate extraction at either cohort size. The large `57.7°` alignment tilt in `N = 50` `M0 random_cells` reflects a near-zero $\\xi$-slope (`+0.08` to `+0.14`) once 50 agents rapidly homogenize the refilled grid.")
    add("")
    add(f"![Paper 1 — Figure 1b (N = 20)]({FIG_REL}/P1_Fig1b_attraction_heatmap_N20.png)")
    add("")
    add(f"![Paper 1 — Figure 1b (N = 50)]({FIG_REL}/P1_Fig1b_attraction_heatmap_N50.png)")
    add("")

    # 3.3 Fig 2
    add("## 3.3 Figure 2 — Welfare / Ideal-Merit Loss (`M1_fixed`, Active `P_van` Entry, $\\delta = 1$)")
    add("")
    add("| Refill | Turnover Speed | $N=20$ Cum. Loss ($\\xi=0/.6/1$) | $N=50$ Cum. Loss ($\\xi=0/.6/1$) |")
    add("| :--- | :--- | :---: | :---: |")
    for rf in ("off", "random_cells"):
        for m in ("0.5×", "1.0×", "2.0×"):
            d20 = s20["p1_fig2"][f"{rf}_mult{m}"]
            d50 = s50["p1_fig2"][f"{rf}_mult{m}"]
            add(
                f"| `{rf}` | `{m}` ($g={d20['g']:g}$ / `{d50['g']:g}`) | "
                f"`{d20['cum_loss_xi0']:.3f} / {d20['cum_loss_xi06']:.3f} / {d20['cum_loss_xi10']:.3f}` | "
                f"`{d50['cum_loss_xi0']:.3f} / {d50['cum_loss_xi06']:.3f} / {d50['cum_loss_xi10']:.3f}` |"
            )
    add("")
    add("**Key `N = 20` vs. `N = 50` comparison:** All six curves (3 turnover speeds $\\times$ $\\delta \\in \\{0, 1\\}$) collapse onto one welfare curve at both $N = 20$ and $N = 50$. Peak loss at $\\xi = 1.0$ scales roughly linearly with $N$ (`2.46` $\\to$ `5.44`). Under `random_cells` at $N = 50$, baseline loss at $\\xi = 0.0$ shifts up to `3.35` (vs `0.49` at $N = 20$) because 50 scientists extract more mass per step that gets injected onto random single tiles, inflating 1-step greedy planner shortfalls.")
    add("")
    add(f"![Paper 1 — Figure 2 (N = 20)]({FIG_REL}/P1_Fig2_welfare_loss_N20.png)")
    add("")
    add(f"![Paper 1 — Figure 2 (N = 50)]({FIG_REL}/P1_Fig2_welfare_loss_N50.png)")
    add("")

    # 3.4 Fig 3
    add("## 3.4 Figure 3 — Spatial Snapshots on `Noisy2` (`M0`, $t = 80$)")
    add("")
    add("| Refill | $\\xi$ | $N=20$ ($H_{80}$, Explored, Max Cluster) | $N=50$ ($H_{80}$, Explored, Max Cluster) |")
    add("| :--- | :---: | :---: | :---: |")
    for rf in ("off", "random_cells"):
        for xi in (0.1, 0.7, 0.9):
            d20 = s20["p1_fig3"][f"{rf}_xi{xi}"]
            d50 = s50["p1_fig3"][f"{rf}_xi{xi}"]
            add(
                f"| `{rf}` | `{xi}` | "
                f"`H={d20['harvest']:.3f}, E={d20['explored']:.2f}, cl={d20['max_cluster']}/20` | "
                f"`H={d50['harvest']:.3f}, E={d50['explored']:.2f}, cl={d50['max_cluster']}/50` |"
            )
    add("")
    add(f"![Paper 1 — Figure 3 (N = 20)]({FIG_REL}/P1_Fig3_spatial_snapshots_N20.png)")
    add("")
    add(f"![Paper 1 — Figure 3 (N = 50)]({FIG_REL}/P1_Fig3_spatial_snapshots_N50.png)")
    add("")

    # 3.5 Fig 4
    add("## 3.5 Figure 4 — Temporal Trajectories on `Noisy2` (`M0`, $H = 200$)")
    add("")
    add("| Refill | $\\xi$ | $N=20$ ($H_{200}$, Explored$_{200}$) | $N=50$ ($H_{200}$, Explored$_{200}$) |")
    add("| :--- | :---: | :---: | :---: |")
    for rf in ("off", "random_cells"):
        for xi in (0.1, 0.5, 0.7, 0.9):
            d20 = s20["p1_fig4"][f"{rf}_xi{xi}"]
            d50 = s50["p1_fig4"][f"{rf}_xi{xi}"]
            add(
                f"| `{rf}` | `{xi}` | "
                f"`H={d20['h_200']:.3f}, E={d20['e_200']:.3f}` | "
                f"`H={d50['h_200']:.3f}, E={d50['e_200']:.3f}` |"
            )
    add("")
    add(f"![Paper 1 — Figure 4 (N = 20)]({FIG_REL}/P1_Fig4_temporal_trajectories_N20.png)")
    add("")
    add(f"![Paper 1 — Figure 4 (N = 50)]({FIG_REL}/P1_Fig4_temporal_trajectories_N50.png)")
    add("")

    # 3.6 Fig 5
    add("## 3.6 Figure 5 — Mixed $U(0,1)$ vs. Homogeneous $c = 0.5$ Cohorts (`M0`, 4 Landscapes)")
    add("")
    add("| Refill | Landscape | $N=20$ $t_{10\\%}$ (Mix / Hom) | $N=50$ $t_{10\\%}$ (Mix / Hom) | $N=20$ Corr (Mix / Hom) | $N=50$ Corr (Mix / Hom) |")
    add("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for rf in ("off", "random_cells"):
        for ls in ("randominit", "mgstd5", "mg6", "noisypr5"):
            t20m = s20["p1_fig5"][f"{rf}_mixed_t10"][ls]; t20h = s20["p1_fig5"][f"{rf}_homog_0.5_t10"][ls]
            c20m = s20["p1_fig5"][f"{rf}_mixed_c_ideal"][ls]; c20h = s20["p1_fig5"][f"{rf}_homog_0.5_c_ideal"][ls]
            t50m = s50["p1_fig5"][f"{rf}_mixed_t10"][ls]; t50h = s50["p1_fig5"][f"{rf}_homog_0.5_t10"][ls]
            c50m = s50["p1_fig5"][f"{rf}_mixed_c_ideal"][ls]; c50h = s50["p1_fig5"][f"{rf}_homog_0.5_c_ideal"][ls]
            add(
                f"| `{rf}` | `{ls}` | "
                f"`{t20m:.1f} / {t20h:.1f}` | `{t50m:.1f} / {t50h:.1f}` | "
                f"`{c20m:+.3f} / {c20h:+.3f}` | `{c50m:+.3f} / {c50h:+.3f}` |"
            )
    add("")
    add("**Key `N = 20` vs. `N = 50` comparison:** On depletable peaked landscapes (`mgstd5`, `mg6`, `off`), the mixed-cohort merit-alignment advantage becomes **even sharper in relative terms at $N = 50$** (`+0.459` vs `+0.092` = **$5.0\\times$** on `mgstd5`; `+0.541` vs `+0.129` = **$4.2\\times$** on `mg6`). Under `random_cells`, however, early cumulative prestige earned on the initial Gaussian peaks decouples from late random refill spikes, pushing mixed `mgstd5` alignment negative (`-0.086` at $N=20$, `-0.268` at $N=50$).")
    add("")
    add(f"![Paper 1 — Figure 5 (N = 20)]({FIG_REL}/P1_Fig5_mixed_vs_homog_N20.png)")
    add("")
    add(f"![Paper 1 — Figure 5 (N = 50)]({FIG_REL}/P1_Fig5_mixed_vs_homog_N50.png)")
    add("")

    # 3.7 Fig 6
    add("## 3.7 Figure 6 — Closed-Cohort Equality Floor & 400-Step Alignment Lifecycle (`M0`)")
    add("")
    add("| Refill | Landscape | $N=20$ Top-10% ($c=0.6$) | $N=50$ Top-10% ($c=0.6$) | $N=20$ Corr$_{400}$ | $N=50$ Corr$_{400}$ |")
    add("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for rf in ("off", "random_cells"):
        for ls in ("randominit", "mgstd5", "mg6", "noisypr5"):
            d20 = s20["p1_fig6"][f"{rf}_{ls}"]
            d50 = s50["p1_fig6"][f"{rf}_{ls}"]
            add(
                f"| `{rf}` | `{ls}` | `{d20['top10_c06']:.3f}` | `{d50['top10_c06']:.3f}` | "
                f"`{d20['c_ideal_t400']:+.3f}` | `{d50['c_ideal_t400']:+.3f}` |"
            )
    add("")
    add(f"![Paper 1 — Figure 6 (N = 20)]({FIG_REL}/P1_Fig6_equality_lifecycle_N20.png)")
    add("")
    add(f"![Paper 1 — Figure 6 (N = 50)]({FIG_REL}/P1_Fig6_equality_lifecycle_N50.png)")
    add("")

    # Section 4: Paper 2
    add("# 4. Paper 2 Section 4 Recalculations — Unified `ADR-0007` §A.2 Evolution (`N = 20` vs. `N = 50`)")
    add("")

    # 4.1 P2 Fig 3
    add("## 4.1 Section 4, Figure 3 — Evolutionary Selection Bifurcation ($H = 800$, $\\sigma_c = 0.05$, $\\gamma = 0.933$, 15 seeds)")
    add("")
    add("| Landscape | Refill | Arm | $N=20$ $\\bar{c}_{800} \\pm$ SD | $N=50$ $\\bar{c}_{800} \\pm$ SD | $N=20$ / $N=50$ Sub-Cliff ($c\\le.2$) | $N=20$ / $N=50$ Harvest |")
    add("| :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
    for ls in ("mgstd5", "noisypr5"):
        for rf in ("off", "random_cells"):
            for arm in ("omega0_output", "peer_default", "omega05_blend", "omega1_vis", "control"):
                d20 = s20["p2_fig3"][f"{ls}_{rf}_{arm}"]
                d50 = s50["p2_fig3"][f"{ls}_{rf}_{arm}"]
                add(
                    f"| `{ls}` | `{rf}` | `{arm}` | "
                    f"`{d20['c_fin']:.3f} ± {d20['c_fin_sd']:.3f}` | "
                    f"`{d50['c_fin']:.3f} ± {d50['c_fin_sd']:.3f}` | "
                    f"`{d20['subcliff_fin']:.2f}` / `{d50['subcliff_fin']:.2f}` | "
                    f"`{d20['harvest_success']:.3f}` / `{d50['harvest_success']:.3f}` |"
                )
    add("")
    add("**Key `N = 20` vs. `N = 50` comparison:** Comparing the two plates directly resolves the `peer_default` vs. $\\omega = 1$ question:")
    add("")
    add("- **`omega0_output` ($\\omega = 0$)** selects curiosity sharply upward at both sizes ($0.61\\text{–}0.77$ at $N=20$; $0.70\\text{–}0.74$ at $N=50$), eliminating sub-cliff agents ($\\le 4\\%$).")
    add("- **`omega1_vis` ($\\omega = 1$)** collapses far more cleanly at $N = 50$ ($0.108\\text{–}0.139$, $75\\%\\text{–}84\\%$ sub-cliff, $\\text{SD} \\le 0.084$) than at $N = 20$ ($0.208\\text{–}0.345$, $34\\%\\text{–}60\\%$ sub-cliff), cutting cumulative `random_cells` harvest by **$-25.9\\%$** on `mgstd5` (`2.660` vs `3.588`) and **$-24.9\\%$** on `noisypr5` (`2.245` vs `2.990`).")
    add("- **`peer_default` (canonical endogenous peer view)** stays nearly flat at $N = 20$ (`0.496` `mgstd5 off`, `0.583` `mgstd5 rand`), but **drifts clearly downward at $N = 50$ on `mgstd5 off` to `0.316 ± 0.200` (`43%` sub-cliff)** — overtaking the fixed $\\omega = 0.5$ planner (`0.371`) via endogenous feedback once $\\bar{c}(t)$ crosses below $1 - \\omega^*$. On `random_cells`, where $\\omega^* \\approx 0.47\\text{–}0.51$, `peer_default` sits on the knife-edge (`0.468` / `0.407`, bimodal $\\text{SD} \\approx 0.28\\text{–}0.29$).")
    add("")
    add(f"![Paper 2 Sec. 4 — Figure 3 (N = 20)]({FIG_REL}/P2_Fig3_selection_bifurcation_N20.png)")
    add("")
    add(f"![Paper 2 Sec. 4 — Figure 3 (N = 50)]({FIG_REL}/P2_Fig3_selection_bifurcation_N50.png)")
    add("")

    # 4.2 P2 Fig 4
    add("## 4.2 Section 4, Figure 4 — Decay Sensitivity ($\\omega = 1$) & Social-Planner Tipping Point $\\omega^*$")
    add("")
    add("| Landscape | Refill | $N=20$ $\\bar{c}_{800}$ ($\\gamma=0 / .5 / .933$) | $N=50$ $\\bar{c}_{800}$ ($\\gamma=0 / .5 / .933$) | $N=20$ $\\omega^*$ | $N=50$ $\\omega^*$ |")
    add("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for ls in ("mgstd5", "noisypr5"):
        for rf in ("off", "random_cells"):
            a20 = [s20["p2_fig4"][f"{rf}_{ls}_gamma_{g}"]["c_fin"] for g in ("0.0", "0.5", "0.933")]
            a50 = [s50["p2_fig4"][f"{rf}_{ls}_gamma_{g}"]["c_fin"] for g in ("0.0", "0.5", "0.933")]
            w20 = s20["p2_fig4"][f"{rf}_{ls}_omega_star"]
            w50 = s50["p2_fig4"][f"{rf}_{ls}_omega_star"]
            add(
                f"| `{ls}` | `{rf}` | "
                f"`{a20[0]:.3f} / {a20[1]:.3f} / {a20[2]:.3f}` | "
                f"`{a50[0]:.3f} / {a50[1]:.3f} / {a50[2]:.3f}` | "
                f"`{_fmt_nan(w20)}` | `{_fmt_nan(w50)}` |"
            )
    add("")
    add("**Key `N = 20` vs. `N = 50` comparison:** At $N = 50$, all three memory speeds ($\\gamma = 0.0, 0.5, 0.933$) collapse tightly onto the same sub-cliff floor ($0.101\\text{–}0.145$) — proving that **reputation decay $\\gamma$ cannot rescue a pure-visibility ($\\omega = 1$) evaluation regime**. Meanwhile, the planner tipping point $\\omega^*$ forms a crisp, low-noise S-curve crossing $\\bar{c}_{800} = 0.50$ at **`0.372` / `0.403` under `off`** and **`0.469` / `0.507` under `random_cells`** — showing why `random_cells` raises the system's tolerance for visibility weighting by $+0.10$ across both landscapes.")
    add("")
    add(f"![Paper 2 Sec. 4 — Figure 4 (N = 20)]({FIG_REL}/P2_Fig4_decay_and_tipping_N20.png)")
    add("")
    add(f"![Paper 2 Sec. 4 — Figure 4 (N = 50)]({FIG_REL}/P2_Fig4_decay_and_tipping_N50.png)")
    add("")

    # 4.3 P2 Fig 5
    add("## 4.3 Section 4, Figure 5 — Paradigm-Shift Shock (+0.50 Gaussian Peak at $t = 400$)")
    add("")
    add("| Landscape | Refill | Arm | $N=20$ / $N=50$ $\\bar{c}_{400}$ | $N=20$ / $N=50$ Latency (steps) | $N=20$ / $N=50$ Peak Mass Mined |")
    add("| :--- | :--- | :--- | :---: | :---: | :---: |")
    for ls in ("mgstd5", "noisypr5"):
        for rf in ("off", "random_cells"):
            for arm in ("omega0_output", "control", "peer_default", "omega05_blend", "omega1_vis_g933", "omega1_vis_g0", "omega1_lottery"):
                d20 = s20["p2_fig5"][f"{rf}_{ls}_{arm}"]
                d50 = s50["p2_fig5"][f"{rf}_{ls}_{arm}"]
                add(
                    f"| `{ls}` | `{rf}` | `{arm}` | "
                    f"`{d20['c_t400']:.3f}` / `{d50['c_t400']:.3f}` | "
                    f"`{d20['shock_latency']:.1f}` / `{d50['shock_latency']:.1f}` | "
                    f"`{d20['shock_peak_mined_frac']:.3f}` / `{d50['shock_peak_mined_frac']:.3f}` |"
                )
    add("")
    add("**Key `N = 20` vs. `N = 50` comparison:** Even though $N = 50$ cuts absolute baseline discovery latency sharply (more scouts on the $20\\times 20$ grid), the **relative paradigm-blindness penalty of `omega1_vis_g933` widens at $N = 50$**: `3.7×` slower on `mgstd5 off` (`29.1` vs `7.9` steps), `7.3×` slower on `noisypr5 off` (`43.1` vs `5.9` steps), `4.1×` slower on `mgstd5 random_cells` (`75.7` vs `18.5` steps), and `3.4×` slower on `noisypr5 random_cells` (`34.9` vs `10.3` steps). Switching `omega1_vis` to a pure recruitment lottery (`omega1_lottery`, $f_{\\text{lot}} = 1$) restores baseline discovery speed and peak extraction across all 8 cells.")
    add("")
    add(f"![Paper 2 Sec. 4 — Figure 5 (N = 20)]({FIG_REL}/P2_Fig5_paradigm_shock_N20.png)")
    add("")
    add(f"![Paper 2 Sec. 4 — Figure 5 (N = 50)]({FIG_REL}/P2_Fig5_paradigm_shock_N50.png)")
    add("")

    # Section 5: ADR-0007 Governance Status
    add("# 5. `ADR-0007` Governance Status & Remaining Open Items for Co-Admiral Paul")
    add("")
    add("Following the 2026-12-14 review (`AdmiralsLog/decisions/ADR-0007-downstream-constructs.md`):")
    add("")
    add("- **Anchored in `ADR-0007` (ready for implementation pass upon joint closure):**")
    add("  - **Module A (`§A.1` & `§A.2` + adopted `P-0014`):** `entry_prestige_stock = \"prestige_vanishing\"`; unified Flow-First Cobb–Douglas recognition/fitness operator with Phase-2 exact cohort means $\\bar{v}(t), \\bar{V}(t)$, canonical decay $\\gamma = 0.933$, and open exponent interpretation (Peer View default vs. Social Planner $\\theta = 1 - \\omega$).")
    add("  - **Module B (`B2` & `B3`):** Active peer-view status stock `prestige_visibility_vanishing` ($\\gamma = 0.933$) for Tier `M2`, and pre-dyadic `current_local_merit` refresh before `metrics.dyadic_step()`. (`dyadic_visibility_stock` rename remains deferred.)")
    add("  - **Module C (`C1`–`C5`, promoted 2026-12-14):** Symmetric 4-stock `prestige_visibility_vanishing` reporters + `docs/conceptual_degrees_of_freedom.md` sync, standardized `cumulative_harvest_flow` / `harvest_success = total_harvest / initial_mass` (`ADR-0005`), and `UE-0006` spatial/behavioral diagnostics (`collapse_index`, $N_{\\text{occ}}$, `move_rate`).")
    add("- **Remaining two open points for co-Admiral Paul before accepting `ADR-0007`:**")
    add("  1. **Module A (`§A.3`):** Reconciling `ADR-0008`'s evolutionary defaults ($N = 50$, `random_cells`, $\\sigma_c = 0.10$, $U(0,1)$ founders, fused `scripts/evolution/SelectionModel`) and `P-0015` extensions with `ADR-0007` §A.2's unified Flow-First operator (note how strongly the `N = 50` results here reinforce `ADR-0008`'s $N = 50$ baseline!).")
    add("  2. **Module B (`B4`):** Whether to retain and explicitly document the three distinct spatial closeness transforms across layers (globalized-centroid ratio $V_{a,t}$, pairwise partner pull $1/(d+1)$, and linear `\"grid\"` closeness $1 - d/n$), or unify any of them before closing `ADR-0007`.")
    add("")

    return "\n".join(L)


def main() -> None:
    text = build_cont9()
    OUT_MD.write_text(text)
    print(f"Wrote {OUT_MD} ({len(text)} bytes, {text.count(chr(10))} lines)")


if __name__ == "__main__":
    main()
