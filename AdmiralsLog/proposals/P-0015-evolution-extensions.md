---
title: "P-0015 - Extensions of the evolutionary selection paradigm, parked from the darwinian_curiosity line (curvature, partial lottery, blended fitness, smoothed visibility, sabbaticals, noisier PhDs, random birth tile, paradigm shock, M2 bridge)"
author: "Paul (ruling and request), Claude (proposal)"
date: "2026-12-14"
tags: [proposal, operative, evolution, selection, cont8, paper-darwinian, extensions, lottery]
project: "sciencemodels"
status: open
---

- **Status:** open (awaiting a ruling per extension: port, keep as a
  historical result, or drop)
- **Class:** operative
- **Date:** 2026-12-14
- **Spark:** Paul's rulings of 2026-12-14 on `P-0013` Module A:
  - fuse `scripts/darwinian_curiosity/` into `scripts/evolution/` and delete
    the redundant folder;
  - selection curvature should not be an important parameter of the model;
  - treat the extensions of Jakob's line in a proposal;
  - remove junior perception noise from the paradigm.
- **Outcome target:** For each extension below, a ruling, so that
  `paper_darwinian_v1` (the main storyline, `CONT8`) knows which of its
  sections stay in the model and which become extension or historical
  material. The ruling is one of:
  - port it to `SelectionModel` as an optional knob, with its baseline
    level bit-identical to the standard procedure;
  - keep it as a historical result of the code at commit `499a930`;
  - drop it.
- **Ruling:** pending (co-Admirals; under `ADR-0004` Jakob's concurrence
  matters here, since every extension is his line's work).
- **Related:** `AdmiralsLog/proposals/P-0013-adr0007-downstream-constructs.md`
  (Module A), `AdmiralsLog/contributions/CONT8-article-story.md`,
  `AdmiralsLog/contributions/CONT9-refill-screen-and-standard-procedure.md`,
  `AdmiralsLog/ideas/IE-0008-metric-for-reproduction.md`,
  `AdmiralsLog/proposals/executed/P-0007-sabbatical-shocks-x-frontier-refills.md`,
  `drafts/paper_darwinian_v1.md`, `scripts/evolution/evolution_model.py`,
  `scripts/evolution/legacy_darwinian.py`
- **Spawned:** -

---

# What the fused paradigm contains

After the fusion (2026-12-14) the evolutionary line has one engine:
`SelectionModel` in `scripts/evolution/evolution_model.py`, run at the
standard procedure (`ADR-0008`; `BASELINE`).

- **Mechanism.** Heritable curiosity with Gaussian mutation, clipped to
  $[0, 1]$.
- **Supervisor rules.** `prestige` (on any of the four `ADR-0006` stocks),
  `prestige_x_visibility`, `visibility`, and `uniform`.
- **The pure PhD lottery stays in the paradigm.** It is the `uniform` rule,
  which equals Jakob's $\alpha = 0$ and $f_{\text{lot}} = 1$.
- **Proven equal to Jakob's model.** `SelectionModel` reproduces Jakob's
  `DarwinianModel` at every Part A arm, after every step
  (`check_darwinian_fusion.py`).

Everything Jakob's line added beyond Part A is listed below. That code is no
longer in the tree. Commit `499a930` holds it, under
`scripts/darwinian_curiosity/`. Jakob's run archives (`data/darwinian*`) are
not in the repository.

**Removed, not parked.** Junior perception noise (`epsilon_junior`: noise
$\epsilon = 0.30$ for tenure under 20 steps) is not part of the paradigm
(Paul, 2026-12-14). Its Part B result (a null) remains in
`output/reports/darwinian_curiosity_v1.md` and in `paper_darwinian_v1` §5.
Those sections should drop it at their next revision.

**Not an extension.** Retention $\gamma$ is the core parameter
`vanishing_factor_for_prestige`; nothing needs porting.

# The extensions

| Id | Extension | Knob and driver (at `499a930`) | Jakob's result (report) | Porting to `SelectionModel` |
| --- | --- | --- | --- | --- |
| E1 | **Selection curvature** (damped roulette, $p_a \propto W_a^{\alpha}$) | `alpha`, `run_darwinian_curiosity.py`; sweep in `run_v3_robustness_policy.py` | $\alpha = 0.5$ recovers about half the visibility drift; holding $\bar{c}_{800} \ge 0.40$ needs $\alpha^* \approx 0.45$ (`mgstd5`) and $0.18$ (`noisypr5`) (`darwinian_curiosity_v1`, `darwinian_v3_robustness_policy`) | Small: one exponent on the weights. Paul: not an important model parameter. **Recommended: historical result, not ported.** |
| E2 | **Mixed-funding lottery** (a share $f_{\text{lot}}$ of PhD slots drawn uniformly, the rest by fitness) | `f_lot`, `DarwinianV3Model` in `run_v3_robustness_policy.py` | Holding $\bar{c}_{800} \ge 0.40$ needs $f_{\text{lot}}^* \approx 0.61$ / $0.62$ (`darwinian_v3_robustness_policy`) | Small: a mixture in `_supervisor_weights`. It is the realistic policy form of the lottery. **Recommended: port if the paper keeps a policy-threshold result.** |
| E3 | **Blended fitness** $W_a = \tilde{P}_a^{1-\beta}\tilde{V}_a^{\beta}$ (`beta_blend`; to be renamed $\omega$ under `P-0013` A1) | `fitness_mode="beta_blend"`, `DarwinianV2Model` in `run_v2_smoothed_and_beta.py` | Selection turns against curiosity at $\beta^* = 0.392$ (`mgstd5`) and $0.231$ (`noisypr5`) (`darwinian_v2_smoothed_beta`) | Small: one more weight rule. Port together with the `P-0013` A1 rename. Note: `prestige_x_visibility` ($p_a \propto \tilde{P}_a\tilde{V}_a$) is not the $\omega = 0.5$ blend ($p_a \propto (\tilde{P}_a\tilde{V}_a)^{1/2}$). Jakob's v3 ran them as separate arms with different results (0.43 / 0.35 against 0.41–0.45 at $H = 1600$). |
| E4 | **Smoothed visibility stock** $V_{\text{stock}}(t) = \gamma_v V_{\text{stock}}(t-1) + V(t)$, $\gamma_v = 0.933$ | `fitness_mode="v_stock"`, `DarwinianV2Model` | The collapse survives smoothing: $\bar{c}_{800} = 0.325$ / $0.229$; at $H = 1600$, 0.21 / 0.19 (`darwinian_v2_smoothed_beta`, `darwinian_v3_robustness_policy`) | Small: one per-agent stock. Tied to `P-0013` A3 (instantaneous or smoothed attention). |
| E5 | **Sabbatical relocation** (rate `p_reloc` when the tile is depleted) | `p_reloc`; the hook is imported from `scripts/interventions/run_interventions_v1.py`, which is still in the tree | Depends on the terrain: $+0.17$ on `noisypr5`; $-0.084$ on `mgstd5` under `vis_x_prestige` (`darwinian_curiosity_v1`) | Small: the hook exists. Related: `P-0007` (executed). |
| E6 | **Noisier PhDs** (mutation SD above the standard 0.1) | no new code: `mutation_sd` exists in `SelectionModel` | Jakob, $\sigma_c = 0.15$: null under `visibility`; under `vis_x_prestige` on `mgstd5` it worsens the drift ($-0.097$, sub-cliff share $+23$ pp). Paul (founders in 0–0.3): SD 0.15–0.2 raises curiosity and harvest (`CONT8` §5) | An experiment, not a mechanism. The two results disagree, and their designs differ in both fitness rule and founders. A matched pair at the standard procedure, changing one factor at a time, would settle it. |
| E7 | **Random birth tile** | `r_spawn="random"`, `run_darwinian_curiosity.py` | Null on curiosity ($+0.086$ / $+0.061$, CIs include 0); shifts alignment ($+0.096$ / $-0.049$) (`darwinian_curiosity_v1`) | Small: a placement rule. **Recommended: historical result.** |
| E8 | **Paradigm shock** at $t = 400$ (a Gaussian peak, $\sigma = 3$, +0.5 of the stock, placed far from everyone; not stock-conserving) | `run_v2_paradigm_shock.py` | Under `visibility` the discovery latency is $2.7$–$7.4\times$ that under `prestige`; the lottery restores 100% discovery (`darwinian_v2_paradigm_shock`) | It is the forerunner of `ADR-0005` `periodic_peak`, but a one-off and not stock-conserving. Either an experiment on the refill engine, or historical. |
| E9 | **`M2` bridge** (goal-matched collaboration on top of selection) | `run_v3_m2_bridge.py`, `run_v3_m2_buffer.py`, using the core dyadic layer | Buffers the visibility collapse in 12/12 credit x pull cells ($+0.165$ / $+0.228$ at pull 1) without arresting it (`darwinian_v3_m2_bridge`, `darwinian_v3_m2_buffer`) | `SelectionModel` already forwards the dyadic keywords to `MyModel`, but the combination is unchecked. It needs an equivalence check against `499a930`. Tied to `P-0013` Module B. |

# What depends on the rulings

`drafts/paper_darwinian_v1.md` rests on these extensions in the following
places:

- §4.2: E3, E4;
- §4.3: E8;
- §5 and Figure 6: E1, E5, E6, E7, and the junior-noise arm, which is to be
  dropped;
- §6 boundaries and Figure 8: E1, E2, E4 at $H = 1600$, E9.

Its §2.3 protocol ($N = 20$, mutation SD 0.02 and 0.05, no refill) also
differs from the standard procedure of `CONT9` §3 ($N = 50$, SD 0.1,
`random_cells`). The next version of the paper therefore needs, for each
section:

- a rerun at the standard procedure (on the ported knob, where there is one);
- or an explicit label as a historical result at commit `499a930`, with its
  protocol.

# Recommended sequence

1. Rule on E1–E9 (Jakob and Paul).
2. Port the accepted extensions into `CuriositySelectionMixin`, each with
   its baseline level bit-identical to `BASELINE`. Extend
   `check_darwinian_fusion.py` to compare each ported knob with Jakob's
   class at `499a930` (his arms at $N = 20$, no refill).
3. Run the matched pair for E6 at the standard procedure.
4. Rerun the paper's sections at the standard procedure, under the current
   `ADR-0006` stock definitions.
