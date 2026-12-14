---
title: "CONT8 - Article storyline"
author: "Paul"
date: "2026-11-27"
tags: [contribution, article]
project: "sciencemodels"
---

- **Spawned:** `AdmiralsLog/proposals/P-0012-evolutionary-curiosity-selection.md` (2026-12-07 review rulings and the evolutionary-loop design; first results in `output/reports/evolution_v1.md`), `AdmiralsLog/unexplored/UE-0004-population-size-in-evolutionary-loop.md`, `AdmiralsLog/unexplored/UE-0005-open-items-if-cont8-becomes-the-article.md`

# Summary plan for the article


Intro: models of science usually consider that science rewards people based on how much they produce but a lot of the reward is also due to how visible they are. 

We make a model to investigate that question. (here hopefully we have between one and three setup to focus on so people are not lost).

We test different values of curiosity and show that the problem is definitely there when a lot of people are interested by visibility more than anything. 

We introduce reproduction where people reproduce when they are good at visibility (probably prestige_visibility with a vanishing factor). And we show that if we make a darwinian evolution, with mutation rate of curiosity around 0.1, PhDs are slowly shifting towards less curiosity. We show that in around 100 year, the population has changes quite a bit, with a loss of scientific production relatively important. We also show that most of the scientific production is kept because a minority of "curious" individual is maintained (even when we start with a non curious population). This minority guides the population to keep it moving in the landscape and is thus very important but is rewarded relatively less than others that are not as essential for the population

We can then identify potential solutions against that effect (and put everything we investigate and deem interesting there, sabbatical, PhD lotteries on the researcher that gets the grant, varying the vanishment on prestige, making the PhD students more noisy, ... I don't think simulated annealing is a realistic situation)

And we round up talking about additional thing that could change a bit the results, like w,  and conclude on some potential policy options that would be cool in domains where this problem would be identified.



---

## Empirical Pilot Update (`darwinian_curiosity_v1`, 2026-12-12)

*Added by Jakob & Antigravity after executing the 1,040-run pilot (`cc16d7c`, `output/reports/darwinian_curiosity_v1.{md,pdf}`) on the `ADR-0003` 6-month clock ($N = 20$, $g = 0.25$, `fixed_span`, $\tau_{\max} = 80$, $\gamma = 0.933$, $H = 800$ = 10 generations, 20 seeds/cell; founder cohort $c_i(0) \sim U(0, 1)$, mean $0.50$).*

### 1. Selection Engine (Part A, 400 runs — `F_darwinian_curiosity_drift.png`)

| Reproduction Fitness $W_i$ | Final $\bar{c}$ (`mgstd5`) | Final $\bar{c}$ (`noisypr5`) | Share at $c \le 0.2$ (`mgstd5` / `noisypr5`) | Verdict |
| --- | ---: | ---: | ---: | --- |
| **`prestige`** (output proxy) | **0.70** | **0.64** | low | Selects curiosity **UP** (favors pioneers) |
| **`non-heritable control`** | **0.50** | **0.50** | baseline | Exact flat null (bit-identical across fitness rules) |
| **`prestige_visibility`** (hybrid) | **0.46** | **0.46** | low | Barely drifts *(flag, 2026-12-14: under the current `ADR-0006` Module 2 definition the same protocol and seeds give 0.469 / 0.404; `P-0013`)* |
| **`vis_x_prestige`** (normalized mix) | **0.45** | **0.34** | moderate | Drifts downward (stronger on noisy terrain) |
| **`visibility`** (pure spatial attention) | **0.220** | **0.183** | **48% / 61%** | **Crosses Stage-2 cliff**; harvest drops $\approx 10$ pp on `noisypr5` |

### 2. Countermeasures Against Drift (Part B, 640 runs — `F_darwinian_interventions.png`)

- **PhD grant lottery ($\alpha = 0$): clear winner.** Fully arrests collapse on both landscapes ($\Delta \bar{c} \approx +0.35$, restoring $\bar{c} \approx 0.57$ / $0.54$, 95% CIs exclude zero) and improves harvest by $+0.02$ / $+0.09$ with no efficiency trade-off. Damped lottery ($\alpha = 0.5$) recovers roughly half the drift.
- **Sabbatical shocks (`p_reloc = 0.02`): landscape-conditional.** Helps on `noisypr5` ($\Delta \bar{c} = +0.17$, CI excludes zero), null on `mgstd5` under `visibility`, and *backfires* on `mgstd5` under `vis_x_prestige` ($\Delta \bar{c} = -0.08$).
- **Retention $\gamma \in \{0.5, 1.0\}$ & junior noise ($\epsilon = 0.30$ for tenure $< 20$, random spawn): nulls** *(2026-12-14, Paul: junior perception noise is not part of the paradigm and was removed from the code; this result stands only as history, `P-0015`)* on curiosity drift (random spawn shifts alignment $+0.096$ on `mgstd5` vs. $-0.049$ on `noisypr5`).
- **High mutation ($\sigma_c = 0.15$): not a rescue** — under `vis_x_prestige` on `mgstd5`, it *worsens* drift ($\Delta \bar{c} = -0.097$, sub-cliff share $+23$ pp).

### 3. Follow-Up Stress Tests Completed (`darwinian_v2_smoothed_beta` & `darwinian_v2_paradigm_shock`, 2026-12-12)

Both follow-up checks ran on `jokoexplore` (520 runs total, 0 failures; `output/reports/darwinian_v2_smoothed_beta.{md,pdf}` and `output/reports/darwinian_v2_paradigm_shock.{md,pdf}`):

1. **Smoothed visibility stock ($V_{\text{stock}}$, 5-year half-life $\gamma_v = 0.933$, 120 runs) — collapse survives:**
   Smoothing softens the drop modestly but does **not** arrest it: even at $\gamma_v = 0.933$, final $\bar{c}_{800}$ falls to **$0.325 \pm 0.097$** on `mgstd5` (34% at $c \le 0.2$) and **$0.229 \pm 0.069$** on `noisypr5` (50% at $c \le 0.2$).
2. **Continuous fitness tipping point $\beta^*$ ($W_i(\beta) = \tilde{P}_i^{1-\beta}\tilde{V}_i^\beta$, 200 runs) — tips well below 50/50:**
   Selection flips from upward ($\bar{c}_{800} > 0.5$) to downward ($\bar{c}_{800} < 0.5$) at **$\beta^* = 0.392$** (95% CI `[0.277, 0.529]`) on `mgstd5` and **$\beta^* = 0.231$** (95% CI `[0.142, 0.530]`) on `noisypr5`. Even when reproduction rewards 60%–75% production and only 25%–40% visibility, Darwinian selection already erodes curiosity.
3. **$t = 400$ Paradigm-Shift Shock (+0.50 mass fresh Gaussian peak, 200 runs) — clean-terrain output cost & full lottery rescue:**
   - Pure `visibility` loses **$-16.6$ pp** of new-paradigm mass mined vs. `prestige` on `mgstd5` ($0.455$ vs. $0.622$, paired $p = 0.0014$) and **$-14.6$ pp** on `noisypr5` ($0.483$ vs. $0.629$, $p = 5.4 \times 10^{-5}$).
   - Discovery latency slows **$2.7\times\text{–}4.0\times$** on `mgstd5` ($146.3$ vs. $54.4$ steps; 2/20 seeds never find the new peak) and **$5.1\times\text{–}7.4\times$** on `noisypr5` ($109.3$ vs. $16.1$ steps; all paired $p \le 0.009$).
   - **PhD grant lottery ($\alpha = 0$) fully rescues adaptability:** cuts latency by $-109.3$ steps (`mgstd5`, $p = 0.0050$) and $-87.9$ steps (`noisypr5`, $p = 0.0012$), restores 100% discovery, and recovers $+14.7$ pp / $+13.2$ pp of new-paradigm mass mined ($p = 0.0092$ / $0.00037$).


### 4. Robustness, Policy Thresholds, `M2` Bridge & First Paper Draft (`darwinian_v3` + `paper_darwinian_v1`, 2026-12-13)

- **Partial-lottery threshold (`darwinian_v3_robustness_policy.md`, 680 runs):** Mixed-funding lotteries need **$f_{\text{lot}}^* \approx 0.61$** (`mgstd5`) / **$0.62$** (`noisypr5`) to hold $\bar{c}_{800} \ge 0.40$; damped roulettes need $\alpha^* \approx 0.45$ / $0.18$.
- **Finite-size check ($N = 50$, $g = 0.625$):** Visibility collapse **deepens** to $0.099$ / $0.118$ (vs. $0.220$ / $0.183$ at $N = 20$), ruling out small-$N$ genetic drift; lottery rescue ($0.58$ / $0.45$) and prestige up-selection ($0.73$ / $0.69$) hold.
- **20-generation horizon ($H = 1600$):** 5-year smoothed visibility stock ($\gamma_v = 0.933$) crosses the cliff completely ($0.21$ / $0.19$, 58%–63% sub-cliff); `vis_x_prestige` equilibrates at $0.43$ / $0.35$; $\beta = 0.5$ self-limits at $0.41$–$0.45$.
- **`Tier M2` bridge (`darwinian_v3_m2_bridge.md` & `darwinian_v3_m2_buffer.md`, 480 runs):** Goal-matched collaboration ($\lambda = 1$) buffers visibility collapse across **12/12** `credit` $\times$ `pull` cells ($+0.165$ / $+0.228$ at `pull = 1`, holding $\bar{c} \approx 0.38$–$0.41$) without arresting it, and is neutral under `prestige` fitness.
- **First lean manuscript delivered:** `drafts/paper_darwinian_v1.{md,pdf}` (v1.1, 8 main-text figures uniting static v3.5 baseline + `CONT8` Darwinian arc + v3 robustness).


### 5. Evolution line update (`P-0012`, `scripts/evolution/`, 2026-12-07 to 2026-12-14)

*Added by Paul & Claude when `origin/jokoexplore` was merged (2026-12-14).
This line ran in Paul's working tree at the same time as the
`darwinian_curiosity` line above. It was not committed until 2026-12-14, so
neither line saw the other.*

- **Full account:** `output/reports/curiosity_selection_trials_v1.md`,
  `AdmiralsLog/ideas/embraced/IE-0009-new-peak-refilling.md`, and
  `AdmiralsLog/logs/2026-12.md` (2026-12-07 to 2026-12-14).
- **Figures:** `drafts/article_latex_files/figures/` (`fig1`–`fig5` and
  `potential_landscape/`; not committed, deleted on 2026-12-14, rebuilt from
  the data by `plot_article_figures.py` and `plot_article_figure5.py`) and
  `data/article_founder_ranges/figures/` (tracked).

**Design.** `EvolutionModel` sits on the refill round's
`GaussianRefillModel`, built to Paul's rulings in `P-0012`.

- $N = 50$ (20, 40 and 80 in `evolution_v2`).
- `mgstd5` hills, with a noise variant.
- Refill:
  - the stock-conserving Gaussian refill with $\sigma = 5$ (`ADR-0005`
    `gaussian_neighbour`);
  - from 2026-12-14, new-peak refilling (`ADR-0005`
    `potential_landscape`).
- Mutation: SD 0.1, clipped to $[0, 1]$.
- Founders: $U(0, 1)$, plus founder ranges.
- Supervisor drawn in proportion to the cumulative or the vanishing
  (5-year) `prestige_visibility` stock, against a lottery.
- 40 seeds.

**Headlines.**

1. **Selection lowers curiosity slowly, down to a floor.** Under selection
   on `prestige_visibility`, mean curiosity falls from 0.5 to 0.25 in 6.25
   generations and to 0.19 by generation 10 ($N = 50$). The floor is
   0.12–0.15 after 15–20 generations ($N = 40$, 80). The mutation clip at 0
   sets it. Under the lottery, curiosity stays at 0.54.
2. **The harvest cost is moderate.** In the last generation, selection
   harvests 0.165–0.171 per generation against 0.199 for the lottery, about
   15–17% less. With the Gaussian refill, every population is capped at the
   flat-landscape rate of 0.20.
3. **A curious minority survives and is rewarded less.** About 15% have
   $c \ge 0.3$, even when the founders are incurious. They keep the crowd
   moving, but get 0.76 students per career against 1.04 for the others.
4. **Robust to stock and landscape.** The cumulative and vanishing stocks,
   and the hills and noise landscapes, give the same results.
5. **Mutation size (founders in 0–0.3).**
   - Below an SD of 0.02–0.05 the population behaves like a homogeneous one.
   - At SD 0.15–0.2 the harvest rises to 0.166 (lottery 0.186).
6. **New-peak refilling** (`ADR-0005` mode 5, `potential_landscape`).
   - The harvest ceiling rises to 0.35 per generation.
   - Curiosity under selection is unchanged (0.266).
   - Selection still costs $15\% \pm 8\%$ of the lottery's harvest.

**The two lines side by side.**

| | `darwinian_curiosity` (Jakob, 2026-12-12/13) | `evolution` (Paul, 2026-12-07/14) |
| --- | --- | --- |
| Model | `DarwinianModel(MyModel)`, `scripts/darwinian_curiosity/` | `EvolutionModel(GaussianRefillModel)`, `scripts/evolution/`; since 2026-12-14 also `SelectionModel(MyModel)` with the `ADR-0005` modes |
| Landscape renewal | v1 and v3: none, depletable landscape over 800 steps; v2 (`paper_darwinian_v1` §4.3): one paradigm shock at $t = 400$, a torus Gaussian peak ($\sigma = 3$) adding 0.5 to the stock at the tile farthest from every researcher (not stock-conserving; the forerunner of `ADR-0005` `periodic_peak`) | Gaussian refill $\sigma = 5$; new-peak refilling (`potential_landscape`) |
| $N$ | 20 (check at 50) | 50 (20, 40, 80 in `evolution_v2`) |
| Mutation SD | 0.02 and 0.05 (0.15 tested) | 0.1 (0–0.2 swept) |
| `prestige_visibility` fitness | barely drifts: 0.46 at 10 generations ($N = 20$) | drifts: 0.19 at 10 generations ($N = 50$); 0.43 at 6.25 generations for $N = 20$ |
| Pure visibility fitness | 0.22 / 0.18 ($N = 20$); 0.10 / 0.12 ($N = 50$) | 0.18 / 0.14 / 0.11 ($N = 20$ / 40 / 80, generations 41–50) |
| Lottery | arrests the drift | arrests the drift |
| Noisier PhDs | $\sigma_c = 0.15$ worsens the drift (`vis_x_prestige`, $U(0, 1)$ founders) | a larger SD raises curiosity and harvest (`prestige_visibility`, founders in 0–0.3) |
| Manuscript | `drafts/paper_darwinian_v1.md` v1.1 | `drafts/article_latex_files/` (*Research Policy* skeleton, figures 1–5) |

Both lines agree on four points:

- selection by attention erodes curiosity;
- pure visibility is the strongest pull;
- the collapse deepens with $N$;
- a lottery stops it.

They differ on two points, `prestige_visibility` fitness and noisier PhDs.
On each, the two lines differ in landscape renewal, $N$, mutation size and
founders at once, so neither difference is a contradiction yet. Settling
them takes one matched pair of runs.

*Correction, 2026-12-14 (later):* the row "Landscape renewal" first said
"none" for the `darwinian_curiosity` line. That holds for v1 and v3 only;
v2 adds the one-shot paradigm shock of `paper_darwinian_v1` §4.3.

**One model (checked 2026-12-14).** With one tie rule aligned (which
researcher an all-zero weight vector draws at step 0), `SelectionModel` with
no refill reproduces Jakob's `DarwinianModel` bit for bit. The check covers
`prestige_visibility` fitness, $N = 20$, both of his landscapes, mutation SD
0.05 and 0.1: 24 runs of 800 steps, compared on curiosities and knowledge
map after every step (`scripts/evolution/check_adr0005_equivalence.py`).
The two lines therefore differ only in their settings, not in their code.
The refill screen (`output/reports/refill_screen_v1.md`) varies refill, $N$
and landscape on this common engine.

**One folder (2026-12-14, later; Paul).**
- **Code.** `scripts/darwinian_curiosity/` is fused into
  `scripts/evolution/` and deleted; commit `499a930` holds it.
  `check_darwinian_fusion.py` extends the equivalence to every Part A arm.
  Jakob's extensions are parked in `P-0015`. Junior perception noise is
  removed from the paradigm.
- **Standard procedure** (`ADR-0008`; grounds in `CONT9`): $N = 50$,
  mutation SD 0.1, $U(0, 1)$ founders, `random_cells` refill (provisional).
- **Manuscript.** `paper_darwinian_v1` is the main storyline, and
  `drafts/article_latex_files/` is legacy. The paper's protocol ($N = 20$,
  SD 0.02 and 0.05, no refill) therefore needs a rerun at the standard
  procedure (`P-0013` Module A, `P-0015`).
