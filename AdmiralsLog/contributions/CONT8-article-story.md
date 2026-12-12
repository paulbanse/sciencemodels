---
title: "CONT8 - Article storyline"
author: "Paul"
date: "2026-11-27"
tags: [contribution, article]
project: "sciencemodels"
---

# Summary plan for the article


Intro: models of science usually consider that science rewards people based on how much they produce but a lot of the reward is also due to how visible they are. 

We make a model to investigate that question. (here hopefully we have between one and three setup to focus on so people are not lost).

We test different values of curiosity and show that the problem is definitely there when a lot of people are interested by visibility more than anything. 

We introduce reproduction where people reproduce when they are good at visibility (or some visibility x prestige). And we show that if we make a darwinian evolution, PhDs are slowly shifting towards less curiosity. (this part we would need some more data to be sure that this basically lead the whole population slowly in a "bad" situation). 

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
| **`prestige_visibility`** (hybrid) | **0.46** | **0.46** | low | Barely drifts |
| **`vis_x_prestige`** (normalized mix) | **0.45** | **0.34** | moderate | Drifts downward (stronger on noisy terrain) |
| **`visibility`** (pure spatial attention) | **0.220** | **0.183** | **48% / 61%** | **Crosses Stage-2 cliff**; harvest drops $\approx 10$ pp on `noisypr5` |

### 2. Countermeasures Against Drift (Part B, 640 runs — `F_darwinian_interventions.png`)

- **PhD grant lottery ($\alpha = 0$): clear winner.** Fully arrests collapse on both landscapes ($\Delta \bar{c} \approx +0.35$, restoring $\bar{c} \approx 0.57$ / $0.54$, 95% CIs exclude zero) and improves harvest by $+0.02$ / $+0.09$ with no efficiency trade-off. Damped lottery ($\alpha = 0.5$) recovers roughly half the drift.
- **Sabbatical shocks (`p_reloc = 0.02`): landscape-conditional.** Helps on `noisypr5` ($\Delta \bar{c} = +0.17$, CI excludes zero), null on `mgstd5` under `visibility`, and *backfires* on `mgstd5` under `vis_x_prestige` ($\Delta \bar{c} = -0.08$).
- **Retention $\gamma \in \{0.5, 1.0\}$ & junior noise ($\epsilon = 0.30$ for tenure $< 20$, random spawn): nulls** on curiosity drift (random spawn shifts alignment $+0.096$ on `mgstd5` vs. $-0.049$ on `noisypr5`).
- **High mutation ($\sigma_c = 0.15$): not a rescue** — under `vis_x_prestige` on `mgstd5`, it *worsens* drift ($\Delta \bar{c} = -0.097$, sub-cliff share $+23$ pp).

### 3. Open Checks Queued Next (`darwinian_curiosity_v2`)

1. **Clean-terrain output cost (`mgstd5`):** Because early generations mine out most of the finite 2-peak grid while $\bar{c}$ is still $\ge 0.4$, `mgstd5` harvest barely drops over $H = 800$. Testing a **fresh paradigm peak injected at $t = 400$** (after curiosity diverges) directly measures post-collapse adaptability.
2. **Smoothed visibility stock ($V_{\text{stock}}$):** Part A used instantaneous single-step visibility; testing exponentially smoothed visibility ($V_{\text{stock}}(t) = \gamma V_{\text{stock}}(t-1) + V_i(t)$) verifies whether the collapse holds under realistic cumulative visibility.
3. **Continuous fitness interpolation $W_i(\beta) = P_i^{1-\beta} V_i^\beta$:** Pinpoints the exact critical visibility weight $\beta^*$ where Darwinian selection flips from upward ($\bar{c} \to 0.70$) to downward ($\bar{c} \to 0.20$).
