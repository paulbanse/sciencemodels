---
title: "Darwinian curiosity v2: post-collapse adaptability to a paradigm shock"
version: 1
date: 2026-12-12
revision-vehicle: strikethrough
revision-renders: "md, pdf, html"
tags: [darwinian-curiosity, paradigm-shock, ie-0008, cont8, visibility, lottery, not-calibrated]
project: sciencemodels
---

**Version 1** (December 2026)

> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13).
> Follow-up to `darwinian_curiosity_v1` testing post-collapse
> adaptability to a **new epistemic paradigm**. In v1, early generations
> on `mgstd5` mined out the static 2-peak grid before
> visibility-selected curiosity crossed the Stage-2 herding cliff
> ($c \leq 0.2$), masking the clean-terrain output cost. Here we inject
> a fresh 2D torus Gaussian peak at $t = 400$ (after 5 generations of
> evolution; $\sigma = 3.0$, added mass $= 0.50$, placed at the tile
> maximizing the minimum Manhattan torus distance to all active agents)
> and measure discovery and harvesting over $t = 401\text{--}800$ across
> 5 arms $\times$ 2 landscapes $= 10$ cells $\times$ 20 seeds $= 200$
> runs. **No model file was edited** -- `DarwinianShockModel` subclasses
> `DarwinianModel` (`scripts/darwinian_curiosity/run_v2_paradigm_shock.py`)
> on the exact ADR-0003 canonical clock ($N = 20$, $g = 0.25$,
> `fixed_span`, $\tau_{\max} = 80$, $\gamma = 0.933$, harvest $0.02$,
> $\epsilon = 0.1$, $H = 800$, $c_i(0) \sim U(0,1)$, $\sigma_c = 0.05$).
> Every number below is computed directly from
> `data/darwinian_v2_shock/` by `analyse_v2_paradigm_shock.py`.

# Summary

- **(i) Visibility-selected populations suffer severe paradigm-shift
  blindness on BOTH clean and noisy landscapes.** Once 5 generations of
  pure `visibility` selection pull mean curiosity down to $0.304$
  (`mgstd5`) and $0.253$ (`noisypr5`), discovering a newly injected peak
  takes **$146.3 \pm 56.2$ steps** on `mgstd5` (2/20 runs never find it
  within 400 steps; median $86.0$) and **$109.3 \pm 44.1$ steps** on
  `noisypr5` (median $83.5$) -- **2.7--4.0x slower** on `mgstd5` and
  **5.1--7.4x slower** on `noisypr5` than `prestige`, `non_heritable`,
  or `visibility_lottery` (every paired comparison vs `visibility` has
  $p \leq 0.009$).
- **(ii) The masked clean-terrain output cost now surfaces cleanly.**
  Measuring the exact fraction of the injected $0.50$ new-paradigm mass
  mined over $t = 401\text{--}800$, `visibility` extracts only
  **$0.455 \pm 0.087$** on `mgstd5` and **$0.483 \pm 0.057$** on
  `noisypr5`, compared with **$0.622 \pm 0.018$** / **$0.629 \pm 0.013$**
  under `prestige` -- a loss of **$-16.6$ pp** ($p = 0.0014$) on clean
  terrain and **$-14.6$ pp** ($p = 5.4 \times 10^{-5}$) on noisy terrain.
  Inside the core peak zone (Manhattan radius $\leq 4$, injected mass
  $0.2556$), exact injected-mass extraction drops by $-17.9$ pp on
  `mgstd5` ($0.639$ vs $0.818$) and $-9.2$ pp on `noisypr5` ($0.689$ vs
  $0.781$).
- **(iii) The PhD grant lottery ($\alpha = 0$) fully restores
  post-shock adaptability.** Under `visibility_lottery`, curiosity stays
  healthy ($\bar{c}_{400} = 0.550$, $\bar{c}_{800} = 0.573$ / $0.542$),
  100% of seeds find the new peak on both landscapes, discovery latency
  drops by **$-109.3$ steps** on `mgstd5` ($37.0 \pm 26.0$, $p = 0.0050$)
  and **$-87.9$ steps** on `noisypr5` ($21.4 \pm 7.5$, $p = 0.0012$),
  and new-paradigm mass mined rebounds by **$+14.7$ pp** (`mgstd5`,
  $p = 0.0092$) and **$+13.2$ pp** (`noisypr5`, $p = 0.00037$) --
  statistically indistinguishable from `prestige` and the non-heritable
  control.

# Setup and verification gates

At the boundary between step $t = 400$ and step $t = 401$ (before any
agent moves on step 401), `DarwinianShockModel` identifies the tile
$(p_x, p_y)$ maximizing the minimum Manhattan torus distance to all 20
active scientists (breaking ties by maximum mean distance, then
lexicographically; zero RNG consumed), adds a discretized 2D torus
Gaussian peak $M_{\text{shock}}(x,y)$ ($\sigma = 3.0$, exact sum
$0.50$; mass within Manhattan radius $\leq 4$ is $0.255587$) to
`grid.properties["knowledge"].data`, and synchronizes
`previous_knowledge` so `update_ideal_merit` scores step 401 against
the post-shock frontier. Because `farm()` removes a constant share
$h = 0.02$ of tile knowledge, tracking a parallel decay array
$M_{\text{rem}}$ yields an exact linear decomposition of post-shock
harvest into pre-existing background mass versus newly injected
paradigm mass, reported alongside the raw zone share and total
post-shock harvest flow.

| Gate | Result |
| --- | --- |
| `tests/test_smoke.py` | 23/23 preceding checks + all attraction-trias functional checks (`w=0==False`, `w=1==True`, `w=0.5` binding) PASS; known macOS/scipy-1.18.1 ULP drift on the hardcoded Linux/scipy-1.16.1 SHA-256 `ATTR_PRE_EDIT_DIGEST` (line 627), disclosed |
| Pre-shock bit-identity ($t = 0\text{--}400$) | Exact match vs `DarwinianModel` on both `mgstd5` and `noisypr5` (401/401 rows equal) |
| Shock mass & placement proof | All 10 cells verified on seed 0: injected sum $= 0.50 \pm 2\times 10^{-16}$, `min_dist` $\geq 12$ tiles (well outside discovery radius $\leq 2$), post-shock mass conservation error $\leq 1.3\times 10^{-15}$ |
| `ideal_Merit` stability | Zero NaNs/infs in `Corr_prestige_ideal_merit` and `Ideal_merit_cum` across $t = 401\text{--}800$ |
| Sweep completion | 10/10 cells, 200/200 runs OK, 0 failed seeds, 111.9 s wall time (`n_jobs=4`) |
| Figure QA | `F_darwinian_v2_paradigm_shock` passed `visual_qa.py` with 0 failures |

# Headline results

All entries are seed means $\pm$ 95% CI ($1.96\,\text{sd}/\sqrt{20}$)
over 20 seeds per cell. `Disc.` gives `%` (count/20) of seeds entering
Manhattan distance $\leq 2$ of $(p_x, p_y)$; `Latency` is right-censored
at $400$ steps if never discovered; `Post flow` is total $\sum \Delta k$
over $t = 401\text{--}800$; `Zone share` is cumulative radius-$\leq 4$
harvest divided by injected zone mass ($0.2556$); `Peak mined` is the
exact fraction of the injected $0.50$ peak mass mined over the grid
(and `Zone inj.` the exact injected fraction mined inside radius
$\leq 4$); `Corr_post` is mean `Corr(prestige, ideal_merit)` over
$t = 401\text{--}800$.

## Clean terrain (`mgstd5`)

| Arm | $\bar{c}_{400}$ | $\bar{c}_{800}$ | Disc. | Latency (med.) | Post flow | Zone share | Peak mined | Corr$_{\text{post}}$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prestige | 0.635 $\pm$ 0.055 | 0.674 $\pm$ 0.060 | 100% | 54.4 $\pm$ 21.7 (28) | 0.364 $\pm$ 0.014 | 0.835 $\pm$ 0.020 | 0.622 $\pm$ 0.018 | +0.107 $\pm$ 0.022 |
| non-herit. | 0.480 $\pm$ 0.022 | 0.506 $\pm$ 0.031 | 100% | 55.7 $\pm$ 26.9 (34) | 0.410 $\pm$ 0.042 | 0.867 $\pm$ 0.061 | 0.605 $\pm$ 0.028 | +0.150 $\pm$ 0.017 |
| vis x prest. | 0.482 $\pm$ 0.072 | 0.460 $\pm$ 0.066 | 100% | 74.8 $\pm$ 33.1 (40) | 0.377 $\pm$ 0.036 | 0.887 $\pm$ 0.114 | 0.596 $\pm$ 0.035 | +0.096 $\pm$ 0.023 |
| visibility | 0.304 $\pm$ 0.071 | 0.244 $\pm$ 0.058 | 90% | 146.3 $\pm$ 56.2 (86) | 0.337 $\pm$ 0.058 | 0.724 $\pm$ 0.165 | 0.455 $\pm$ 0.087 | +0.104 $\pm$ 0.029 |
| vis. lottery | 0.550 $\pm$ 0.099 | 0.573 $\pm$ 0.110 | 100% | 37.0 $\pm$ 26.0 (17) | 0.369 $\pm$ 0.025 | 0.800 $\pm$ 0.023 | 0.602 $\pm$ 0.032 | +0.111 $\pm$ 0.036 |

## Noisy terrain (`noisypr5`)

| Arm | $\bar{c}_{400}$ | $\bar{c}_{800}$ | Disc. | Latency (med.) | Post flow | Zone share | Peak mined | Corr$_{\text{post}}$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prestige | 0.605 $\pm$ 0.081 | 0.634 $\pm$ 0.068 | 100% | 16.1 $\pm$ 8.4 (9) | 0.482 $\pm$ 0.005 | 0.958 $\pm$ 0.021 | 0.629 $\pm$ 0.013 | +0.070 $\pm$ 0.020 |
| non-herit. | 0.507 $\pm$ 0.029 | 0.502 $\pm$ 0.033 | 100% | 14.8 $\pm$ 2.9 (14) | 0.484 $\pm$ 0.003 | 0.972 $\pm$ 0.016 | 0.637 $\pm$ 0.004 | +0.123 $\pm$ 0.018 |
| vis x prest. | 0.442 $\pm$ 0.100 | 0.388 $\pm$ 0.103 | 100% | 44.0 $\pm$ 18.0 (31) | 0.462 $\pm$ 0.012 | 0.935 $\pm$ 0.031 | 0.584 $\pm$ 0.024 | +0.109 $\pm$ 0.024 |
| visibility | 0.253 $\pm$ 0.071 | 0.198 $\pm$ 0.055 | 100% | 109.3 $\pm$ 44.1 (84) | 0.380 $\pm$ 0.037 | 0.855 $\pm$ 0.082 | 0.483 $\pm$ 0.057 | +0.092 $\pm$ 0.015 |
| vis. lottery | 0.550 $\pm$ 0.091 | 0.542 $\pm$ 0.119 | 100% | 21.4 $\pm$ 7.5 (18) | 0.467 $\pm$ 0.010 | 0.937 $\pm$ 0.025 | 0.615 $\pm$ 0.016 | +0.098 $\pm$ 0.028 |

*(Exact injected-mass share mined inside radius $\leq 4$, free of pre-existing background mass: on `mgstd5`, prestige $0.818 \pm 0.012$, non-heritable $0.806 \pm 0.020$, vis $\times$ prestige $0.804 \pm 0.030$, visibility $0.639 \pm 0.111$, vis. lottery $0.795 \pm 0.024$; on `noisypr5`, prestige $0.781 \pm 0.015$, non-heritable $0.791 \pm 0.007$, vis $\times$ prestige $0.746 \pm 0.030$, visibility $0.689 \pm 0.065$, vis. lottery $0.768 \pm 0.022$. Exact medians for Latency: `mgstd5` 28.0, 34.0, 39.5, 86.0, 16.5; `noisypr5` 9.0, 14.0, 30.5, 83.5, 17.5.)*

![Post-shock adaptability across the 5 arms on mgstd5 (top) and noisypr5 (bottom): cumulative post-shock harvest flow (Col A), discovery latency annotated with % of seeds finding the peak (Col B), and exact fraction of the injected 0.50 new-paradigm mass mined (Col C).](../report_notebook_v1/F_darwinian_v2_paradigm_shock.png)

# Mechanism and paired contrasts vs `visibility`

Same-seed paired contrasts (`arm - visibility`, mean [95% CI], two-sided
paired $t$-test $p$-value, $n = 20$):

| Landscape | Contrast vs visibility | $\Delta$ Latency (steps) | $\Delta$ Peak mined | $\Delta$ Post flow | $\Delta \bar{c}_{800}$ |
| --- | --- | --- | --- | --- | --- |
| mgstd5 | prestige | $-91.9$ $[-147.1, -36.7]$ ($p = 0.0041$) | $+0.166$ $[+0.079, +0.254]$ ($p = 0.0014$) | $+0.028$ $[-0.026, +0.081]$ | $+0.430$ $[+0.366, +0.493]$ |
| mgstd5 | non-heritable | $-90.6$ $[-152.0, -29.2]$ ($p = 0.0093$) | $+0.149$ $[+0.057, +0.242]$ ($p = 0.0050$) | $+0.073$ $[+0.027, +0.118]$ | $+0.262$ $[+0.192, +0.333]$ |
| mgstd5 | vis x prestige | $-71.5$ $[-135.7, -7.3]$ ($p = 0.0418$) | $+0.140$ $[+0.047, +0.233]$ ($p = 0.0081$) | $+0.040$ $[-0.009, +0.089]$ | $+0.216$ $[+0.139, +0.293]$ |
| mgstd5 | vis. lottery | $-109.3$ $[-176.7, -41.8]$ ($p = 0.0050$) | $+0.147$ $[+0.048, +0.246]$ ($p = 0.0092$) | $+0.032$ $[-0.025, +0.088]$ | $+0.329$ $[+0.218, +0.440]$ |
| noisypr5 | prestige | $-93.3$ $[-139.3, -47.2]$ ($p = 0.0008$) | $+0.146$ $[+0.091, +0.202]$ ($p < 0.0001$) | $+0.102$ $[+0.065, +0.139]$ | $+0.436$ $[+0.363, +0.509]$ |
| noisypr5 | non-heritable | $-94.5$ $[-139.1, -49.9]$ ($p = 0.0005$) | $+0.155$ $[+0.098, +0.212]$ ($p < 0.0001$) | $+0.104$ $[+0.067, +0.140]$ | $+0.304$ $[+0.253, +0.355]$ |
| noisypr5 | vis x prestige | $-65.3$ $[-111.0, -19.6]$ ($p = 0.0115$) | $+0.101$ $[+0.037, +0.165]$ ($p = 0.0060$) | $+0.082$ $[+0.048, +0.116]$ | $+0.190$ $[+0.085, +0.295]$ |
| noisypr5 | vis. lottery | $-87.9$ $[-133.0, -42.8]$ ($p = 0.0012$) | $+0.132$ $[+0.072, +0.192]$ ($p = 0.0004$) | $+0.087$ $[+0.047, +0.127]$ | $+0.344$ $[+0.234, +0.454]$ |

Key mechanism findings:

1. **Why raw post-shock flow vs exact new-peak extraction diverge on
   `mgstd5`.** By $t = 400$ on `mgstd5`, `prestige` has already mined
   $82.7\%$ of the original landscape (leaving $0.173$ residual stock),
   whereas `visibility` ($77.4\%$, leaving $0.226$) and `non_heritable`
   ($77.6\%$, leaving $0.224$) carry $\approx 0.05$ more unmined
   pre-shock stock into the post-shock window. On two `visibility` seeds
   (15 and 17) and one `vis_x_prestige` seed (17), the maximin shock
   even landed adjacent to an unmined original peak (`zone_pre_mass`
   $0.17\text{--}0.29$), pushing the raw radius-$\leq 4$ ratio above
   $1.0$. Separating injected mass via exact linear decay removes this
   background confound and reveals a consistent **13--17 pp** deficit
   under `visibility` on **both** landscapes (total 800-step harvest on
   `mgstd5` out of $1.50$ total mass is also lowest under `visibility`:
   $1.111$ vs $1.176\text{--}1.191$ across the other four arms).
2. **Two compounding channels behind `visibility`'s blindness.** First,
   spatial herding leaves vast unexplored blind spots: at $t = 400$, the
   maximin distance to the nearest scientist is $17.7$ tiles (`mgstd5`)
   and $18.0$ tiles (`noisypr5`) under `visibility` (near the torus
   maximum of $20$), versus $13.4$ / $10.7$ under `prestige` and
   $13.1$ / $12.4$ under `visibility_lottery`. Second, even normalizing
   latency by initial distance to the peak, `visibility` advances at
   $8.3$ (`mgstd5`) and $6.1$ (`noisypr5`) steps per tile versus
   $2.8\text{--}4.1$ (`mgstd5`) and $1.3\text{--}1.7$ (`noisypr5`) for
   `prestige`, `non_heritable`, and `visibility_lottery` -- low
   curiosity suppresses gradient climbing even when the new peak's
   tails are reached.
3. **Post-shock alignment remains low across all arms.** Mean
   `Corr(prestige, ideal_merit)` over $t = 401\text{--}800$ sits between
   $+0.070$ and $+0.150$; `non_heritable` is slightly higher
   ($+0.150$ / $+0.123$, paired $p \leq 0.014$ vs `visibility`) because
   fresh $U(0,1)$ draws preserve cohort diversity without hereditary
   lock-in.

# Caveats and provenance

- **Caveats.** Model-internal ($N = 20$ on a $20\times 20$ torus, 20
  seeds per cell); not empirically calibrated. Shock placement via
  maximin distance intentionally reflects each arm's endogenous spatial
  coverage at $t = 400$ (including blind spots created by herding); a
  fixed-distance shock sensitivity check was not run here.
- **Provenance.**
  - Code under `scripts/darwinian_curiosity/`: driver
    (`run_v2_paradigm_shock.py`), analysis script
    (`analyse_v2_paradigm_shock.py`), and figure builder
    (`plot_v2_paradigm_shock.py`).
  - Data under `data/darwinian_v2_shock/`: `cells/`, `summaries/`,
    `state/`, `probe/probe_results.json`, `analysis/`, and `design.json`.
  - Figure under `output/report_notebook_v1/`:
    `F_darwinian_v2_paradigm_shock.{png,pdf}` with adjacent `_data.csv`
    sidecar.
