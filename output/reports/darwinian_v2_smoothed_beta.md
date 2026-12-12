---
title: "Darwinian curiosity follow-up (v2): smoothed visibility stock and the continuous fitness tipping point"
version: 1
date: 2026-12-12
revision-vehicle: strikethrough
revision-renders: "md, pdf, html"
tags: [darwinian-curiosity, ie-0008, cont8, visibility-stock, tipping-point, beta-sweep, not-calibrated]
project: sciencemodels
---

**Version 1** (December 2026)

> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13).
> Focused follow-up to the Darwinian curiosity pilot (`darwinian_curiosity_v1.md`,
> CONT8 / IE-0008), testing two sharp robustness questions on `mgstd5` and
> `noisypr5`: (1) does smoothing instantaneous visibility into a decaying
> attention stock (`gamma_v` in `{0.0, 0.5, 0.933}`) arrest the downward
> curiosity collapse, and (2) at what visibility weight $\beta^*$ in a
> continuous geometric fitness blend $W_i(\beta) = \tilde{P}_i^{1-\beta}\tilde{V}_i^{\beta}$
> does selection flip from upward ($\bar{c}_{800} > 0.5$) to downward
> ($\bar{c}_{800} < 0.5$)? **No model file under `sciencemodels/` was edited** --
> all mechanics live in `DarwinianV2Model(DarwinianModel)`
> (`scripts/darwinian_curiosity/run_v2_smoothed_and_beta.py`). Exact ADR-0003
> clock throughout ($N = 20$, $g = 0.25$, `fixed_span`, $\tau_{\max} = 80$,
> $\gamma = 0.933$, harvest $0.02$, $\epsilon = 0.1$,
> `use_visibility_reward = True`, $H = 800$ steps = 10 academic generations,
> 20 seeds/cell, founder $c_i(0) \sim U(0,1)$, $\sigma_c = 0.05$).
> Total: 16 cells $\times$ 20 seeds = 320 runs; every reported number is
> computed from `data/darwinian_v2_smoothed/cells/` by
> `analyse_and_plot_v2_smoothed_beta.py`.

# Executive summary

- **(i) Smoothing visibility stock softens but does NOT arrest the collapse.**
  Accumulating per-agent visibility via
  $V_{\text{stock}, i}(t) = \gamma_v V_{\text{stock}, i}(t-1) + \max(V_i(t), 0)$
  raises final mean curiosity $\bar{c}_{800}$ modestly from $0.220 \pm 0.052$
  ($\gamma_v = 0.0$) to $0.273 \pm 0.057$ ($\gamma_v = 0.5$) and
  $0.325 \pm 0.097$ ($\gamma_v = 0.933$, 5-year half-life) on `mgstd5`, and
  from $0.183 \pm 0.058$ to $0.213 \pm 0.064$ and $0.229 \pm 0.069$ on
  `noisypr5`. Even with a 5-year memory half-life, 95% CIs on $\bar{c}_{800}$
  sit well below the $0.50$ founder mean on both landscapes, and $34.0\%$
  (`mgstd5`) to $50.0\%$ (`noisypr5`) of the population ends below the Stage-2
  cliff ($c \leq 0.2$). The Darwinian collapse is not a one-step noise artifact.
- **(ii) Selection flips against curiosity well below equal weighting ($\beta^* < 0.5$).**
  Sweeping $\beta \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$ moves $\bar{c}_{800}$
  monotonically from upward selection at $\beta = 0.0$ ($0.723 \pm 0.066$ on
  `mgstd5`; $0.627 \pm 0.062$ on `noisypr5`) to steep downward collapse at
  $\beta = 1.0$ ($0.271 \pm 0.071$; $0.186 \pm 0.045$). The linear crossing of
  $\bar{c}_{800} = 0.5$ occurs at **$\beta^* = 0.392$** (95% bootstrap CI
  $[0.277, 0.529]$; PCHIP check $0.379$) on `mgstd5` and **$\beta^* = 0.231$**
  (95% bootstrap CI $[0.142, 0.530]$; PCHIP check $0.211$) on `noisypr5`.
  Attention does not need to dominate reproduction to drive curiosity down: a
  $23\%$--$39\%$ weight on visibility is sufficient, and noisy epistemic
  landscapes tip earlier.

# Setup and verification gates

`DarwinianV2Model` subclasses `DarwinianModel(MyModel)` without touching
`sciencemodels/`:

1. **Smoothed visibility stock (`v_stock`, 6 cells = 120 runs).** At each step
   $t \geq 1$, after all living scientists execute `step()` and before
   `__generate_new_agents()` runs the reproduction roulette, each living
   scientist updates
   $$V_{\text{stock}, i}(t) = \gamma_v V_{\text{stock}, i}(t - 1) + \max(V_i(t), 0),$$
   with $V_{\text{stock}, i} = 0$ at birth (newcomers are not updated on their
   birth step, mirroring `prestige_vanishing`). Reproduction fitness is
   $W_i = V_{\text{stock}, i}$ for $\gamma_v \in \{0.0, 0.5, 0.5^{1/10} \approx 0.933\}$.
2. **Continuous fitness blend (`beta_blend`, 10 cells = 200 runs).** At each
   reproduction step, cohort prestige and nonnegative visibility are
   mean-normalized:
   $$\tilde{P}_i = \frac{P_i}{\bar{P}} \;\; (\text{fallback } 1.0 \text{ if } \bar{P} = 0), \qquad \tilde{V}_i = \frac{\max(V_i, 0)}{\overline{\max(V, 0)}} \;\; (\text{fallback } 1.0 \text{ if mean } = 0),$$
   and fitness is $W_i(\beta) = \tilde{P}_i^{1 - \beta} \tilde{V}_i^{\beta}$
   for $\beta \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$.

| Gate | Result |
| --- | --- |
| `tests/test_smoke.py` | Checks 1--13 and 14b--14d PASS; check 14a hardcoded Linux SHA-256 string-repr digest differs on macOS arm64 / Python 3.12 / scipy 1.18.1 (disclosed; $\gamma_v = 0.0$ reproduces v1's container `visibility` cell means identically to 3 decimal places on both landscapes) |
| $\gamma_v = 0.0$ bit-identity vs v1 | 4/4 checks (2 landscapes $\times$ 2 seeds) bit-identical to `DarwinianModel(fitness="visibility")` |
| Binding canaries | $\gamma_v$ max $|\Delta \bar{c}|$: $0.385$ (`0.0` vs `0.5`), $0.202$ (`0.0` vs `0.933`), $0.260$ (`0.5` vs `0.933`); $\beta$ adjacent max $|\Delta \bar{c}|$: $0.173$--$0.394$; 10-step stock accumulation confirmed (`max_v_stock = 10.6544` vs `max_v_inst = 1.6544`) |
| Schema & timing probe | Worker-written probe CSV: 1,602 rows (2 seeds $\times$ 801 steps), all 9 required columns present, 3.03 s for 2 seeds |
| Sweep completion | 16/16 cells ok, 320/320 runs ok, 0 failed seeds, 177.9 s wall time (`n_jobs = 4`) |
| Visual QA (`visual_qa.py`) | `F_darwinian_v2_smoothed_beta.{png,pdf}` passed rendered-artist data and collision-free layout contracts with 0 failures |

# Experiment 1 -- Smoothed visibility stock ($\gamma_v$)

Final-step ($t = 800$) seed means $\pm$ 95% CI ($1.96 \cdot s / \sqrt{20}$) and
time-mean $\mathrm{Corr}(P, \text{ideal merit})$ across 20 seeds per cell:

| Landscape | $\gamma_v$ | $\bar{c}_{800}$ | share $c \leq 0.2$ | harvest | time-mean Corr | top-10% share |
| --- | --- | --- | --- | --- | --- | --- |
| mgstd5 | 0.000 (inst.) | 0.220 $\pm$ 0.052 | 0.480 $\pm$ 0.160 | 0.905 $\pm$ 0.033 | +0.132 | 0.229 |
| mgstd5 | 0.500 | 0.273 $\pm$ 0.057 | 0.375 $\pm$ 0.154 | 0.889 $\pm$ 0.044 | +0.113 | 0.214 |
| mgstd5 | 0.933 (5-yr) | 0.325 $\pm$ 0.097 | 0.340 $\pm$ 0.171 | 0.906 $\pm$ 0.032 | +0.162 | 0.215 |
| noisypr5 | 0.000 (inst.) | 0.183 $\pm$ 0.058 | 0.610 $\pm$ 0.140 | 0.548 $\pm$ 0.026 | +0.175 | 0.241 |
| noisypr5 | 0.500 | 0.213 $\pm$ 0.064 | 0.522 $\pm$ 0.151 | 0.561 $\pm$ 0.028 | +0.173 | 0.233 |
| noisypr5 | 0.933 (5-yr) | 0.229 $\pm$ 0.069 | 0.500 $\pm$ 0.146 | 0.580 $\pm$ 0.017 | +0.194 | 0.216 |

Paired same-seed deltas relative to instantaneous visibility ($\gamma_v = 0.0$):

| Landscape | $\gamma_v$ | $\Delta \bar{c}_{800}$ [95% CI] | $\Delta$ share $c \leq 0.2$ [95% CI] | $\Delta$ harvest [95% CI] | $\Delta$ time-mean Corr [95% CI] |
| --- | --- | --- | --- | --- | --- |
| mgstd5 | 0.500 | +0.053 [+0.002, +0.104] | -0.105 [-0.276, +0.066] | -0.015 [-0.048, +0.018] | -0.019 [-0.044, +0.006] |
| mgstd5 | 0.933 | +0.106 [-0.001, +0.212] | -0.140 [-0.373, +0.093] | +0.001 [-0.026, +0.028] | +0.029 [+0.000, +0.059] |
| noisypr5 | 0.500 | +0.030 [-0.013, +0.073] | -0.088 [-0.229, +0.054] | +0.012 [-0.005, +0.030] | -0.002 [-0.019, +0.015] |
| noisypr5 | 0.933 | +0.047 [-0.050, +0.143] | -0.110 [-0.315, +0.095] | +0.032 [-0.002, +0.066] | +0.019 [-0.015, +0.052] |

**Mechanism interpretation.** Accumulating visibility over time slows the early
rate of curiosity loss (Panel A1/A2 below), especially on `mgstd5` during the
first 3--4 generations ($t \leq 300$), because seniors accumulate higher stock
than transient newcomers and brief visibility spikes matter less. Nevertheless,
because low-$c$ herding scientists stay persistently closer to the crowd over
their entire career, their *cumulative* visibility stock still exceeds that of
high-$c$ pioneers. Consequently, downward selection persists across all 10
generations, finishing at $\bar{c}_{800} = 0.325$ (`mgstd5`) and $0.229$
(`noisypr5`) -- far below the $0.50$ neutral benchmark and still driving
$34\%$--$50\%$ of scientists below the Stage-2 cliff.

# Experiment 2 -- Continuous fitness tipping point ($\beta^*$)

Final-step ($t = 800$) outcomes across $\beta \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$
(20 seeds per cell):

| Landscape | $\beta$ | $\bar{c}_{800}$ | share $c \leq 0.2$ | harvest | time-mean Corr | top-10% share |
| --- | --- | --- | --- | --- | --- | --- |
| mgstd5 | 0.00 | 0.723 $\pm$ 0.066 | 0.015 $\pm$ 0.029 | 0.937 $\pm$ 0.011 | +0.111 | 0.206 |
| mgstd5 | 0.25 | 0.597 $\pm$ 0.088 | 0.045 $\pm$ 0.032 | 0.935 $\pm$ 0.011 | +0.130 | 0.206 |
| mgstd5 | 0.50 | 0.426 $\pm$ 0.085 | 0.220 $\pm$ 0.115 | 0.925 $\pm$ 0.020 | +0.141 | 0.211 |
| mgstd5 | 0.75 | 0.372 $\pm$ 0.094 | 0.267 $\pm$ 0.135 | 0.925 $\pm$ 0.018 | +0.122 | 0.218 |
| mgstd5 | 1.00 | 0.271 $\pm$ 0.071 | 0.408 $\pm$ 0.142 | 0.907 $\pm$ 0.033 | +0.119 | 0.233 |
| noisypr5 | 0.00 | 0.627 $\pm$ 0.062 | 0.035 $\pm$ 0.035 | 0.649 $\pm$ 0.004 | +0.123 | 0.212 |
| noisypr5 | 0.25 | 0.490 $\pm$ 0.079 | 0.150 $\pm$ 0.110 | 0.636 $\pm$ 0.011 | +0.145 | 0.215 |
| noisypr5 | 0.50 | 0.460 $\pm$ 0.096 | 0.172 $\pm$ 0.098 | 0.632 $\pm$ 0.010 | +0.153 | 0.205 |
| noisypr5 | 0.75 | 0.292 $\pm$ 0.048 | 0.298 $\pm$ 0.115 | 0.601 $\pm$ 0.018 | +0.171 | 0.220 |
| noisypr5 | 1.00 | 0.186 $\pm$ 0.045 | 0.568 $\pm$ 0.126 | 0.557 $\pm$ 0.029 | +0.172 | 0.225 |

Tipping point $\beta^*$ where $\bar{c}_{800}(\beta^*) = 0.50$ (linear
interpolation between the bracketing grid points; 5,000-draw paired-seed
bootstrap 95% CI; monotone cubic PCHIP interpolation sensitivity):

| Landscape | Bracketing grid points | $\beta^*$ (linear) | 95% bootstrap CI | $\beta^*$ (PCHIP) |
| --- | --- | --- | --- | --- |
| mgstd5 | $\beta = 0.25$ ($0.597$) to $\beta = 0.50$ ($0.426$) | **0.392** | [0.277, 0.529] | 0.379 |
| noisypr5 | $\beta = 0.00$ ($0.627$) to $\beta = 0.25$ ($0.490$) | **0.231** | [0.142, 0.530] | 0.211 |

![F1: Col A shows mean curiosity trajectories under smoothed visibility stock ($\gamma_v \in \{0.0, 0.5, 0.933\}$); Col B shows final mean curiosity and sub-cliff share ($c \leq 0.2$) across the continuous fitness blend $\beta \in [0, 1]$ with the estimated tipping point $\beta^*$ and 95% bootstrap CI](../report_notebook_v1/F_darwinian_v2_smoothed_beta.png)

**Findings.**

- **Monotone transition from pioneer selection to herding collapse.** Across
  $\beta \in [0, 1]$, final mean curiosity declines monotonically and the
  sub-cliff share ($c \leq 0.2$) rises monotonically from $1.5\%$--$3.5\%$ at
  $\beta = 0$ to $40.8\%$--$56.8\%$ at $\beta = 1$. On `noisypr5`, harvested
  knowledge drops in tandem by $9.2$ pp (from $0.649$ to $0.557$).
- **Asymmetry favors visibility over prestige ($\beta^* < 0.5$).** On `mgstd5`,
  selection flips from upward to downward at $\beta^* = 0.392$; on `noisypr5`,
  the curve already crosses $0.50$ at $\beta^* = 0.231$ (with a flatter plateau
  just below $0.50$ across $\beta \in [0.25, 0.50]$, which explains why the
  upper bootstrap CI bound reaches $0.530$, before plunging at $\beta = 0.75$).
  In both landscapes, equal weighting ($\beta = 0.5$) already selects curiosity
  downward ($\bar{c}_{800} = 0.426$ and $0.460$).
- **Consistency with v1.** At $\beta = 0.5$,
  $W_i(0.5) = \sqrt{\tilde{P}_i \tilde{V}_i}$ is the square root of v1's
  `vis_x_prestige` weight ($\propto \tilde{P}_i \tilde{V}_i$), matching its
  downward sign while halving the selection exponent (yielding $0.426$ vs v1's
  $0.453$ on `mgstd5`, and $0.460$ vs v1's sharper $0.342$ on `noisypr5`).
  Small differences between $\beta = 1.0$ ($0.271$ / $0.186$) and
  $\gamma_v = 0.0$ ($0.220$ / $0.183$) reflect only the step-0 fallback rule
  (`mean == 0` fallback `1.0` draws uniformly among founders at $t = 0$,
  whereas raw `0.0` weights pick founder 0, producing an independent seed
  realization of the same pure-visibility process; CIs overlap broadly).

# Caveats and provenance

- **Scope:** $N = 20$, $20 \times 20$ torus, 20 seeds per cell, two standard
  landscapes (`mgstd5`, `noisypr5`), and a 5-point $\beta$ grid (step $0.25$).
  A finer grid around $\beta \in [0.15, 0.55]$ would narrow the bootstrap CI on
  $\beta^*$, especially across the `noisypr5` plateau.
- **Code:** `scripts/darwinian_curiosity/run_v2_smoothed_and_beta.py` (driver +
  probes) and `scripts/darwinian_curiosity/analyse_and_plot_v2_smoothed_beta.py`
  (aggregation + figure + visual QA).
- **Data:** `data/darwinian_v2_smoothed/cells/` (16 checkpointed cell CSVs),
  `state/`, `probe/probe_results.json`, `design.json`, and `analysis/`
  (`vstock_trajectories.csv`, `vstock_final_summary.csv`,
  `vstock_paired_deltas.csv`, `beta_final_summary.csv`,
  `beta_tipping_point.json`).
- **Figure:** `output/report_notebook_v1/F_darwinian_v2_smoothed_beta.{png,pdf}`
  with data sidecar `F_darwinian_v2_smoothed_beta_data.csv`.
