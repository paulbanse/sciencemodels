---
title: "evolution_v1: first look at the evolutionary curiosity loop (P-0012, CONT8)"
version: 1
date: 2026-12-07
revision-vehicle: strikethrough
revision-renders: "md, pdf"
tags: [p-0012, cont8, ie-0008, evolution, curiosity, reproduction, visibility, refill, not-calibrated]
project: sciencemodels
---

**Version 1** (December 2026)

> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13).
> First look at the evolutionary loop that `CONT8` needs, built to Paul's
> design rulings of 2026-12-07 (recorded in `P-0012`). 15 arms, 40 seeds
> each, 600 runs of 4,000 steps (50 generations), 600/600 complete. **No
> model file was edited**: `scripts/evolution/evolution_model.py` subclasses
> the refill round's `GaussianRefillModel`. Every number below is computed
> from `data/evolution_v1/` by `scripts/evolution/analyse_evolution_v1.py`.

# Verdict

1. **Selection against curiosity holds.** When supervisors are drawn by
   normalised prestige $\times$ normalised visibility and curiosity is
   inherited (mutation SD 0.1), population mean curiosity falls from 0.53 to
   0.42 by generation 5, 0.38 by generation 10 and 0.30 by generation 20.
   It then stays at a mutation–selection balance around 0.32 (late mean
   $0.324 \pm 0.026$). Without selection (same inheritance, uniform
   supervisor draw) it stays at $0.523 \pm 0.065$. Half the late population
   sits below $c = 0.3$, a fifth below $c = 0.1$.
2. **The harvest decline is small in this world.** The evolved population
   harvests $7.4\% \pm 2.2\%$ less than the non-evolving mixed population
   (seed-paired). That equals a homogeneous population at $c \approx 0.45$.
   Herding roughly doubles: the largest co-located group grows from 6.5 to
   12.7 agents of 20.
3. **The reason is mainly the refill, not evolution.** The harvest-conserving
   Gaussian refill at $\sigma = 5$ flattens the landscape within about ten
   generations. After that, even a fully curious population harvests exactly
   the flat-landscape flow, so curiosity has almost nothing left to find.
   The population also stays heterogeneous: its curious minority keeps
   harvesting.
4. **A sharp decline exists, just below where evolution stops.**
   Homogeneous populations lose 13% of the harvest at $c = 0.4$, 26% at
   $c = 0.3$, 46% at $c = 0.2$ and all of it at $c = 0$. The evolved
   population's mean (0.32) sits on the edge of this cliff, but its spread
   keeps it above.

For the `CONT8` storyline: the first half of part 2 (visibility-weighted
reproduction selects for less curious scientists) is supported. The second
half (this leads the community into a sharp decline in knowledge harvested)
is **not** supported in this world. Whether it holds depends mostly on two
design choices that Paul's rulings left open to revision: the refill rule and
the mutation size (see "Decisions this result feeds").

# Design

**World** (`ADR-0003` canonical where it applies): `mgstd5` landscape
(two Gaussian peaks, $20 \times 20$ torus), $N = 20$, $\epsilon = 0.1$,
$h = 0.02$, $\gamma = 0.933$, $g = 0.25$, $\tau_{\max} = 80$, `fixed_span`
(founders' ages uniform over the 25–65 window; each arrival retires the
oldest scientist), visibility-weighted movement (`use_visibility_reward=True`),
harvest-conserving Gaussian refill at $\sigma = 5$ (every harvested unit is
moved to a tile drawn from a torus Gaussian around the harvested tile; the
total stock stays 1). $H = 4000$ steps = 50 generations = 2,000 model-years.

**Fitness weight.** The supervisor of each newcomer is drawn with probability
$\tilde P_i \tilde V_i / \sum_j \tilde P_j \tilde V_j$, with
$\tilde P_i = P_i / \bar P$ (cumulative `prestige`) and
$\tilde V_i = V_i / \bar V$ (unweighted peer proximity, the paper's pure
attention proxy). Because the normalising constants are population-wide,
this equals $P_i V_i / \sum_j P_j V_j$: the choice of normalisation
does not affect selection.

**Inheritance.** $c_{\text{new}} = \text{clip}(c_{\text{sup}} + \eta, 0, 1)$,
$\eta \sim \mathcal N(0, \sigma_c^2)$. Founders draw $c \sim U(0, 1)$.

| Arm | Inheritance | Supervisor draw | Curiosity | Role |
| --- | --- | --- | --- | --- |
| `evo_pxv` | yes, $\sigma_c = 0.1$ | $\propto \tilde P \tilde V$ | founders $U(0,1)$ | **the main loop** |
| `evo_pxv_sd0p32` | yes, $\sigma_c = 0.32$ | $\propto \tilde P \tilde V$ | founders $U(0,1)$ | literal "variance 0.1" reading |
| `drift_uniform` | yes, $\sigma_c = 0.1$ | uniform | founders $U(0,1)$ | no selection: drift and mutation only |
| `mixed_static` | no | $\propto \tilde P \tilde V$ | everyone $U(0,1)$ | the non-evolving population |
| `homog_c00`–`homog_c10` | no | $\propto \tilde P \tilde V$ | fixed $c \in \{0, 0.1, \dots, 1\}$ | yardstick |

**Harvest metric.** The refill conserves the stock, so the cumulative
harvested share is meaningless here. The headline metric is the **harvest
flow**: knowledge removed per step, as a share of the (constant) total
stock, averaged over the last 10 generations. On a perfectly flat landscape
with every agent alone on an average tile, the flow is
$N h / L^2 = 20 \times 0.02 / 400 = 0.0010$ per step (the "flat-landscape
benchmark" in the figures).

# Results

## 1. Curiosity converges downwards under visibility-weighted reproduction

![E1. Population mean curiosity](../../data/evolution_v1/figures/E1_mean_curiosity_vs_generation.png)

*E1.* Population mean curiosity per generation, mean over 40 seeds with 95%
CI (a) and every seed of the main arm (b). The main arm declines over
about 20 generations and then holds. Individual seeds end between 0.16 and
0.55, and 16 of 40 end below 0.3.

| Arm | Late mean $c$ | Share $c<0.3$ | Late harvest per step ($\times 10^{-3}$) | Largest group | Selection differential, gen. 1–4 | Selection differential, last 10 gen. | Corr(prestige, ideal merit), last 10 gen. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `evo_pxv` | 0.324 ± 0.026 | 0.49 | 0.926 ± 0.022 | 12.7 | −0.012 ± 0.007 | −0.006 ± 0.003 | +0.156 |
| `evo_pxv_sd0p32` | 0.409 ± 0.024 | 0.44 | 0.963 ± 0.010 | 8.4 | −0.016 ± 0.009 | −0.029 ± 0.006 | +0.210 |
| `drift_uniform` | 0.523 ± 0.065 | 0.29 | 0.953 ± 0.031 | 7.8 | +0.004 ± 0.009 | −0.002 ± 0.005 | +0.104 |
| `mixed_static` | 0.504 ± 0.005 | 0.30 | 1.001 ± 0.002 | 6.5 | −0.020 ± 0.010 | −0.046 ± 0.006 | +0.125 |

*"Late" = last 10 generations; ± = 95% CI over 40 seeds. Selection
differential = supervisor's curiosity minus population mean, averaged over
births.*

![E5. Selection differential](../../data/evolution_v1/figures/E5_selection_differential_vs_generation.png)

*E5.* The direction of selection. In the non-evolving population
(`mixed_static`), supervisors are less curious than average from the first
generations on ($-0.020$ in generations 1–4, while the landscape still has
peaks) and more so once it is flat ($-0.046$). Visibility-weighted
reproduction therefore favours low curiosity throughout. In the evolving arm
the measured differential is small late ($-0.006$) because selection has
already used up much of the population's spread. The neutral arm sits at
zero.

![E4. Curiosity distribution](../../data/evolution_v1/figures/E4_curiosity_distribution_heatmap.png)

*E4.* Curiosity distribution per generation, pooled over seeds. The main
arm shifts its mass to $c < 0.5$ with a persistent pile at $c < 0.1$
(19% of agents late). With $\sigma_c = 0.32$, clipping at the bounds piles
agents at exactly $c = 0$ and $c = 1$: a bimodal artefact of large clipped
mutation, which also explains that arm's higher mean.

## 2. Harvest: the decline is mostly common to all arms

![E2. Harvest flow](../../data/evolution_v1/figures/E2_harvest_flow_vs_generation.png)

*E2.* Harvest flow per step, one-generation rolling mean. (a) Every arm
falls from 0.0051 per step in the first generation to about the flat
benchmark (0.0010) by generation 10; this is the landscape flattening, not
evolution. (b) From generation 10 on, the evolving arm runs below the
non-evolving one, at the level of a homogeneous $c \approx 0.4$–$0.5$
population.

![E3. Yardstick](../../data/evolution_v1/figures/E3_yardstick_flow_and_herding_vs_curiosity.png)

*E3.* (a) Late harvest flow and (b) late herding against curiosity. The
grey curve is the homogeneous yardstick; the diamonds place each
dynamic arm at its late mean curiosity. Heterogeneous populations sit
above the yardstick at their mean: their curious minority harvests for
them.

| Fixed $c$ | Late harvest per step ($\times 10^{-3}$) | vs. $c = 1.0$ | Largest group (agents) |
| ---: | ---: | ---: | ---: |
| 0.0 | 0.000 | −100% | 20.0 |
| 0.1 | 0.277 | −73% | 19.7 |
| 0.2 | 0.555 | −46% | 19.3 |
| 0.3 | 0.755 | −26% | 18.7 |
| 0.4 | 0.891 | −12.6% | 17.9 |
| 0.5 | 0.961 | −5.7% | 15.3 |
| 0.6 | 1.001 | −1.8% | 8.3 |
| 0.7 | 1.014 | −0.5% | 3.3 |
| 0.8 | 1.017 | −0.1% | 2.0 |
| 0.9 | 1.019 | 0.0% | 1.8 |
| 1.0 | 1.019 | — | 1.7 |

This table is also `CONT8`'s part-1 figure in this world (harvest against
curiosity). The cliff lies below $c \approx 0.4$, where homogeneous
populations collapse into a single herd of 18–20 agents.

## 3. Why the evolved population loses so little

![E6. Landscape flattening](../../data/evolution_v1/figures/E6_landscape_flattening_diagnostic.png)

*E6.* Side diagnostic (`scripts/evolution/diagnose_landscape_v1.py`, 6
seeds per arm, re-runs of the archive's seeds 0–5; curiosity trajectories
match the archive exactly). (a) The share of the stock on the 20 richest
tiles falls from 0.27–0.29 in generation 0 to 0.054 for the fully curious
population and to about 0.08 for the evolved one (flat value 0.05) within
about ten generations. (b) A fully curious population sits on tiles 4.9
times richer than average in generation 0, 1.08 times in generation 9, and
1.00 from generation 24 on. The evolved population drops below 1 (0.67 in
generation 24, 0.78 in generation 49): it herds onto depleted ground. The $c = 0$ population drains one tile and never
leaves it, so its harvest is zero and the landscape freezes.

Three things keep the cost small:

- **Flattening.** With $\sigma = 5$ on a $20 \times 20$ torus the refill
  scatters harvested knowledge almost uniformly, so peaks dissolve and do
  not re-form. Once the landscape is flat, curiosity can gain at most what
  a random placement gets, and herding costs only the depletion of the
  herd's own tile.
- **Heterogeneity.** Evolution lowers the mean, but mutation keeps a spread;
  the curious tail spreads out and harvests at the flat rate.
- **Balance above the cliff.** Selection and mutation balance around
  $\bar c \approx 0.32$, where a homogeneous population would lose 26%, but
  the spread lifts the population to the $c \approx 0.45$ level.

# Decisions this result feeds

These are Paul's calls; the data only frame them.

1. **Does the `CONT8` story hold?** The selection mechanism does. The
   "sharp decline in knowledge harvested" does not, in this world. The
   current figures support a weaker statement: visibility-weighted
   reproduction breeds out curiosity and doubles herding at a modest
   harvest cost.
2. **Refill rule** (ruling 1f: "can be questioned later if needed"). This
   is the main lever on how much curiosity is worth, hence on how much its
   loss costs. A renewal that keeps structure (new peaks born at random
   places, `IE-0006` Option 3) would keep exploration valuable throughout.
   A smaller $\sigma$ keeps redistributed knowledge local. Both are
   untested here.
3. **Mutation size** (ruling 1a: "can be questioned"). Larger mutation keeps
   curiosity higher (0.41 at $\sigma_c = 0.32$), so smaller mutation
   ($\sigma_c \in \{0.02, 0.05\}$, `IE-0008`'s original suggestion) would
   likely push the balance lower, possibly into the cliff. Untested.
4. **Time scale.** Half of the decline takes about 5 generations
   (200 model-years); the full decline about 20 (800 model-years). An
   article would have to present this as slow cultural evolution across
   academic lineages.
5. **Population size** (`UE-0004`). At $N = 20$ seeds range from 0.16 to
   0.55; the drift arm's CI ($\pm 0.065$) shows how strong drift is.

# Verification

- **Identity canaries** (`run_evolution_v1.py --probe`): with default
  switches `EvolutionModel` reproduces `MyModel` bit-exactly (58 report
  keys, 2 seeds); with `refill_sigma=6` it reproduces
  the refill round's `gaussian_s6` mode of `GaussianRefillModel`
  bit-exactly (76 keys, 2 seeds).
- **Mechanics**: total stock conserved to $8.9 \times 10^{-16}$; refill
  added equals harvest removed; $N = 20$ at every recorded step; measured
  mutation on interior births mean $+0.016$, SD $0.106$ (target 0, 0.1).
- **Binding**: the supervisor rule and the inheritance switch each move
  the dynamics.
- **Sweep**: 15/15 arms, 600/600 runs, no failures (wall time 3,565 s,
  18 workers).
- **Seeded smoke test** (`tests/test_smoke.py`) passes on the environment
  used (mesa 3.1.4, numpy 2.5.1). Note: `requirements.txt` pins mesa 3.2.0;
  the smoke test's bit-identity digests pass on 3.1.4.

# Caveats

Model-internal and not calibrated. One landscape (`mgstd5`). $N = 20$. One
fitness rule (cumulative prestige $\times$ unweighted visibility). Clipped
Gaussian mutation. The landscape diagnostic uses 6 seeds per arm. Harvest
flow is the only welfare metric used. The ideal-merit correlation is
reported but not interpreted, since the flat landscape makes the planner
benchmark nearly uninformative.

# Provenance

| Artifact | Path |
| --- | --- |
| Model subclass | `scripts/evolution/evolution_model.py` |
| Driver (probes, sweep) | `scripts/evolution/run_evolution_v1.py` |
| Analysis and figures E1–E6 | `scripts/evolution/analyse_evolution_v1.py` |
| Landscape diagnostic | `scripts/evolution/diagnose_landscape_v1.py` |
| Run archive | `data/evolution_v1/cells/` (summary, trajectory every 10 steps, births log), `design.json` (with source hashes), `run_log.txt`, `probe/probe_results.json`, `diagnostics/landscape_diag.csv` |
| Tables | `data/evolution_v1/summary_by_arm.csv`, `data/evolution_v1/key_numbers.json` |
| Figures | `data/evolution_v1/figures/E1`–`E6` (`.png`, `.pdf`) |
| Design record | `P-0012` in `AdmiralsLog/proposals/` |
