---
title: "Selected Against Curiosity: How Reproduction by Attention Drives Science Across the Herding Cliff — and How a Lottery Stops It"
version: 1.1
date: 2026-12-13
revision-vehicle: strikethrough
revision-renders: "md, pdf, html"
tags: [paper-darwinian, proxy-failure, visibility, curiosity, darwinian-selection, lotteries, metascience, abm, not-calibrated]
project: sciencemodels
---

**Version 1.1** (December 2026)
**Version 1.0** (December 2026)

> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13).
> No parameter in this manuscript is fitted to empirical data. Every
> simulation number is computed from a reproducible, checkpointed run
> archive in this repository and cited alongside its source artifact
> (Section 8); the static baseline reuses the verified archive of the
> v3.5 sketch (`drafts/paper_sketch_v1.md`), which is preserved intact as
> the static-baseline record. Target venues: *Research Policy*, *Royal
> Society Open Science*, *JASSS*.

# Abstract

Models of science typically reward scientists for what they produce.
Academia, however, also rewards scientists for how *visible* they are —
for standing where their peers already stand. We study what happens to a
scientific community when that attention channel is allowed to shape not
only where scientists work but *who reproduces*. In an agent-based model
of science on a depletable epistemic landscape, scientists trade epistemic
curiosity against peer-proximity attraction in a Cobb–Douglas movement
utility, and academic lineages reproduce through a supervisor roulette.
Three findings organize the paper. **First, the static cliff:** when
curiosity is fixed, aggregate discovery tolerates moderate visibility
seeking on a wide plateau and collapses only beyond an interior kink at
visibility weight $\xi^* \in [0.6, 0.8]$. **Second, the endogenous
collapse:** making curiosity heritable and reproduction
visibility-weighted removes the need to impose that kink by hand —
Darwinian selection itself drives population mean curiosity from a
moderate $0.5$ down to $0.22$ (clean terrain) and $0.18$ (noisy terrain)
within ten academic generations, i.e. *across* the cliff, while
reproduction by output prestige selects curiosity *upward* to $0.70$ /
$0.64$. The collapse survives smoothing visibility into a five-year
attention stock, tips at a visibility weight in the reproduction fitness
as low as $\beta^* = 0.23$–$0.39$, and leaves the evolved community
$2.7$–$7.4\times$ slower to discover an injected new paradigm, mining
$15$–$17$ percentage points less of its mass. **Third, the policy
inversion:** the reform that is inert in the static model — a pure
lottery over PhD grants — is the *only* countermeasure that fully
arrests the evolutionary collapse ($+0.35$ mean curiosity, restored
paradigm-shift adaptability, zero efficiency trade-off), while the
reforms that help statically (sabbaticals) become terrain-conditional,
and retention tuning and noisier juniors are nulls. The model is
stylized and not calibrated to empirical data; its contribution is a
mechanism: visibility-based reproduction is an evolutionary selection
pressure against the very disposition — curiosity — that frontier
science requires.

# 1. Introduction: Credit for Output, Reproduction by Attention

The reward system of science is usually modelled as if it paid for
output. Priority, publications, citations and prestige accrue to those
who *produce* — and formal models of science, from the epistemic
landscape tradition of Weisberg and Muldoon (2009) through network
epistemology (Zollman 2010) to cumulative-advantage models (Merton 1968;
Petersen et al. 2014), reproduce that assumption when they wire
success back into success. Yet the institutions of academia tell a
second story in parallel: a great deal of reward flows to scientists not
for what they found, but for how *visible* they are — for working where
the crowd works, on topics the field already watches, inside dense
clusters of attention. The economics and sociology of science have long
worried that when career survival depends on observable proxies, a
community risks *proxy failure* (Goodhart 1975; Strathern 1997): the
proxy decouples from the epistemic goal it was meant to signal.

Two accounts of that failure are often conflated, and the distinction
matters for what follows. The first is **behavioural**: scientists
deliberately inflate metrics — p-hacking, salami slicing, citation
cartels — and the emblematic formal result is Smaldino and McElreath's
(2016) demonstration that a discipline can *select for* bad methods
whenever successful labs reproduce their practices faster than careful
ones. The second is **structural and relational**: proxy failure without
any cheating, produced by the interaction of visibility incentives,
finite topic exhaustion, and intergenerational recruitment — the causal
typology formalized in the proxy-pattern grammar of Kapeller, Paul and
Braganza (`context/Hunting_Proxy_Patterns.md`, the pre-formalization
companion to John et al. 2023, which distinguishes the global goal from
the proxies that substitute for it and separates distraction from
destruction). Our earlier work on this model (the static-baseline
archive, `drafts/paper_sketch_v1.md` v3.5) belongs to the second
account: it showed *where* the wedge between prestige and discovery
opens when scientists' curiosity — their willingness to trade peer
attention for tile knowledge — is fixed by the modeller.

This paper asks the harder question the static model cannot ask: **what
happens when the community gets to *choose* its scientists, and it
chooses them by the proxy?** In every cohort, senior scientists recruit
the next generation — and if the supervisors who win the reproduction
lottery are those who sit in dense attention clusters, then the trait
that gets *transmitted* is the trait that *got them there*. Smaldino and
McElreath (2016) made this Darwinian point for methods; we make it for
the cognitive disposition toward exploration itself. The mechanism
requires three ingredients, and we add exactly three to the static
model: (i) differential reproduction with an explicit supervisor weight
$W_i$ that can mix output prestige with instantaneous peer attention;
(ii) trait transmission with bounded mutation, so a newborn's curiosity
is its supervisor's curiosity plus noise; and (iii) turnover closure, so
traits that fail to reproduce die out with their carriers instead of
lingering as immortal founders. With those ingredients the kink is no
longer a parameter region the modeller scans — it is a destination the
community walks to.

Where does this sit in the landscape of formal models of science? A
systematic review of 46 formal and agent-based models
(`docs/related_publications.md`) — clustering the epistemic-landscape
line from Weisberg and Muldoon (2009) and Thoma (2015), the
network-epistemology line from Zollman (2010), priority-rule models
(Strevens 2003), and cumulative-advantage models (Merton 1968; Petersen
et al. 2014) — finds the intersection this paper occupies unclaimed:
no existing model combines (i) spatial-topical search on a depletable
epistemic landscape, (ii) visibility-proxy incentives coupled to
prestige-proportional demographic entry and retirement, and (iii) an
external, reward-independent planner benchmark against which epistemic
success is scored independently of the community's own reward function.
Without the third ingredient a model can only report that its internal
reward variable shifted; with it, we can measure when the community's
reward stops tracking discovery. The static baseline adds a Kitcher
(1990) division-of-labor result that the evolutionary turn then puts at
risk: in a closed cohort, mixing high-curiosity mavericks with
low-curiosity followers costs nothing in discovery speed while more than
doubling merit–prestige alignment on structured terrain — cognitive
diversity is free when the cohort composition is fixed. The question of
this paper is what happens to that free diversity when the composition
is chosen by the proxy instead.

**Preview of the results.** Section 3 restates the static baseline on
the canonical simulation clock: the visibility cliff with its Stage-1
plateau, the interior kink at $\xi^* \in [0.6, 0.8]$, and the Stage-2
herding collapse in which all twenty agents pile onto a single tile
while knowledge sits unharvested in an unvisited corner (Figures 1–2).
Section 4 then closes the evolutionary loop (Figure 3): reproduction by
output prestige selects curiosity *up* ($\bar{c} \to 0.70$ / $0.64$ on
the two canonical landscapes), reproduction by pure instantaneous
visibility selects it *down across the Stage-2 cliff* ($\bar{c} \to 0.22$ / $0.18$; $48\%$ / $61\%$ of all scientists at $c \leq 0.2$ after
ten generations), and a non-heritable control stays exactly flat at
$0.50$, isolating selection-plus-inheritance as the engine. The collapse
is robust to smoothing attention into a five-year stock and, more
worryingly, does not require attention to dominate: selection flips
against curiosity at a visibility weight in the reproduction fitness of
$\beta^* = 0.39$ on clean terrain and $\beta^* = 0.23$ on noisy terrain
(Figure 4). Its epistemic cost is concrete: evolved visibility
communities are $2.7$–$7.4\times$ slower to discover a paradigm injected
after five generations and leave $15$–$17$ pp more of its mass unmined
(Figure 5). Section 5 delivers the policy inversion (Figure 6): the PhD
grant lottery — inert in the static model — is the *only*
countermeasure that fully arrests the evolutionary collapse, while
sabbaticals, statically effective, become terrain-conditional, and
retention tuning and noisier juniors are nulls. Section 6 shows the
selection gradient runs through raw spatial proximity rather than
past-prestige weighting (12/12 vertical heatmap panels, Figure 7), and
Section 7 draws the policy and boundary lessons. All claims rest on a
reproducible run archive; the model is not calibrated to empirical data.

# 2. Model and Standard Simulation Protocol

## 2.1 Goal, proxies, and the movement utility

The model (code: `sciencemodels/`, unmodified for every experiment in
this paper; all evolutionary mechanics live in driver-side subclasses)
places $N = 20$ scientists on a $20 \times 20$ toroidal epistemic
landscape whose tiles carry depletable knowledge: harvesting removes a
fraction $h = 0.02$ of a tile's remaining stock per step,
$k_{xy}(t+1) = (1-h)\,k_{xy}(t)$, independently for every agent sharing
the tile. Two canonical landscapes are used throughout: `mgstd5`, two
smooth Gaussian peaks ($\sigma = 5$), and `noisypr5`, the same peaks
buried under proportional random background noise (`noisyGaussian`,
`prop_random` $= 5$) — the legible and illegible terrains of the
static baseline.

Following the proxy-pattern grammar (Section 1), we keep three
quantities apart that are often collapsed into one "prestige" variable:

- The **global goal** $G = M^*$ (`ideal_Merit`): the knowledge a
  one-step greedy planner would have harvested on the tiles a scientist
  works — an external, reward-independent benchmark of epistemic merit.
- The **historical output proxy** $P_{\text{out},i} \equiv P_i$
  (`prestige`): cumulative harvested flow credited to scientist $i$,
  confounded under turnover by tenure (incumbents accumulate longer) and
  by location (advisees enter on their supervisor's tile).
- The **spatial proximity / peer attention proxy** $P_{\text{vis},i} = V_i(w)$ (`visibility`): peer proximity with no output content,
  $V_i = (\bar{d}_{\text{global}} + 1)/(\bar{d}_i + 1)$. Two proximity
  measures exist and are kept apart: the **unweighted** mean torus
  distance $d_{\text{own}}$ (a headcount rule, active under
  `use_visibility_reward = False`), and the **prestige-weighted**
  $d_{\text{own},P} = \sum_j P_{\text{van},j}\, d_{ij} \,/\, \sum_j P_{\text{van},j}$ (an eminence-weighted rule, the model default,
  active behind every figure in this paper); $V_i(w)$ interpolates
  between them with weight $w \in [0,1]$ (Section 6).

Movement follows a strict-improvement rule over the 5-tile von Neumann
neighbourhood with multiplicative perception noise $\epsilon = 0.1$ on
candidate tiles (the current tile is evaluated noise-free). Each
candidate tile is scored by a Cobb–Douglas reward that trades tile
knowledge against peer attention,

$$R_i(\text{tile}) \;=\; \left(\frac{k_{\text{tile}}}{\bar{k}}\right)^{c_i} \cdot V_i(\text{tile})^{\,1 - c_i},$$

where $c_i \in [0,1]$ is **curiosity** — the trait this paper is about.
High $c_i$ scientists climb knowledge gradients toward unvisited peaks;
low $c_i$ scientists are pulled toward crowded tiles where $V_i$ is
large. The static baseline fixes $c_i$ per run; this paper makes it a
heritable, evolving trait.

## 2.2 The Darwinian reproduction loop

Academic lineages reproduce: at the canonical entry rate, newcomers
enter with zero prestige and are placed on their supervisor's tile, and
senior cohorts retire. The evolutionary extension adds three explicit
ingredients (the Gate-B mechanism of the project's decision record):

1. **Differential reproduction.** When a newcomer is spawned, supervisor
   $i$ is drawn by roulette with probability $p_i \propto W_i^{\alpha}$,
   $\alpha \in [0,1]$; $\alpha = 1$ is the prestige-proportional
   baseline and $\alpha = 0$ a pure uniform lottery. The fitness metric
   $W_i$ varies across arms: $W_i = P_i$ (`prestige`, the output-proxy
   baseline); $W_i = P_{\text{vis-mix},i}$ (`prestige_visibility`, the
   code's existing hybrid stock); $W_i = \max(V_i, 0)$ (`visibility`,
   pure instantaneous attention); and $W_i = \max(V_i, 0) \cdot P_i/\bar{P}$ (`vis_x_prestige`, normalized prestige times attention).
2. **Trait transmission with mutation.** A newborn inherits its
   supervisor's curiosity with bounded Gaussian mutation, $c_{\text{new}} = \mathrm{clip}(c_{\text{sup}} + \eta,\; 0,\; 1)$, $\eta \sim \mathcal{N}(0, \sigma_c^2)$, $\sigma_c \in \{0.02, 0.05, 0.15\}$; the
   founder cohort starts at $c_i(0) \sim U(0,1)$, mean $0.5$. The
   non-heritable control redraws $c_{\text{new}} \sim U(0,1)$
   independently of the supervisor.
3. **Turnover closure.** Under the stationary `fixed_span` rule the
   population is pinned at $N \equiv 20$: one-for-one replacement as
   careers end, so traits that fail to reproduce die out.

## 2.3 Standard simulation protocol

All experiments run on the project's canonical clock (ADR-0003): one
step is half an academic year; a career runs 40 years (80 steps) from
entry at 25 to retirement at 65; the entry rate is $g = 0.25$ newcomers
per step (full cohort renewal per generation); the prestige retention
factor is $\gamma = 0.933$, giving the recency-weighted stock
$P_{\text{van}}(t) = \gamma P_{\text{van}}(t-1) + \Delta P(t)$ a
five-year half-life; the horizon is $H = 800$ steps — **ten academic
generations** — with 20 seeds per cell.

| Parameter | Value | Interpretation |
| :--- | :--- | :--- |
| Step length | 0.5 yr | 1 step = 6 months (ADR-0003) |
| Career span $\tau_{\max}$ | 80 steps | 40 years, entry 25 to retirement 65 |
| Population $N$ | 20 (stationary) | `fixed_span` one-for-one replacement |
| Entry rate $g$ | 0.25 / step | one newcomer every 4 steps |
| Retention $\gamma$ | 0.933 | 5-year (10-step) prestige half-life |
| Horizon $H$ | 800 steps | 10 academic generations |
| Harvest $h$ / noise $\epsilon$ | 0.02 / 0.1 | depletion flow / perception noise |
| Seeds per cell | 20 | all CIs are seed-level |

## 2.4 Measurement and verification

Four outcome families are tracked per run: macro efficiency (the
harvested knowledge share of the initial landscape stock), the curiosity
distribution ($\bar{c}(t)$, its dispersion, and the share at or below
the Stage-2 threshold $c \leq 0.2$), signal alignment (the Pearson
correlation between the output proxy and the planner benchmark across
active agents, per step and as time mean), and concentration (the
top-10% prestige share). Post-shock arms add discovery latency (first
step any agent comes within Manhattan distance 2 of the injected peak,
right-censored at the horizon) and the exact fraction of the injected
paradigm mass mined, obtained from a parallel decay array that separates
new mass from pre-existing background.

The anchors above are interpretive, chosen for narrative coherence with
academic careers; they are not empirical calibration, and the
no-calibration ruling of 2026-11-13 remains in force throughout.
Verification is infrastructural, not rhetorical: every driver carries a
bit-identity proof against the unmodified model at its baseline
configuration (worst trajectory/report difference $0.0$ across seeds and
landscapes), binding canaries confirming that each mechanism knob moves
the trajectories it should, schema proofs on worker-written checkpoint
files, and per-cell archives with atomic writes so that a restarted
sweep resumes from verified cells only. The evolutionary driver's
baseline cell — `prestige` fitness, non-heritable curiosity, lottery
exponent $\alpha = 1$, no relocation — is bit-identical to the plain
static model on the canonical clock, so every divergence reported below
is attributable to the named mechanism and to nothing else. The static
baseline's measurement history is additionally underwritten by a
7,960-run paired invariance ledger (v3.5 sketch, Section 9), which
demonstrates that its measurement corrections never touched dynamics.

# 3. Static Baseline: The Visibility Cliff

With curiosity fixed per run, the model's organising object is the
**two-stage scale of proxy failure** (Figure 1): aggregate discovery and
signal alignment do not fail together. Moderate visibility seeking only
reshuffles *where* scientists look — Stage 1, the macro plateau, with
gradual alignment attenuation. Extreme herding is different in kind:
past the kink the community concentrates on a handful of tiles, exhausts
them, and stops searching — Stage 2, where output and alignment break
down together.

![The two-stage scale of proxy failure across the visibility axis on the ADR-0003 clock](../output/report_notebook_v1/F6_v2_two_stage_proxy_failure.png)

*Figure 1.* The two-stage scale on `mgstd5` (`data/fig1_xi_adr0003/`,
55 cells $\times$ 20 seeds = 1,100 runs; dense 11-point $\xi$ grid;
$\gamma = 0.933$, $g = 0.25$, $\tau_{\max} = 80$). **(a)** Harvested
knowledge share vs. visibility weight $\xi = 1 - c$: the stationary
mentorship tier (`M1 fixed_span`, the demography used throughout this
paper) holds its plateau through $\xi = 0.5$ ($0.829 \to 0.825$) and
collapses to $0.493$ at $\xi = 0.9$; the closed cohort (`M0`) holds
$0.665 \to 0.657$ and falls to $0.327$. **(b)** Time-mean
Corr($P_{\text{out}}$, $M^*$): `M0` $+0.344 \to +0.045$, `M1`
$+0.094 \to +0.023$ — entry attenuates the signal roughly fourfold
before the cliff. Piecewise-linear regression on the companion welfare
archive places the interior kink at $\xi^* \in [0.6, 0.8]$ (24/24
series, interior bootstrap CIs). Model-internal, not calibrated.

| $\xi = 1 - c$ | curiosity $c$ | `M0` harvest | `M1` harvest | `M0` Corr | `M1` Corr | Regime |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0.1 | 0.9 | 0.665 | 0.829 | +0.344 | +0.094 | Stage 1 |
| 0.3 | 0.7 | 0.665 | 0.829 | +0.327 | +0.076 | Stage 1 |
| 0.5 | 0.5 | 0.657 | 0.825 | +0.286 | +0.068 | Stage 1 |
| 0.7 | 0.3 | 0.618 | 0.789 | +0.186 | +0.057 | Kink |
| 0.9 | 0.1 | 0.327 | 0.493 | +0.045 | +0.023 | Stage 2 |

The spatial mechanism is visible to the naked eye (Figure 2): at low
visibility weight the cohort scatters across the terrain and harvests
broadly; near the kink it clusters while still exploring; deep in Stage
2 **all twenty agents collapse onto a single tile** while an unvisited
corner of the grid keeps its knowledge. The temporal panels show the
same anatomy as trajectories: a slow plateau at low $\xi$, sustained
growth through the kink, and early saturation with declining marginal
harvest at $\xi = 0.9$.

![Spatial snapshots (a) and temporal trajectories (b) of the kink on Noisy2](../output/report_notebook_v1/prototypes/D5_combined_fig2.png)

*Figure 2.* **(a)** Spatial mechanism of the kink on a `noisypr5`
landscape at $t = 80$ (closed cohort, one seed; remaining knowledge on a
square-root colour scale, circle size = co-located agents): $\xi = 0.1$
scattered exploration ($12.3\%$ harvested, $39.5\%$ explored, largest
cluster 2); $\xi = 0.7$ clustering while exploring ($13.3\%$, $39.0\%$,
cluster 7); $\xi = 0.9$ collapse onto a single tile ($7.9\%$, $32.8\%$,
cluster 20) while an unvisited corner keeps its knowledge. **(b)**
Harvested knowledge share and explored grid share over 200 steps on
`noisypr5` (closed cohort, 20 seeds, shaded 95% bands) for four
visibility weights: plateau at low $\xi$, sustained growth through the
kink ($\xi = 0.7$), saturation collapse at $\xi = 0.9$. Prototype
artifacts (`output/report_notebook_v1/prototypes/`; builder
`scripts/fig_prototypes/build_snapshots_and_temporal.py`).

The static cliff is thus a *parameterized* verdict: it tells the
community "do not let visibility seeking exceed the kink". But in real
academia nobody sets $\xi$. The question that matters is whether the
community's own reproduction dynamics push it there — and that is an
evolutionary question, to which we now turn.

# 4. Endogenous Collapse: Darwinian Evolution of Curiosity

## 4.1 The selection bifurcation

Closing the reproduction loop (Section 2.2) turns the static axis into
an endogenous trajectory. Figure 3 follows population mean curiosity
$\bar{c}(t)$ over ten generations under the four fitness metrics, plus
the non-heritable control, on both canonical landscapes (20 seeds per
cell; founder cohort $c_i(0) \sim U(0,1)$).

![Selection bifurcation — output prestige selects curiosity up, pure visibility selects it down across the Stage-2 cliff](../output/report_notebook_v1/F_darwinian_curiosity_drift.png)

*Figure 3.* Trajectories over $t = 0$–$800$ of mean curiosity with the
Stage-2 cliff band $c \leq 0.2$ shaded (left), harvested knowledge share
(centre) and Corr($P_{\text{out}}$, $M^*$) (right), on `mgstd5` (top)
and `noisypr5` (bottom); $\sigma_c = 0.05$, lines are seed means with
95% CI bands. Source: `data/darwinian_curiosity_v1/cells/` (Part A, 400
runs); report `output/reports/darwinian_curiosity_v1.md`.

| Fitness $W_i$ | Landscape | $\bar{c}_{800}$ | share $c \leq 0.2$ | harvest |
| :--- | :--- | :--- | :--- | :--- |
| prestige (output) | mgstd5 | 0.698 $\pm$ 0.056 | 0.002 | 0.935 |
| prestige (output) | noisypr5 | 0.644 $\pm$ 0.073 | 0.022 | 0.646 |
| prestige_visibility | mgstd5 | 0.462 $\pm$ 0.103 | 0.172 | 0.921 |
| prestige_visibility | noisypr5 | 0.460 $\pm$ 0.124 | 0.262 | 0.618 |
| vis x prestige | mgstd5 | 0.453 $\pm$ 0.067 | 0.123 | 0.933 |
| vis x prestige | noisypr5 | 0.342 $\pm$ 0.082 | 0.262 | 0.612 |
| visibility | mgstd5 | 0.220 $\pm$ 0.052 | 0.480 | 0.905 |
| visibility | noisypr5 | 0.183 $\pm$ 0.058 | 0.610 | 0.548 |
| control (non-heritable) | both | 0.502 – 0.506 | 0.19 | — |

Three facts organize the bifurcation. **Output prestige selects
curiosity upward.** Under $W_i = P_i$, high-$c$ pioneers harvest richer
peaks early and reproduce more; the mean climbs to $0.64$–$0.70$ and the
sub-cliff share vanishes. **Pure attention selects curiosity downward
across the cliff.** Under $W_i = V_i$, low-$c$ visibility chasers sit in
dense clusters, enjoy higher instantaneous attention, and out-reproduce
pioneers: the mean falls to $0.220$ (mgstd5) and $0.183$ (noisypr5) —
at or below the Stage-2 threshold — with $48\%$ / $61\%$ of the
population at $c \leq 0.2$ and harvest degraded by $\approx 10$
percentage points on noisy terrain ($0.548$ vs. the $0.650$ control
norm). **The engine is inheritance, not demography.** Both non-heritable
controls hold $\bar{c}$ at $0.502$–$0.506$ — and their curiosity
trajectories are *bit-identical* across fitness metrics (fresh $U(0,1)$
draws consume the same random numbers regardless of who reproduces), an
exact mechanism witness rather than a statistical one; the control's
$19\%$ sub-cliff share is simply the $U(0,1)$ mass below $0.2$, which
the visibility engine more than doubles. The hybrid metrics order
monotonically between the poles, exactly as their attention content
predicts, and prestige concentration rises under `visibility` (top-10%
share $0.229$ / $0.241$ against $\approx 0.20$–$0.21$ elsewhere).

## 4.2 Robustness: smoothed attention and the tipping point

Two objections meet the bifurcation head-on. First, instantaneous
visibility is jumpy — would a slower attention stock, the kind
reputations actually are, arrest the drift? Second, pure visibility is
an extreme fitness — where is the tipping point between output and
attention weighting? Figure 4 answers both.

![Smoothed visibility stock still collapses, and selection tips against curiosity well below equal weighting](../output/report_notebook_v1/F_darwinian_v2_smoothed_beta.png)

*Figure 4.* Left: mean-curiosity trajectories when reproduction fitness
is the smoothed visibility stock $V_{\text{stock},i}(t) = \gamma_v V_{\text{stock},i}(t-1) + \max(V_i(t), 0)$ for $\gamma_v \in \{0.0, 0.5, 0.933\}$. Right: final mean curiosity and sub-cliff share across
the continuous fitness blend $W_i(\beta) = \tilde{P}_i^{1-\beta} \tilde{V}_i^{\beta}$, with the estimated tipping point $\beta^*$ and 95%
bootstrap CI. Source: `data/darwinian_v2_smoothed/` (320 runs); report
`output/reports/darwinian_v2_smoothed_beta.md`.

**Smoothing softens but does not arrest.** A five-year attention
half-life ($\gamma_v = 0.933$) lifts the final mean only from $0.220$
to $0.325 \pm 0.097$ on `mgstd5` and from $0.183$ to $0.229 \pm 0.069$
on `noisypr5`, with $34\%$–$50\%$ of the population still below the
cliff — because low-$c$ herders are *persistently* close to the crowd,
their cumulative stock outlasts pioneers' transient spikes. The collapse
is not a one-step noise artifact.

**Selection tips against curiosity well below 50/50.** The blend
$W_i(\beta) = \tilde{P}_i^{1-\beta} \tilde{V}_i^{\beta}$ (mean-normalized
stocks) moves $\bar{c}_{800}$ monotonically from upward selection at
$\beta = 0$ ($0.723$ / $0.627$) to steep collapse at $\beta = 1$
($0.271$ / $0.186$):

| Landscape | $\beta^*$ (linear) | 95% bootstrap CI | $\beta^*$ (PCHIP) |
| :--- | :--- | :--- | :--- |
| mgstd5 | 0.392 | [0.277, 0.529] | 0.379 |
| noisypr5 | 0.231 | [0.142, 0.530] | 0.211 |

Even when reproduction rewards $60\%$–$75\%$ production and only
$25\%$–$40\%$ visibility, Darwinian selection already erodes curiosity —
and noisy terrain tips earlier. Equal weighting ($\beta = 0.5$) is
already on the wrong side ($0.426$ / $0.460$). If the static cliff says
"visibility seeking beyond $\xi^* \approx 0.6$–$0.8$ is dangerous", the
evolutionary answer is that a *quarter* of that weight in the
reproduction rule suffices to walk the community there by itself.

## 4.3 The epistemic cost: paradigm-shift blindness

Does the evolved low-curiosity community merely mine less efficiently,
or does it lose the capacity for frontier science? We inject a fresh
Gaussian peak (added mass $0.50$, $\sigma = 3$, placed at the tile
maximizing the minimum distance to all active agents) at $t = 400$ —
after five generations of selection — and measure discovery and
extraction over the remaining five (200 runs; report
`output/reports/darwinian_v2_paradigm_shock.md`).

![Post-shock adaptability — visibility-evolved communities are slower to find the new paradigm and mine less of it](../output/report_notebook_v1/F_darwinian_v2_paradigm_shock.png)

*Figure 5.* Post-shock adaptability across five arms on `mgstd5` (top)
and `noisypr5` (bottom): cumulative post-shock harvest flow (left),
discovery latency with discovery share (centre), and the exact fraction
of the injected $0.50$ new-paradigm mass mined (right). Source:
`data/darwinian_v2_shock/`.

| Arm (mgstd5 / noisypr5) | $\bar{c}_{400}$ | Latency (steps) | Peak mined |
| :--- | :--- | :--- | :--- |
| prestige | 0.635 / 0.605 | 54.4 / 16.1 | 0.622 / 0.629 |
| non-heritable | 0.480 / 0.507 | 55.7 / 14.8 | 0.605 / 0.637 |
| vis x prestige | 0.482 / 0.442 | 74.8 / 44.0 | 0.596 / 0.584 |
| visibility | 0.304 / 0.253 | 146.3 / 109.3 | 0.455 / 0.483 |
| visibility lottery | 0.550 / 0.550 | 37.0 / 21.4 | 0.602 / 0.615 |

The evolved `visibility` community enters the shock at $\bar{c} = 0.30$
/ $0.25$ and pays for it twice. **Discovery latency**: $146.3 \pm 56.2$
steps on `mgstd5` (2/20 seeds never find the peak within 400 steps)
versus $54.4$ under `prestige`, and $109.3 \pm 44.1$ versus $16.1$ on
`noisypr5` — $2.7$–$4.0\times$ and $5.1$–$7.4\times$ slower
respectively (all paired $p \leq 0.009$). **Extraction**: only $0.455$
/ $0.483$ of the injected mass mined, against $0.622$ / $0.629$ under
`prestige` — a loss of $16.6$ pp ($p = 0.0014$) on clean terrain and
$14.6$ pp ($p = 5.4 \times 10^{-5}$) on noisy terrain, now visible
precisely because the shock removes the mined-out baseline that masked
the clean-terrain cost in Section 4.1. The mechanism is twofold: spatial
herding leaves blind spots (maximin distance to the new peak $17.7$ /
$18.0$ tiles under `visibility` — near the torus maximum of 20 —
versus $13.4$ / $10.7$ under `prestige`), and even on contact,
low-curiosity agents climb the new gradient at $8.3$ / $6.1$ steps per
tile against $1.3$–$4.1$ for every comparison arm. The lottery column
anticipates Section 5: under a pure reproduction lottery the community
arrives at the shock with $\bar{c} = 0.55$, finds the peak in $37.0$ /
$21.4$ steps (100% of seeds) and mines $0.602$ / $0.615$ of its mass —
statistically indistinguishable from `prestige`.

# 5. Institutional Countermeasures: The Lottery Policy Inversion

If visibility-weighted reproduction is the selection pressure, which
institutional reforms relieve it? The static baseline (Section 3, and
the v3.5 archive) offered a clear verdict for *fixed* curiosity:
score-keeping reforms are inert — re-indexing prestige stocks changes
nothing, and PhD entry lotteries "redistribute places, not topics"
(lottery penalty change $-0.9\%$) — while physical mobility works:
sabbatical relocation shocks cut the high-visibility welfare penalty by
about $40\%$ and lift exploration from $31.5\%$ to $97.6\%$ at
$\xi = 0.9$. The evolutionary experiment reruns the same reform menu
against the *endogenous* drift (640 runs; Figure 6), and the verdict
inverts.

![Countermeasure comparison — paired deltas against the visibility-reproduction baseline](../output/report_notebook_v1/F_darwinian_interventions_v2.png)

*Figure 6.* Paired same-seed deltas (mean $\pm$ 95% CI, 20 seeds)
against the Part-A baseline ($\alpha = 1.0$, no sabbatical,
$\gamma = 0.933$, $\sigma_c = 0.05$) for final mean curiosity (left),
final harvested share (centre) and time-mean Corr($P_{\text{out}}$,
$M^*$) (right), under `vis_x_prestige` (top) and `visibility` (bottom)
reproduction; purple circles `mgstd5`, orange squares `noisypr5`.
Source: `data/darwinian_curiosity_v1/cells/` (Part B); report
`output/reports/darwinian_curiosity_v1.md`. Dot-and-whisker variant
without connecting segments (the arms are categorical, not a
continuum).

| Arm ($\Delta$ vs. `visibility` baseline) | mgstd5 | noisypr5 | Verdict |
| :--- | :--- | :--- | :--- |
| lottery $\alpha = 0$ | +0.353 [+0.248, +0.459] | +0.360 [+0.246, +0.474] | full arrest |
| lottery $\alpha = 0.5$ | +0.170 [+0.094, +0.246] | +0.106 [+0.018, +0.193] | half arrest |
| sabbatical $p = 0.02$ | -0.007 [-0.099, +0.085] | +0.169 [+0.012, +0.326] | terrain-conditional |
| retention $\gamma = 0.5$ | +0.024 [-0.060, +0.107] | +0.069 [+0.003, +0.135] | near-null |
| retention $\gamma = 1.0$ | +0.043 [-0.027, +0.114] | +0.083 [-0.003, +0.169] | near-null |
| mutation $\sigma_c = 0.15$ | +0.009 [-0.037, +0.055] | +0.012 [-0.066, +0.090] | null |
| junior $\epsilon = 0.30$ | -0.024 [-0.094, +0.046] | +0.070 [-0.046, +0.185] | null |
| random spawn | +0.086 [-0.010, +0.181] | +0.061 [-0.048, +0.171] | null |

**The pure PhD grant lottery is the only reform that fully arrests the
collapse.** Removing the selection gradient ($\alpha = 0$) restores
$\bar{c}_{800}$ to $0.573$ / $0.542$ (from $0.220$ / $0.183$), cuts the
sub-cliff share by $36$–$42$ pp, and *improves* harvest by $+0.02$ /
$+0.09$ — there is no efficiency trade-off to bargain away. The damped
lottery ($\alpha = 0.5$) recovers roughly half the drift. A dedicated policy-threshold sweep (`output/reports/darwinian_v3_robustness_policy.md`, Figure 8a, 680 runs) maps both real-world lottery designs continuously across $x \in \{0, 0.25, 0.5, 0.75, 1.0\}$: **mixed-funding lotteries** (allocating a fraction $f_{\text{lot}}$ of PhD slots uniformly and the rest by visibility) require **$f_{\text{lot}}^* \approx 0.61$** (`mgstd5`) and **$0.62$** (`noisypr5`) to hold $\bar{c}_{800} \ge 0.40$ safely above the Stage-2 cliff, while **damped roulettes** ($p_i \propto W_i^{\alpha}$) require $\alpha^* \approx 0.45$ on `mgstd5` and $\alpha^* \approx 0.18$ on `noisypr5`. Section 4.3
adds the functional bottom line: the lottery fully rescues paradigm-shift
adaptability (latency $-109.3$ / $-87.9$ steps, $p = 0.0050$ /
$0.0012$; new-paradigm mass $+14.7$ / $+13.2$ pp, $p = 0.0092$ /
$0.0004$; 100% discovery). It is the selection gradient itself — not
noise, not memory, not placement — that does the damage, so only
removing the gradient repairs it.

**The statically-effective reforms degrade or fade.** Sabbaticals, the
static winner, help only on noisy terrain ($+0.17$, CI excludes zero)
and significantly *backfire* on clean terrain under `vis_x_prestige`
($-0.084$ [$-0.160$, $-0.008$]): relocating trapped agents pays when
the landscape still rewards exploration and re-anchors the herd when
attention-weighted prestige dominates. Retention tuning ($\gamma \in \{0.5, 1.0\}$), junior perception noise ($\epsilon = 0.30$ for tenure
$< 20$) and random birth-tile dispersal are nulls on the drift.
**Higher mutation can feed the cliff**: $\sigma_c = 0.15$ significantly
lowers $\bar{c}$ under `vis_x_prestige` on clean terrain ($-0.097$;
sub-cliff share $+23$ pp) — symmetric mutation around a low-$c$ parent
mass injects variance that the attention filter then skews downward.
(Random spawn does move *alignment* — $\Delta$Corr $+0.096$ on `mgstd5`
but $-0.049$ on `noisypr5`, both CIs excluding zero — a flag for the
boundary discussion, not a countermeasure.)

The inversion is the paper's policy headline: **a reform's value depends
on whether curiosity is a parameter or a population trait.** In the
static world, lotteries cannot help because curiosity is fixed and only
mobility changes behaviour; in the evolutionary world, mobility shocks
treat symptoms within a generation while the lottery removes the
intergenerational selection pressure that manufactures the symptom.
Simulated annealing, tested and retained in the static archive, is
deliberately not a candidate here (we follow the article storyline in
judging it institutionally unrealistic).

# 6. Structural Robustness: Raw Proximity Dominates Past-Prestige Weighting

A natural objection to the whole construction is that the visibility
proxy might work through *whose* attention it aggregates — the
eminence-weighted $d_{\text{own},P}$ — rather than through proximity as
such. The attraction-trias sweep answers it by sweeping the blend
$V_i(w)$ between the unweighted headcount rule ($w = 0$) and the
prestige-weighted rule ($w = 1$) jointly with the visibility axis
$\xi$ across **5,400 runs** on three landscapes (`mgstd5`, `MultG6`,
`Noisy2`; 90 cells $\times$ 20 seeds each; reports
`output/reports/attraction_heatmap_v1.md` and
`attraction_heatmap_landscapes_v1.md`).

![Attraction-trias heatmap — iso-lines are vertical: raw proximity dominates past-prestige weighting](../output/report_notebook_v1/F_attraction_trias_heatmap.png)

*Figure 7.* Harvested share (left) and time-mean Corr($P_{\text{out}}$,
$M^*$) (right) over $(\xi, w)$, closed cohort (top) and stationary
turnover (bottom), `mgstd5`; `data/attraction_heatmap_adr0003/`, 1,800
runs. Iso-lines are vertical in every panel.

| Landscape | $\theta$ range (4 panels) | Verdict | Corner $w$-effect ($M0$, $\xi = 1$) |
| :--- | :--- | :--- | :--- |
| mgstd5 | $0.33°$–$0.63°$ | vertical | +0.0545 [+0.020, +0.108] |
| MultG6 | $0.22°$–$0.63°$ | vertical | +0.0382 [+0.005, +0.091] |
| Noisy2 | $0.75°$–$1.33°$ | vertical | +0.2087 [+0.080, +0.347] |

All **12 of 12** panels are vertical ($\theta \in [0.22°, 1.33°]$, an
order of magnitude inside the $10°$ threshold): the surfaces are
governed by the proximity axis $\xi$ on every terrain, and
past-prestige weighting exerts a detectable effect only at the
zero-curiosity corner — where eminence weighting partially rescues
alignment (most strongly on `Noisy2`, $+0.209$) — and even there the
rescue largely vanishes under turnover (significant only on `mgstd5`,
$+0.028$). Substantively: the evolutionary selection pressure of
Sections 4–5 runs through *where peers stand*, not through how the
attention index is weighted, so re-engineering the visibility metric
cannot defuse it either.

**Scale, long-horizon, and collaboration robustness (Figure 8).** Three structural stress tests (`output/reports/darwinian_v3_robustness_policy.md`, 680 runs; `darwinian_v3_m2_bridge.md` and `darwinian_v3_m2_buffer.md`, 480 runs) confirm that the evolutionary collapse is neither a small-population drift artefact nor a short-horizon transient:
1. *Finite size ($N = 50$, $g = 0.625$ preserving the 80-step generation):* Raising cohort size $2.5\times$ **deepens** the visibility collapse — $\bar{c}_{800}$ plunges to **$0.099$** (`mgstd5`) and **$0.118$** (`noisypr5`) against $0.220$ / $0.183$ at $N = 20$ — showing that genetic drift at $N = 20$ actually *understated* the selection gradient, while both output-prestige up-selection ($0.73$ / $0.69$) and the lottery rescue ($0.58$ / $0.45$) remain intact.
2. *20-generation horizon ($H = 1600$):* Over 20 generations, the 5-year smoothed visibility stock ($\gamma_v = 0.933$) **crosses the Stage-2 cliff completely** on both terrains ($\bar{c}_{1600} = 0.21$ / $0.19$, **$58\%$–$63\%$ sub-cliff**, 14–17 of 20 seeds crossing) — smoothing attention only delays collapse to mid-horizon. By contrast, `vis_x_prestige` equilibrates near $0.43$ (`mgstd5`) / $0.35$ (`noisypr5`, 10/20 crossing) and the geometric blend $\beta = 0.5$ self-limits at $0.41$–$0.45$.
3. *Horizontal collaboration (`Tier M2` bridge):* Across 480 runs crossing goal-matching ($\lambda = 1$) and prestige-matching ($\lambda = 0$) over `credit_sharing` $\times$ `dyadic_move_pull`, **goal-matched collaboration buffers visibility collapse without arresting it** — positive in **12 of 12** `credit` $\times$ `pull` cells (significant in 8/12; $+0.165$ `[+0.041, +0.288]` on `mgstd5`, $+0.228$ `[+0.082, +0.374]` on `noisypr5` at `pull = 1`, holding $\bar{c}_{800} \approx 0.38$–$0.41$, driven by `dyadic_move_pull` while credit regime is secondary), though at a harvest/alignment cost on `mgstd5` ($-0.054$ / $-0.058$). Under `prestige` fitness, `M2` is completely neutral ($\Delta \bar{c} = 0.000$ / $+0.011$). Explicit collaboration thus acts as a partial tax on herd advantage rather than a cure, reserving full `M2` network dynamics (`P-0010` link dissolution) cleanly for Paper 2.

![Policy thresholds, finite-size robustness (N=50), and 20-generation equilibrium (H=1600)](../output/report_notebook_v1/F_darwinian_v3_robustness_policy.png)

*Figure 8.* **Policy threshold and structural robustness** (`data/darwinian_v3_policy/`, 34 cells $\times$ 20 seeds = 680 runs, `ADR-0003` clock). **(a)** Partial-lottery threshold: mixed-funding share $f_{\text{lot}}$ vs. damped roulette $1-\alpha$ ($f_{\text{lot}}^* \approx 0.61$–$0.62$ to hold $\bar{c}_{800} \ge 0.40$). **(b)** Finite-size check ($N = 20$ vs. $N = 50$): collapse deepens at $N = 50$ ($0.099$ / $0.118$) while lottery rescue and prestige up-selection hold. **(c)** 20-generation trajectories ($H = 1600$): 5-year smoothed visibility stock crosses the cliff completely ($0.21$ / $0.19$, 58%–63% sub-cliff). Model-internal, not calibrated.

On **open-endedness**, the finite-stock landscape is a deliberate constraint: an open-ended refill pilot (harvest-conserving Gaussian neighbour refill; `IE-0006` Option 5 / `P-0007` executed, reports `refill_gaussian_v1.md` / `refill_gaussian_v2.md`, 1,080 runs up to $H = 800$) shows that local redistribution avoids occupied-tile lock-in and saturates exploration at $\sigma = 6$, but evolves as flat sub-diffusive churn (directedness $0.023$–$0.032$) with throughput $0.0049$/step against $0.343$/step for frontier refills — paradigm *renewal*, not stock preservation, is the channel that matters, which is why Section 4.3 tests a paradigm shock directly.

# 7. Policy Discussion and Limitations

**Policy.** Three lessons survive the model's stylization. (1) *Watch
the reproduction rule, not just the reward rule.* A discipline's output
incentives and its *selection* incentives are different levers; the
damage in this model is done by who gets to train the next generation.
Doctoral admissions and grant allocation by pure attention metrics —
visibility, fashion, cluster membership — manufacture low-curiosity
communities within a handful of generations even when output-based
evaluation keeps working for the sitting cohort. (2) *Lotteries are not
anti-excellence here; they are anti-selection.* The objection that grant
lotteries abandon quality control assumes the selection gradient tracks
the goal. When the gradient tracks a proxy, removing it restores the
trait distribution that output-based rewards would have produced anyway
— at zero measured efficiency cost, and with paradigm-shift
adaptability recovered. Partial lotteries (a lottery share $\alpha$ of
slots) buy proportional relief, giving funders a tunable instrument
rather than a binary. (3) *Mobility policies are generation-conditional
tools.* Sabbaticals treat the symptom within a career and only where the
terrain still rewards exploration; they cannot stop the trait
distribution itself from drifting, and under attention-weighted prestige
they can re-anchor the herd.

**Limits of the Darwinian analogy.** The inheritance channel is
cultural, not genetic: curiosity here is a transmitted disposition —
the temperament a doctoral student absorbs from a supervisor's example
— not a biological trait, and supervisors in reality are chosen by
students as much as the reverse. Our roulette models the institutional
side of that two-sided market (who gets the grant line, the research group, the
PhD slot), which is the side funders can govern — and it is precisely
the governable side that the lottery addresses. Nor does the model need
the analogy to be exact: the collapse requires only that transmitted
curiosity correlate with supervisor curiosity and that reproduction
weight correlate with attention, both of which are weaker claims than
any gene-culture coevolution story.

**Limitations.** The model is stylized and not calibrated: baseline $N = 20$ on a
$20 \times 20$ torus (verified at $N = 50$ in Figure 8b, where collapse deepens to $0.099$–$0.118$, ruling out small-$N$ drift), two landscape families, 20 seeds per cell, a
one-parameter curiosity trait, and a one-channel attention proxy. The
cliff crossing is large relative to seed noise; the countermeasure
*nulls* are power-limited statements, and the $\beta^*$ intervals are
wide (a finer grid around $\beta \in [0.15, 0.55]$ would narrow them).
The shock placement reflects each arm's endogenous coverage (a
fixed-distance sensitivity check was not run), the $\alpha = 0$ arm is
bit-identical across fitness metrics by construction ($W_i^0 = 1$), and
"visibility" throughout is the prestige-weighted proximity rule
$d_{\text{own},P}$ — which Section 6 shows to be interchangeable with
the headcount rule for every aggregate reported. None of the numbers are
empirical estimates; they are mechanism statements about this model.

# 8. Provenance and Figure-to-Artifact Map

Every number in this manuscript is recomputed from a checkpointed run
archive and cited next to its claim; no number is carried by memory or
paraphrase. The run drivers subclass the unmodified model
(`sciencemodels/`); each carries a bit-identity proof at baseline,
binding canaries per knob, schema and timing probes, and checkpointed
per-cell archives with atomic writes (`data/*/state/*.json`); all seven
figures pass the house visual-QA contract with zero failures, with every
plotted value in an adjacent `_data.csv` sidecar. The static baseline
(Section 3) reuses the verified v3.5 archive (`drafts/paper_sketch_v1.md`
and its Section 9 ledger of 7,960 paired runs), which is preserved
intact.

| Section | Core claims | Source reports | Run archives (under data/) |
| :--- | :--- | :--- | :--- |
| 3 (static cliff) | two-stage scale; kink $\xi^* \in [0.6, 0.8]$; spatial collapse | `paper_sketch_v1.md` (v3.5), `welfare_probe_v1.md` | fig1_xi_adr0003; welfare_adr0003; prototypes (under output/report_notebook_v1/) |
| 4.1 (bifurcation) | prestige up $0.70/0.64$; visibility down $0.220/0.183$; control flat | `darwinian_curiosity_v1.md` | darwinian_curiosity_v1 (Part A, 400 runs) |
| 4.2 (smoothing, $\beta^*$) | stock $0.325/0.229$; $\beta^* = 0.392/0.231$ | `darwinian_v2_smoothed_beta.md` | darwinian_v2_smoothed (320 runs) |
| 4.3 (paradigm shock) | latency $2.7$–$7.4\times$; mined $-16.6/-14.6$ pp; lottery rescue | `darwinian_v2_paradigm_shock.md` | darwinian_v2_shock (200 runs) |
| 5 (countermeasures) | lottery $+0.35$; sabbatical terrain-conditional; nulls | `darwinian_curiosity_v1.md` | darwinian_curiosity_v1 (Part B, 640 runs) |
| 6 (proximity vs. weighting) | 12/12 vertical; $\theta \leq 1.33°$ | `attraction_heatmap_v1.md`, `attraction_heatmap_landscapes_v1.md` | the three attraction_heatmap archives, one per landscape (5,400 runs) |
| 6 (boundaries & v3) | $f_{\text{lot}}^* \approx 0.61\text{–}0.62$; $N=50$ deepens ($0.099/0.118$); $H=1600$ smoothed cliff; `M2` buffers $+0.165/+0.228$ (12/12 cells); refill churn | `darwinian_v3_robustness_policy.md`, `darwinian_v3_m2_bridge.md`, `darwinian_v3_m2_buffer.md`, `refill_gaussian_v1/v2.md` | darwinian_v3_policy (680); darwinian_v3_m2 + buffer (480); refill_gaussian_v1/v2 (1,080) |

**Figure-to-artifact map.**

| Figure | Content | Artifact (under output/report_notebook_v1/) | Builder (under scripts/) |
| ---: | :--- | :--- | :--- |
| 1 | Two-stage scale across the visibility axis | F6_v2_two_stage_proxy_failure.png | fig_F6_v2.py (report_notebook/); archive fig1_xi_adr0003 |
| 2 | Spatial snapshots (a) + temporal trajectories (b) of the kink | prototypes/D5_combined_fig2.png (composited from the two D5 artifacts) | the D5 prototype builder (fig_prototypes/) |
| 3 | Selection bifurcation | F_darwinian_curiosity_drift.png | plot_darwinian_curiosity.py (darwinian_curiosity/); archive darwinian_curiosity_v1 |
| 4 | Smoothed stock + tipping point | F_darwinian_v2_smoothed_beta.png | the v2 smoothed/beta builder (darwinian_curiosity/); archive darwinian_v2_smoothed |
| 5 | Paradigm-shift adaptability | F_darwinian_v2_paradigm_shock.png | plot_v2_paradigm_shock.py (darwinian_curiosity/); archive darwinian_v2_shock |
| 6 | Countermeasure deltas | F_darwinian_interventions_v2.png | plot_darwinian_curiosity.py (darwinian_curiosity/); archive darwinian_curiosity_v1 |
| 7 | Attraction-trias heatmap | F_attraction_trias_heatmap.png | plot_attraction_heatmap.py (attraction_heatmap/); archive attraction_heatmap_adr0003 |
| 8 | Partial-lottery threshold, $N=50$ finite-size, & $H=1600$ equilibrium | F_darwinian_v3_robustness_policy.png | plot_v3_robustness_policy.py (darwinian_curiosity/); archive darwinian_v3_policy |

# Revision log

| Version | Date | Scope |
| :--- | :--- | :--- |
| 1.1 | 2026-12-13 | Integrated `darwinian_v3_robustness_policy` (Figure 8: $f_{\text{lot}}^* \approx 0.61\text{–}0.62$, $N=50$ deepening collapse, $H=1600$ smoothed-stock crossing) and `darwinian_v3_m2_{bridge,buffer}` (`M2` $\lambda=1$ buffers across 12/12 cells without arresting); committed missing `D5_combined_fig2.png`; scrubbed stray `"lab"` and fixed `refill_gaussian_v1/v2` archive name. |
| 1.0 | 2026-12-12 | First full draft on the merged Darwinian archive (static baseline from the v3.5 sketch; evolutionary Sections 4–6 from the 2026-12-12 pilot and v2 rounds). |

**References.** Goodhart, C. (1975); John et al. (2023, *Behavioral and
Brain Sciences* proxy-failure target article; see
`context/Hunting_Proxy_Patterns.md`); Kitcher, P. (1990); Merton, R. K.
(1968); Petersen, A. M. et al. (2014); Smaldino, P. E. and McElreath, R.
(2016), *Royal Society Open Science* 3:160384; Strathern, M. (1997);
Strevens, M. (2003); Thoma, J. (2015); Weisberg, M. and Muldoon, R.
(2009); Zollman, K. J. S. (2010).
