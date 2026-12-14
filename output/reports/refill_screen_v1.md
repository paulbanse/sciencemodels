---
title: "Refill screen v1 (ADR-0005, CONT8): refill mode, population size and landscape under curiosity selection, on one integrated engine"
version: 1
date: 2026-12-14
revision-vehicle: strikethrough
revision-renders: "md, pdf"
tags: [adr-0005, cont8, ie-0009, refill, evolution, curiosity, selection, darwinian-curiosity, not-calibrated]
project: sciencemodels
---

**Version 1** (December 2026)

> **Flag (2026-12-14, added after this report): `prestige_visibility` has changed definition.** `ADR-0006` Module 2 renormalised the perceived recognition flow after these runs. Every run in this report selects on `prestige_visibility`, so every run used the earlier definition, and the current code no longer reproduces them. On Jakob's Part A protocol ($N = 20$, no refill, mutation SD 0.05, the same 20 seeds), the current code reproduces his archived `prestige`, `vis_x_prestige` and `visibility` end points to the third decimal. It moves `prestige_visibility` from 0.462 to 0.469 (`mgstd5`) and from 0.460 to **0.404** (`noisypr5`); the share at or below the cliff falls from 0.262 to 0.182 (`scripts/evolution/check_darwinian_fusion.py`, `data/evolution_fusion_check/summary.json`). The conclusions here should be rechecked under the current definition (`ADR-0008`, first run due).

> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13).
> Paul asked on 2026-12-14 to integrate the two evolution lines (his
> `scripts/evolution/`, Jakob's `scripts/darwinian_curiosity/`), to apply
> `ADR-0005` to the refill, and to screen first which variables matter,
> "especially refill; population size and grid type". The lottery and noisier
> PhDs were to stay out. This report covers the integration and the screen.
> Every number comes from `data/refill_screen_v1/` (computed by
> `scripts/evolution/analyse_refill_screen.py`) or from
> `data/adr0005_checks/`.

# Verdict

1. **Population size is the only one of the three variables that clearly
   moves curiosity.**
   - After 10 generations, mean curiosity has fallen from 0.5 to 0.41 at
     $N = 20$ and to 0.21 at $N = 50$ (mean over refills and landscapes).
   - $N$ explains 21% of the variance of mean curiosity at $t = 800$.
     Refill explains 0.2% ($p = 0.8$), landscape 0.7% ($p = 0.08$), and no
     interaction reaches 1%.
   - The share of researchers at $c \le 0.2$ is 0.29 at $N = 20$ and 0.57 at
     $N = 50$.
2. **The disagreement between the two lines is mostly $N$.**
   - At $N = 20$, the 15 refill-landscape cells end between 0.34 and 0.47,
     close to Jakob's 0.46.
   - At $N = 50$ they end between 0.17 and 0.27, close to the article
     line's 0.19.
   - Refill and landscape do not account for the gap.
3. **Refill sets the harvest, not the selection.**
   - Harvest per generation over the 800 steps: 0.082 with no refill;
     0.16–0.20 with refill.
   - In the last generation, the depletable landscape yields 0.022. The
     refills yield:
     - `random_cells` 0.157;
     - `potential_landscape` 0.147;
     - `periodic_peak` 0.123;
     - `gaussian_neighbour` 0.117.
   - $N = 50$ harvests twice what $N = 20$ does (0.211 against 0.105 per
     generation).
4. **The refill modes rank differently by landscape.**
   - `potential_landscape` stands out only on the hills: at $N = 50$, 0.385
     per generation against 0.25 for the Gaussian and periodic refills. On
     the two noisy landscapes it harvests like them (0.19–0.20), because
     potentials drawn from a noisy recipe are nearly flat.
   - `random_cells` harvests the most on the noisy landscapes (0.255 and
     0.266 at $N = 50$).
5. **One weak refill effect on curiosity, at $N = 50$ only.**
   - Within $N = 50$, refill explains 4% of the variance of mean curiosity
     ($p = 0.014$).
   - `random_cells` ends 0.06 above the other four refills pooled
     ($p = 0.013$). This would not survive a correction for five
     comparisons.
   - The same mode lowers $\mathrm{Corr}(\text{prestige}, \text{ideal
     merit})$ by 0.17 ($p = 3 \times 10^{-10}$): the step's whole harvest
     lands on one random tile, so prestige tracks luck more than merit.
   - Worth a confirmation run with more seeds.
6. **Most of the variation in curiosity is between runs of the same cell**:
   77% of the variance at $t = 800$. The spread of mean curiosity across runs
   is 0.23 at $N = 20$ and 0.11 at $N = 50$ (SD within a cell). Smaller
   populations drift more.
7. **The screen reproduces Jakob's published baseline exactly.** The two
   anchor cells give, to the digits he reports, the numbers in
   `darwinian_curiosity_v1` (table below).

# Integration: one engine, five refill modes

**The five `ADR-0005` modes are in the core.**

- `sciencemodels/refill.py` holds them; `MyModel(refill_mode=...)` selects
  one: `off` (the default), `random_cells`, `gaussian_neighbour`,
  `periodic_peak`, `potential_landscape`.
- `MyModel` calls the engine after each harvest and once at the end of each
  step. With `off` nothing is drawn: `tests/test_smoke.py` passes, including
  its bit-identity digests from before the change.
- Random draws: `gaussian_neighbour` uses the model's generator, as the
  legacy code did. The other modes use generators seeded from `agent_seed`.
  The arms of one seed therefore see the same refill draws.

**The two selection loops are one model.**

- `scripts/evolution/evolution_model.py` now keeps the selection loop in a
  mixin. Two classes use it:
  - `EvolutionModel` sits on the legacy Gaussian refill and reproduces every
    stored run.
  - `SelectionModel` sits on core `MyModel` and takes the five modes.
- One rule differed between the lines: whom an all-zero weight vector
  draws. That happens once per run, at the newcomer spawned during model
  set-up, when every stock is still zero.
  - Paul's loop drew uniformly over the roster.
  - `MyModel` and Jakob's `DarwinianModel` take the first researcher on the
    roster.
- With `zero_weight_pick="first"` and no refill, `SelectionModel`
  reproduces `DarwinianModel` bit for bit. The check compared curiosities
  and the knowledge map after every step: 24 runs of 800 steps,
  `prestige_visibility` fitness, $N = 20$, both of Jakob's landscapes,
  mutation SD 0.05 and 0.1.

**Checks** (`scripts/evolution/check_adr0005_equivalence.py`,
`data/adr0005_checks/`). Every replay matched its reference exactly, with no
tolerance.

| Check | Runs | Result |
| --- | --- | --- |
| `EvolutionModel` after the refactor and the core edit, against stored Gaussian-refill runs | 4 | identical |
| `SelectionModel(refill_mode="gaussian_neighbour", refill_sigma=5)`, against the same stored runs | 4 | identical |
| `SelectionModel(refill_mode="off")` against `EvolutionModel(refill_sigma=None)` | 1 | identical |
| `SelectionModel(refill_mode="potential_landscape")` against the stored new-peak runs (potential switches and refill totals included) | 4 | identical |
| The rewritten article driver against stored new-peak run files, every field but the wall time | 3 | identical |
| `SelectionModel` against Jakob's `DarwinianModel`, after every step | 24 | identical |
| Stock after every step, every mode, two landscapes, 300 steps | 10 | worst error $2.3 \times 10^{-15}$ |

The first run of the checker also replayed `newpeak_model.NewPeakModel`
against its own stored runs (4 runs, identical). Its output is kept as
`data/adr0005_checks/equivalence_with_newpeak_model.json`, and the class
was then retired; commit `043fa2b` has it.

**New-peak data renamed, not rerun.**

- `IE-0009` "new_peak" refilling is `ADR-0005` mode 5. Paul: "don't rerun
  experiment, if the problem is naming, just adapt the naming in the data".
- `scripts/evolution/rename_newpeak_to_potential_landscape.py` made the
  changes:
  - the folder `data/article_figures_newpeak/` is now
    `data/article_figures_potential_landscape/`;
  - the `refill` field of 560 run files and 120 population files, and both
    design files, now say `potential_landscape`.
- No number changed; the script compares every number before and after.
  The analysis output, rebuilt, is identical apart from the key name.

**Article figures folder deleted.** `drafts/article_latex_files/figures/`
is no longer committed (`.gitignore`). The plotting scripts rebuild it from
the data; a test render into a scratch folder worked for every figure.

# Design of the screen

- **Engine.** `SelectionModel`, `zero_weight_pick="first"`.
- **Selection.** The supervisor is drawn in proportion to the cumulative
  `prestige_visibility` stock. This is the arm on which the two lines
  disagreed: Jakob found 0.46 at 10 generations, $N = 20$, no refill; Paul
  found 0.19 at 10 generations, $N = 50$, Gaussian refill. Curiosity is
  inherited with mutation SD 0.1 (the article line), and founders draw
  $c \sim U(0, 1)$.
- **World.** The `ADR-0003` world of both lines:
  - 20 x 20 torus;
  - harvest 0.02;
  - `fixed_span` careers of 80 steps;
  - one newcomer every $80 / N$ steps;
  - 800 steps (10 generations of 40 years).
- **Factors.** 5 x 2 x 3 = 30 cells, 20 seeds each, 600 runs.

| Factor | Levels |
| --- | --- |
| Refill (`ADR-0005`) | `off`; `random_cells` (each step's harvest returns to $m = 1$ random tile); `gaussian_neighbour` ($\sigma = 5$); `periodic_peak` (every 100 steps the accumulated harvest returns as one torus Gaussian peak, $\sigma = 3$, at the tile farthest from every researcher); `potential_landscape` (`IE-0009`) |
| Population size $N$ | 20 (Jakob's line), 50 (the article line) |
| Landscape | `mgstd5`, two von Mises hills; `noisypr5`, Jakob's noisy hill ($U(0, 1)$ plus 5 times one hill); `randominit`, i.i.d. $U(0, 1)$ per tile (the article's "noise") |

- **Anchor.** Two more cells, 40 runs, at Jakob's Part A baseline exactly:
  `off`, $N = 20$, mutation SD 0.05, on `mgstd5` and `noisypr5`. They tie
  the screen to his reported numbers; they do not explore the mutation size.
- **Stock check in every run, after every step.**
  - The identity $\sum K = K_{tot} - \text{harvested} + \text{added}$ holds
    to $10^{-12}$.
  - Modes 2, 3 and 5 keep $\sum K = K_{tot}$ after every step; mode 4 at
    every respawn.
  - The sweep started only after a probe passed: seed 0 of every refill and
    landscape at $N = 50$, 15 runs, plus a determinism check.
- **Out of the screen** (Paul): the lottery, and the mutation size.

# Results

![Mean curiosity at $t = 800$ (top) and knowledge harvested per generation
over the 800 steps (bottom), by refill mode, population size and landscape.
Dots: means over 20 runs; bars: 95% intervals. Dashed line: the founders'
mean curiosity.](../../data/refill_screen_v1/figures/screen_overview.png)

**Share of the variance explained** (eta$^2$, balanced three-way ANOVA on
the 600 runs; R = refill, N = population size, L = landscape; bold where
$p < 0.001$).

| Outcome | R | N | L | R x N | R x L | N x L | R x N x L | Between runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean curiosity, $t = 800$ | 0.002 | **0.212** | 0.007 | 0.007 | 0.004 | 0.000 | 0.003 | 0.765 |
| Share $c \le 0.2$, $t = 800$ | 0.003 | **0.273** | 0.006 | 0.005 | 0.008 | 0.001 | 0.003 | 0.702 |
| Harvest per generation, 800 steps | **0.247** | **0.407** | **0.153** | **0.084** | **0.063** | **0.001** | **0.009** | 0.038 |
| Harvest, last generation | **0.408** | **0.262** | **0.014** | **0.104** | **0.057** | 0.000 | 0.002 | 0.153 |
| Explored share of tiles, $t = 800$ | **0.073** | **0.402** | **0.287** | 0.002 | **0.054** | **0.051** | 0.003 | 0.128 |
| Corr(prestige, ideal merit), last generation | **0.050** | **0.269** | 0.000 | **0.044** | 0.018 | 0.001 | 0.009 | 0.610 |
| Share on the most crowded tile, last generation | 0.011 | 0.001 | 0.012 | 0.015 | 0.006 | 0.002 | 0.007 | 0.945 |

*Between runs* is the share of the variance that comes from runs with the
same settings (same refill, $N$ and landscape; only the seed differs), the
ANOVA residual. The seed sets:

- the initial landscape draw;
- the founders' curiosities and positions;
- every move, supervisor draw and mutation.

For curiosity, 77% of the spread across the 600 runs is of this kind:
repeats of one setting end far apart, because selection in a small
population drifts. The effect of $N$ is still clear ($p = 4 \times
10^{-32}$), because 20 runs per cell pin each mean down. The harvest, by
contrast, is almost fully set by the settings (4% between runs).

**Mean curiosity at $t = 800$** (mean $\pm$ 95% interval over 20 runs).

| | `off` | `random_cells` | `gaussian_neighbour` | `periodic_peak` | `potential_landscape` |
| --- | --- | --- | --- | --- | --- |
| $N = 20$, `mgstd5` | 0.385 $\pm$ 0.096 | 0.399 $\pm$ 0.103 | 0.375 $\pm$ 0.120 | 0.390 $\pm$ 0.083 | 0.425 $\pm$ 0.095 |
| $N = 20$, `noisypr5` | 0.420 $\pm$ 0.117 | 0.389 $\pm$ 0.109 | 0.400 $\pm$ 0.112 | 0.391 $\pm$ 0.102 | 0.344 $\pm$ 0.101 |
| $N = 20$, `randominit` | 0.450 $\pm$ 0.121 | 0.381 $\pm$ 0.121 | 0.469 $\pm$ 0.104 | 0.466 $\pm$ 0.143 | 0.395 $\pm$ 0.110 |
| $N = 50$, `mgstd5` | 0.189 $\pm$ 0.030 | 0.270 $\pm$ 0.090 | 0.199 $\pm$ 0.046 | 0.185 $\pm$ 0.029 | 0.201 $\pm$ 0.036 |
| $N = 50$, `noisypr5` | 0.174 $\pm$ 0.030 | 0.245 $\pm$ 0.077 | 0.197 $\pm$ 0.039 | 0.198 $\pm$ 0.034 | 0.181 $\pm$ 0.049 |
| $N = 50$, `randominit` | 0.222 $\pm$ 0.051 | 0.271 $\pm$ 0.082 | 0.232 $\pm$ 0.056 | 0.217 $\pm$ 0.056 | 0.234 $\pm$ 0.071 |

**Harvest per generation over the 800 steps** (share of the stock; mean
$\pm$ 95% interval).

| | `off` | `random_cells` | `gaussian_neighbour` | `periodic_peak` | `potential_landscape` |
| --- | --- | --- | --- | --- | --- |
| $N = 20$, `mgstd5` | 0.092 $\pm$ 0.003 | 0.149 $\pm$ 0.005 | 0.149 $\pm$ 0.007 | 0.141 $\pm$ 0.005 | 0.205 $\pm$ 0.011 |
| $N = 20$, `noisypr5` | 0.063 $\pm$ 0.001 | 0.097 $\pm$ 0.005 | 0.089 $\pm$ 0.004 | 0.089 $\pm$ 0.004 | 0.092 $\pm$ 0.003 |
| $N = 20$, `randominit` | 0.061 $\pm$ 0.002 | 0.094 $\pm$ 0.004 | 0.085 $\pm$ 0.004 | 0.087 $\pm$ 0.003 | 0.087 $\pm$ 0.003 |
| $N = 50$, `mgstd5` | 0.099 $\pm$ 0.000 | 0.316 $\pm$ 0.018 | 0.252 $\pm$ 0.009 | 0.255 $\pm$ 0.007 | 0.385 $\pm$ 0.018 |
| $N = 50$, `noisypr5` | 0.088 $\pm$ 0.001 | 0.255 $\pm$ 0.016 | 0.194 $\pm$ 0.006 | 0.197 $\pm$ 0.008 | 0.196 $\pm$ 0.008 |
| $N = 50$, `randominit` | 0.088 $\pm$ 0.001 | 0.266 $\pm$ 0.010 | 0.191 $\pm$ 0.008 | 0.196 $\pm$ 0.008 | 0.194 $\pm$ 0.008 |

With no refill, $N = 50$ on the hills harvests 0.990 of the stock in 800
steps (mean over runs); its last generation yields 0.003.

**Other outcomes** (marginal means over the other two factors).

- Explored share of tiles at $t = 800$:
  - by $N$: 0.75 ($N = 20$), 0.94 ($N = 50$);
  - by landscape: 0.73 on the hills, 0.89–0.91 on the noisy landscapes;
  - by refill: highest with `gaussian_neighbour` and `periodic_peak`
    (0.88–0.89), lowest with no refill (0.77).
- Corr(prestige, ideal merit) in the last generation: 0.13 at $N = 20$, 0.29
  at $N = 50$; `random_cells` is the lowest refill (0.14).
- Crowding: on average 55% of researchers share the most crowded tile
  (cell means 0.41–0.65). No factor explains it: 95% of its variance is
  between runs.

**$N = 20$ against $N = 50$ with random-cells refill** (added 2026-12-14
at Paul's request; `scripts/evolution/plot_refill_screen.py --refill
random_cells`).

![Random-cells refill, $N = 20$ (blue) against $N = 50$ (orange) on the
three landscapes. Top: mean curiosity, single runs (thin) and their mean
(thick). Middle: harvest per generation, mean over runs with 95% band
(per-run moving average over 50 steps). Bottom: curiosity at $t = 800$,
pooled over the 20 runs.](../../data/refill_screen_v1/figures/random_cells_n20_vs_n50.png)

- The two population sizes start together and part after two to three
  generations. At $t = 800$, mean curiosity is 0.38–0.40 for $N = 20$ and
  0.25–0.27 for $N = 50$ on the three landscapes.
- Single runs spread widely:
  - at $N = 20$ they end between 0.10 and 0.92 (SD 0.22–0.26 across runs);
  - at $N = 50$, between 0.09 and 0.78 (SD 0.16–0.19).
- At $t = 800$:
  - the share of researchers with $c \le 0.2$ is 0.27–0.33 for $N = 20$
    and 0.52–0.53 for $N = 50$;
  - the share with $c \ge 0.5$ is 0.31–0.35 for $N = 20$ and 0.14–0.19 for
    $N = 50$.
- Harvest in the last generation: 0.080–0.094 for $N = 20$, 0.213–0.237 for
  $N = 50$. Per researcher that is 0.0040–0.0047 and 0.0043–0.0047: the
  larger, less curious population harvests about as much per head.

**Anchor: Jakob's Part A baseline** (`off`, $N = 20$, mutation SD 0.05,
seeds 0–19; his values from `output/reports/darwinian_curiosity_v1.md`).

| | `mgstd5`, here | `mgstd5`, Jakob | `noisypr5`, here | `noisypr5`, Jakob |
| --- | --- | --- | --- | --- |
| Mean curiosity, $t = 800$ | 0.4618 $\pm$ 0.103 | 0.462 $\pm$ 0.103 | 0.4597 $\pm$ 0.124 | 0.460 $\pm$ 0.124 |
| Share $c \le 0.2$ | 0.1725 | 0.172 | 0.2625 | 0.262 |
| Knowledge harvested by $t = 800$ | 0.9212 | 0.921 | 0.6184 | 0.618 |
| Corr(prestige, ideal merit), time mean | 0.129 | 0.130 | 0.166 | 0.166 |

Notes on the anchor:

- Jakob's $\pm$ is $1.96 \cdot \mathrm{SD} / \sqrt{20}$; the column "here"
  uses the same.
- His correlation is a time mean over every step of a run. Ours averages
  every 10th step, the only steps the run files keep.
- At mutation SD 0.1 (the screen), the same two cells end at 0.385 and
  0.420. That is a single pair, inside the run-to-run spread, and the screen
  does not vary the mutation size.

# Caveats

- **Ten generations, 20 runs per cell.** At $N = 20$ the run-to-run spread
  is large (SD 0.23 of mean curiosity), so refill effects smaller than about
  0.1 cannot be seen there.
- **The refill parameters are first choices, not tuned.**
  - `random_cells` uses $m = 1$: the step's whole harvest lands on one tile.
  - `periodic_peak` returns the harvest every 100 steps.
  - `gaussian_neighbour` uses $\sigma = 5$.
  - Other values may rank the modes differently.
- **No lottery arm** (Paul's exclusion). The screen measures how curiosity
  and harvest respond, not the selection loss against a lottery.
- **One selection stock** (cumulative `prestige_visibility`). The article's
  vanishing variant was not screened.

# Possible next steps

- Confirm or drop the `random_cells` effect at $N = 50$: more seeds, and
  $m > 1$.
- Rule the default $N$ jointly (`ADR-0004`), since it decides the curiosity
  result. A third level ($N = 80$) would show whether the collapse keeps
  deepening.
- Choose the refill mode on grounds other than curiosity: renewal,
  realism, and harvest level. In 10 generations it does not change what
  selection does to curiosity.

# Provenance

- Engine: `scripts/evolution/evolution_model.py` (`SelectionModel`), core
  `sciencemodels/model.py` and `sciencemodels/refill.py`.
- Checks: `scripts/evolution/check_adr0005_equivalence.py` →
  `data/adr0005_checks/equivalence.json` and
  `equivalence_with_newpeak_model.json`.
- Rename: `scripts/evolution/rename_newpeak_to_potential_landscape.py`.
- Screen: `scripts/evolution/run_refill_screen.py` → `data/refill_screen_v1/`
  (`design.json`, `probe.json`, `run_log.txt`, 640 run files; the sweep
  started at 12:27 UTC and took 1681 s on 12 cores at nice 19). No run
  failed, and every run passed the per-step stock check.
- Analysis and figure: `scripts/evolution/analyse_refill_screen.py` →
  `data/refill_screen_v1/analysis/summary.json`,
  `data/refill_screen_v1/figures/screen_overview.{pdf,png}`.
