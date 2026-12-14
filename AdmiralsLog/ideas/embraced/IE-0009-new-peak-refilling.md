---
title: "IE-0009 - New-peak refilling: harvested knowledge refills a hidden potential landscape, renewed each time a full stock has been harvested"
author: "Paul (idea), Claude (record)"
date: "2026-12-14"
tags: [idea, refill, epistemic-landscape, open-endedness, evolution, curiosity, cont8]
project: "sciencemodels"
status: embraced
---

- **Status:** embraced (2026-12-14: adopted as mode 5, `potential_landscape`,
  of `ADR-0005`, ruled by Jakob the same day; design ruled by Paul; first
  implemented in `scripts/evolution/newpeak_model.py` under the name
  `new_peak`; first trial, article figures 1–5, run 2026-12-14; the same day
  moved into the core as `MyModel(refill_mode="potential_landscape")`,
  `sciencemodels/refill.py`, which reproduces the stored runs exactly, and
  the data renamed to `potential_landscape` without rerunning)
- **Date:** 2026-12-14
- **Spark:** Paul, 2026-12-14. Trials so far use the Gaussian refill
  ($\sigma = 5$), which spreads the initial hills into a flat landscape
  within about four generations; after that every population harvests at
  most 0.20 per generation, so curiosity has little left to find
  (`output/reports/curiosity_selection_trials_v1.md`, "The refill sets the
  ceiling"). Paul's request: get ready to repeat the trials with a
  different refill rule.
- **Related:** `AdmiralsLog/decisions/accepted/ADR-0005-canonical-refill-modes.md`
  (mode 5 `potential_landscape` is this rule: same conversion
  $K \leftarrow K + \Delta k\,\Pi$, rollover when the cycle harvest reaches
  $K_{\text{tot}}$, the same split of the crossing harvest),
  `AdmiralsLog/ideas/IE-0006-endless-epistemic-space.md`
  (Option 3, new-peak birth; Option 5, the Gaussian refill this would
  replace), `AdmiralsLog/proposals/P-0012-evolutionary-curiosity-selection.md`,
  `output/reports/curiosity_selection_trials_v1.md` (baseline),
  `AdmiralsLog/contributions/CONT8-article-story.md`

## The idea (Paul's words, 2026-12-14)

> during the simulation, you generate the initial landscape and you store
> the total value of knowledge in the landscape, then you store the
> "potential" landscape, in the simulation, every time knowledge is
> harvested, you refill this knowledge following the potential landscape.
> Once enough knowledge have been harvested (as many as it was in the
> initial landscape) the potential landscape has been converted in
> knowledge to be harvested, thus you create a new potential landscape, and
> so on until the end of the simulation.

## Working reading (confirmed by Paul's rulings, 2026-12-14)

**Setup.**

- $K$ is the visible knowledge map. Its initial total is $T$ ($T = 1$
  under the `share` normalisation).
- $P_1$ is a potential landscape drawn at the start, normalised to total
  $T$. Researchers do not see it.
- $R$ is what is left of the current potential. It starts at $R = T$.

**At each harvest.** When a researcher removes $\Delta$ from a tile:

1. Add $a = \min(\Delta, R)$ to the visible map following the potential:
   $K \leftarrow K + a \, P_n / T$.
2. Lower what is left: $R \leftarrow R - a$.
3. If $R = 0$, the potential is used up: draw $P_{n+1}$, set $R = T$, and
   put the rest, $\Delta - a$, back following $P_{n+1}$.

**Properties.**

- The total stock stays at $T$ at every step, as with the Gaussian refill,
  so the harvest-flow measures stay comparable.
- After a cumulative harvest of $nT$, exactly $P_1 + \dots + P_n$ has been
  added to the map.
- The old knowledge is never reset: what is not harvested stays where it
  is.
- The pace of renewal depends on the harvest itself. A population that
  harvests little converts its potential slowly and sees few new peaks.
  - At today's harvest rates a full stock is harvested about every 150–200
    steps at first, then every 400–500 steps.
  - A homogeneous $c = 0.1$ population does not harvest one full stock in
    500 steps.
  - (Gaussian-refill runs, report above.)

## Design questions and Paul's rulings (2026-12-14)

Rulings, in the order of the questions below:

1. Spread over all tiles.
2. Fresh draw with the same recipe, independent of the researchers.
3. Repeat the article figures 1–5 first.
4. Selection on the vanishing stock.

The questions as put:

1. **How the refill follows the potential.**
   - Spread each harvest over every tile in proportion to $P_n$ (smooth,
     no randomness).
   - Or put each harvest on one tile drawn in proportion to the remaining
     potential (like the Gaussian refill, which uses one tile per
     harvest).
2. **How each new potential is drawn.**
   - The same generator as the initial landscape (two random hills on
     `mgstd5`, fresh noise on the noise world), independent of where the
     researchers are.
   - Or something else (more or fewer peaks, placed away from the crowd).
3. **Which trials to repeat.** The article figures 1–5, the founder ranges,
   the mutation sizes.
4. **Which selection stock is the main one.** Cumulative or vanishing.

## Implementation note

- **Where.** A subclass in `scripts/evolution/`; nothing under
  `sciencemodels/` is edited (the same boundary as `evolution_model.py`).
- **Random draws.** Each potential is drawn from its own generator, seeded
  by (run seed, cycle number). The model's random stream is not touched,
  and the arms of one seed see the same sequence of potentials, so
  selection and lottery stay paired.
- **Probes before any sweep:**
  - stock conservation;
  - the cycle accounting ($R$, the cycle switch steps);
  - the `refill_sigma` arms still reproducing their stored runs.
- **As built (2026-12-14):**
  - `newpeak_model.NewPeakModel` subclasses `EvolutionModel` with
    `refill_sigma=None`.
  - `draw_potential(cell_init_function, generation_params, size, seed,
    cycle)` rebuilds any potential.
  - The drivers `run_article_figures.py` and `run_article_population.py`
    take `--refill new_peak`; outputs go to `data/article_figures_newpeak/`.
  - The probe (`data/article_figures_newpeak/probe.json`, now
    `data/article_figures_potential_landscape/probe.json`, seed 0, 500
    steps) passed:
    - stock error at most $8.9 \times 10^{-16}$;
    - refill equal to harvest;
    - potentials drawn at steps 170 and 369, at a cumulative harvest of
      1.00014 and 2.000006;
    - the same first potential in every arm;
    - deterministic;
    - a stored Gaussian-refill run reproduced exactly by the edited driver.
- **Moved into the core (2026-12-14, Paul: "apply ADR 5", "make sure the
  two codes do the same thing", "adapt the naming in the data"):**
  - `sciencemodels/refill.py` holds the five `ADR-0005` modes. The loop of
    mode 5 is the one of `NewPeakModel`, with the same float operations in
    the same order and the same seed tag.
  - `evolution_model.SelectionModel` runs the selection loop on core
    `MyModel`. With `refill_mode="potential_landscape"` it reproduces the
    stored runs of `NewPeakModel` bit for bit: 4 runs replayed, trajectories,
    potential switches and refill totals. The rewritten driver reproduces 3
    stored run files field for field (`scripts/evolution/check_adr0005_equivalence.py`,
    `data/adr0005_checks/`).
  - `NewPeakModel` was then retired; commit `043fa2b` has it.
  - `scripts/evolution/rename_newpeak_to_potential_landscape.py` renamed the
    data without rerunning. The folder is now
    `data/article_figures_potential_landscape/`. The `refill` field of 560
    run files and 120 population files, and both design files, now say
    `potential_landscape`. No number changed, and the script checks this.
  - The drivers take `--refill potential_landscape`.

## First trial: article figures 1–5 (2026-12-14)

**Design.** Hills, $N = 50$, 500 steps, 40 seeds. Arms: homogeneous
$c = 0, \dots, 1$, heterogeneous, lottery, and selection on the vanishing
stock. The figures go to `drafts/article_latex_files/figures/potential_landscape/`;
that folder is not committed and was deleted on 2026-12-14, and
`plot_article_figures.py` rebuilds it from the data. The numbers are in
`data/article_figures_potential_landscape/analysis/comparison.json`.
Full account: `AdmiralsLog/logs/2026-12.md`, 2026-12-14 (second entry).

**Harvest ceiling.** Over the last 80 steps, homogeneous populations with
$c \ge 0.5$ harvest 0.35–0.36 per generation, against 0.20 with the
Gaussian refill. The landscape stays peaked, and the shape of the curiosity
curve barely changes:

| | $c = 0.3$ | $c = 0.2$ | $c = 0.1$ |
| --- | --- | --- | --- |
| Harvest relative to $c = 1$, new-peak refill | 0.81 | 0.66 | 0.33 |
| Same, Gaussian refill | 0.79 | 0.61 | 0.45 |

**Renewal pace.** In 500 steps, populations draw 2.2–2.3 new potentials at
$c \ge 0.5$, 1.3 at $c = 0.2$, 0.47 at $c = 0.1$ and none at $c = 0$.

**Selection** is unchanged.

| | New-peak refill | Gaussian refill |
| --- | --- | --- |
| Mean curiosity, last 80 steps, selection | 0.266 | 0.266 |
| Relative harvest loss against the lottery | $15\% \pm 8\%$ | $17\% \pm 5\%$ |
| Harvest, selection vs lottery | 0.298 vs 0.354 | 0.165 vs 0.199 |

**Open.** It is not yet known whether the gap widens over 10 generations.
The founder ranges (800 steps) would show it. The noise landscape is not
run.

## Compliance with `ADR-0005` (checked 2026-12-14, after the merge)

| `ADR-0005` rule | `newpeak_model.py` (first build) | core `refill.py` (2026-12-14, later) |
| --- | --- | --- |
| Conversion, rollover and crossing-harvest split of mode 5 | identical | identical (bit for bit) |
| Potential from the same landscape family, fresh seeded draw | yes; own generator per (`agent_seed`, cycle), which the ADR allows ("dedicated seeded sub-generator derived from `agent_seed`") | the same generator |
| Mode name `potential_landscape` | no: the code and the data folder said `new_peak` | yes; the data renamed |
| Probe: stock error $\le 10^{-12}$ per step | checked at every record (every 10 steps; worst $8.9 \times 10^{-16}$), not at every step | checked after every step (worst $1.1 \times 10^{-15}$); `run_refill_screen.py` checks every step of every run |
| Record `cumulative_harvest_flow` and windowed flow | yes | yes |
| Record `explored_percentage` and `Corr(prestige, ideal_merit)` | not in the article runs | yes (`SelectionModel` records) |
| Refill in core `MyModel`, default `"off"` | no: a subclass in `scripts/evolution/` | yes; `off` stays bit-identical (`tests/test_smoke.py`) |
