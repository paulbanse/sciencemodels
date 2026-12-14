---
title: "P-0012 - Evolutionary curiosity selection: does visibility-weighted reproduction breed out curiosity?"
author: "Paul (rulings), Claude (record and first-look experiment)"
date: "2026-12-07"
tags: [proposal, strategic, operative, evolution, curiosity, reproduction, visibility, refill, cont8]
project: "sciencemodels"
status: exercised
---

- **Status:** exercised (first look `evolution_v1` delivered; awaiting the ruling on whether the `CONT8` story holds)
- **Class:** strategic / operative
- **Date:** 2026-12-07
- **Spark:** the 2026-12-07 review of `AdmiralsLog/contributions/CONT8-article-story.md`, which found that `CONT8`'s central step (PhDs drifting towards low curiosity under Darwinian reproduction) had no code or data, and `IE-0008`'s three-part selection mechanism (workplan item 17: "Draft `P-0012`").
- **Outcome target:** a ruling on whether the evolutionary loop gives the `CONT8` storyline a result strong enough to pursue, and, if so, which parked items of `UE-0005` to take up.
- **Ruling:** design ruled by Paul (2026-12-07, below); storyline ruling pending.
- **Related:** `AdmiralsLog/decisions/accepted/ADR-0005-canonical-refill-modes.md` (refill modes; the Gaussian refill used here is `gaussian_neighbour`, new-peak refilling is `potential_landscape`), `output/reports/darwinian_curiosity_v1.md` and `drafts/paper_darwinian_v1.md` (Jakob's parallel line on the same question, 2026-12-12/13; comparison in `CONT8`, "Evolution line update"), `AdmiralsLog/contributions/CONT8-article-story.md`, `AdmiralsLog/ideas/IE-0008-metric-for-reproduction.md`, `AdmiralsLog/ideas/IE-0006-endless-epistemic-space.md` (Option 5 refill), `AdmiralsLog/decisions/accepted/ADR-0003-time-scale-anchoring.md`, `AdmiralsLog/workplan_2026_11.md` (Gate B, item 17)
- **Spawned:** `output/reports/evolution_v1.md` (run archive `data/evolution_v1/`, code `scripts/evolution/`), `AdmiralsLog/unexplored/UE-0004-population-size-in-evolutionary-loop.md`, `AdmiralsLog/unexplored/UE-0005-open-items-if-cont8-becomes-the-article.md`, `output/reports/curiosity_selection_trials_v1.md` (trials of 2026-12-09 to 2026-12-11 gathered, 2026-12-14)

## The proposal

Close the Darwinian loop that `IE-0008` describes and `CONT8` needs:
newcomers inherit their supervisor's curiosity with mutation, supervisors are
drawn by a fitness weight that rewards visibility, the landscape refills so
that curiosity keeps its value over many generations, and the population
turns over at a constant size. Then observe where the population's curiosity
converges and how much knowledge the converged population harvests.

## Rulings on the `CONT8` review (Paul, 2026-12-07)

The review's points are numbered as in the review; letters follow Paul's
answer.

| Review point | Ruling | Where it lives |
| --- | --- | --- |
| 1a Curiosity transmission | Inherited from the supervisor with mutation; baseline mutation 0.1, open to question. Mentorship is the transmission of research behaviour. | `scripts/evolution/evolution_model.py`; see interpretation note 1 below |
| 1b Fitness weight (who gets PhDs) | Normalised prestige $\times$ normalised visibility, normalised across all agents. | `supervisor_rule="prestige_x_visibility"` |
| 1c Neutral control (supervisor lottery) | Not ruled. Kept as a reference arm (`drift_uniform`): with $N = 20$ it is the only way to separate selection from drift. | `evolution_v1` |
| 1d Output-only control ($W = P$) | Not needed: visibility driving the bias is the point of the design. | not run |
| 1e Generations, population | Initial ages randomised, population constant. $N = 20$ kept for now and parked as a question. | already the `ADR-0003` `fixed_span` rule (founders' ages uniform over the 25–65 window, each arrival retires the oldest); `UE-0004` |
| 1f Depletion confound | Harvest-conserving Gaussian refill with $\sigma \approx 5$, open to question later. | `refill_sigma=5` |
| 1g What counts as "bad" | First see how curiosity converges in the reproduction / refill loop, then judge. | `output/reports/evolution_v1.md` |
| 2 Relation to Paper v3.5 / Gate B | `CONT8` is an exploratory, story-oriented paper idea; if it proves clearer and simpler it replaces the previous options. | parked in `UE-0005` item 1 (joint decision under `ADR-0004`) |
| 3a Intro vs model (visibility only a preference) | Acknowledged; this is why reproduction should rest, at least partly, on visibility. | fitness weight (1b) |
| 3b Meaning of "the problem" | A sharp decline in knowledge harvested. | harvest flow is the headline metric of `evolution_v1` |
| 3c Figures | Part 1 (no evolution): harvest vs curiosity with the uniform population shown; harvest vs step for selected curiosity values. Part 2 (reproduction): harvest vs step; mean curiosity vs step. | `evolution_v1` E1–E3 (see below) |
| 4–5 Solutions, robustness | Discussed only if parts 1–3 hold. | parked in `UE-0005` items 3–4 |
| 6 Novelty against Smaldino et al. | The evolving practice limits the exploration of scientific questions (community / research-interest level), whereas Smaldino et al. study numerically measured methodological practice. | `UE-0005` item 5 |
| 7 Setups, empirical motivation, venue, housekeeping | Addressed only if the reproduction figures show something interesting; stored as questions. | `UE-0005` items 2, 6–8 |

### Interpretation notes (choices the rulings left open)

1. **"Variance of 0.1".** Read as a mutation standard deviation of 0.1
   (variance 0.01). A literal variance of 0.1 is an SD of 0.32; that reading
   runs as a sensitivity arm (`evo_pxv_sd0p32`). Mutated curiosity is clipped
   to $[0, 1]$, as in `IE-0008`.
2. **Which prestige, which visibility.** Prestige is the model's cumulative
   `prestige` (the current default supervisor stock); visibility is the
   agent's unweighted peer proximity $V_i = (\bar d_{\text{global}} + 1) / (d_{\text{own}} + 1)$,
   the paper's pure attention proxy. The recency-weighted
   `prestige_vanishing` is one parameter away (`fitness_prestige_stock`).
3. **Normalisation does not matter for selection.** With
   $\tilde P_i = P_i / \bar P$ and $\tilde V_i = V_i / \bar V$, the draw
   probability is $\tilde P_i \tilde V_i / \sum_j \tilde P_j \tilde V_j = P_i V_i / \sum_j P_j V_j$.
   Any population-wide normalising constant (mean, sum or maximum) gives the
   same selection; only a min-max normalisation would differ. When every
   weight is zero (the very first draw), the supervisor is drawn uniformly.
4. **World.** `mgstd5` landscape, $N = 20$, `ADR-0003` clock
   ($\gamma = 0.933$, $g = 0.25$, $\tau_{\max} = 80$, `fixed_span`), founders'
   curiosity $c \sim U(0, 1)$, refill $\sigma = 5$, $H = 4000$ steps
   (50 generations), 40 seeds per arm.

### How the article figures of ruling 3c map onto `evolution_v1`

- Part 1, harvest vs curiosity with the uniform population: E3(a). The 11
  fixed-curiosity populations form the curve; the non-evolving mixed
  population ($c \sim U(0,1)$) sits on it as a marker.
- Part 1, harvest vs step for selected curiosity values: the fixed-curiosity
  arms' trajectories in `data/evolution_v1/cells/homog_c*_traj.csv`; E2 draws
  their late levels as reference lines.
- Part 2, mean curiosity vs step: E1. Harvest vs step: E2.
- Supporting: E4 (curiosity distribution over generations), E5 (selection
  differential, i.e. the direction of selection per generation).

## First results (`evolution_v1`)

Full report: `output/reports/evolution_v1.md` (600 runs, 15 arms, 40 seeds,
50 generations; figures E1–E6). In short:

1. **Selection against curiosity holds.** Mean curiosity falls from 0.53 to
   about 0.32 within 20 generations (late $0.324 \pm 0.026$) and then holds
   at a mutation–selection balance. Without selection it stays at
   $0.523 \pm 0.065$. Half the late population is below $c = 0.3$. Even in a
   non-evolving population, visibility-weighted reproduction picks
   supervisors less curious than average, from the first generations on.
2. **The harvest cost is small in this world.** $-7.4\% \pm 2.2\%$ against
   the non-evolving mixed population (the level of a homogeneous
   $c \approx 0.45$ population). Herding doubles (largest group 6.5 to 12.7
   of 20 agents).
3. **Why: the $\sigma = 5$ refill flattens the landscape within about ten
   generations**, so curiosity has little left to find (even a fully
   curious population then harvests the flat-landscape flow). The evolved
   population also stays heterogeneous, and its balance point sits just
   above the cliff: homogeneous populations lose 26% at $c = 0.3$ and 46%
   at $c = 0.2$.

So the mechanism half of `CONT8`'s part 2 is supported, and the "sharp
decline in knowledge harvested" half is not, in this world. The two levers
the rulings left open (refill rule 1f, mutation size 1a) are the ones that
decide it; see the report's "Decisions this result feeds".
