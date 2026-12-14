---
title: "UE-0005 - Open items if the CONT8 storyline becomes the article"
author: "Paul (rulings), Claude (record)"
date: "2026-12-07"
tags: [unexplored, article, cont8, storyline, evolution, policy, positioning]
project: "sciencemodels"
status: unexplored
---

- **Status:** unexplored
- **Date:** 2026-12-07
- **Related:** `AdmiralsLog/contributions/CONT8-article-story.md`, `AdmiralsLog/proposals/P-0012-evolutionary-curiosity-selection.md`, `drafts/paper_sketch_v1.md`, `AdmiralsLog/workplan_2026_11.md` (Gate B), `AdmiralsLog/proposals/P-0001-phase1-paper.md`, `AdmiralsLog/decisions/accepted/ADR-0004-two-admirals-co-command.md`

## The unexplored path

The 2026-12-07 review of `CONT8` raised items that matter only if the
evolutionary loop gives a result worth building on. Paul ruled (2026-12-07)
that they wait until then. They are parked here so they are not lost if the
main goal moves to the `CONT8` storyline.

1. **Relation to Paper v3.5 and to Gate B.** `CONT8` is an exploratory
   storyline: if it turns out to be a clearer and simpler story, it replaces
   the previous options (Paul, 2026-12-07). Paper v3.5 (`drafts/paper_sketch_v1.md`)
   currently follows the three-tier spine (closed cohort, mentorship,
   collaborators). The Gate B ruling of 2026-11-26 keeps evolution outside the
   Phase-1 paper. A replacement would be a joint decision of both Admirals
   (`ADR-0004`).
2. **Which one to three setups.** Landscape(s) (for example `mgstd5` against
   `Noisy2`, clean against illegible terrain) and model tiers. The static part
   can run on the closed cohort; reproduction needs entry ($g > 0$).
3. **Solutions section (`CONT8` §5).** Every candidate needs a test *under
   evolution*, since the existing evidence covers static populations only:
   - mid-career sabbaticals (static: high-visibility loss cut about 40%);
   - PhD lotteries on the supervisor (static: inert, $-0.9\%$; under evolution
     a lottery removes selection altogether and may be the strongest fix, which
     would revise Paper v3.5's "lotteries are inert");
   - prestige retention $\gamma$ (static: inert; it matters under evolution
     because the fitness weight contains prestige);
   - "noisier PhDs" (not in the code: newcomers take the model-wide `epsilon`;
     the mechanism is close to the crowding-noise "annealing" result that
     `CONT8` sets aside);
   - frontier refills (the strongest static result, absent from `CONT8`).
4. **Robustness section (`CONT8` §6).** The peer-prestige weight $w$ is
   already shown inert (5,400 runs, 12/12 panels with vertical iso-lines), so
   it belongs with the checks that leave results unchanged. Other checks to
   choose from: $\gamma$, prestige stock, refill $\sigma$, mutation SD,
   landscape, population size (`UE-0004`).
5. **Literature positioning.** The closest work is Smaldino & McElreath (2016)
   and Smaldino, Turner & Contreras Kallens (2019), both in
   `docs/related_publications.md`. Paul's statement of the difference
   (2026-12-07): here the evolving practice limits the *exploration of
   scientific questions*, a community / research-interest property, whereas
   Smaldino et al. select on methodological practice measured numerically.
   The related-work entry still frames the project's novelty as collaborator
   choice and would need rewriting.
6. **Empirical motivation.** Keep or drop the Klann co-authorship stylised
   facts that open Paper v3.5.
7. **Venue.** Still open under `P-0001`.
8. **Housekeeping.** `CONT8` is Admiral-authored, and `ADR-0004` places such
   material in the live records (for example `drafts/`) rather than
   `contributions/`; `CONT8` is also missing from the contributions register.

9. **Two parallel lines (added 2026-12-14, after the merge of
   `origin/jokoexplore`).** The `CONT8` question now has two independent
   implementations:
   - Jakob's `scripts/darwinian_curiosity/`: no refill in v1 and v3, one
     paradigm shock at $t = 400$ in v2 (`paper_darwinian_v1` §4.3; corrected
     2026-12-14, first written as "no refill"), $N = 20$; manuscript
     `drafts/paper_darwinian_v1.md`.
   - Paul's `scripts/evolution/`: Gaussian or new-peak refill, $N = 50$;
     manuscript `drafts/article_latex_files/`.

   *Update, 2026-12-14 (later):* the implementation question is partly
   settled. Paul asked to integrate the two lines and to apply `ADR-0005`.
   - The five refill modes are now in the core (`sciencemodels/refill.py`).
   - `SelectionModel` reproduces `DarwinianModel` bit for bit once one
     step-0 tie rule is aligned (`CONT8` §5).
   - A first screen of refill, $N$ and landscape ran on this engine
     (`output/reports/refill_screen_v1.md`).
   - Still open: the refill mode to adopt, the manuscript, and the default
     $N$ and mutation size.

   To be ruled jointly (`ADR-0004`):
   - one model implementation, or the two kept as cross-checks;
   - one manuscript;
   - the refill mode under `ADR-0005`;
   - the default $N$ and mutation size.

   A matched pair of runs should first settle the two disagreements:
   `prestige_visibility` fitness, and noisier PhDs (see `CONT8` §5).

   *Update, 2026-12-14 (later still; Paul's rulings, Jakob's concurrence
   pending under `ADR-0004`):*
   - one implementation: `scripts/evolution/` (`SelectionModel`);
     `scripts/darwinian_curiosity/` is deleted (commit `499a930` holds it);
   - one manuscript: `paper_darwinian_v1`; `drafts/article_latex_files/` is
     legacy;
   - standard procedure: $N = 50$, mutation SD 0.1, $U(0, 1)$ founders,
     refill `random_cells` (provisional; `ADR-0008`, grounds in `CONT9`);
   - the `prestige_visibility` disagreement is mostly $N$ (refill screen).
     The noisier-PhD one is still open: `P-0015` E6, matched pair.

