# proposals/

Suggestions of all sorts awaiting the owner's ruling: **operative** proposals
(a route for something the project already wants) and **strategic** proposals
(a direction or framing choice). Status runs `open` -> `exercised` ->
`adopted`/`dismissed`. Completed/exercised experimental proposals are filed
under `executed/`. Nothing here binds; an adopted proposal that binds
behaviour spawns an ADR, which cites the proposal in `Spawned:`. Naming:
`P-####-<slug>.md`. `IDEA.md` (repository root) is authoritative.

## Open / Active Proposals (`proposals/`)

| P | Topic | Class | Status | Assignee |
| --- | --- | --- | --- | --- |
| P-0001 | Phase-1 paper synthesis (`drafts/paper_sketch_v1.md`, superseding `drafts/archive/paper_phase1_v1.md`) | strategic | exercised (awaiting venue/framing ruling) | co-Admirals |
| P-0008 | Path D v2: stock-level epistemic destruction and normalized superstar counterforce (`typology_v2`) | strategic | open (companion paper track) | co-Admirals |
| P-0010 | Path B v3: post-project link dissolution hazard and shift-based Gate 2 evaluation (`path_b_probe_v3`) | operative | open (flagship collaboration track) | co-Admirals |
| P-0012 | Evolutionary curiosity selection: heritable curiosity, prestige x visibility supervisor choice, Gaussian refill (`CONT8` storyline, `IE-0008`; first look `evolution_v1`) | strategic / operative | exercised (awaiting ruling on whether the `CONT8` story holds) | Paul |
| P-0013 | Develop `ADR-0007`: canonical downstream constructs — Selection Fitness ($W_a$, renaming $\beta \to \omega$), Tier `M2` Dyadic Utility ($U_{ij}$), and External Evaluation ($M_{\text{local}}, M^*$, flow & alignment reporters) | strategic / operative | open (Module A partly ruled by Paul 2026-12-14: evolution lines fused, standard procedure, curvature out; Jakob's concurrence pending; Modules B–C awaiting rulings) | co-Admirals |
| P-0014 | Synchronize reference flow ($\bar{v}(t)$ & $\bar{V}(t)$) via Phase-2 exact contemporaneous means (eliminating the 1-agent lag, $1-h$ offset, and `equal_split` rift) | operative | adopted (folded into `ADR-0007` §A.2; verified in driver, pending core `sciencemodels/` implementation) | co-Admirals |
| P-0015 | Extensions of the evolutionary selection paradigm parked from the `darwinian_curiosity` line: curvature, partial lottery, blended fitness, smoothed visibility, sabbaticals, noisier PhDs, random birth tile, paradigm shock, `M2` bridge (port / historical / drop) | operative | open (awaiting a ruling per extension) | co-Admirals |
| P-0016 | Making $\delta$ matter: diagnose `Corr(V, Pi) > 0.995` invariance in Figure 1b and compare null framing vs. convex star weights, pairwise gravity (`UE-0007`), and elder/crowd spatial wedges | strategic / operative | open (awaiting co-Admiral ruling); recomputed 2026-12-18 under `ADR-0009` + `ADR-0010` (§4: $\delta$ still inert under the canonical centroid; B and D give +2–5% harvest and −0.03 to −0.09 alignment in the current `M1`, gravity bites mainly at $c = 0.2$) | co-Admirals |

## Executed Proposals (`proposals/executed/`)

| P | Topic | Class | Status | Deliverable / Report |
| --- | --- | --- | --- | --- |
| [executed/P-0002](executed/P-0002-spatial-spawn-dispersal.md) | Spatial spawn dispersal experiment: disentangle birth-tile depletion from visibility herding (`r_spawn` in `{0, 1, random}`) | operative | exercised | `output/reports/interventions_v1.md` (Arm A) |
| [executed/P-0003](executed/P-0003-institutional-counterforces-lotteries.md) | Institutional counterforce experiments: prestige-damped entry lotteries and transient-diversity shocks (Path C) | operative | exercised | `output/reports/interventions_v1.md` (Arm B) |
| [executed/P-0004](executed/P-0004-paradigm-refill-regimes.md) | Endogenous paradigm refills: contrast incumbent hot-spot bailouts against frontier emergence (`new_questions`) | operative | exercised | `output/reports/interventions_v1.md` (Arm C) |
| [executed/P-0005](executed/P-0005-typology-distraction-destruction-counterforce.md) | Path D typology experiment: formalize distraction, destruction, and $P \to G$ counterforces (`Hunting_Proxy_Patterns.md`) | strategic | exercised | `output/reports/typology_v1.md` |
| [executed/P-0006](executed/P-0006-demographic-turnover-steady-state.md) | Demographic turnover and retirement probe: test career flows under stationary population (`turnover_v1`) | operative | exercised | `output/reports/turnover_v1.md` |
| [executed/P-0007](executed/P-0007-sabbatical-shocks-x-frontier-refills.md) | Sabbatical shocks $\times$ paradigm refills (`refill_gaussian_v2`, 360 runs @ $H=800$; stock-conserving conjecture falsified; open-endedness remains open in `IE-0006`) | operative | exercised | `output/reports/refill_gaussian_v2.md` |
| [executed/P-0009](executed/P-0009-core-turnover-and-steady-state-interventions.md) | Core demographic turnover promotion (`exit_mode`, `tau_max=80`, `gap_recent`) into `sciencemodels/model.py` (`ADR-0003`) | operative | adopted | `8b36a72`, `output/reports/adr0003_remeasure_v1.md` |
| [executed/P-0011](executed/P-0011-canonical-three-tier-model-specification.md) | Canonical three-tier specification (`M0`/`M1`/`M2`) & `M0+M2` ($g=0$) isolation probe (`links_tm = 0.00`) | strategic / operative | adopted | `drafts/paper_sketch_v1.md` §§2.2 & 6, `data/path_b_postbug/m0_m2_probe/` |
