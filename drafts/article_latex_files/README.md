---
title: "drafts/article_latex_files/ - LaTeX skeleton for a Research Policy submission"
date: 2026-12-08
project: sciencemodels
---

# `drafts/article_latex_files/`: LaTeX skeleton for Research Policy

> **Legacy (Paul, 2026-12-14).** The main storyline is
> `drafts/paper_darwinian_v1.md`. This folder may be deleted after about
> ten days. The scripts that build its figures stay for now:
>
> - `run_article_figures.py` and `plot_article_figures.py` in
>   `scripts/evolution/` also supply the world settings, process helpers and
>   plot style of live scripts (`run_refill_screen.py`,
>   `check_adr0005_equivalence.py`, the founder-range drivers and analyses);
> - deleting them first needs those helpers moved.

An empty manuscript skeleton set up for *Research Policy* (Elsevier). It
holds a dummy title and placeholders only, with no article text. Every
placeholder prints in red as `[...]`, so nothing unwritten slips into a
submission.

## Files

| File | Role |
| --- | --- |
| `main.tex` | Anonymised manuscript: title, abstract, keywords, sections, data availability, references. No author information. |
| `sections/0*_*.tex` | One file per section (Introduction, Model, Results, Discussion, Conclusion), input by `main.tex`. Headings are placeholders. |
| `titlepage.tex` | Separate, identifying title page: authors, affiliations, corresponding author, acknowledgements, funding, competing interest, CRediT statement, generative-AI declaration. |
| `highlights.tex` | Highlights, uploaded as a separate file. |
| `metadata.tex` | The title, shared by the three documents. |
| `references.bib` | BibTeX database. It holds one real entry (Smaldino and McElreath 2016, from `docs/related_publications.md`) as a format example. |
| `figures/` | Figures (on the graphics path of `main.tex`), generated; see "Figures" below. |
| `elsarticle.cls`, `elsarticle-harv.bst` | Elsevier's class (v3.5, 2026/01/09) and author-year bibliography style, from CTAN (LPPL). They are bundled because the class is not installed on every machine. |
| `Makefile` | Build and word count. |

## Build

```sh
make            # main.pdf, titlepage.pdf, highlights.pdf (latexmk + pdflatex + BibTeX)
make wordcount  # approximate words: text, footnotes and tables, plus references
make clean      # remove auxiliary files
```

The manuscript uses `\documentclass[preprint,review,12pt,authoryear,doubleblind]{elsarticle}`:

- double line spacing (`review`);
- line numbers (`lineno`);
- page numbers;
- name-year citations through `natbib` (`\citet`, `\citep`);
- `doubleblind`, which suppresses any author block.

When text begins citing, remove `\nocite{*}` in `main.tex`. It only keeps
BibTeX from failing while nothing is cited.

## Figures

Generated files: do not edit them by hand. Each figure exists as PDF (for
LaTeX) and PNG (preview). `figures/figures_manifest.json` records, per figure,
the landscape, the runs and arms behind it, and its key numbers.

The `figures/` folder is not committed (Paul, 2026-12-14; it is in
`.gitignore`). It was deleted on that day; rebuild it from the stored runs
with the plotting commands at the end of this file. No simulation is needed.

All use 50 researchers, the 20 x 20 torus, Gaussian refill (sigma 5) and
500 time steps (6.25 generations of 80 steps, i.e. 40 years), 40 runs per arm
(Paul, 2026-12-09).

```text
figures/
  fig1_curiosity_vs_harvest           hill landscape, no inheritance
  fig2_harvest_over_time
  reproduction/                       figures 3-5, one folder per variant
    hills_cumulative/
    hills_vanishing/
    noise_cumulative/
    noise_vanishing/
      fig3_harvest_with_reproduction
      fig4_curiosity_with_reproduction
      fig5_population_behaviours
  potential_landscape/                the same with potential-landscape refilling (ADR-0005 mode 5, IE-0009)
    fig1_curiosity_vs_harvest
    fig2_harvest_over_time
    reproduction/hills_vanishing/
      fig3_harvest_with_reproduction
      fig4_curiosity_with_reproduction
      fig5_population_behaviours
```

| File | Shows |
| --- | --- |
| `fig1_curiosity_vs_harvest` | Knowledge harvested per generation, averaged over the 500 steps, against curiosity: homogeneous populations c = 0, 0.1, ..., 1, and a heterogeneous population (c drawn uniformly in [0, 1], plotted at its mean 0.5). |
| `fig2_harvest_over_time` | The same runs over time. |
| `fig3_harvest_with_reproduction` | Harvest over time when newcomers inherit their supervisor's curiosity (mutation SD 0.1): supervisor drawn by lottery, or in proportion to the variant's prestige-visibility stock. |
| `fig4_curiosity_with_reproduction` | The same runs: mean curiosity over time. |
| `fig5_population_behaviours` | Inside the populations of figure 3, lottery vs selection: (a) curiosity distribution in generations 1, 3, 5 and the last 80 steps; over the last 80 steps, (b) researchers by the number of researchers on their tile, (c) mean number on a researcher's tile by own curiosity, (d) harvest per researcher, relative to a researcher on an average tile, by own curiosity. |

Variants of figures 3-5 (`reproduction/<landscape>_<stock>/`):

| Folder | Initial landscape | Supervisor drawn in proportion to (arm) |
| --- | --- | --- |
| `hills_cumulative` | `mgstd5`, two hills | `prestige_visibility`, cumulative (`pvis`) |
| `hills_vanishing` | `mgstd5`, two hills | `prestige_visibility` with a 5-year half-life (`pvis_van`) |
| `noise_cumulative` | noise | `prestige_visibility`, cumulative (`pvis`) |
| `noise_vanishing` | noise | `prestige_visibility` with a 5-year half-life (`pvis_van`) |

The lottery runs are shared by the two folders of a landscape: the prestige
stocks do not change behaviour, only who supervises.

**Noise landscape** (Paul, 2026-12-10). Every tile draws an independent value
from U(0, 1) (`sciencemodels.landscapes.randominit`, the repository's null
landscape), and the stock is scaled to 1 as usual. Each run draws its own
map. The richest tile holds about twice the mean, and the top 5% of tiles
hold about 10% of the stock (with `mgstd5`, 12-18 times the mean and 43-60%).

**Potential-landscape refilling** (Paul, 2026-12-14, `AdmiralsLog/ideas/embraced/IE-0009-new-peak-refilling.md`,
where it is called new-peak refilling; `ADR-0005` mode 5, `potential_landscape`).
`figures/potential_landscape/` holds figures 1-5 again, with the Gaussian refill replaced
by potential-landscape refilling, on the hill landscape, with selection on the vanishing
stock (Paul's choices). How it works:
- A hidden potential landscape, drawn with the same recipe as the initial
  one (two random hills) and scaled to the stock (1), sits under the visible
  map.
- Each harvested amount goes back at once, spread over every tile in
  proportion to the potential.
- When a full stock has been harvested since the potential was drawn, the
  potential has been turned entirely into visible knowledge, and a new one is
  drawn.
- The stock stays at 1, so the harvest is measured as before.

Runs: `scripts/evolution/run_article_figures.py --refill potential_landscape` and
`run_article_population.py --refill potential_landscape`, data in
`data/article_figures_potential_landscape/`, model: the core mode
(`sciencemodels/refill.py`) through `evolution_model.SelectionModel`. The
stored runs were made under the name new_peak by
`scripts/evolution/newpeak_model.py` (commit `043fa2b`, since retired) and
renamed without rerunning (`rename_newpeak_to_potential_landscape.py`); the
core mode reproduces them exactly (`check_adr0005_equivalence.py`).

**Vanishing stock** (Paul, 2026-12-10). Each step, a researcher's
`prestige_visibility_vanishing` stock decays by the ADR-0003 retention factor
and receives the step's `prestige_visibility` credit (the harvest as the other
researchers value it): S(t) = 0.933 S(t - 1) + credit(t), with
0.933 = 0.5^(1/10), a half-life of 10 steps = 5 years. This is the rule of
`prestige_vanishing`, applied to `prestige_visibility`. It is computed in
`scripts/evolution/evolution_model.py`; nothing under `sciencemodels/`
changes. Check: the same code applied to `prestige` reproduces the model's own
`prestige_vanishing` (relative difference 1e-15).

Regenerate (each driver skips finished runs, binds itself to 12 cores at the
lowest priority, and stops at any time with `--stop`, keeping finished runs):

```sh
python scripts/evolution/run_article_figures.py                    # hill runs
python scripts/evolution/run_article_figures.py --landscape noise  # noise runs
python scripts/evolution/run_article_population.py                 # researcher records (figure 5), hills
python scripts/evolution/run_article_population.py --landscape noise
python scripts/evolution/run_article_figures.py --stop             # stops any driver of that script
python scripts/evolution/plot_article_figures.py                   # figures 1-4, every variant with runs
python scripts/evolution/plot_article_figure5.py                   # figure 5, every variant with records
```

Data: `data/article_figures/` (hills) and `data/article_figures_noise/`
(noise), each with `runs/<arm>/seed_XX.json` and `population/<arm>/`. On the
hills the `pvis` arm reuses the first 500 steps of the archived N = 50 runs
(`data/evolution_v2/n50_short`), after a probe re-ran one of them and matched
every record.

Figure 5 reads researcher-level records kept so that other views of the
population need no new runs: `population/<arm>/` for the arms `pvis`,
`pvis_van` (selection), `lottery` and `hetero` (no inheritance), 40 runs each.
`seed_XX_agents.csv.gz` holds every researcher every 10 steps (`step,
agent_id, curiosity, x, y, pile, age, prestige, prestige_vanishing,
prestige_visibility, visibility, tile_knowledge`, and for `pvis_van`
`prestige_visibility_vanishing`; `prestige` accrues exactly the knowledge
harvested, so its growth between snapshots is the harvest).
`seed_XX_extra.npz` holds the knowledge map every 50 steps and the births
log. `load_population(arm, landscape="mgstd5" or "noise")` in
`plot_article_figure5.py` returns one arm as a DataFrame. Each recorded run
reproduces its sweep run exactly (checked per run).

## Journal requirements checklist

The publisher's Guide for Authors could not be read directly: Elsevier's
pages refuse automated fetches. Check every line marked "verify" against the
guide at <https://www.elsevier.com/journals/research-policy/0048-7333/guide-for-authors>
before submission.

| Requirement | Set up here | Source status |
| --- | --- | --- |
| Length: full research articles about 8,000 to 10,000 words, counting footnotes, references and text in tables; research notes about 3,000 to 5,000 words | `make wordcount` | From search-result excerpts of the journal's guide and FAQ; verify |
| Double-anonymised review: identifying information on a separate title page, none in the manuscript | `titlepage.tex` vs `main.tex` (`doubleblind`) | From search-result excerpts; verify |
| Self-citations written in the third person, or anonymised, during review | note in `references.bib` | Standard for double-anonymised review; verify |
| Graphical abstract encouraged at submission | commented block in `main.tex` | From search-result excerpts; verify |
| Research data: Elsevier "Option C" (deposit data or explain why not), with a data availability statement | `Data availability` section in `main.tex` | From search-result excerpts; verify |
| No authorship changes after acceptance | none needed | From search-result excerpts |
| Abstract length | placeholder only | Not found; verify |
| Keywords, number allowed; JEL codes | three placeholders; JEL line commented | Not found; verify |
| Highlights: 3 to 5 bullets of at most 85 characters each, separate file | `highlights.tex` | Elsevier's general rule; verify for this journal |
| Author-year references | `authoryear` + `elsarticle-harv.bst` | Elsevier's name-year style; verify the journal's exact reference format |
| Competing interest, CRediT, funding, generative-AI declaration, acknowledgements on the title page | `titlepage.tex` | Elsevier's general declarations; verify placement for this journal |

Two LaTeX notes:

- **Fonts.** `lmodern` gives vector fonts under the class's T1 encoding; without it the PDFs embed bitmap fonts.
- **Expected warnings.** Building `titlepage.tex` prints four `hyperref` "Token not allowed in a PDF string" warnings. They come from the class writing the corresponding-author marker into the PDF metadata and are harmless.
