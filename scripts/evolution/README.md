# scripts/evolution: the evolutionary selection line (CONT8, P-0012, IE-0008)

This is the one home of the evolutionary curiosity loop: heritable
curiosity, a supervisor roulette, and `ADR-0003` `fixed_span` turnover. On
2026-12-14 (Paul) Jakob's `scripts/darwinian_curiosity/` was fused into this
folder and deleted. Commit `499a930` holds it.

## Engine

| Name | What it is |
| --- | --- |
| `SelectionModel` (`evolution_model.py`) | The selection loop (`CuriositySelectionMixin`) on core `MyModel`, with the five `ADR-0005` refill modes. Use it for new work. |
| `BASELINE`, `baseline_params()` (`evolution_model.py`) | The standard procedure (`ADR-0008`; grounds in `AdmiralsLog/contributions/CONT9`). |
| `EvolutionModel` (`evolution_model.py`) | The same loop on the legacy `GaussianRefillModel`. It is kept so that the stored runs of `evolution_v1`/`v2` and the Gaussian-refill article figures replay. |

The standard procedure (`ADR-0008`, Paul, 2026-12-14):

- $N = 50$, with entry rate $g = N / \tau_{\max}$;
- founders $c \sim U(0, 1)$;
- mutation SD 0.1;
- refill `random_cells` with one tile per step. This is provisional: the
  refill mode is not settled under `ADR-0005`.

Each experiment chooses the supervisor rule, the landscape, the seeds and
the horizon.

```python
from evolution_model import SelectionModel, baseline_params
m = SelectionModel(**baseline_params(supervisor_rule="visibility",
                                     cell_init_function=..., generation_params=...,
                                     agent_seed=0, step_limit=800))
```

## Jakob's fitness names

| `darwinian_curiosity` (`fitness=`) | `SelectionModel` |
| --- | --- |
| `prestige` | `supervisor_rule="prestige"`, `fitness_prestige_stock="prestige"` |
| `prestige_visibility` | `supervisor_rule="prestige"`, `fitness_prestige_stock="prestige_visibility"` |
| `visibility` | `supervisor_rule="visibility"` |
| `vis_x_prestige` | `supervisor_rule="prestige_x_visibility"`, `fitness_prestige_stock="prestige"` |
| lottery, $\alpha = 0$ | `supervisor_rule="uniform"` |

Jakob's other knobs are not in the engine:

- the extensions (curvature, partial lottery, blended fitness, smoothed
  visibility, sabbaticals, noisier PhDs, random birth tile, the $t = 400$
  shock, the `M2` bridge) are parked in `AdmiralsLog/proposals/P-0015`;
- junior perception noise was removed from the paradigm.

## Checks

| Script | What it proves |
| --- | --- |
| `check_darwinian_fusion.py` | Each of Jakob's 20 Part A cells (20 seeds) against `SelectionModel`, after every step. |
| `check_adr0005_equivalence.py` | The core refill modes against the legacy refills and the stored runs; the `prestige_visibility` case of the above; the stock after every step. |
| `legacy_darwinian.py` | Not a check. It loads Jakob's `DarwinianModel` from commit `499a930` for both checks. |

## Legacy

- **The LaTeX article is legacy** (`drafts/article_latex_files/`; Paul,
  2026-12-14). Its figure scripts stay for now: `run_article_figures.py` and
  `plot_article_figures.py` also supply helpers and plot style to live
  scripts. These are `run_article_*.py`, `plot_article_*.py`,
  `analyse_potential_landscape_article.py` and
  `analyse_article_supervisors.py`.
- **Runs stored before 2026-12-14 that select on `prestige_visibility` or
  `prestige_visibility_vanishing`** no longer replay: `ADR-0006` Module 2
  renormalised the stock (log, 2026-12-14, eighth entry). These include
  `refill_screen_v1` and the `pvis_van` article arms. On Jakob's Part A,
  the current code gives 0.469 / 0.404 where his archive has 0.462 / 0.460
  (`check_darwinian_fusion.py`); every other arm matches.
