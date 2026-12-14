# perceived_merit_forms/

Driver and analysis for the `UE-0006` exploration sweep: canonical
`ADR-0006` Module 1 (two-stage Cobb--Douglas plus globalized-centroid
visibility) against the seven parked functional-form / spatial-kernel
alternatives.

| File | Purpose |
| --- | --- |
| `run_perceived_merit_forms.py` | `PerceivedMeritModel(MyModel)` driver: 12 arms, `beta` x `delta` x terrain x tier x seeds, checkpointed per cell. `--probe` runs formula, legacy-endpoint, binding, schema and timing gates. |
| `analyse_perceived_merit_forms.py` | Reads `data/perceived_merit_forms_v1/cells/`, writes aggregates, figures and `output/reports/perceived_merit_forms_v1.md`. |

No file under `sciencemodels/` is edited. Run from the repository root:

```sh
MPLBACKEND=Agg /opt/hermes/.venv/bin/python \
    scripts/perceived_merit_forms/run_perceived_merit_forms.py --probe
MPLBACKEND=Agg /opt/hermes/.venv/bin/python \
    scripts/perceived_merit_forms/run_perceived_merit_forms.py --n-jobs 10
MPLBACKEND=Agg /opt/hermes/.venv/bin/python \
    scripts/perceived_merit_forms/analyse_perceived_merit_forms.py
```
