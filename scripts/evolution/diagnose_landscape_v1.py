"""evolution_v1 side diagnostic: does the sigma = 5 refill keep anything to find?

The harvest-conserving Gaussian refill moves every harvested unit to a tile
drawn from a broad torus Gaussian (sigma = 5 on a 20 x 20 torus).  Over many
generations this can flatten the landscape, in which case curiosity has
little left to discover and every population harvests about the flat-landscape
flow ``N * h / L^2``.  This script re-runs a few seeds of three arms of
``run_evolution_v1`` (same parameters, same code) and records, every 40 steps:

- ``top20_share``: share of the total stock on the 20 richest tiles (flat
  landscape: 20 / 400 = 0.05);
- ``max_over_mean``: richest tile over the mean tile;
- ``agent_tile_ratio``: mean stock on the agents' tiles over the mean tile
  (random placement: about 1; above 1 means agents sit on richer ground).

Writes ``data/evolution_v1/diagnostics/landscape_diag.csv``.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from joblib import Parallel, delayed  # noqa: E402

import run_evolution_v1 as RE  # noqa: E402
from evolution_model import EvolutionModel  # noqa: E402

ARMS = ("evo_pxv", "homog_c00", "homog_c10")
SEEDS = range(6)
EVERY = 40


def diag_run(arm_name: str, seed: int) -> list[dict]:
    arm = next(a for a in RE.arm_list() if a["arm"] == arm_name)
    model = EvolutionModel(**RE.params_for(arm, seed))
    rows = []
    last_flow = 0.0
    for t in range(1, RE.STEPS + 1):
        model.step(True)
        if t % EVERY:
            continue
        k = model.grid.properties["knowledge"].data
        flat = np.sort(k.ravel())[::-1]
        mean_k = flat.mean()
        agent_k = np.mean([k[a.pos] for a in model._scientists])
        flow = float(model.cumulative_harvest_flow)
        rows.append({
            "arm": arm_name, "seed": seed, "step": t,
            "top20_share": float(flat[:20].sum() / flat.sum()),
            "max_over_mean": float(flat[0] / mean_k),
            "agent_tile_ratio": float(agent_k / mean_k),
            "flow_rate": (flow - last_flow) / EVERY,
            "mean_c": float(np.mean([a.curiosity for a in model._scientists])),
        })
        last_flow = flow
    return rows


def main() -> int:
    out = RE.OUT / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(a, s) for a in ARMS for s in SEEDS]
    res = Parallel(n_jobs=4, return_as="list")(delayed(diag_run)(a, s) for a, s in jobs)
    df = pd.DataFrame([r for rows in res for r in rows])
    df.to_csv(out / "landscape_diag.csv", index=False)
    df["gen"] = (df["step"] - 1) // RE.GENERATION_STEPS
    pick = df[df["gen"].isin([0, 1, 4, 9, 24, 49])]
    print(pick.groupby(["arm", "gen"])[
        ["top20_share", "max_over_mean", "agent_tile_ratio", "flow_rate", "mean_c"]
    ].mean().round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
