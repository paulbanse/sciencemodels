"""Where does selection on curiosity stop? Read-only analysis of the
50-generation ``evolution_v2`` runs (4000 steps, N = 20 / 40 / 80).

For every birth the change of curiosity against the population mean splits
exactly into

    c_new - mean_c = (c_sup - mean_c) + (c_new - c_sup)
                   =        S         +        M

S is the selection pull (how far the drawn supervisor sits from the mean) and
M is the mutation step. Mutation is ``clip(c_sup + eta, 0, 1)`` with
``eta ~ N(0, 0.1^2)``, so M has mean zero except near the bounds; the
expected M from clipping alone is computed per birth and compared with the
realised M.

Per generation window the script reports, averaged over seeds:

- from ``cells/<arm>_traj.csv``: mean, 10th / 50th / 90th percentile of
  curiosity, largest cluster as a share of N, occupied tiles;
- from ``cells/<arm>_births.csv``: S, M, S + M, the curiosity variance,
  S / Var(c), the share of newborns clipped to exactly 0, and the M expected
  from clipping.

Writes ``data/evolution_v2/floor/floor_stats.json``. Reads nothing else and
runs no simulation.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
V2 = REPO / "data" / "evolution_v2"
OUT = V2 / "floor" / "floor_stats.json"
ARMS = ("evo_pvis_n20", "evo_pvis_n40", "evo_pvis_n80",
        "evo_vis_n20", "evo_vis_n40", "evo_vis_n80",
        "drift_n40", "drift_n80")
WINDOWS = ((1, 3), (4, 6), (7, 10), (11, 20), (21, 30), (31, 40), (41, 50))
GEN_STEPS = 80
MUTATION_SD = 0.1


def _phi(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _Phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def expected_clip_step(c: float, sd: float = MUTATION_SD) -> float:
    """E[clip(c + eta, 0, 1)] - c for eta ~ N(0, sd^2)."""
    a, b = (0.0 - c) / sd, (1.0 - c) / sd
    inside = c * (_Phi(b) - _Phi(a)) + sd * (_phi(a) - _phi(b))
    return inside + (1.0 - _Phi(b)) - c


def generation(step: int) -> int:
    return (step - 1) // GEN_STEPS + 1


def traj_by_gen(arm: str) -> tuple[int, dict[int, list[dict]]]:
    rows = list(csv.DictReader(open(V2 / "cells" / f"{arm}_traj.csv")))
    by: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by[generation(int(r["step"]))].append(r)
    return int(rows[0]["n_agents"]), by


def analyse(arm: str) -> dict:
    n, traj = traj_by_gen(arm)
    b = np.genfromtxt(V2 / "cells" / f"{arm}_births.csv", delimiter=",",
                      names=True, dtype=None, encoding=None)
    gen = b["step"] // GEN_STEPS + 1  # births are logged at the 0-based step
    m_expected = np.array([expected_clip_step(float(c)) for c in b["c_sup"]])
    out = {"n_agents": n,
           "n_seeds": len({r["seed"] for rows in traj.values() for r in rows}),
           "windows": []}
    for lo, hi in WINDOWS:
        rows = [r for g in range(lo, hi + 1) for r in traj[g]]
        t = lambda k: float(np.mean([float(r[k]) for r in rows]))  # noqa: E731
        var = float(np.mean([float(r["sd_c"]) ** 2 for r in rows]))
        m = (gen >= lo) & (gen <= hi)
        s = float(np.mean(b["c_sup"][m] - b["pop_mean_c"][m]))
        mu = float(np.mean(b["c_new"][m] - b["c_sup"][m]))
        out["windows"].append({
            "generations": [lo, hi],
            "mean_c": t("mean_c"), "q10_c": t("q10_c"), "q50_c": t("q50_c"),
            "q90_c": t("q90_c"),
            "largest_cluster_share": t("largest_cluster") / n,
            "occupied_tiles": t("occupied_tiles"),
            "births": int(m.sum()),
            "S_selection": s, "M_mutation": mu, "S_plus_M": s + mu,
            "M_expected_from_clipping": float(np.mean(m_expected[m])),
            "var_c": var, "S_over_var": s / var,
            "share_newborn_c_eq_0": float(np.mean(b["c_new"][m] == 0.0)),
        })
    return out


def main() -> None:
    result = {
        "schema": "evolution_v2_floor",
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "data/evolution_v2/cells/<arm>_{traj,births}.csv",
        "mutation_sd": MUTATION_SD,
        "generation_steps": GEN_STEPS,
        "arms": {arm: analyse(arm) for arm in ARMS},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1))
    for arm, r in result["arms"].items():
        print(f"== {arm} (N = {r['n_agents']}, {r['n_seeds']} seeds)")
        print("  gens   mean_c  q10   q90   pile  tiles   S       M      "
              "M_clip   S+M     Var    S/Var  c_new=0")
        for w in r["windows"]:
            lo, hi = w["generations"]
            print(f"  {lo:2d}-{hi:2d}  {w['mean_c']:.3f}  {w['q10_c']:.3f} "
                  f"{w['q90_c']:.3f}  {w['largest_cluster_share']:.2f}  "
                  f"{w['occupied_tiles']:5.1f}  {w['S_selection']:+.4f} "
                  f"{w['M_mutation']:+.4f} {w['M_expected_from_clipping']:+.4f} "
                  f"{w['S_plus_M']:+.4f}  {w['var_c']:.4f} "
                  f"{w['S_over_var']:+.2f}  {w['share_newborn_c_eq_0']:.2f}")
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
