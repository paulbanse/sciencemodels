"""Jakob's Part A, every arm, against ``SelectionModel`` (Paul, 2026-12-14: check that the visibility arms are the same).

Before ``scripts/darwinian_curiosity/`` was fused into this folder, only the
``prestige_visibility`` arm had been checked (``check_adr0005_equivalence.py``
case 4b, 24 runs).  This check covers all 20 cells of Jakob's Part A
(``darwinian_curiosity_v1``): four heritable fitness rules x two landscapes x
mutation SD {0.02, 0.05}, plus the four non-heritable controls; N = 20, no
refill, 800 steps.  Each cell runs ``--seeds`` seeds (default 20, his count).

Fitness names map as follows (Jakob -> ``SelectionModel``):

| Jakob (``fitness``) | ``supervisor_rule`` | ``fitness_prestige_stock`` |
| --- | --- | --- |
| ``prestige`` | ``prestige`` | ``prestige`` |
| ``prestige_visibility`` | ``prestige`` | ``prestige_visibility`` |
| ``visibility`` | ``visibility`` | (unused) |
| ``vis_x_prestige`` | ``prestige_x_visibility`` | ``prestige`` |

Both models run side by side.  After every step the curiosities and the
knowledge map are compared exactly; the first step where they part is
recorded, and both runs go on to the end so that their final mean
curiosity, share at or below the cliff (c <= 0.2) and share of knowledge
harvested can be compared when they are not identical.

``DarwinianModel`` comes from git history (``legacy_darwinian.py``).  Each
pair writes its own JSON under ``data/evolution_fusion_check/pairs/`` and is
skipped when that file exists, so the run can be stopped and resumed.

Run:  python scripts/evolution/check_darwinian_fusion.py [--seeds 20] [--jobs 12] [--probe]
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (REPO, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from joblib import Parallel, delayed  # noqa: E402

OUT = REPO / "data" / "evolution_fusion_check"
PAIRS = OUT / "pairs"
STEPS = 800
CLIFF = 0.2
RULES = {  # Jakob's fitness -> (supervisor_rule, fitness_prestige_stock)
    "prestige": ("prestige", "prestige"),
    "prestige_visibility": ("prestige", "prestige_visibility"),
    "visibility": ("visibility", "prestige"),
    "vis_x_prestige": ("prestige_x_visibility", "prestige"),
}


def _tag(cell: dict, seed: int) -> str:
    inh = "inh1" if cell["inherit_curiosity"] else "inh0"
    return f"{cell['fitness']}_{cell['landscape']}_s{int(round(cell['sigma_c'] * 100)):03d}_{inh}_seed{seed:02d}"


def _final(model) -> dict:
    cs = np.array([float(a.curiosity) for a in model._scientists])
    return {"mean_c": float(cs.mean()), "share_at_or_below_cliff": float(np.mean(cs <= CLIFF)),
            "harvested": float(model.percentage_knowledge_harvested)}


def run_pair(cell: dict, seed: int, steps: int = STEPS) -> dict:
    import legacy_darwinian
    from evolution_model import SelectionModel

    D = legacy_darwinian.load()
    t0 = time.time()
    p = D.params_for(cell, seed)
    p["step_limit"] = steps
    # Every knob of DarwinianModel beyond the three Part A varies must sit at
    # its default, the setting SelectionModel reproduces.
    sig = inspect.signature(D.DarwinianModel.__init__).parameters
    own = {n for n, prm in sig.items() if prm.kind is prm.KEYWORD_ONLY}
    for n in own - {"fitness", "inherit_curiosity", "sigma_c"}:
        if n in p and p[n] != sig[n].default:
            raise ValueError(f"{n}={p[n]!r} is not DarwinianModel's default; not a Part A cell")
    a = D.DarwinianModel(**p)
    rule, stock = RULES[cell["fitness"]]
    q = {k: v for k, v in p.items() if k not in own}
    q.update(supervisor_rule=rule, fitness_prestige_stock=stock,
             inherit_curiosity=cell["inherit_curiosity"], mutation_sd=cell["sigma_c"],
             zero_weight_pick="first", refill_mode="off", record_every=steps)
    b = SelectionModel(**q)
    first = None
    for t in range(steps):
        a.step(True)
        b.step(True)
        if first is None and (
                [float(x.curiosity) for x in a._scientists] != [float(x.curiosity) for x in b._scientists]
                or not np.array_equal(a.grid.properties["knowledge"].data,
                                      b.grid.properties["knowledge"].data)):
            first = t + 1
    return {"fitness": cell["fitness"], "landscape": cell["landscape"], "sigma_c": cell["sigma_c"],
            "inherit_curiosity": cell["inherit_curiosity"], "seed": seed, "steps": steps,
            "identical": first is None, "first_divergent_step": first,
            "darwinian": _final(a), "selection": _final(b), "wall_s": round(time.time() - t0, 1)}


def _job(cell: dict, seed: int, steps: int) -> dict:
    path = PAIRS / f"{_tag(cell, seed)}.json"
    if path.exists():
        return json.loads(path.read_text())
    res = run_pair(cell, seed, steps)
    path.write_text(json.dumps(res, indent=1))
    return res


def summarise(results: list[dict]) -> list[dict]:
    rows = []
    keys = sorted({(r["fitness"], r["landscape"], r["sigma_c"], r["inherit_curiosity"]) for r in results})
    for f, land, sd, inh in keys:
        rs = [r for r in results if (r["fitness"], r["landscape"], r["sigma_c"], r["inherit_curiosity"])
              == (f, land, sd, inh)]
        row = {"fitness": f, "landscape": land, "sigma_c": sd, "inherit_curiosity": inh,
               "n": len(rs), "n_identical": sum(r["identical"] for r in rs)}
        for m in ("mean_c", "share_at_or_below_cliff", "harvested"):
            da = np.array([r["darwinian"][m] for r in rs])
            sb = np.array([r["selection"][m] for r in rs])
            d = sb - da
            row[m] = {"darwinian": float(da.mean()), "selection": float(sb.mean()),
                      "mean_diff": float(d.mean()),
                      "se_diff": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0}
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--probe", action="store_true", help="one pair of 100 steps, timed")
    args = ap.parse_args()
    import legacy_darwinian
    D = legacy_darwinian.load()
    cells = D.cell_list_part_a()
    if args.probe:
        res = run_pair(cells[0], 0, steps=100)
        print(json.dumps(res, indent=1))
        return 0 if res["identical"] else 1
    os.nice(19 - os.nice(0))
    PAIRS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    results = Parallel(n_jobs=args.jobs)(
        delayed(_job)(c, s, STEPS) for c in cells for s in range(args.seeds))
    rows = summarise(results)
    out = {"written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "legacy_commit": legacy_darwinian.PIN, "steps": STEPS, "seeds": args.seeds,
           "n_pairs": len(results), "n_identical": sum(r["identical"] for r in results),
           "cells": rows, "wall_s": round(time.time() - t0, 1)}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(f"{out['n_identical']}/{out['n_pairs']} pairs identical after every step "
          f"({out['wall_s']} s)")
    for r in rows:
        print(f"{r['fitness']:>20} {r['landscape']:>8} sd={r['sigma_c']:.2f} inh={int(r['inherit_curiosity'])}"
              f"  identical {r['n_identical']}/{r['n']}"
              f"  mean_c {r['mean_c']['darwinian']:.3f} vs {r['mean_c']['selection']:.3f}"
              f"  (diff {r['mean_c']['mean_diff']:+.3f} +- {r['mean_c']['se_diff']:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
