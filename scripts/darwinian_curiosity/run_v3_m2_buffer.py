"""Darwinian v3 -- M2 buffer robustness sweep (follow-up round).

The v3 M2 bridge (`run_v3_m2_bridge.py`, report
`output/reports/darwinian_v3_m2_bridge.{md,pdf}`) found that
goal-matched collaboration (M2, lambda = 1) BUFFERS the
visibility-driven curiosity collapse (+0.165 / +0.228 final mean
curiosity, both CIs excluding zero). This round tests the robustness of
that buffer across the two remaining Tier-M2 axes the bridge held fixed:

  credit_sharing  in {"structural", "equal_split"}
  dyadic_move_pull in {0.0, 0.5, 1.0}

at lambda = 1, fitness = "visibility", both landscapes
(mgstd5, noisypr5) = 6 arms x 2 landscapes = 12 cells x 20 seeds = 240
runs, H = 800, ADR-0003 clock, Darwinian baseline (inheritance on,
sigma_c = 0.05, alpha = 1.0, p_reloc = 0.0). pull = 0.0 isolates the
link + credit channel without the movement coupling; the structural vs
equal-split axis isolates the harvest-sharing rule. The bridge's own
cell (lambda = 1, pull = 1.0, equal_split) is INSIDE the grid and acts
as a cross-round reproducibility canary: its trajectories must be
bit-identical to `data/darwinian_v3_m2/cells/V3_m2lam1_visibility_*`
(same seeds, same configuration).

Paired same-seed deltas are computed against the v3 M1 baseline cells
(`V3_m1_visibility_*`, identical configuration and seeds), read-only --
this round writes strictly to `data/darwinian_v3_m2_buffer/`.

Probes (``--probe``): repo smoke; M1 bit-identity (imported from the
bridge driver); binding -- pull moves trajectories THROUGH the scale
(0.0 vs 0.5 vs 1.0) and credit_sharing moves trajectories; schema of a
WORKER-written cell file; timing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from joblib import Parallel, delayed  # noqa: E402

from run_v3_m2_bridge import (  # noqa: E402
    LANDSCAPES,
    REQUIRED_COLUMNS,
    SEEDS,
    STEPS,
    params_for,
    proof_identity,
    proof_smoke,
    run_one,
)
from run_darwinian_curiosity import GAMMA  # noqa: E402

OUT = REPO / "data" / "darwinian_v3_m2_buffer"
CELLS_DIR = OUT / "cells"
STATE_DIR = OUT / "state"
PROBE_DIR = OUT / "probe"
ANALYSIS_DIR = OUT / "analysis"
for d in (OUT, CELLS_DIR, STATE_DIR, PROBE_DIR, ANALYSIS_DIR):
    d.mkdir(parents=True, exist_ok=True)

#: the v3 bridge archive, READ-ONLY: M1 baselines for pairing and the
#: overlap cell for the cross-round bit-identity canary.
V3_CELLS = REPO / "data" / "darwinian_v3_m2" / "cells"

CREDITS = ("structural", "equal_split")
PULLS = (0.0, 0.5, 1.0)
LAM = 1.0
FITNESS = "visibility"

ARM_LABEL = {f"lam1_{cr}_pu{int(round(pu * 10)):02d}":
             f"$\\lambda$=1, {cr}, pull={pu}"
             for cr in CREDITS for pu in PULLS}


# ------------------------------------------------------------------ cells
def cell_list() -> list[dict]:
    cells = []
    for credit in CREDITS:
        for pull in PULLS:
            for land in LANDSCAPES:
                cells.append(dict(
                    arm=f"lam1_{credit}_pu{int(round(pull * 10)):02d}",
                    fitness=FITNESS, landscape=land,
                    sigma_c=0.05, inherit_curiosity=True, alpha=1.0,
                    p_reloc=0.0, gamma=float(GAMMA), epsilon_junior=None,
                    r_spawn="exact",
                    dyadic_mode="logit", dyadic_lambda=LAM,
                    dyadic_move_pull=pull, credit_sharing=credit))
    assert len(cells) == 12, f"expected 12 cells, got {len(cells)}"
    return cells


def cell_tag(cell: dict) -> str:
    return f"BUF_{cell['arm']}_{cell['landscape']}"


# ------------------------------------------------------------------ proofs
def proof_binding() -> dict:
    """pull must move trajectories THROUGH the scale (0 / 0.5 / 1.0 all
    pairwise distinct) and credit_sharing must move trajectories."""
    cells = {c["arm"]: c for c in cell_list() if c["landscape"] == "mgstd5"}
    frames = {}
    for arm in ("lam1_structural_pu00", "lam1_structural_pu05",
                "lam1_structural_pu10", "lam1_equal_split_pu10"):
        st, f = run_one(cells[arm], 0)
        assert st == "ok", (arm, st)
        frames[arm] = f
    out = {}
    cols = [c for c in REQUIRED_COLUMNS if c not in ("agent_seed", "step")]
    for a, b, name in (
            ("lam1_structural_pu00", "lam1_structural_pu05", "pull_00_vs_05"),
            ("lam1_structural_pu05", "lam1_structural_pu10", "pull_05_vs_10"),
            ("lam1_structural_pu00", "lam1_structural_pu10", "pull_00_vs_10"),
            ("lam1_structural_pu10", "lam1_equal_split_pu10", "credit")):
        moved = [c for c in cols
                 if not np.array_equal(frames[a][c].to_numpy(float),
                                       frames[b][c].to_numpy(float),
                                       equal_nan=True)]
        assert moved, f"binding failed: {name} moved nothing"
        out[name] = moved
    return out


def proof_schema(n_jobs: int) -> dict:
    """A WORKER-written cell file must carry every analysis column."""
    cell = cell_list()[0]
    rows = Parallel(n_jobs=n_jobs, return_as="list")(
        delayed(run_one)(cell, s) for s in SEEDS[:2])
    ok = [r for st, r in rows if st == "ok"]
    assert len(ok) == 2, f"schema probe: {len(ok)}/2 runs ok"
    frame = pd.concat(ok, ignore_index=True)
    path = PROBE_DIR / "schema_probe.csv"
    tmp = path.with_suffix(".csv.tmp")
    frame.to_csv(tmp, index=False)
    back = pd.read_csv(tmp)
    os.replace(tmp, path)
    missing = [c for c in REQUIRED_COLUMNS if c not in back.columns]
    assert not missing, f"worker-written file missing columns: {missing}"
    assert len(back) == 2 * (STEPS + 1), (
        f"expected {2 * (STEPS + 1)} rows, got {len(back)}")
    return {"rows": int(len(back)), "missing": missing}


def probe_timing() -> dict:
    out = {}
    for arm in ("lam1_structural_pu00", "lam1_equal_split_pu10"):
        cell = next(c for c in cell_list()
                    if c["arm"] == arm and c["landscape"] == "mgstd5")
        t0 = time.time()
        st, _ = run_one(cell, 0)
        out[arm] = {"wall_s": round(time.time() - t0, 2), "status": st}
    return out


# --------------------------------------------------------------- the sweep
def run_cell(cell: dict, n_jobs: int, log) -> dict:
    tag = cell_tag(cell)
    csv_path = CELLS_DIR / f"{tag}.csv"
    state_path = STATE_DIR / f"{tag}.json"
    if state_path.is_file():
        st = json.loads(state_path.read_text())
        if st.get("status") in ("ok", "ok_with_failures", "crashed"):
            log(f"SKIP {tag} (already {st['status']})")
            return st
    t0 = time.time()
    results = Parallel(n_jobs=n_jobs, return_as="list")(
        delayed(run_one)(cell, s) for s in SEEDS)
    frames, errors = [], {}
    for seed, (status, payload) in zip(SEEDS, results):
        if status == "ok":
            frames.append(payload)
        else:
            errors[str(seed)] = payload[-2000:]
    n_expect = len(SEEDS)
    status = "ok" if len(frames) == n_expect else (
        "ok_with_failures" if frames else "crashed")
    n_rows = 0
    if frames:
        full = pd.concat(frames, ignore_index=True)
        n_rows = len(full)
        tmp = csv_path.with_suffix(".csv.tmp")
        full.to_csv(tmp, index=False)
        back = pd.read_csv(tmp)
        assert len(back) == n_rows, (
            f"{tag}: wrote {n_rows} rows, read back {len(back)}")
        os.replace(tmp, csv_path)
    entry = {
        "cell_tag": tag, "arm": cell["arm"], "fitness": cell["fitness"],
        "landscape": cell["landscape"],
        "status": status,
        "params": {k: v for k, v in cell.items()},
        "seeds_ok": len(frames), "seeds_failed": len(errors),
        "rows": n_rows, "rows_expected": n_expect * (STEPS + 1),
        "errors": errors,
        "csv": csv_path.name if frames else None,
        "wall_s": round(time.time() - t0, 2),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    tmp_state = state_path.with_suffix(".json.tmp")
    tmp_state.write_text(json.dumps(entry, indent=1))
    os.replace(tmp_state, state_path)
    log(f"CELL {tag} -> {status} seeds_ok={entry['seeds_ok']} "
        f"rows={entry['rows']}/{entry['rows_expected']} wall={entry['wall_s']}s"
        + (f" ERRORS={list(errors)}" if errors else ""))
    return entry


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=4)
    args = ap.parse_args()

    log_path = OUT / "run_log.txt"

    def log(msg):
        line = f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")

    if args.probe:
        log("PROBE start")
        smoke = proof_smoke()
        log(f"PROBE smoke ok: rc={smoke['rc']} ({smoke['tail']})")
        ident = proof_identity()
        log(f"PROBE identity ok: {ident['checks']} checks, worst diff 0.0")
        binding = proof_binding()
        log("PROBE binding ok: "
            + "; ".join(f"{k}->{','.join(v)}" for k, v in binding.items()))
        schema = proof_schema(args.n_jobs)
        log(f"PROBE schema ok: {schema['rows']} rows, missing={schema['missing']}")
        timing = probe_timing()
        log(f"PROBE timing: {timing}")
        (PROBE_DIR / "probe_results.json").write_text(json.dumps(
            {"smoke": smoke, "identity": ident, "binding": binding,
             "schema": schema, "timing": timing}, indent=1, default=str))
        print(json.dumps({"identity": ident, "binding": binding,
                          "schema": schema, "timing": timing},
                         indent=1, default=str))
        return 0

    t_start = time.time()
    cells = cell_list()
    design = {
        "schema": "darwinian_v3_m2_buffer",
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "grid": f"cells={len(cells)} seeds={len(SEEDS)} steps={STEPS}",
        "question": ("robustness of the v3 M2 lambda=1 buffer across "
                     "credit_sharing x dyadic_move_pull"),
        "arms": {c["arm"]: {"dyadic_lambda": LAM,
                            "dyadic_move_pull": c["dyadic_move_pull"],
                            "credit_sharing": c["credit_sharing"]}
                 for c in cells if c["landscape"] == "mgstd5"},
        "fixed": {"fitness": FITNESS, "inherit_curiosity": True,
                  "sigma_c": 0.05, "alpha": 1.0, "p_reloc": 0.0,
                  "gamma": float(GAMMA), "r_spawn": "exact"},
        "pairing_baseline": ("read-only v3 archive cells "
                             "V3_m1_visibility_{landscape}.csv"),
        "cross_round_canary": ("lam1_equal_split_pu10 must be bit-identical "
                               "to v3 V3_m2lam1_visibility_{landscape}.csv"),
        "model_boundary": "reuses probe-proven DarwinianModel; no model edit",
    }
    (OUT / "design.json").write_text(json.dumps(design, indent=1, default=str))

    gross = len(cells) * len(SEEDS)
    log(f"sweep start: cells={len(cells)} gross_runs={gross} "
        f"seeds/cell={len(SEEDS)} steps={STEPS} n_jobs={args.n_jobs}")

    states = [run_cell(cell, args.n_jobs, log) for cell in cells]
    n_ok = sum(1 for s in states if s["status"] == "ok")
    n_part = sum(1 for s in states if s["status"] == "ok_with_failures")
    n_crash = sum(1 for s in states if s["status"] == "crashed")
    runs_ok = sum(s["seeds_ok"] for s in states)
    runs_fail = sum(s["seeds_failed"] for s in states)
    wall = time.time() - t_start
    line = (f"GROSS cells={len(cells)} runs={gross} | NET ok_cells={n_ok} "
            f"ok_with_failures={n_part} crashed={n_crash} "
            f"runs_ok={runs_ok} runs_failed={runs_fail} "
            f"wall={wall:.1f}s")
    log(line)
    print(line)
    return 0 if n_crash == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
