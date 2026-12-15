"""Rerun the CONT10 figure suite under ADR-0009 (Tier M1 = ADR-0008 standard).

Same figures as ``scripts/adr0007_recalc/run_recalc_all.py`` (Paper 1 Figs. 1,
1b, 2-6, 18; Paper 2 Sec. 4 Figs. 3-5), N = 50 only, with these changes:

- every M1 and M2 run is built by ``standard.m1_task`` / ``m2_task``: N = 50
  constant (``fixed_span``), g = 0.625, founders U(0, 1), heritable curiosity
  with mutation SD 0.1, supervisor roulette on the §A.2 peer-view fitness;
- M1 and M2 have no curiosity axis, so each is one cell per refill mode
  (40 seeds instead of 10 seeds per xi point);
- ``M1_staggered`` is gone: under the ADR-0008 retirement rule it is
  ``M1`` (ADR-0009 item 4);
- the Paper 2 evolution runs use mutation SD 0.1 (CONT10: 0.05);
- M0 runs are unchanged and reproduce CONT10's N = 50 runs.

Declared departures from the standard (recorded per run in
``adr0009_departures``): ``refill = off`` arms (CONT10 compares both refill
modes), the 0.5x and 2x entry rates of Fig. 2, and the Paper 2 selection arms
(planner omega, gamma, lottery, non-heritable control).

The worker is ``run_recalc_all._run_one`` (read-only reuse). Each finished run
is appended to ``<batch>.partial.jsonl``; a restart skips finished runs, so
the suite can be stopped at any time. Outputs: ``data/adr0009_m1_v1/``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.adr0007_recalc.run_recalc_all import _run_one, _save_table  # noqa: E402
from scripts.adr0009_m1.standard import (  # noqa: E402
    BASELINE,
    GAMMA_CANON,
    check_worker_pins,
    departures,
    m0_task,
    m1_task,
    m2_task,
)

OUT_DIR = REPO / "data" / "adr0009_m1_v1"
REFILLS = ("off", "random_cells")
N = int(BASELINE["n_agents"])
G_STD = float(BASELINE["agent_generation_time"])
SEEDS_M0 = range(10)       # as CONT10 (per xi point)
SEEDS_POP = range(40)      # one cell per refill for M1 / M2 (no xi axis)
SEEDS_P2 = range(15)       # as CONT10


def _declare(task: dict[str, Any], tier: str) -> dict[str, Any]:
    """Record the run's departures from the tier standard in its meta."""
    dep = departures(task, tier)
    task["meta"]["adr0009_departures"] = (
        ";".join(f"{k}={v[1]}" for k, v in sorted(dep.items())) if dep else "none"
    )
    return task


def build_batches() -> list[tuple[str, list[dict[str, Any]]]]:
    batches: list[tuple[str, list[dict[str, Any]]]] = []

    # 1. Paper 1 Fig. 1 & Fig. 18: M0 along xi; M1, M2 (lambda = 0, 1) as populations.
    t = []
    for refill in REFILLS:
        for xi_int in range(11):
            xi = round(xi_int * 0.1, 1)
            c = round(1.0 - xi, 1)
            for seed in SEEDS_M0:
                t.append(m0_task(c, landscape="mgstd5", horizon=200, seed=seed, refill=refill,
                                 meta={"n_agents": N, "tier": "M0", "xi": xi, "curiosity": c}))
        for seed in SEEDS_POP:
            t.append(_declare(m1_task(landscape="mgstd5", horizon=400, seed=seed, refill=refill,
                                      save_series=True, series_stride=5,
                                      meta={"n_agents": N, "tier": "M1"}), "M1"))
            for tier, lam in (("M2_l1", 1.0), ("M2_l0", 0.0)):
                t.append(_declare(m2_task(lam, landscape="mgstd5", horizon=200, seed=seed, refill=refill,
                                          save_series=True, series_stride=5,
                                          meta={"n_agents": N, "tier": tier}), tier))
    batches.append(("p1_fig1_fig18", t))

    # 2. Paper 1 Fig. 1b: M0 xi x delta heatmap; M1 along delta only.
    t = []
    for refill in REFILLS:
        for xi in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            c = round(1.0 - xi, 1)
            for delta in (0.0, 0.25, 0.5, 0.75, 1.0):
                for seed in SEEDS_M0:
                    t.append(m0_task(c, landscape="mgstd5", horizon=200, delta=delta, seed=seed, refill=refill,
                                     meta={"n_agents": N, "tier": "M0", "xi": xi, "delta": delta}))
        for delta in (0.0, 0.25, 0.5, 0.75, 1.0):
            for seed in SEEDS_POP:
                t.append(_declare(m1_task(landscape="mgstd5", horizon=200, delta=delta, seed=seed, refill=refill,
                                          meta={"n_agents": N, "tier": "M1", "delta": delta}), "M1"))
    batches.append(("p1_fig1b", t))

    # 3. Paper 1 Fig. 2: M1 welfare loss, entry rate 0.5x / 1x / 2x the standard, delta in {0, 1}.
    t = []
    for refill in REFILLS:
        for g_mult in (0.5, 1.0, 2.0):
            g = round(g_mult * G_STD, 6)
            for delta in (0.0, 1.0):
                for seed in SEEDS_POP:
                    t.append(_declare(m1_task(landscape="mgstd5", horizon=200, delta=delta, g=g, seed=seed,
                                              refill=refill,
                                              meta={"n_agents": N, "tier": "M1", "g_mult": g_mult, "g": g,
                                                    "delta": delta}), "M1"))
    batches.append(("p1_fig2", t))

    # 4-7. Paper 1 Figs. 3-6: M0, unchanged (CONT10 at N = 50).
    t = []
    for refill in REFILLS:
        for xi in (0.1, 0.7, 0.9):
            c = round(1.0 - xi, 1)
            t.append(m0_task(c, landscape="noisypr5", horizon=80, seed=0, refill=refill, save_snapshot=True,
                             meta={"n_agents": N, "xi": xi, "curiosity": c}))
    batches.append(("p1_fig3", t))

    t = []
    for refill in REFILLS:
        for xi in (0.1, 0.5, 0.7, 0.9):
            c = round(1.0 - xi, 1)
            for seed in SEEDS_M0:
                t.append(m0_task(c, landscape="noisypr5", horizon=200, seed=seed, refill=refill,
                                 save_series=True, series_stride=2,
                                 meta={"n_agents": N, "xi": xi, "curiosity": c}))
    batches.append(("p1_fig4", t))

    t = []
    for refill in REFILLS:
        for ls in ("randominit", "mgstd5", "mg6", "noisypr5"):
            for cohort, dist in (("mixed", "uniform"), ("homog_0.5", "fixed")):
                for seed in SEEDS_M0:
                    t.append(m0_task(0.5, landscape=ls, horizon=200, curiosity_dist=dist, seed=seed,
                                     refill=refill, meta={"n_agents": N, "landscape": ls, "cohort": cohort}))
    batches.append(("p1_fig5", t))

    t = []
    for refill in REFILLS:
        for ls in ("randominit", "mgstd5", "mg6", "noisypr5"):
            for c in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                for seed in SEEDS_M0:
                    t.append(m0_task(c, landscape=ls, horizon=400, seed=seed, refill=refill,
                                     save_series=(c == 0.6), series_stride=5,
                                     meta={"n_agents": N, "landscape": ls, "curiosity": c}))
    batches.append(("p1_fig6", t))

    # 8-10. Paper 2 Sec. 4 Figs. 3-5: the CONT10 arms on the M1 standard (mutation SD 0.1).
    p2_f3_arms = [
        ("omega0_output", dict(evaluator_mode="planner", fitness_omega=0.0)),
        ("peer_default", dict()),
        ("omega05_blend", dict(evaluator_mode="planner", fitness_omega=0.5)),
        ("omega1_vis", dict(evaluator_mode="planner", fitness_omega=1.0)),
        ("control", dict(inherit_curiosity=False)),
    ]
    t = []
    for refill in REFILLS:
        for ls in ("mgstd5", "noisypr5"):
            for arm, kw in p2_f3_arms:
                for seed in SEEDS_P2:
                    t.append(_declare(m1_task(landscape=ls, horizon=800, seed=seed, refill=refill,
                                              save_series=True, series_stride=10,
                                              meta={"n_agents": N, "landscape": ls, "arm": arm}, **kw), "M1"))
    batches.append(("p2_fig3", t))

    t = []
    for refill in REFILLS:
        for ls in ("mgstd5", "noisypr5"):
            for gname, gval in (("gamma_0.0", 0.0), ("gamma_0.5", 0.5), ("gamma_0.933", GAMMA_CANON)):
                for seed in SEEDS_P2:
                    t.append(_declare(m1_task(landscape=ls, horizon=800, seed=seed, refill=refill,
                                              evaluator_mode="planner", fitness_omega=1.0, fitness_gamma=gval,
                                              save_series=True, series_stride=10,
                                              meta={"n_agents": N, "landscape": ls, "gamma_label": gname,
                                                    "gamma": gval}), "M1"))
    batches.append(("p2_fig4a", t))

    t = []
    for refill in REFILLS:
        for ls in ("mgstd5", "noisypr5"):
            for w_int in range(11):
                omega = round(w_int * 0.1, 1)
                for seed in SEEDS_P2:
                    t.append(_declare(m1_task(landscape=ls, horizon=800, seed=seed, refill=refill,
                                              evaluator_mode="planner", fitness_omega=omega,
                                              meta={"n_agents": N, "landscape": ls, "omega": omega}), "M1"))
    batches.append(("p2_fig4b", t))

    p2_f5_arms = [
        ("omega0_output", dict(evaluator_mode="planner", fitness_omega=0.0)),
        ("control", dict(inherit_curiosity=False)),
        ("peer_default", dict()),
        ("omega05_blend", dict(evaluator_mode="planner", fitness_omega=0.5)),
        ("omega1_vis_g933", dict(evaluator_mode="planner", fitness_omega=1.0)),
        ("omega1_vis_g0", dict(evaluator_mode="planner", fitness_omega=1.0, fitness_gamma=0.0)),
        ("omega1_lottery", dict(evaluator_mode="planner", fitness_omega=1.0, f_lot=1.0)),
    ]
    t = []
    for refill in REFILLS:
        for ls in ("mgstd5", "noisypr5"):
            for arm, kw in p2_f5_arms:
                for seed in SEEDS_P2:
                    t.append(_declare(m1_task(landscape=ls, horizon=800, seed=seed, refill=refill, shock_step=400,
                                              meta={"n_agents": N, "landscape": ls, "arm": arm}, **kw), "M1"))
    batches.append(("p2_fig5", t))
    return batches


def _run_indexed(idx: int, task: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    return idx, _run_one(task)


def _run_batch_checkpointed(name: str, tasks: list[dict[str, Any]], out_dir: Path, workers: int) -> None:
    csv_path = out_dir / f"{name}.csv"
    if csv_path.exists():
        print(f"[{name}] complete on disk, skipped", flush=True)
        return
    part = out_dir / f"{name}.partial.jsonl"
    done: dict[int, dict[str, Any]] = {}
    if part.exists():
        with open(part) as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    done[int(rec["idx"])] = rec["row"]
    todo = [(i, t) for i, t in enumerate(tasks) if i not in done]
    print(f"[{name}] {len(tasks)} runs, {len(done)} already done, {len(todo)} to run", flush=True)
    t0 = time.time()
    js_default = lambda o: o.item() if hasattr(o, "item") else str(o)  # noqa: E731
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as ex, open(part, "a") as fout:
            futs = [ex.submit(_run_indexed, i, t) for i, t in todo]
            for k, fut in enumerate(as_completed(futs), start=1):
                i, row = fut.result()
                done[i] = row
                fout.write(json.dumps({"idx": i, "row": row}, default=js_default) + "\n")
                fout.flush()
                if k % 200 == 0:
                    print(f"[{name}] {k}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    rows = [done[i] for i in range(len(tasks))]
    _save_table(out_dir, name, rows)
    part.unlink()
    max_err = max((float(r.get("max_stock_err", 0.0)) for r in rows), default=0.0)
    print(f"[{name}] saved {len(rows)} runs in {time.time() - t0:.0f}s (max stock err {max_err:.2e})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", nargs="*", default=None, help="batch names to run (default: all)")
    args = ap.parse_args()
    os.nice(19)
    check_worker_pins()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    batches = build_batches()
    if args.only:
        batches = [b for b in batches if b[0] in set(args.only)]
    total = sum(len(t) for _, t in batches)
    print(f"ADR-0009 suite: N={N}, g={G_STD}, {len(batches)} batches, {total} runs, "
          f"{args.workers} workers -> {out_dir}", flush=True)
    t0 = time.time()
    for name, tasks in batches:
        _run_batch_checkpointed(name, tasks, out_dir, args.workers)
    print(f"ALL {total} RUNS DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
