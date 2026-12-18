"""Does curiosity fall faster in a larger population?  (Paul, 2026-12-18.)

The ADR-0009 M1 standard at N = 50, 100 and 200; every other setting at the
standard (``standard.m1_task``; the entry rate scales with N, g = N / 80, so
one generation of 80 steps still replaces the whole population).  The grid
stays 20 x 20, so a larger N is also a denser population, and without refill
it depletes the stock faster.

``mgstd5`` and ``noisypr5``; refill ``off`` and ``random_cells``; seeds 0-9;
800 steps (10 generations).  Runs and snapshots through
``run_pvis_old_vs_new.run_m1`` (same recording as the m1_std arm there).
Output ``data/m1_population_size_v1/`` (gitignored): one JSON line per run in
``runs.jsonl``; a relaunch skips finished runs.  nice 19, 12 workers; the
largest N first, for load balance.

Usage: ``--time`` (one N = 200 run of 100 steps), then no argument.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_pvis_old_vs_new as B  # noqa: E402

OUT = B.REPO / "data" / "m1_population_size_v1"
NS = (200, 100, 50)


def specs() -> list[dict]:
    out = [dict(arm="m1_std", n=n, landscape=ls, refill=rf, seed=s)
           for n in NS for ls in B.LANDSCAPES for rf in B.M1_REFILLS for s in B.SEEDS]
    for s in out:
        s["key"] = f"n{s['n']}|{s['landscape']}|{s['refill']}|{s['seed']}"
    return out


def work(spec: dict) -> dict:
    try:
        t0 = time.time()
        d = B.run_m1(spec)
        d["wall_s"] = round(time.time() - t0, 1)
        return d
    except Exception:  # noqa: BLE001
        return {"key": spec["key"], "error": traceback.format_exc()}


def init() -> None:
    os.nice(19)
    if not B.MOD:
        B._setup(None, "m1_std")


def done_keys() -> set[str]:
    f = OUT / "runs.jsonl"
    if not f.exists():
        return set()
    return {d["key"] for d in map(json.loads, f.read_text().splitlines()) if "error" not in d}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", action="store_true")
    a = ap.parse_args()
    if a.time:
        init()
        B.H = 100
        t0 = time.time()
        d = B.run_m1(dict(arm="m1_std", n=200, landscape="mgstd5", refill="off", seed=0, key="t"))
        print(f"N = 200, 100 steps: {time.time() - t0:.1f} s; population at the end "
              f"{d['snaps'][-1]['n']}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "driver.pid").write_text(str(os.getpid()))
    todo = [s for s in specs() if s["key"] not in done_keys()]
    log = open(OUT / "run.log", "a")
    log.write(f"{time.strftime('%F %T')} start: {len(todo)} runs to do\n")
    log.flush()
    t0 = time.time()
    n_done = fails = 0
    with open(OUT / "runs.jsonl", "a") as fh, ProcessPoolExecutor(12, initializer=init) as ex:
        for f in as_completed([ex.submit(work, s) for s in todo]):
            d = f.result()
            fh.write(json.dumps(d) + "\n")
            fh.flush()
            n_done += 1
            fails += "error" in d
            if "error" in d:
                log.write(d["error"] + "\n")
            if n_done % 20 == 0 or n_done == len(todo):
                log.write(f"{time.strftime('%F %T')} {n_done}/{len(todo)} "
                          f"({time.time() - t0:.0f}s, {fails} failed)\n")
                log.flush()
    log.close()
    (OUT / "driver.pid").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
