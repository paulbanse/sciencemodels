"""P-0016 ("Making delta matter") recomputed under the current standard.

Paul, 2026-12-18: "Could you recompute also the conclusion of P.0016?"
(same request as the adoption of the z-scored credit, ``ADR-0010``).

``P-0016`` (2026-12-14) rests on two probes, run ad hoc and not saved:

- section 1, a decision-level diagnostic: how far apart are the unweighted
  centroid visibility ``V`` and the prestige-weighted one ``Pi`` on the five
  candidate tiles of each move (correlation, argmax disagreement, relative
  gap), with the spread of ``prestige_vanishing`` (CV, top-10% share);
- section 2, a probe of the levers that could make ``delta`` matter: the
  change of harvest and of Corr(prestige, ideal merit) from ``delta = 0`` to
  ``delta = 1``.

They used ``N = 20``, the old ``M1`` (``M1_fixed``: one curiosity, no
inheritance), ``refill = off`` and 6 seeds.  This script redoes both under
the standards in force on 2026-12-18:

- ``N = 50``, refill ``random_cells`` (``ADR-0008``; no refill-off runs, Paul
  2026-12-18);
- ``M1`` = ``ADR-0009`` (the evolutionary standard population) with the
  z-scored credit of ``ADR-0010`` (``ZModel``, ``credit_norm = "logz1"``);
  ``M1_lvl`` keeps the previous credit for the baseline only;
- ``M0`` = closed cohort, ``c = 1 - xi`` (unchanged; ``xi`` in 0.4, 0.6, 0.8);
- horizon 200 (as ``P-0016`` and Fig. 1b); landscapes ``mgstd5``, ``mg6``,
  ``noisypr5``; 10 seeds for ``M0``, 20 for ``M1``.

Levers (``P-0016`` sections 2-3).  Each gives two trendiness values per
candidate tile, ``T0`` (``delta = 0``) and ``T1`` (``delta = 1``), mixed as
``T0^(1-delta) T1^delta``; ``P`` is ``prestige_vanishing`` unless stated:

- ``base``: ``ADR-0006`` Module 1 (``T0 = V``, ``T1 = Pi``, weights ``P``);
  runs through the parent's own code, untouched;
- ``star6``: centroid weights ``P^6`` (Option B);
- ``top20``: centroid of the top 20% of peers by ``P`` (Option B);
- ``grav_e1`` / ``grav_e3``: pairwise gravity ``(d + 1)^-2``, mean over peers
  for ``T0``, weights ``P`` / ``P^3`` for ``T1`` (Option C, ``UE-0007``);
- ``elder4``: centroid weights ``prestige^4``, the cumulative stock
  (Option D.1, the "elder" plate of ``P-0016`` section 3).

Only the move decision changes.  The visibility stored on the researcher,
which feeds the perceived credit and hence ``M1``'s fitness, stays the
canonical centroid ``V`` under every lever.

The diagnostic is recorded for every lever every 10 steps (all decisions of
that step): ``T0`` against ``T1`` on the five tiles, whatever ``delta`` the
run uses.  It reads no random numbers, so the runs are unchanged by it.

Output ``data/p0016_delta_v1/`` (gitignored), checkpointed per run.  nice 19,
12 workers.  ``--probe`` runs the gates first.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.adr0007_recalc import run_recalc_all as rr  # noqa: E402
from scripts.adr0009_m1 import run_zscore_suite as zs  # noqa: E402
from scripts.adr0009_m1.standard import check_worker_pins, m0_task, m1_task  # noqa: E402

OUT_DIR = REPO / "data" / "p0016_delta_v1"
WORKERS = 12
HORIZON = 200
REFILL = "random_cells"
LANDSCAPES = ("mgstd5", "mg6", "noisypr5")
XIS_M0 = (0.4, 0.6, 0.8)
SEEDS_M0 = range(10)
SEEDS_M1 = range(20)
DELTAS = (0.0, 1.0)
DIAG_EVERY = 10

MECHS: dict[str, dict[str, Any]] = {
    "base": {"kind": "centroid", "w": "pvan", "eta": 1.0},
    "star6": {"kind": "centroid", "w": "pvan", "eta": 6.0},
    "top20": {"kind": "centroid", "w": "top20", "eta": 1.0},
    "grav_e1": {"kind": "gravity", "w": "pvan", "eta": 1.0, "kappa": 2.0},
    "grav_e3": {"kind": "gravity", "w": "pvan", "eta": 3.0, "kappa": 2.0},
    "elder4": {"kind": "centroid", "w": "pcum", "eta": 4.0},
    # gate only: the canonical form through the reimplemented path
    "base_reimpl": {"kind": "centroid", "w": "pvan", "eta": 1.0},
}


class MechModel(zs.ZModel):
    """``ZModel`` whose move decision uses lever ``mech`` and records the diagnostic."""

    mech = "base"

    def __init__(self, **kw):
        self._dg_n = 0
        self._dg_arg = 0
        self._dg_arg_strict = 0
        self._dg_corr: list[float] = []
        self._dg_rel: list[float] = []
        self._dg_cv: list[float] = []
        self._dg_top10: list[float] = []
        self._dg_pop_step = -1
        super().__init__(**kw)

    # -- the two trendiness values ------------------------------------------
    def _weights(self, others: list) -> np.ndarray:
        spec = MECHS[self.mech]
        n = len(others)
        if spec["w"] == "pcum":
            p = np.fromiter((float(b.prestige) for b in others), dtype=np.float64, count=n)
        else:
            p = np.fromiter((float(b.prestige_vanishing) for b in others), dtype=np.float64, count=n)
        if spec["w"] == "top20":
            w = np.zeros(n, dtype=np.float64)
            k = int(math.ceil(0.2 * n))
            idx = np.argsort(-p, kind="stable")[:k]
            w[idx] = 1.0
            w[p <= 0.0] = 0.0
            return w
        pmax = float(p.max()) if n else 0.0
        if pmax <= 0.0:
            return np.zeros(n, dtype=np.float64)
        return (p / pmax) ** float(spec["eta"])

    def _t_pair(self, dists: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        spec = MECHS[self.mech]
        ws = float(w.sum())
        if spec["kind"] == "centroid":
            d1 = float(self.agent_avg_distance) + 1.0
            t0 = d1 / (dists.mean(axis=1) + 1.0)
            t1 = d1 / ((dists @ w) / ws + 1.0) if ws > 0.0 else t0
        else:
            g = (dists + 1.0) ** (-float(spec["kappa"]))
            t0 = g.mean(axis=1)
            t1 = (g @ w) / ws if ws > 0.0 else t0
        return t0, t1

    def _dists(self, cands: list, others: list) -> np.ndarray:
        n = len(others)
        ox = np.fromiter((b.pos[0] for b in others), dtype=np.int64, count=n)
        oy = np.fromiter((b.pos[1] for b in others), dtype=np.int64, count=n)
        cx = np.array([p[0] for p in cands], dtype=np.int64)[:, None]
        cy = np.array([p[1] for p in cands], dtype=np.int64)[:, None]
        size = self.size
        dx = np.abs(ox[None, :] - cx)
        dx = np.minimum(dx, size - dx)
        dy = np.abs(oy[None, :] - cy)
        dy = np.minimum(dy, size - dy)
        return (dx + dy).astype(np.float64)

    # -- the diagnostic (no random numbers) ----------------------------------
    def _diag_now(self) -> bool:
        return self.steps % DIAG_EVERY == 0

    def _record(self, t0: np.ndarray, t1: np.ndarray) -> None:
        if self._dg_pop_step != self.steps:
            self._dg_pop_step = self.steps
            p = np.array([float(b.prestige_vanishing) for b in self._scientists], dtype=np.float64)
            if p.sum() > 0.0:
                self._dg_cv.append(float(p.std() / p.mean()))
                k = int(math.ceil(0.1 * len(p)))
                self._dg_top10.append(float(np.sort(p)[::-1][:k].sum() / p.sum()))
        self._dg_n += 1
        i0, i1 = int(np.argmax(t0)), int(np.argmax(t1))
        if i0 != i1:
            self._dg_arg += 1
            # a real disagreement: T1's pick is strictly worse under T0
            if t0[i1] < t0[i0] * (1.0 - 1e-12):
                self._dg_arg_strict += 1
        if t0.std() > 0.0 and t1.std() > 0.0:
            self._dg_corr.append(float(np.corrcoef(t0, t1)[0, 1]))
        self._dg_rel.extend((np.abs(t1 - t0) / t0).tolist())

    def diag_summary(self) -> dict[str, float]:
        n = max(1, self._dg_n)
        nan = float("nan")
        return {
            "dg_n_dec": int(self._dg_n),
            "dg_argdiff": self._dg_arg / n,
            "dg_argdiff_strict": self._dg_arg_strict / n,
            "dg_corr_mean": float(np.mean(self._dg_corr)) if self._dg_corr else nan,
            "dg_corr_n": len(self._dg_corr),
            "dg_rel_median": float(np.median(self._dg_rel)) if self._dg_rel else nan,
            "dg_pv_cv": float(np.mean(self._dg_cv)) if self._dg_cv else nan,
            "dg_pv_top10": float(np.mean(self._dg_top10)) if self._dg_top10 else nan,
        }

    # -- the move decision ---------------------------------------------------
    def _fast_5tile_rewards(self, a, cands, novelties):
        others = [b for b in self._scientists if b is not a]
        if self.mech == "base":
            rews, vis = super()._fast_5tile_rewards(a, cands, novelties)
            if others and self.use_distance and self._diag_now():
                self._record(*self._t_pair(self._dists(cands, others), self._weights(others)))
            return rews, vis
        if not others or not self.use_distance:
            return super()._fast_5tile_rewards(a, cands, novelties)
        assert self.dyadic_mode == "off", "levers are defined without the dyadic layer"
        dists = self._dists(cands, others)
        d1 = float(self.agent_avg_distance) + 1.0
        vis = d1 / (dists.mean(axis=1) + 1.0)  # canonical V: stored, feeds the credit
        t0, t1 = self._t_pair(dists, self._weights(others))
        w = self.prestige_weight_in_visibility
        delta = (1.0 if self.use_visibility_reward else 0.0) if w is None else float(w)
        if delta == 0.0:
            trend = t0
        elif delta == 1.0:
            trend = t1
        else:
            trend = (t0 ** (1.0 - delta)) * (t1 ** delta)
        k_bar = float(self.avg_current_agent_knowledge)
        c = float(a.curiosity)
        nov = np.array([float(x) for x in novelties], dtype=np.float64)
        rews = ((nov / k_bar) ** c) * (trend ** (1.0 - c))
        if self._diag_now():
            self._record(t0, t1)
        return rews, vis


def run_task(task: dict[str, Any]) -> dict[str, Any]:
    """``rr._run_one`` with ``MechModel`` (lever ``task["mech"]``, credit ``task["credit_norm"]``)."""
    holder: dict[str, Any] = {}
    mech_, norm_ = task["mech"], task["credit_norm"]

    class Keep(MechModel):
        mech = mech_
        credit_norm = norm_

        def __init__(self, **kw):
            super().__init__(**kw)
            holder["m"] = self

    saved = rr.ADR0007Model
    rr.ADR0007Model = Keep
    try:
        row = rr._run_one(task)
    finally:
        rr.ADR0007Model = saved
    m = holder["m"]
    row.update(m.diag_summary())
    row["n_zero_v"] = int(m._n_zero_v)
    row["n_zero_V"] = int(m._n_zero_V)
    return row


def build_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for ls in LANDSCAPES:
        for mech in (k for k in MECHS if k != "base_reimpl"):
            for delta in DELTAS:
                for xi in XIS_M0:
                    c = round(1.0 - xi, 1)
                    for seed in SEEDS_M0:
                        t = m0_task(c, landscape=ls, horizon=HORIZON, delta=delta, seed=seed, refill=REFILL,
                                    meta={"tier": "M0", "xi": xi, "curiosity": c, "delta": delta,
                                          "landscape": ls, "mech": mech, "credit_norm": "logz1"})
                        tasks.append({**t, "mech": mech, "credit_norm": "logz1"})
                tiers = [("M1", "logz1")] + ([("M1_lvl", "lvl")] if mech == "base" else [])
                for tier, norm in tiers:
                    for seed in SEEDS_M1:
                        t = m1_task(landscape=ls, horizon=HORIZON, delta=delta, seed=seed, refill=REFILL,
                                    meta={"tier": tier, "delta": delta, "landscape": ls, "mech": mech,
                                          "credit_norm": norm})
                        tasks.append({**t, "mech": mech, "credit_norm": norm})
    return tasks


def _init() -> None:
    os.nice(19)


def _run_indexed(idx: int, task: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    return idx, run_task(task)


def run_all(tasks: list[dict[str, Any]], name: str = "p0016") -> None:
    csv_path = OUT_DIR / f"{name}.csv"
    if csv_path.exists():
        print(f"[{name}] complete on disk, skipped", flush=True)
        return
    part = OUT_DIR / f"{name}.partial.jsonl"
    done: dict[int, dict[str, Any]] = {}
    if part.exists():
        for line in part.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[int(rec["idx"])] = rec["row"]
    todo = [(i, t) for i, t in enumerate(tasks) if i not in done]
    print(f"[{name}] {len(tasks)} runs, {len(done)} already done, {len(todo)} to run", flush=True)
    t0 = time.time()
    js_default = lambda o: o.item() if hasattr(o, "item") else str(o)  # noqa: E731
    if todo:
        with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init) as ex, open(part, "a") as fout:
            futs = [ex.submit(_run_indexed, i, t) for i, t in todo]
            for k, fut in enumerate(as_completed(futs), start=1):
                i, row = fut.result()
                done[i] = row
                fout.write(json.dumps({"idx": i, "row": row}, default=js_default) + "\n")
                fout.flush()
                if k % 100 == 0:
                    print(f"[{name}] {k}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    rows = [done[i] for i in range(len(tasks))]
    rr._save_table(OUT_DIR, name, rows)
    part.unlink()
    print(f"[{name}] saved {len(rows)} runs in {time.time() - t0:.0f}s", flush=True)


def probe() -> None:
    """Gates.  P1: ``base`` (instrumented) equals ``zs.run_task`` in every output
    field (M0 and M1, both credits).  P2: the reimplemented decision path with
    the canonical weights equals ``base``.  P3: every lever runs and its
    diagnostic is filled."""
    check_worker_pins()
    H = 60
    cases = {
        "M0": m0_task(0.4, landscape="noisypr5", horizon=H, delta=1.0, seed=2, refill=REFILL, meta={"tier": "M0"}),
        "M1": m1_task(landscape="mgstd5", horizon=H, delta=1.0, seed=2, refill=REFILL, meta={"tier": "M1"}),
    }
    res: dict[str, Any] = {}

    def diff(a: dict, b: dict) -> list[str]:
        bad = []
        for k, x in a.items():
            if k.startswith("dg_") or k.startswith("n_zero"):
                continue
            y = b.get(k)
            if isinstance(x, float) and isinstance(y, float) and (np.isnan(x) and np.isnan(y)):
                continue
            if x != y:
                bad.append(k)
        return bad

    for name, task in cases.items():
        for norm in ("logz1", "lvl"):
            ref = zs.run_task(dict(task), norm=norm)
            mine = run_task({**task, "mech": "base", "credit_norm": norm})
            bad = diff(ref, mine)
            res[f"P1_base_equals_zmodel_{name}_{norm}"] = bad
            assert not bad, (name, norm, bad)
        base = run_task({**task, "mech": "base", "credit_norm": "logz1"})
        re = run_task({**task, "mech": "base_reimpl", "credit_norm": "logz1"})
        gap = abs(base["harvest_success"] - re["harvest_success"])
        res[f"P2_reimpl_{name}"] = {"harvest_gap": gap, "differing": diff(base, re),
                                    "argdiff_base": base["dg_argdiff"], "argdiff_reimpl": re["dg_argdiff"]}
        assert gap < 1e-12, (name, gap)
        for mech in MECHS:
            r = run_task({**task, "mech": mech, "credit_norm": "logz1"})
            res.setdefault("P3_levers", {})[f"{name}_{mech}"] = {
                "harvest": r["harvest_success"], "dg_n_dec": r["dg_n_dec"], "dg_corr_mean": r["dg_corr_mean"],
                "dg_argdiff": r["dg_argdiff"]}
            assert r["dg_n_dec"] > 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "probe.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    if a.probe:
        probe()
        return
    os.nice(19)
    check_worker_pins()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "driver.pid").write_text(str(os.getpid()))
    tasks = build_tasks()
    print(f"P-0016 recompute: {len(tasks)} runs, {WORKERS} workers -> {OUT_DIR}", flush=True)
    t0 = time.time()
    run_all(tasks)
    print(f"ALL {len(tasks)} RUNS DONE in {time.time() - t0:.0f}s", flush=True)
    (OUT_DIR / "driver.pid").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
