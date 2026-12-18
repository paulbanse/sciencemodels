"""Is selection on visibility still an evolutionary trap under ADR-0009's M1?

Paul, 2026-12-15: "if the population favors visibility, the population stays
together and curious members are not rewarded, which I would expect is an
evolutionary trap; is it still the case?"  Earlier evidence (log 2026-12-10,
fifth, sixth and tenth entries; old ``prestige_visibility`` definition,
Gaussian-refill world): founders in 0-0.3 stay locked near 0.15, founders in
0.7-1 feel no pull, mixed founders slide and the slide accelerates; the
curious sit off the crowd and get fewer students.

Design (N = 50, mutation SD 0.1, ``fixed_span``, 800 steps = 10 generations):

A. The M1 standard (ADR-0009: ``ADR0007Model`` through
   ``run_recalc_all._run_one`` with ``standard.m1_task``).  Founders in
   ``full`` (0, 1), ``low`` (0, 0.3), ``mid`` (0.3, 0.7), ``high`` (0.7, 1),
   the ranges of ``scripts/evolution/run_founder_ranges.py``.  Supervisor
   drawn by the fitness stock (``sel``) or at random (``lot``, f_lot = 1).
   ``mgstd5`` and ``noisypr5``; refill ``off`` and ``random_cells``; seeds
   0-19.  640 runs.
B. As A ``sel`` with a fitness stock that never decays (fitness_gamma = 1):
   ``low`` and ``full``, ``mgstd5``, both refills, seeds 0-19.  80 runs.
C. The evolution engine (``SelectionModel`` with the refill-screen settings
   of CONT9, imported from ``run_refill_screen.params_for``), selection on
   the cumulative ``prestige_visibility`` stock at its current (ADR-0006
   Module 2) definition: ``low`` and ``full``, ``mgstd5``, both refills,
   seeds 0-14.  60 runs.  ``full`` has the world and seeds of the stored
   CONT9 runs; only the founder call and the code version differ.

Founders draw one ``rng.uniform(lo, hi)``: for a seed, every range has the
full-range founders rescaled, and the same world.

Recorded per run: the standard row (A, B) or the run's own trajectory (C); a
snapshot every 10 steps (population curiosity, crowding, the selection weight
and, by curiosity band, the step's normalised output v~, visibility V~ and
peer-view reward r); births summarised per 80-step generation (realised and
expected selection differential, mutation push).

Output ``data/adr0009_trap_check_v1/`` (``data/*`` is gitignored; kept in a
temporary commit at Paul's request).  One JSON line per finished run in
``<part>.jsonl``; relaunching skips finished runs, so the driver can be
stopped at any time (``driver.pid``).  nice 19, 12 workers.

Usage: ``--probe`` (gates, writes probe.json), then no argument (the suite).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
EVO = REPO / "scripts" / "evolution"
for _p in (REPO, EVO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
warnings.filterwarnings("ignore")

from scripts.adr0007_recalc import run_recalc_all as rr  # noqa: E402
from scripts.adr0007_recalc.recalc_model import ADR0007Model  # noqa: E402
from scripts.adr0009_m1.standard import check_worker_pins, m1_task  # noqa: E402
import run_refill_screen as RS  # noqa: E402  refill-screen world (read-only)
from evolution_model import SelectionModel  # noqa: E402

OUT = REPO / "data" / "adr0009_trap_check_v1"
H = 800
SNAP = 10
GEN = 80
RANGES = {"full": (0.0, 1.0), "low": (0.0, 0.3), "mid": (0.3, 0.7), "high": (0.7, 1.0)}
BANDS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0000001)
LANDSCAPES = ("mgstd5", "noisypr5")
REFILLS = ("off", "random_cells")
WORKERS = 12


class RangeUniform:
    """Founder draw: one ``rng.uniform(lo, hi)`` (``landscapes.uniform`` rescaled)."""

    def __init__(self, lo: float, hi: float):
        self.lo, self.hi = float(lo), float(hi)
        self.__name__ = f"uniform_{lo}_{hi}"

    def __call__(self, _mu, rng, _params):
        return rng.uniform(self.lo, self.hi)


# --------------------------------------------------------------- helpers
def _r(x: Any, nd: int = 5) -> Any:
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd)


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _crowding(positions: list[tuple[int, int]], size: int = 20):
    """On the most crowded tile, on it or one of its 8 neighbours (torus), occupied tiles."""
    cnt = Counter(positions)
    (px, py), _ = cnt.most_common(1)[0]

    def near(p):
        dx = abs(p[0] - px)
        dy = abs(p[1] - py)
        return max(min(dx, size - dx), min(dy, size - dy)) <= 1

    on = np.array([p == (px, py) for p in positions], dtype=float)
    nxt = np.array([near(p) for p in positions], dtype=float)
    return on, nxt, len(cnt)


def _bands(c: np.ndarray, cols: dict[str, np.ndarray]) -> dict[str, list]:
    out: dict[str, list] = {"n": []}
    for k in cols:
        out[k] = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        m = (c >= lo) & (c < hi)
        out["n"].append(int(m.sum()))
        for k, v in cols.items():
            out[k].append(_r(v[m].mean()) if m.any() else None)
    return out


def _births_by_generation(births: list[tuple]) -> dict[str, list]:
    """births: (step, c_sup, c_mean, ew_c or nan, var_c or nan, c_new)."""
    out = {k: [] for k in ("n", "s_real", "s_exp", "mut", "var")}
    b = np.array(births, dtype=float) if births else np.zeros((0, 6))
    for g in range(H // GEN):
        m = (b[:, 0] > g * GEN) & (b[:, 0] <= (g + 1) * GEN) if len(b) else np.zeros(0, bool)
        sub = b[m] if len(b) else b
        out["n"].append(int(len(sub)))
        if len(sub) == 0:
            for k in ("s_real", "s_exp", "mut", "var"):
                out[k].append(None)
            continue
        out["s_real"].append(_r(np.mean(sub[:, 1] - sub[:, 2]), 6))
        out["s_exp"].append(_r(np.nanmean(sub[:, 3] - sub[:, 2]), 6) if np.isfinite(sub[:, 3]).any() else None)
        out["mut"].append(_r(np.mean(sub[:, 5] - sub[:, 1]), 6))
        out["var"].append(_r(np.nanmean(sub[:, 4]), 6) if np.isfinite(sub[:, 4]).any() else None)
    return out


# --------------------------------------------------------------- A and B
class _M1Trap(ADR0007Model):
    """ADR0007Model plus recording; dynamics untouched (no RNG drawn here)."""

    founder_fn: RangeUniform | None = None
    last: "_M1Trap | None" = None

    def __init__(self, **kw):
        if _M1Trap.founder_fn is not None:
            kw["agent_generation_function"] = _M1Trap.founder_fn
        self._snaps: list[dict] = []
        self._births: list[tuple] = []
        self._pending: tuple | None = None
        self._flow: dict[int, tuple] | None = None
        self._flow_err = 0.0
        self._ids_before: set[int] = set()
        super().__init__(**kw)
        self.founder_c = [float(a.curiosity) for a in self._scientists]
        _M1Trap.last = self

    def _phase2_pool_and_credit_perceived(self):
        snap = self.steps % SNAP == 0
        if snap:
            w_before = {a.unique_id: float(a.fitness_stock) for a in self._scientists}
        super()._phase2_pool_and_credit_perceived()
        if not snap:
            return
        agents = list(self._scientists)
        credits = np.array([float(a._step_credit) for a in agents])
        vis = np.array([max(float(a.visibility), 0.0) for a in agents])
        v_bar, V_bar = float(self._last_v_bar), float(self._last_V_bar)
        tv = credits / v_bar if v_bar > 0 else np.zeros_like(credits)
        tV = vis / V_bar if V_bar > 0 else np.ones_like(vis)
        c = np.array([float(a.curiosity) for a in agents])
        n = len(agents)
        mat = (tv[:, None] ** c[None, :]) * (tV[:, None] ** (1.0 - c[None, :]))
        r = (mat.sum(axis=1) - np.diag(mat)) / (n - 1) if n > 1 else np.zeros(n)
        if self.evaluator_mode == "peer":
            g = self.fitness_gamma
            err = max(abs(float(a.fitness_stock) - (g * w_before[a.unique_id] + r[i]))
                      for i, a in enumerate(agents))
            self._flow_err = max(self._flow_err, err)
        self._flow = {a.unique_id: (tv[i], tV[i], r[i]) for i, a in enumerate(agents)}
        self._v_bar_raw = v_bar

    def _draw_supervisor(self):
        agents = self._scientists
        c = np.array([float(a.curiosity) for a in agents])
        if self.f_lot >= 1.0:
            w = np.ones(len(agents))
        else:
            w = np.array([max(float(getattr(a, "fitness_stock", 0.0)), 0.0) for a in agents])
            if w.sum() <= 0.0:
                w = np.ones(len(agents))
        ew = float((w * c).sum() / w.sum())
        sup = super()._draw_supervisor()
        self._pending = (int(self.steps), float(sup.curiosity), float(c.mean()), ew, float(c.var()))
        return sup

    def _spawn_newcomer_from_supervisor(self, supervisor):
        a = super()._spawn_newcomer_from_supervisor(supervisor)
        if self._pending is not None:
            self._births.append(self._pending + (float(a.curiosity),))
            self._pending = None
        return a

    def step(self, endupdate: bool = True):
        snap = self.steps % SNAP == 0  # steps already advanced by mesa's wrapper
        if snap:
            self._ids_before = {a.unique_id for a in self._scientists}
        super().step(endupdate)
        if snap:
            self._snaps.append(self._snapshot())
        self._flow = None

    def _snapshot(self) -> dict:
        allag = list(self._scientists)
        c_all = np.array([float(a.curiosity) for a in allag])
        W = np.array([max(float(a.fitness_stock), 0.0) for a in allag])
        w_rel = W / W.mean() if W.mean() > 0 else np.ones_like(W)
        on, nxt, occ = _crowding([tuple(a.pos) for a in allag], self.size)
        old = [i for i, a in enumerate(allag) if a.unique_id in self._ids_before
               and self._flow is not None and a.unique_id in self._flow]
        idx = np.array(old, dtype=int)
        c = c_all[idx]
        tv = np.array([self._flow[allag[i].unique_id][0] for i in old])
        tV = np.array([self._flow[allag[i].unique_id][1] for i in old])
        r = np.array([self._flow[allag[i].unique_id][2] for i in old])
        if self.f_lot >= 1.0:
            ew = float(c_all.mean())
        else:
            ws = W if W.sum() > 0 else np.ones_like(W)
            ew = float((ws * c_all).sum() / ws.sum())
        return {
            "t": int(self.steps), "n": len(allag),
            "c_mean": _r(c_all.mean()), "c_var": _r(c_all.var(), 6),
            "share_le02": _r((c_all <= 0.2).mean()),
            "pile": _r(on.mean()), "near_pile": _r(nxt.mean()), "occupied": occ,
            "s_exp": _r(ew - c_all.mean(), 6),
            "corr_c_w": _r(_corr(c_all, W)), "corr_c_tv": _r(_corr(c, tv)),
            "corr_c_tV": _r(_corr(c, tV)), "corr_c_r": _r(_corr(c, r)),
            "v_bar_raw": _r(getattr(self, "_v_bar_raw", np.nan), 8),
            "stock": _r(float(np.sum(self.grid.properties["knowledge"].data)), 6),
            "bands": _bands(c, {"w_rel": w_rel[idx], "tv": tv, "tV": tV, "r": r,
                                "on": on[idx], "near": nxt[idx]}),
        }


def _m1_task(spec: dict) -> dict:
    kw: dict[str, Any] = dict(landscape=spec["landscape"], horizon=H, seed=spec["seed"],
                              refill=spec["refill"], save_series=True, series_stride=SNAP,
                              meta={k: spec[k] for k in ("part", "arm", "range", "rule")})
    if spec["rule"] == "lot":
        kw["f_lot"] = 1.0
    if spec["part"] == "B":
        kw["fitness_gamma"] = 1.0
    return m1_task(**kw)


def run_m1(spec: dict) -> dict:
    lo, hi = RANGES[spec["range"]]
    _M1Trap.founder_fn = RangeUniform(lo, hi)
    rr.ADR0007Model = _M1Trap
    try:
        row = rr._run_one(_m1_task(spec))
    finally:
        rr.ADR0007Model = ADR0007Model
        _M1Trap.founder_fn = None
    m = _M1Trap.last
    return {
        "key": spec["key"], **{k: spec[k] for k in ("part", "arm", "range", "rule", "landscape", "refill", "seed")},
        "founder_c_mean": _r(np.mean(m.founder_c)),
        "harvest_success": _r(row["harvest_success"]), "c_fin": _r(row["c_fin"]),
        "ts_mean_c": [_r(x) for x in row["_ts_mean_c"]],
        "max_stock_err": row["max_stock_err"], "flow_err": m._flow_err,
        "births": _births_by_generation(m._births), "snaps": m._snaps,
    }


# --------------------------------------------------------------- C
class _SelTrap(SelectionModel):
    """SelectionModel plus recording; dynamics untouched (no RNG drawn here)."""

    last: "_SelTrap | None" = None

    def __init__(self, **kw):
        self._snaps: list[dict] = []
        self._ids_before: set[int] = set()
        self._stock_before: dict[int, float] = {}
        super().__init__(**kw)
        self.founder_c = [float(a.curiosity) for a in self._scientists]
        _SelTrap.last = self

    def step(self, endupdate=True):
        snap = self.steps % SNAP == 0
        if snap:
            self._ids_before = {a.unique_id for a in self._scientists}
            self._stock_before = {a.unique_id: float(getattr(a, self.fitness_prestige_stock))
                                  for a in self._scientists}
        super().step(endupdate=endupdate)
        if snap:
            self._snaps.append(self._snapshot())

    def _snapshot(self) -> dict:
        allag = list(self._scientists)
        c_all = np.array([float(a.curiosity) for a in allag])
        w = np.asarray(self._supervisor_weights(allag), dtype=float)
        w_rel = w / w.mean() if w.mean() > 0 else np.ones_like(w)
        on, nxt, occ = _crowding([tuple(a.pos) for a in allag], self.size)
        idx = np.array([i for i, a in enumerate(allag) if a.unique_id in self._ids_before], dtype=int)
        c = c_all[idx]
        credit = np.array([float(getattr(allag[i], self.fitness_prestige_stock))
                           - self._stock_before[allag[i].unique_id] for i in idx])
        r_rel = credit / credit.mean() if credit.mean() > 0 else np.zeros_like(credit)
        vis = np.array([max(float(allag[i].visibility), 0.0) for i in idx])
        tV = vis / vis.mean() if vis.mean() > 0 else np.ones_like(vis)
        ew = float((w * c_all).sum() / w.sum()) if w.sum() > 0 else float(c_all.mean())
        return {
            "t": int(self.steps), "n": len(allag),
            "c_mean": _r(c_all.mean()), "c_var": _r(c_all.var(), 6),
            "share_le02": _r((c_all <= 0.2).mean()),
            "pile": _r(on.mean()), "near_pile": _r(nxt.mean()), "occupied": occ,
            "s_exp": _r(ew - c_all.mean(), 6),
            "corr_c_w": _r(_corr(c_all, w)), "corr_c_tV": _r(_corr(c, tV)),
            "corr_c_r": _r(_corr(c, r_rel)),
            "stock": _r(float(np.sum(self.grid.properties["knowledge"].data)), 6),
            "bands": _bands(c, {"w_rel": w_rel[idx], "tV": tV, "r": r_rel,
                                "on": on[idx], "near": nxt[idx]}),
        }


def run_sel(spec: dict) -> dict:
    lo, hi = RANGES[spec["range"]]
    cell = dict(cell=f"{spec['refill']}_n50_{spec['landscape']}", refill=spec["refill"],
                n_agents=50, landscape=spec["landscape"], mutation_sd=0.1)
    p = RS.params_for(cell, spec["seed"], steps=H)
    p["agent_generation_function"] = RangeUniform(lo, hi)
    p["record_every"] = SNAP
    m = _SelTrap(**p)
    for _ in range(H):
        m.step(True)
    births = [(b[0], b[1], b[2], np.nan, np.nan, b[3]) for b in m.births]
    return {
        "key": spec["key"], **{k: spec[k] for k in ("part", "arm", "range", "rule", "landscape", "refill", "seed")},
        "founder_c_mean": _r(np.mean(m.founder_c)),
        "harvest_success": _r(float(m.cumulative_harvest_flow)),
        "c_fin": _r(np.mean([a.curiosity for a in m._scientists])),
        "ts_mean_c": [_r(row["mean_c"]) for row in m.trajectory],
        "births": _births_by_generation(births), "snaps": m._snaps,
    }


# --------------------------------------------------------------- tasks
def specs() -> list[dict]:
    out = []
    for ls in LANDSCAPES:
        for refill in REFILLS:
            for rng_name in RANGES:
                for rule in ("sel", "lot"):
                    for seed in range(20):
                        out.append(dict(part="A", arm=f"m1_{rule}", range=rng_name, rule=rule,
                                        landscape=ls, refill=refill, seed=seed))
    for refill in REFILLS:
        for rng_name in ("low", "full"):
            for seed in range(20):
                out.append(dict(part="B", arm="m1_gamma1", range=rng_name, rule="sel",
                                landscape="mgstd5", refill=refill, seed=seed))
            for seed in range(15):
                out.append(dict(part="C", arm="evo_pvis_current", range=rng_name, rule="sel",
                                landscape="mgstd5", refill=refill, seed=seed))
    for s in out:
        s["key"] = f"{s['arm']}|{s['range']}|{s['landscape']}|{s['refill']}|{s['seed']}"
    return out


def _work(spec: dict) -> dict:
    try:
        return run_sel(spec) if spec["part"] == "C" else run_m1(spec)
    except Exception:  # noqa: BLE001
        return {"key": spec["key"], "part": spec["part"], "error": traceback.format_exc()}


def _init_worker() -> None:
    os.nice(19)


def _done_keys() -> set[str]:
    keys = set()
    for part in ("A", "B", "C"):
        f = OUT / f"{part}.jsonl"
        if f.exists():
            for line in f.read_text().splitlines():
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "error" not in d:
                    keys.add(d["key"])
    return keys


# --------------------------------------------------------------- probe
def probe() -> None:
    res: dict[str, Any] = {}
    check_worker_pins()
    res["G1_worker_pins"] = "PASS"

    # G2: the full-range M1 run reproduces the stored P2 Fig. 3 peer-view run.
    base = dict(part="A", arm="m1_sel", range="full", rule="sel", landscape="mgstd5",
                refill="off", seed=0, key="probe")
    d_full = run_m1(base)
    stored = next(s for s in json.load(open(REPO / "data/adr0009_m1_v1/p2_fig3_series.json"))
                  if s["meta"]["arm"] == "peer_default" and s["meta"]["landscape"] == "mgstd5"
                  and s["meta"]["refill"] == "off" and s["meta"]["seed"] == 0)
    diff = max(abs(a - b) for a, b in zip(d_full["ts_mean_c"], stored["ts_mean_c"]))
    res["G2_reproduces_p2_peer_default"] = {"max_abs_diff_mean_c": diff,
                                            "n": len(stored["ts_mean_c"])}
    assert diff < 1e-5, diff  # the run record rounds to 5 decimals

    # G3: founders of a sub-range are the full-range founders rescaled.
    founders = {}
    for name in ("full", "low"):
        _M1Trap.founder_fn = RangeUniform(*RANGES[name])
        m = _M1Trap(**_probe_kw(0))
        founders[name] = np.array(m.founder_c)
    _M1Trap.founder_fn = None
    err = float(np.max(np.abs(founders["low"] - 0.3 * founders["full"])))
    res["G3_founder_rescaling"] = {"max_abs_err": err}
    assert err < 1e-12, err

    # G4: recomputed reward matches the fitness-stock update (peer view).
    res["G4_reward_recompute"] = {"max_abs_err": d_full["flow_err"]}
    assert d_full["flow_err"] < 1e-9

    # G5: with fitness_gamma = 1 the fitness stock equals the engine's own
    # cumulative prestige_visibility (same peer-view flow, no decay).
    run_m1(dict(base, part="B", arm="m1_gamma1"))
    m = _M1Trap.last
    gap = max(abs(float(a.fitness_stock) - float(a.prestige_visibility)) for a in m._scientists)
    res["G5_gamma1_equals_cumulative_pvis"] = {"max_abs_diff": gap}
    assert gap < 1e-8, gap

    # G6: the evolution-engine arm runs; its full-range run against the stored
    # CONT9 run of the same seed (differs by the ADR-0006 definition change).
    t0 = time.time()
    d_c = run_sel(dict(base, part="C", arm="evo_pvis_current"))
    old = json.load(open(REPO / "data/refill_screen_v1/runs/off_n50_mgstd5/seed_00.json"))
    res["G6_evolution_engine"] = {
        "wall_s": round(time.time() - t0, 1),
        "mean_c_step800_current": d_c["ts_mean_c"][-1],
        "mean_c_step800_stored_cont9": _r(old["traj"]["mean_c"][-1]),
        "mean_c_step10_current": d_c["ts_mean_c"][0],
        "mean_c_step10_stored_cont9": _r(old["traj"]["mean_c"][0]),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def _probe_kw(seed: int) -> dict:
    """ADR0007Model kwargs of the M1 standard, built by _run_one itself."""
    captured: dict = {}

    class _Cap(ADR0007Model):
        def __init__(self, **kw):
            captured.update(kw)
            raise _Stop

    class _Stop(Exception):
        pass

    rr.ADR0007Model = _Cap
    try:
        rr._run_one(m1_task(landscape="mgstd5", horizon=1, seed=seed, refill="off", meta={}))
    except _Stop:
        pass
    finally:
        rr.ADR0007Model = ADR0007Model
    return captured


# --------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    if args.probe:
        probe()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "driver.pid").write_text(str(os.getpid()))
    todo = [s for s in specs() if s["key"] not in _done_keys()]
    # long evolution-engine runs first, for load balance
    todo.sort(key=lambda s: s["part"] != "C")
    design = {"schema": "adr0009_trap_check_v1", "steps": H, "snapshot_every": SNAP,
              "generation_steps": GEN, "ranges": RANGES, "bands": BANDS,
              "n_runs": len(specs()), "parts": __doc__.split("Design")[1].split("Founders draw")[0]}
    (OUT / "design.json").write_text(json.dumps(design, indent=1))
    log = open(OUT / "run.log", "a")
    log.write(f"{time.strftime('%F %T')} start: {len(todo)} runs to do\n")
    log.flush()
    t0 = time.time()
    done = fails = 0
    files = {p: open(OUT / f"{p}.jsonl", "a") for p in ("A", "B", "C")}
    with ProcessPoolExecutor(WORKERS, initializer=_init_worker) as ex:
        futs = [ex.submit(_work, s) for s in todo]
        for f in as_completed(futs):
            d = f.result()
            files[d["part"]].write(json.dumps(d) + "\n")
            files[d["part"]].flush()
            done += 1
            fails += "error" in d
            if done % 40 == 0 or done == len(todo):
                log.write(f"{time.strftime('%F %T')} {done}/{len(todo)} ({time.time() - t0:.0f}s, {fails} failed)\n")
                log.flush()
    for fh in files.values():
        fh.close()
    log.write(f"{time.strftime('%F %T')} done: {done} runs, {fails} failed, {time.time() - t0:.0f}s\n")
    log.close()
    (OUT / "driver.pid").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
