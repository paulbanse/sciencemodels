"""Why mixed populations stopped losing curiosity: the old code against the new.

Paul, 2026-12-18: the CONT9 refill screen (``data/refill_screen_v1``, run on
2026-12-14 at commit ``2613027``) shows curiosity going down for founders in
U(0, 1) under every refill mode; under the current code (CONT11, the ADR-0009
M1 standard) it no longer does.  "Run few simulations with the previous code
and the new one and mention the difference that would explain what made the
curiosity stop going down."

Between ``2613027`` and ``HEAD`` the only change that touches the screen's
selection rule (supervisor drawn in proportion to the cumulative
``prestige_visibility`` stock) is ``ADR-0006`` Module 2.3: each peer's credit
``v^c' V^(1-c')`` now takes the output ``v`` divided by the population
reference flow ``h k_bar`` instead of the raw harvest.  The other diffs of
``sciencemodels/`` and ``scripts/evolution/`` are refactors documented as
bit-identical, or rules the screen does not use.  This driver tests that.

Arms (N = 50, mutation SD 0.1, ``fixed_span``, founders U(0, 1), 800 steps =
10 generations; landscapes ``mgstd5`` and ``noisypr5``; seeds 0-9):

- ``eng_old``: the evolution engine of the screen, run from the code of
  commit ``2613027`` (``git archive`` into ``--old-tree``), settings from that
  tree's ``run_refill_screen.params_for``.  Refills ``off``, ``random_cells``,
  ``gaussian_neighbour``.
- ``eng_new``: the same engine and settings from the current code.
- ``eng_new_oldflow``: current code with ``Scientist.perceived_recognition_flow``
  put back to the pre-Module-2 formula (raw ``v``).  Must equal ``eng_old``
  bit for bit if the rescaling is the only behavioural change.
- ``m1_std``: the ADR-0009 M1 standard (``ADR0007Model`` through
  ``run_recalc_all._run_one`` with ``standard.m1_task``).  Refills ``off`` and
  ``random_cells`` (the only two that model has).
- ``m1_oldflow``: the M1 standard with the peer-view reward computed on raw
  output and raw visibility (the pre-Module-2 flow) instead of ``v/v_bar``
  and ``V/V_bar``.  Everything else of M1 (decay 0.933, the synchronous
  credit phase) is kept.

Added the same day (Paul: compare with reproduction on normalised prestige x
normalised visibility, the rule of ``evolution_v1`` and Jakob's
``vis_x_prestige``):

- ``eng_pxv``: as ``eng_new``, supervisor drawn by
  ``(P / P_bar) (V / V_bar)`` (``supervisor_rule="prestige_x_visibility"``) on
  the cumulative objective ``prestige`` stock, as ``evolution_v1`` did.
- ``m1_planner05``: the M1 standard with fixed equal weights on output and
  visibility, ``r = v~^0.5 V~^0.5`` (ADR-0007 planner view, omega = 0.5),
  instead of each peer's own curiosity.

Recorded every 10 steps, besides mean curiosity: the *output weight* of each
researcher's credit, ``sum_e c_e t_e / sum_e t_e`` with ``t_e`` the term peer
``e`` contributes (``t_e = x^c_e V^(1-c_e)``).  It is the elasticity of the
credit to the researcher's own output; one minus it is the elasticity to
visibility.  It is computed for the raw flow and for the normalised flow in
every arm, whichever the arm uses.  Also: the supervisor-draw weight, output
and visibility by curiosity band (each over its population mean), and the
expected selection differential ``E_w[c] - c_bar``.

The instrumentation reads state only and draws no random number (gate G1
checks it against the stored screen runs).

Output ``data/pvis_old_vs_new_v1/`` (gitignored): one JSON line per run in
``<arm>.jsonl``; a relaunch skips finished runs.  nice 19, 12 workers.

Usage::

    git archive 2613027 sciencemodels scripts | tar -x -C OLD_TREE
    python run_pvis_old_vs_new.py --probe [--old-tree OLD_TREE]   # gates G3, G4
    python run_pvis_old_vs_new.py --arm eng_old --old-tree OLD_TREE
    python run_pvis_old_vs_new.py --arm eng_new
    python run_pvis_old_vs_new.py --arm eng_new_oldflow
    python run_pvis_old_vs_new.py --arm m1_std
    python run_pvis_old_vs_new.py --arm m1_oldflow
    python run_pvis_old_vs_new.py --gates            # G1, G2 on the stored lines
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "pvis_old_vs_new_v1"
OLD_COMMIT = "2613027"
H = 800
SNAP = 10
GEN = 80
SEEDS = list(range(10))
LANDSCAPES = ("mgstd5", "noisypr5")
ENG_REFILLS = ("off", "random_cells", "gaussian_neighbour")
M1_REFILLS = ("off", "random_cells")
ARMS = ("eng_old", "eng_new", "eng_new_oldflow", "m1_std", "m1_oldflow",
        "eng_pxv", "m1_planner05")
BANDS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0000001)
WORKERS = 12
warnings.filterwarnings("ignore")

# Filled by _setup(): the modules of the code version this process runs.
MOD: dict[str, Any] = {}


# --------------------------------------------------------------- helpers
def _r(x: Any, nd: int = 6) -> Any:
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd)


def _output_weight(x: float, V: float, c_eval: np.ndarray) -> float:
    """sum_e c_e t_e / sum_e t_e with t_e = x^c_e V^(1-c_e); nan if undefined."""
    if len(c_eval) == 0 or not (x > 0.0) or not (V > 0.0):
        return float("nan")
    lt = c_eval * np.log(x) + (1.0 - c_eval) * np.log(V)
    t = np.exp(lt - lt.max())  # scale-free: the ratio is unchanged
    return float((c_eval * t).sum() / t.sum())


def _bands(c: np.ndarray, cols: dict[str, np.ndarray]) -> dict[str, list]:
    out: dict[str, list] = {"n": []}
    for k in cols:
        out[k] = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        m = (c >= lo) & (c < hi)
        out["n"].append(int(m.sum()))
        for k, v in cols.items():
            vv = v[m]
            vv = vv[np.isfinite(vv)]
            out[k].append(_r(vv.mean()) if len(vv) else None)
    return out


def _births_by_generation(births: list[tuple]) -> dict[str, list]:
    """births: (step, c_sup, c_mean_before, c_new)."""
    out: dict[str, list] = {"n": [], "s_real": [], "mut": []}
    b = np.array(births, dtype=float) if births else np.zeros((0, 4))
    for g in range(H // GEN):
        sub = b[(b[:, 0] > g * GEN) & (b[:, 0] <= (g + 1) * GEN)] if len(b) else b
        out["n"].append(int(len(sub)))
        out["s_real"].append(_r(np.mean(sub[:, 1] - sub[:, 2])) if len(sub) else None)
        out["mut"].append(_r(np.mean(sub[:, 3] - sub[:, 1])) if len(sub) else None)
    return out


def _snapshot(t: int, c_all: np.ndarray, w: np.ndarray, rows: list[tuple],
              uid_index: dict[int, int], v_ref: float) -> dict:
    """rows: (uid, c, v_raw, V_raw, x_norm, V_norm, ow_raw, ow_norm) of the credited agents."""
    w = np.maximum(np.asarray(w, dtype=float), 0.0)
    w_rel = w / w.mean() if w.mean() > 0 else np.ones_like(w)
    ew = float((w * c_all).sum() / w.sum()) if w.sum() > 0 else float(c_all.mean())
    R = np.array([r[1:] for r in rows], dtype=float) if rows else np.zeros((0, 7))
    idx = np.array([uid_index.get(r[0], -1) for r in rows], dtype=int)
    keep = idx >= 0
    R, idx = R[keep], idx[keep]
    c, v, V, owr, own = R[:, 0], R[:, 1], R[:, 2], R[:, 5], R[:, 6]
    v_rel = v / v.mean() if len(v) and v.mean() > 0 else np.full_like(v, np.nan)
    V_rel = V / V.mean() if len(V) and V.mean() > 0 else np.full_like(V, np.nan)
    return {
        "t": int(t), "n": int(len(c_all)),
        "c_mean": _r(c_all.mean()), "c_var": _r(c_all.var()),
        "share_le02": _r((c_all <= 0.2).mean()),
        "s_exp": _r(ew - c_all.mean()),
        "ow_raw": _r(np.nanmean(owr)) if len(owr) else None,
        "ow_norm": _r(np.nanmean(own)) if len(own) else None,
        "v_raw_mean": _r(v.mean(), 10) if len(v) else None,
        "v_ref": _r(v_ref, 10),
        "bands": _bands(c, {"w_rel": w_rel[idx], "v_rel": v_rel, "V_rel": V_rel,
                            "ow_raw": owr, "ow_norm": own}),
    }


# --------------------------------------------------------------- set-up
def _setup(old_tree: str | None, arm: str) -> None:
    """Import the code version of the arm; patch the credit for ``*_oldflow`` arms."""
    root = Path(old_tree).resolve() if old_tree else REPO
    for p in (root / "scripts" / "evolution", root):
        sys.path.insert(0, str(p))
    import sciencemodels  # noqa: F401
    from sciencemodels.agents import Scientist
    import run_refill_screen as RS
    from evolution_model import SelectionModel

    assert Path(sciencemodels.__file__).resolve().is_relative_to(root), sciencemodels.__file__
    MOD.update(root=str(root), Scientist=Scientist, RS=RS, SelectionModel=SelectionModel)
    if arm.startswith("m1"):
        from scripts.adr0007_recalc import run_recalc_all as rr
        from scripts.adr0007_recalc.recalc_model import ADR0007Model
        from scripts.adr0009_m1.standard import check_worker_pins, departures, m1_task

        MOD.update(rr=rr, ADR0007Model=ADR0007Model, m1_task=m1_task,
                   departures=departures, check_worker_pins=check_worker_pins)
    _install_trace(Scientist, oldflow=(arm == "eng_new_oldflow"))


def _install_trace(Scientist, oldflow: bool) -> None:
    """Wrap ``increase_prestige`` (records, no RNG); optionally restore the old flow."""
    if oldflow:
        assert hasattr(Scientist, "perceived_recognition_flow"), "current code expected"

        def legacy_flow(self, value):
            # Pre-ADR-0006-Module-2 formula, verbatim (agents.py at 2613027).
            return np.mean(
                [
                    value ** (a.curiosity) * self.visibility ** (1 - a.curiosity)
                    for a in self.model._scientists
                    if a != self
                ]
            )

        Scientist.perceived_recognition_flow = legacy_flow

    orig = Scientist.increase_prestige
    if getattr(orig, "_traced", False):
        return

    def traced(self, value):
        m = self.model
        if getattr(m, "_trace_on", False) and m.steps % SNAP == 0:
            c_eval = np.array([float(a.curiosity) for a in m._scientists if a is not self])
            v = float(value)
            V = float(self.visibility)
            v_ref = float(m.harvest * m.avg_current_agent_knowledge)
            x_norm = v / v_ref if v_ref > 0 else float("nan")
            m._trace.append((self.unique_id, float(self.curiosity), v, V, x_norm, V,
                             _output_weight(v, V, c_eval), _output_weight(x_norm, V, c_eval)))
            m._v_ref = v_ref
        return orig(self, value)

    traced._traced = True
    Scientist.increase_prestige = traced


# --------------------------------------------------------------- engine arms
def _eng_class():
    SelectionModel = MOD["SelectionModel"]

    class EngTrace(SelectionModel):
        def __init__(self, **kw):
            self._trace_on = False
            self._trace: list[tuple] = []
            self._snaps: list[dict] = []
            self._v_ref = float("nan")
            super().__init__(**kw)
            # ADR-0010 (2026-12-18): "new" here is the ADR-0006 per-agent
            # credit this script traces; since ADR-0010 the core reaches it
            # only under credit_inputs="adr0006" (absent in the old tree).
            if hasattr(self, "credit_inputs"):
                self.credit_inputs = "adr0006"
            self._trace_on = True

        def step(self, endupdate=True):
            snap = self.steps % SNAP == 0  # steps already advanced by mesa's wrapper
            self._trace = []
            super().step(endupdate=endupdate)
            if snap:
                allag = list(self._scientists)
                c_all = np.array([float(a.curiosity) for a in allag])
                w = self._supervisor_weights(allag)
                uid_index = {a.unique_id: i for i, a in enumerate(allag)}
                self._snaps.append(_snapshot(self.steps, c_all, w, self._trace,
                                             uid_index, self._v_ref))
            self._trace = []

    return EngTrace


def run_eng(spec: dict) -> dict:
    RS = MOD["RS"]
    cell = dict(cell=f"{spec['refill']}_n50_{spec['landscape']}", refill=spec["refill"],
                n_agents=50, landscape=spec["landscape"], mutation_sd=0.1)
    p = RS.params_for(cell, spec["seed"], steps=H)
    if spec["arm"] == "eng_pxv":
        p.update(supervisor_rule="prestige_x_visibility", fitness_prestige_stock="prestige")
    m = _eng_class()(**p)
    for _ in range(H):
        m.step(True)
    births = [(b[0], b[1], b[2], b[3]) for b in m.births]
    return {
        **spec, "code": MOD["root"],
        "c_fin": _r(np.mean([a.curiosity for a in m._scientists])),
        "harvest_flow": _r(float(m.cumulative_harvest_flow)),
        "ts_mean_c": [row["mean_c"] for row in m.trajectory],
        "final_curiosity": [float(a.curiosity) for a in m._scientists],
        "births": _births_by_generation(births), "snaps": m._snaps,
    }


# --------------------------------------------------------------- M1 arms
def _m1_class():
    ADR0007Model = MOD["ADR0007Model"]

    class M1Trace(ADR0007Model):
        """ADR0007Model with a re-implemented phase 2 (peer view, structural credit).

        ``oldflow=False`` reproduces the parent bit for bit (gate G3);
        ``oldflow=True`` feeds raw output and raw visibility into the peer
        terms, as the pre-Module-2 ``prestige_visibility`` did.
        """

        oldflow = False

        def __init__(self, **kw):
            self._snaps: list[dict] = []
            self._births: list[tuple] = []
            self._pending: tuple | None = None
            super().__init__(**kw)
            assert self.credit_sharing == "structural"

        def _phase2_pool_and_credit_perceived(self) -> None:
            if self.evaluator_mode != "peer":
                return self._phase2_parent_and_snapshot()
            agents = list(self._scientists)
            if not agents:
                return
            credits = np.array([float(a._step_credit) for a in agents], dtype=np.float64)
            vis_vals = np.array([max(float(a.visibility), 0.0) for a in agents], dtype=np.float64)
            v_bar = float(credits.mean())
            V_bar = float(vis_vals.mean())
            self._last_v_bar = np.float64(v_bar)
            self._last_V_bar = np.float64(V_bar)
            tilde_v = credits / v_bar if v_bar > 0.0 else np.zeros_like(credits)
            tilde_V = vis_vals / V_bar if V_bar > 0.0 else np.ones_like(vis_vals)
            self._last_tilde_v_mean = np.float64(tilde_v.mean())
            self._last_tilde_V_mean = np.float64(tilde_V.mean())
            x, X = (credits, vis_vals) if self.oldflow else (tilde_v, tilde_V)
            curiosities = np.array([float(a.curiosity) for a in agents], dtype=np.float64)
            n = len(agents)
            gamma_van = float(self.vanishing_factor_for_prestige)
            gamma_fit = self.fitness_gamma
            if n > 1:
                peer_mat = (x[:, None] ** curiosities[None, :]) * (
                    X[:, None] ** (1.0 - curiosities[None, :])
                )
                r_peers = (peer_mat.sum(axis=1) - np.diag(peer_mat)) / (n - 1)
            else:
                r_peers = np.zeros(n, dtype=np.float64)
            for idx, a in enumerate(agents):
                r_peer = np.float64(r_peers[idx])
                a.prestige_visibility += r_peer
                if gamma_van != 1.0:
                    a.prestige_visibility_vanishing = (
                        a.prestige_visibility_vanishing * gamma_van + r_peer
                    )
                else:
                    a.prestige_visibility_vanishing += r_peer
                r_fit = np.float64(r_peers[idx])
                if gamma_fit == 0.0:
                    a.fitness_stock = r_fit
                elif gamma_fit != 1.0:
                    a.fitness_stock = a.fitness_stock * gamma_fit + r_fit
                else:
                    a.fitness_stock += r_fit
            if self.steps % SNAP == 0:
                rows = []
                for i, a in enumerate(agents):
                    ce = np.delete(curiosities, i)
                    rows.append((a.unique_id, curiosities[i], credits[i], vis_vals[i],
                                 tilde_v[i], tilde_V[i],
                                 _output_weight(credits[i], vis_vals[i], ce),
                                 _output_weight(tilde_v[i], tilde_V[i], ce)))
                uid_index = {a.unique_id: i for i, a in enumerate(agents)}
                w = np.array([max(float(a.fitness_stock), 0.0) for a in agents])
                self._snaps.append(_snapshot(self.steps, curiosities, w, rows,
                                             uid_index, v_bar))

        def _phase2_parent_and_snapshot(self) -> None:
            """Planner view: the parent's own phase 2, then the snapshot."""
            super()._phase2_pool_and_credit_perceived()
            if self.steps % SNAP:
                return
            agents = list(self._scientists)
            cs = np.array([float(a.curiosity) for a in agents])
            vb, Vb = float(self._last_v_bar), float(self._last_V_bar)
            rows = []
            for i, a in enumerate(agents):
                v = float(a._step_credit)
                V = max(float(a.visibility), 0.0)
                tv = v / vb if vb > 0 else 0.0
                tV = V / Vb if Vb > 0 else 1.0
                ce = np.delete(cs, i)
                rows.append((a.unique_id, cs[i], v, V, tv, tV,
                             _output_weight(v, V, ce), _output_weight(tv, tV, ce)))
            uid_index = {a.unique_id: i for i, a in enumerate(agents)}
            w = np.array([max(float(a.fitness_stock), 0.0) for a in agents])
            self._snaps.append(_snapshot(self.steps, cs, w, rows, uid_index, vb))

        def _draw_supervisor(self):
            c = np.array([float(a.curiosity) for a in self._scientists])
            sup = super()._draw_supervisor()
            self._pending = (int(self.steps), float(sup.curiosity), float(c.mean()))
            return sup

        def _spawn_newcomer_from_supervisor(self, supervisor):
            a = super()._spawn_newcomer_from_supervisor(supervisor)
            if self._pending is not None:
                self._births.append(self._pending + (float(a.curiosity),))
                self._pending = None
            return a

    return M1Trace


def _m1_spec_task(spec: dict) -> dict:
    extra = (dict(evaluator_mode="planner", fitness_omega=0.5)
             if spec["arm"] == "m1_planner05" else {})
    if "n" in spec:  # population size; m1_task rescales the entry rate g = N / tau_max
        extra["n_agents"] = int(spec["n"])
    return MOD["m1_task"](landscape=spec["landscape"], horizon=H, seed=spec["seed"],
                          refill=spec["refill"], save_series=True, series_stride=SNAP,
                          meta={"arm": spec["arm"]}, **extra)


def run_m1(spec: dict, cls=None) -> dict:
    rr = MOD["rr"]
    cls = cls or _m1_class()
    cls.oldflow = spec["arm"] == "m1_oldflow"
    holder: dict = {}

    class Keep(cls):
        def __init__(self, **kw):
            super().__init__(**kw)
            holder["m"] = self

    rr.ADR0007Model = Keep
    try:
        row = rr._run_one(_m1_spec_task(spec))
    finally:
        rr.ADR0007Model = MOD["ADR0007Model"]
    m = holder["m"]
    return {
        **spec, "code": MOD["root"],
        "c_fin": _r(row["c_fin"]), "harvest_flow": _r(float(m.cumulative_harvest_flow)),
        "harvest_success": float(row["harvest_success"]),
        "ts_mean_c": [float(x) for x in row["_ts_mean_c"]],
        "max_stock_err": row["max_stock_err"],
        "births": _births_by_generation(m._births), "snaps": m._snaps,
    }


# --------------------------------------------------------------- tasks
def specs(arm: str) -> list[dict]:
    refills = M1_REFILLS if arm.startswith("m1") else ENG_REFILLS
    out = [dict(arm=arm, landscape=ls, refill=rf, seed=s)
           for ls in LANDSCAPES for rf in refills for s in SEEDS]
    for s in out:
        s["key"] = f"{s['arm']}|{s['landscape']}|{s['refill']}|{s['seed']}"
    return out


def _work(spec: dict) -> dict:
    try:
        return run_m1(spec) if spec["arm"].startswith("m1") else run_eng(spec)
    except Exception:  # noqa: BLE001
        return {"key": spec["key"], "arm": spec["arm"], "error": traceback.format_exc()}


def _init_worker(old_tree: str | None, arm: str) -> None:
    """Each worker loads the code version of its arm (works under fork and forkserver)."""
    os.nice(19)
    if not MOD:
        _setup(old_tree, arm)


def _done_keys(arm: str) -> set[str]:
    f = OUT / f"{arm}.jsonl"
    keys: set[str] = set()
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in d:
                keys.add(d["key"])
    return keys


def run_arm(arm: str, old_tree: str | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "driver.pid").write_text(str(os.getpid()))
    todo = [s for s in specs(arm) if s["key"] not in _done_keys(arm)]
    log = open(OUT / "run.log", "a")
    log.write(f"{time.strftime('%F %T')} {arm}: {len(todo)} runs to do, code {MOD['root']}\n")
    log.flush()
    t0 = time.time()
    done = fails = 0
    with open(OUT / f"{arm}.jsonl", "a") as fh, \
            ProcessPoolExecutor(WORKERS, initializer=_init_worker,
                                initargs=(old_tree, arm)) as ex:
        futs = [ex.submit(_work, s) for s in todo]
        for f in as_completed(futs):
            d = f.result()
            fh.write(json.dumps(d) + "\n")
            fh.flush()
            done += 1
            fails += "error" in d
            if "error" in d:
                log.write(d["error"] + "\n")
    log.write(f"{time.strftime('%F %T')} {arm}: done {done}, failed {fails}, "
              f"{time.time() - t0:.0f}s\n")
    log.close()
    (OUT / "driver.pid").unlink(missing_ok=True)


# --------------------------------------------------------------- gates
def probe() -> None:
    """G3: the re-implemented M1 phase 2 equals the parent; G4: M1 arm is the standard."""
    res: dict[str, Any] = {}
    MOD["check_worker_pins"]()
    task = _m1_spec_task(dict(arm="m1_std", landscape="mgstd5", refill="off", seed=0))
    # The refill is an arm of this experiment (off is a declared departure).
    res["G4_m1_departures_from_standard"] = {k: list(v) for k, v in MOD["departures"](task).items()}
    assert set(res["G4_m1_departures_from_standard"]) <= {"refill"}
    rr = MOD["rr"]
    for refill in M1_REFILLS:
        t = _m1_spec_task(dict(arm="m1_std", landscape="mgstd5", refill=refill, seed=0))
        base = rr._run_one(t)
        mine = run_m1(dict(arm="m1_std", landscape="mgstd5", refill=refill, seed=0, key="probe"))
        diff = max(abs(a - b) for a, b in zip(base["_ts_mean_c"], mine["ts_mean_c"]))
        same_h = base["harvest_success"] == mine["harvest_success"]
        res[f"G3_m1_reimplementation_equals_parent_{refill}"] = {
            "max_abs_diff_mean_c": diff, "n": len(mine["ts_mean_c"]),
            "harvest_success_identical": bool(same_h)}
        assert diff == 0.0 and same_h, (diff, same_h)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def gates() -> None:
    """G1: eng_old equals the stored screen runs; G2: eng_new_oldflow equals eng_old."""
    def load(arm):
        return {(d["landscape"], d["refill"], d["seed"]): d
                for d in map(json.loads, (OUT / f"{arm}.jsonl").read_text().splitlines())
                if "error" not in d}

    old, oldflow = load("eng_old"), load("eng_new_oldflow")
    g1 = {"runs": 0, "identical": 0}
    for (ls, rf, s), d in old.items():
        st = json.load(open(REPO / f"data/refill_screen_v1/runs/{rf}_n50_{ls}/seed_{s:02d}.json"))
        g1["runs"] += 1
        g1["identical"] += int(st["traj"]["mean_c"] == d["ts_mean_c"]
                               and st["final_curiosity"] == d["final_curiosity"])
    g2 = {"runs": 0, "identical": 0}
    for k, d in oldflow.items():
        g2["runs"] += 1
        g2["identical"] += int(k in old and old[k]["ts_mean_c"] == d["ts_mean_c"]
                               and old[k]["final_curiosity"] == d["final_curiosity"])
    res = {"G1_eng_old_equals_stored_refill_screen_v1": g1,
           "G2_new_code_with_old_flow_equals_old_code": g2}
    p = OUT / "probe.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev.update(res)
    p.write_text(json.dumps(prev, indent=1))
    print(json.dumps(res, indent=1))


# --------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--old-tree", default=None)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--gates", action="store_true")
    a = ap.parse_args()
    if a.gates:
        gates()
        return
    if a.probe:
        _setup(None, "m1_std")
        probe()
        return
    if a.arm == "eng_old" and not a.old_tree:
        ap.error(f"--arm eng_old needs --old-tree (git archive {OLD_COMMIT})")
    if a.arm != "eng_old" and a.old_tree:
        ap.error("--old-tree is for --arm eng_old only")
    _setup(a.old_tree, a.arm)
    run_arm(a.arm, a.old_tree)


if __name__ == "__main__":
    main()
