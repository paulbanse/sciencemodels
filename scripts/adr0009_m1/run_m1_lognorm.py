"""Log-normalised credit inputs under the M1 standard.  (Paul, 2026-12-18.)

"Let's stay at N = 50, could you have a look at what would it look if we log
normalize prestige and visibility to avoid this difference in range?"

Under the ADR-0009 M1 standard each peer ``e`` credits researcher ``a`` with
``x_a^c_e X_a^(1-c_e)``, where ``x = v / v_bar`` (step output over the cohort
mean) and ``X = V / V_bar`` (visibility over the cohort mean).  Across the
cohort ``ln x`` has an SD of about 0.34 and ``ln X`` of about 0.21-0.24
(``data/pvis_old_vs_new_v1/credit_ranges/spread_summary.json``): a step of
judge curiosity moves weight onto a wider input, so even a judge with c = 0.5
ranks mostly by output.

Arms (N = 50, every other setting at the standard; ``mgstd5`` and
``noisypr5``; refill ``off`` and ``random_cells``; seeds 0-9; 800 steps = 10
generations):

- ``m1_lvl``: the standard itself, through a re-implemented credit phase.
  Gate: equals the ``m1_std`` arm of ``data/pvis_old_vs_new_v1`` run for run.
- ``m1_logz_eq``: each input standardised in logs across the cohort at every
  step, ``z = (ln y - mean ln y) / sd ln y``, then put back on a common scale
  ``s = sqrt((sd_ln_v^2 + sd_ln_V^2) / 2)`` of that step:
  ``x = exp(s z_v)``, ``X = exp(s z_V)``.  The two inputs then have the same
  log-SD and the total log-variance of the step is kept, so the selection
  strength stays close to the standard's; only the balance changes.
- ``m1_logz1``: pure log z-scores, ``x = exp(z_v)``, ``X = exp(z_V)``
  (log-SD 1 for both; about three times the standard's spread, so stronger
  selection as well as a new balance).

In both log arms the inputs have geometric mean 1 instead of arithmetic mean 1
(centring in logs).  A zero output stays zero (``0^c = 0`` for any judge with
c > 0, as in the standard) and the log statistics are taken over the positive
outputs; zero outputs are counted per run.  Visibility is positive by
construction.

Recorded every 10 steps, besides ``run_pvis_old_vs_new``'s snapshot: the
log-SD of each input as fed to the credit (``sd_lx``, ``sd_lX``), their slopes
on curiosity (``b_x``, ``b_X``), the scale ``s`` and the neutral judge
curiosity ``c* = -b_X / (b_x - b_X)`` (a judge below ``c*`` ranks the
incurious first).

Output ``data/m1_lognorm_v1/`` (gitignored): one JSON line per run in
``runs.jsonl``; a relaunch skips finished runs.  nice 19, 12 workers.

Usage: ``--probe`` (gate: ``m1_lvl`` equals the parent model, seed 0), then
no argument.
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

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_pvis_old_vs_new as B  # noqa: E402

OUT = B.REPO / "data" / "m1_lognorm_v1"
ARMS = ("m1_logz1", "m1_logz_eq", "m1_lvl")
_CLS: dict = {}


def _slope(c: np.ndarray, y: np.ndarray) -> float:
    if len(c) < 3 or c.std() < 1e-9:
        return float("nan")
    return float(np.polyfit(c, y, 1)[0])


def _log_z(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Positive mask, z-scores of ln y over the positive entries (0 elsewhere), SD of ln y."""
    pos = y > 0.0
    z = np.zeros_like(y)
    if pos.sum() < 2:
        return pos, z, 0.0
    ly = np.log(y[pos])
    sd = float(ly.std())
    if sd > 0.0:
        z[pos] = (ly - ly.mean()) / sd
    return pos, z, sd


def lognorm_class():
    if "cls" in _CLS:
        return _CLS["cls"]
    M1Trace = B._m1_class()

    class M1LogNorm(M1Trace):
        mode = "lvl"

        def __init__(self, **kw):
            self._n_zero_v = 0
            super().__init__(**kw)
            assert self.evaluator_mode == "peer"

        def _inputs(self, credits, vis_vals, tilde_v, tilde_V):
            if self.mode == "lvl":
                return tilde_v, tilde_V, float("nan")
            pos_v, z_v, sd_v = _log_z(credits)
            pos_V, z_V, sd_V = _log_z(vis_vals)
            self._n_zero_v += int((~pos_v).sum())
            s = 1.0 if self.mode == "logz1" else float(np.sqrt((sd_v ** 2 + sd_V ** 2) / 2.0))
            x = np.where(pos_v, np.exp(s * z_v), 0.0)
            X = np.where(pos_V, np.exp(s * z_V), 0.0)
            return x, X, s

        def _phase2_pool_and_credit_perceived(self) -> None:
            # As run_pvis_old_vs_new.M1Trace (peer view, structural credit),
            # with the inputs of the peer terms chosen by ``mode``.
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
            x, X, s = self._inputs(credits, vis_vals, tilde_v, tilde_V)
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
            if self.steps % B.SNAP == 0:
                rows = []
                for i, a in enumerate(agents):
                    ce = np.delete(curiosities, i)
                    # "norm" columns: the inputs this arm feeds to the credit
                    rows.append((a.unique_id, curiosities[i], credits[i], vis_vals[i],
                                 x[i], X[i],
                                 B._output_weight(credits[i], vis_vals[i], ce),
                                 B._output_weight(x[i], X[i], ce)))
                uid_index = {a.unique_id: i for i, a in enumerate(agents)}
                w = np.array([max(float(a.fitness_stock), 0.0) for a in agents])
                snap = B._snapshot(self.steps, curiosities, w, rows, uid_index, v_bar)
                ok = (x > 0) & (X > 0)
                lx, lX, c = np.log(x[ok]), np.log(X[ok]), curiosities[ok]
                b_x, b_X = _slope(c, lx), _slope(c, lX)
                den = b_x - b_X
                snap.update(
                    sd_lx=B._r(lx.std()), sd_lX=B._r(lX.std()),
                    corr_lx_lX=B._r(np.corrcoef(lx, lX)[0, 1]) if len(lx) > 2 else None,
                    b_x=B._r(b_x), b_X=B._r(b_X), s=B._r(s),
                    c_neutral=B._r(-b_X / den) if np.isfinite(den) and den != 0 else None,
                )
                self._snaps.append(snap)

    _CLS["cls"] = M1LogNorm
    return M1LogNorm


def specs() -> list[dict]:
    out = [dict(arm=arm, landscape=ls, refill=rf, seed=s)
           for arm in ARMS for ls in B.LANDSCAPES for rf in B.M1_REFILLS for s in B.SEEDS]
    for s in out:
        s["key"] = f"{s['arm']}|{s['landscape']}|{s['refill']}|{s['seed']}"
    return out


def work(spec: dict) -> dict:
    try:
        t0 = time.time()
        cls = lognorm_class()
        cls.mode = spec["arm"][3:]
        holder: dict = {}

        class Keep(cls):
            def __init__(self, **kw):
                super().__init__(**kw)
                holder["m"] = self

        d = B.run_m1(spec, cls=Keep)
        d["n_zero_v"] = int(holder["m"]._n_zero_v) if "m" in holder else None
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


def probe() -> None:
    """Gate: ``m1_lvl`` reproduces the parent ADR0007Model (seed 0, both refills)."""
    init()
    rr = B.MOD["rr"]
    res = {}
    for rf in B.M1_REFILLS:
        spec = dict(arm="m1_lvl", landscape="mgstd5", refill=rf, seed=0, key="probe")
        base = rr._run_one(B._m1_spec_task(spec))
        mine = work(spec)
        assert "error" not in mine, mine["error"]
        diff = max(abs(a - b) for a, b in zip(base["_ts_mean_c"], mine["ts_mean_c"]))
        res[rf] = {"max_abs_diff_mean_c": diff,
                   "harvest_success_identical": base["harvest_success"] == mine["harvest_success"]}
        assert diff == 0.0 and res[rf]["harvest_success_identical"], res
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.json").write_text(json.dumps({"lvl_equals_parent": res}, indent=1))
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    if a.probe:
        probe()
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
