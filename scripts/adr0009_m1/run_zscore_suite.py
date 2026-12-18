"""CONT11's figure suite under a z-scored credit (pure log z-scores), refill ``random_cells`` only.

Paul, 2026-12-18: "can you recompute the draft and the figures using a
z-scored normalization?"  Rulings of the same day: CONT11's key figures; pure
z-scores (log-SD 1); no runs without refill.  Written as a variant (CONT12);
adopted the same day as ``ADR-0010`` (provisional, Jakob to recheck), so
``ZModel`` with ``standard.CREDIT_NORM`` is now the engine for new M1 and M2
runs.  ``sciencemodels/`` is unchanged (the core port is pending).

The variant.  In the standard (``ADR0007Model``, ``P-0014``) the two inputs of
every credit are the step's output and visibility over their cohort means,
``x = v / v_bar`` and ``X = V / V_bar``.  Here each is replaced by its log
z-score across the cohort at that step::

    x = exp((ln v - mean ln v) / sd ln v),   X = exp((ln V - mean ln V) / sd ln V)

(geometric mean 1, log-SD 1 for both).  Everything that reads the two inputs
takes the new ones:

- the peer view ``r = mean_e x^c_e X^(1-c_e)`` (the ``M1`` standard's fitness,
  and the perceived stocks ``prestige_visibility[_vanishing]`` in every tier);
- the planner view ``r = x^(1-omega) X^omega`` (Paper 2 omega arms);
- ``M2``'s dyadic score, through the perceived stock it reads.

A zero output stays zero (``0^c = 0`` for c > 0, as in the standard) and the
log statistics are taken over the positive entries; zeros are counted per run
(``n_zero_v``, ``n_zero_V``).  ``M0``'s dynamics never read the perceived
credit, so its runs must equal ``CONT11``'s except
``c_pvis_van_tm`` (gate in ``plot_zscore_figures.py``).

Tasks: ``run_m1_suite.build_batches()`` (``CONT11``), the ``random_cells``
half, unchanged otherwise; ``meta["credit_norm"] = "logz1"``.  Output
``data/adr0009_zscore_v1/`` (gitignored), one CSV (+ series JSON) per batch,
checkpointed per run in ``<batch>.partial.jsonl``.  nice 19, 12 workers.

Usage: ``--probe`` (gates), then no argument (all batches) or ``--only``.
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

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.adr0007_recalc import run_recalc_all as rr  # noqa: E402
from scripts.adr0007_recalc.recalc_model import ADR0007Model  # noqa: E402
from scripts.adr0009_m1.run_m1_suite import build_batches  # noqa: E402
from scripts.adr0009_m1.standard import CREDIT_NORM, check_worker_pins, m0_task, m1_task, m2_task  # noqa: E402

OUT_DIR = REPO / "data" / "adr0009_zscore_v1"
REFILL = "random_cells"
NORM = CREDIT_NORM  # "logz1", ADR-0010
WORKERS = 12


def _log_z(y: np.ndarray) -> tuple[np.ndarray, int]:
    """exp of the log z-score over the positive entries; zeros stay 0. Returns (values, n_zero)."""
    pos = y > 0.0
    out = np.zeros_like(y)
    n_pos = int(pos.sum())
    if n_pos == 0:
        return out, int(len(y))
    ly = np.log(y[pos])
    sd = float(ly.std())
    z = (ly - ly.mean()) / sd if sd > 0.0 else np.zeros_like(ly)
    out[pos] = np.exp(z)
    return out, int(len(y) - n_pos)


class ZModel(ADR0007Model):
    """``ADR0007Model`` whose credit inputs are log z-scores (``credit_norm = "logz1"``).

    ``credit_norm = "lvl"`` keeps the standard's ``v / v_bar``, ``V / V_bar``
    and must reproduce the parent bit for bit (gate in ``probe``).  The method
    below is the parent's ``_phase2_pool_and_credit_perceived`` verbatim except
    for the marked block.
    """

    credit_norm = NORM

    def __init__(self, **kw):
        self._n_zero_v = 0
        self._n_zero_V = 0
        super().__init__(**kw)

    def _phase2_pool_and_credit_perceived(self) -> None:
        agents = list(self._scientists)
        if not agents:
            return

        if self.credit_sharing == "equal_split" and self.dyadic_mode != "off":
            by_tile: dict[tuple[int, int], list] = {}
            for a in agents:
                if a._pending_tile is None:
                    continue
                by_tile.setdefault(a._pending_tile, []).append(a)
            for group in by_tile.values():
                linked = [
                    a
                    for a in group
                    if any(
                        frozenset((a.unique_id, b.unique_id)) in self.links
                        for b in group
                        if b is not a
                    )
                ]
                if len(linked) >= 2:
                    pool = np.float64(
                        sum(a._pending_prestige for a in linked) / len(linked)
                    )
                    for a in linked:
                        a._step_credit = pool
                        self._credit_objective_stocks(a, pool)
                    for a in group:
                        if a not in linked:
                            a._step_credit = a._pending_prestige
                            self._credit_objective_stocks(a, a._pending_prestige)
                else:
                    for a in group:
                        a._step_credit = a._pending_prestige
                        self._credit_objective_stocks(a, a._pending_prestige)
                for a in group:
                    a._pending_prestige = np.float64(0.0)
                    a._pending_tile = None

        credits = np.array([float(a._step_credit) for a in agents], dtype=np.float64)
        vis_vals = np.array([max(float(a.visibility), 0.0) for a in agents], dtype=np.float64)
        v_bar = float(credits.mean())
        V_bar = float(vis_vals.mean())
        self._last_v_bar = np.float64(v_bar)
        self._last_V_bar = np.float64(V_bar)

        # ---- the variant: the two credit inputs --------------------------
        if self.credit_norm == "lvl":
            tilde_v = credits / v_bar if v_bar > 0.0 else np.zeros_like(credits)
            tilde_V = vis_vals / V_bar if V_bar > 0.0 else np.ones_like(vis_vals)
        elif self.credit_norm == "logz1":
            tilde_v, nz_v = _log_z(credits)
            tilde_V, nz_V = _log_z(vis_vals)
            self._n_zero_v += nz_v
            self._n_zero_V += nz_V
        else:
            raise ValueError(f"credit_norm {self.credit_norm!r}")
        # -------------------------------------------------------------------

        self._last_tilde_v_mean = np.float64(tilde_v.mean())
        self._last_tilde_V_mean = np.float64(tilde_V.mean())

        curiosities = np.array([float(a.curiosity) for a in agents], dtype=np.float64)
        n = len(agents)
        gamma_van = float(self.vanishing_factor_for_prestige)
        gamma_fit = self.fitness_gamma
        theta_plan = 1.0 - self.fitness_omega
        omega = self.fitness_omega

        if n > 1:
            peer_mat = (tilde_v[:, None] ** curiosities[None, :]) * (
                tilde_V[:, None] ** (1.0 - curiosities[None, :])
            )
            r_peers = (peer_mat.sum(axis=1) - np.diag(peer_mat)) / (n - 1)
        else:
            r_peers = np.zeros(n, dtype=np.float64)

        if self.evaluator_mode == "peer":
            r_fits = r_peers
        elif omega == 0.0:
            r_fits = tilde_v
        elif omega == 1.0:
            r_fits = tilde_V
        else:
            r_fits = (tilde_v ** theta_plan) * (tilde_V ** omega)

        for idx, a in enumerate(agents):
            r_peer = np.float64(r_peers[idx])
            a.prestige_visibility += r_peer
            if gamma_van != 1.0:
                a.prestige_visibility_vanishing = (
                    a.prestige_visibility_vanishing * gamma_van + r_peer
                )
            else:
                a.prestige_visibility_vanishing += r_peer

            r_fit = np.float64(r_fits[idx])
            if gamma_fit == 0.0:
                a.fitness_stock = r_fit
            elif gamma_fit != 1.0:
                a.fitness_stock = a.fitness_stock * gamma_fit + r_fit
            else:
                a.fitness_stock += r_fit


def run_task(task: dict[str, Any], norm: str = NORM) -> dict[str, Any]:
    """``rr._run_one`` with ``ZModel`` (credit ``norm``); adds the zero counts to the row."""
    holder: dict[str, Any] = {}

    class Keep(ZModel):
        credit_norm = norm

        def __init__(self, **kw):
            super().__init__(**kw)
            holder["m"] = self

    saved = rr.ADR0007Model
    rr.ADR0007Model = Keep
    try:
        row = rr._run_one(task)
    finally:
        rr.ADR0007Model = saved
    row["n_zero_v"] = int(holder["m"]._n_zero_v)
    row["n_zero_V"] = int(holder["m"]._n_zero_V)
    return row


def _init() -> None:
    os.nice(19)


def _run_indexed(idx: int, task: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    return idx, run_task(task)


def zscore_batches() -> list[tuple[str, list[dict[str, Any]]]]:
    out = []
    for name, tasks in build_batches():
        keep = [t for t in tasks if t["refill"] == REFILL]
        for t in keep:
            t["meta"] = {**t["meta"], "credit_norm": NORM}
        out.append((name, keep))
    return out


def _run_batch_checkpointed(name: str, tasks: list[dict[str, Any]], out_dir: Path) -> None:
    csv_path = out_dir / f"{name}.csv"
    if csv_path.exists():
        print(f"[{name}] complete on disk, skipped", flush=True)
        return
    part = out_dir / f"{name}.partial.jsonl"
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
    rr._save_table(out_dir, name, rows)
    part.unlink()
    nz = sum(int(r.get("n_zero_v", 0)) + int(r.get("n_zero_V", 0)) for r in rows)
    print(f"[{name}] saved {len(rows)} runs in {time.time() - t0:.0f}s (zero inputs: {nz})", flush=True)


def probe() -> None:
    """G1: ``lvl`` equals the parent (M0, M1 peer, M1 planner, M2 equal-split).
    G2: under ``logz1`` an M0 run equals the parent except the perceived-stock
    correlation.  G3: under ``logz1`` the inputs have geometric mean 1 and log-SD 1."""
    check_worker_pins()
    H = 120
    cases = {
        "M0": m0_task(0.5, landscape="mgstd5", horizon=H, seed=3, refill=REFILL, meta={"tier": "M0"}),
        "M1_peer": m1_task(landscape="mgstd5", horizon=H, seed=3, refill=REFILL, meta={"tier": "M1"}),
        "M1_planner05": m1_task(landscape="noisypr5", horizon=H, seed=3, refill=REFILL,
                                evaluator_mode="planner", fitness_omega=0.5, meta={"tier": "M1"}),
        "M2_l0": m2_task(0.0, landscape="mgstd5", horizon=H, seed=3, refill=REFILL, meta={"tier": "M2_l0"}),
    }

    def same(a: dict, b: dict, skip=()) -> list[str]:
        bad = []
        for k in a:
            if k in skip or k.startswith("n_zero"):
                continue
            x, y = a[k], b.get(k)
            if isinstance(x, float) and isinstance(y, float) and np.isnan(x) and np.isnan(y):
                continue
            if x != y:
                bad.append(k)
        return bad

    res: dict[str, Any] = {}
    for name, task in cases.items():
        base = rr._run_one(dict(task))
        mine = run_task(dict(task), norm="lvl")
        bad = same(base, mine)
        res[f"G1_lvl_equals_parent_{name}"] = {"differing_fields": bad}
        assert not bad, (name, bad)
    base = rr._run_one(dict(cases["M0"]))
    z = run_task(dict(cases["M0"]), norm="logz1")
    bad = same(base, z, skip=("c_pvis_van_tm",))
    res["G2_logz1_M0_equals_parent_but_perceived_corr"] = {
        "differing_fields": bad, "c_pvis_van_tm": [base["c_pvis_van_tm"], z["c_pvis_van_tm"]]}
    assert not bad, bad
    # G3: the transformed inputs at one step of an M1 run
    m = ZModel(**_model_kwargs(cases["M1_peer"]))
    for _ in range(30):
        m.step(True)
    credits = np.array([float(a._step_credit) for a in m._scientists])
    vis = np.array([float(a.visibility) for a in m._scientists])
    tv, _ = _log_z(credits)
    tV, _ = _log_z(vis)
    res["G3_inputs_step30"] = {
        "geo_mean_x": float(np.exp(np.log(tv[tv > 0]).mean())), "log_sd_x": float(np.log(tv[tv > 0]).std()),
        "geo_mean_X": float(np.exp(np.log(tV).mean())), "log_sd_X": float(np.log(tV).std()),
        "z_run_differs_from_standard": same(rr._run_one(dict(cases["M1_peer"])),
                                            run_task(dict(cases["M1_peer"]))) != []}
    assert abs(res["G3_inputs_step30"]["log_sd_x"] - 1) < 1e-9 and abs(res["G3_inputs_step30"]["log_sd_X"] - 1) < 1e-9
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "probe.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


def _model_kwargs(task: dict[str, Any]) -> dict[str, Any]:
    """The model kwargs ``_run_one`` would build (captured by a stub class)."""
    got: dict[str, Any] = {}

    class Stub:
        def __init__(self, **kw):
            got.update(kw)
            raise StopIteration

    saved = rr.ADR0007Model
    rr.ADR0007Model = Stub
    try:
        rr._run_one(dict(task))
    except StopIteration:
        pass
    finally:
        rr.ADR0007Model = saved
    return got


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    if a.probe:
        probe()
        return
    os.nice(19)
    check_worker_pins()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "driver.pid").write_text(str(os.getpid()))
    batches = zscore_batches()
    if a.only:
        batches = [b for b in batches if b[0] in set(a.only)]
    total = sum(len(t) for _, t in batches)
    print(f"z-score suite ({NORM}, refill {REFILL}): {len(batches)} batches, {total} runs, "
          f"{WORKERS} workers -> {OUT_DIR}", flush=True)
    t0 = time.time()
    for name, tasks in batches:
        _run_batch_checkpointed(name, tasks, OUT_DIR)
    print(f"ALL {total} RUNS DONE in {time.time() - t0:.0f}s", flush=True)
    (OUT_DIR / "driver.pid").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
