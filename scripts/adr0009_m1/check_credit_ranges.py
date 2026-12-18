"""Ranges of the peer-credit inputs and what the exponent does to them (Paul, 2026-12-18).

Questions: (1) the old credit let the least curious judges outweigh the most
curious about 2,400 to 1; why is the shift in curiosity not stronger?
(2) The normalised output and visibility lie in [0, inf) and carry a judge's
exponent: do values above 1 give very large advantages in extreme cases?

Per researcher, every 10 steps, in three arms (current code; ``eng_oldflow``
uses the pre-ADR-0006 formula, shown identical to the old code by G2 of
``run_pvis_old_vs_new.py``):

- ``eng_new``: the evolution engine of the CONT9 screen, x = v / (h k_bar),
  X = V (visibility is not divided by its mean in this engine);
- ``eng_oldflow``: the same engine, x = raw harvest v, X = V;
- ``m1_std``: the ADR-0009 M1 standard, x = v / v_bar, X = V / V_bar.

Recorded: curiosity, x and X as the credit uses them, the step's credit, the
selection stock, career age (steps since entry); and for the judges (every
other researcher): the ratio of the largest to the smallest judge term,
exp(|ln(x/X)| (c_max - c_min)), and the premium of averaging over judges,
mean_e (x/X)^c_e / (x/X)^mean_e(c_e).

N = 50, founders U(0, 1), mutation SD 0.1, 800 steps; ``mgstd5`` and
``noisypr5``; refills off, random_cells (and gaussian_neighbour for the
engine); seeds 0-2.  48 runs.  Output ``data/pvis_old_vs_new_v1/credit_ranges/``.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_pvis_old_vs_new as B  # noqa: E402  code loading and the credit trace

OUT = B.OUT / "credit_ranges"
SNAP, H = 10, 800
SEEDS = (0, 1, 2)
COLS = ("t", "c", "x", "X", "r", "w", "tenure", "spread", "premium")
warnings.filterwarnings("ignore")


def _judges(x: float, X: float, c_eval: np.ndarray) -> tuple[float, float]:
    if not (x > 0 and X > 0) or len(c_eval) == 0:
        return float("nan"), float("nan")
    lr = np.log(x / X)
    spread = float(np.exp(abs(lr) * (c_eval.max() - c_eval.min())))
    premium = float(np.mean(np.exp(lr * c_eval)) / np.exp(lr * c_eval.mean()))
    return spread, premium


def run_eng(spec: dict) -> np.ndarray:
    SelectionModel, RS = B.MOD["SelectionModel"], B.MOD["RS"]
    raw = spec["arm"] == "eng_oldflow"

    class M(SelectionModel):
        def __init__(self, **kw):
            self._trace_on, self._trace, self.rows = False, [], []
            super().__init__(**kw)
            self._trace_on = True

        def step(self, endupdate=True):
            snap = self.steps % SNAP == 0
            before = {a.unique_id: float(a.prestige_visibility) for a in self._scientists} if snap else {}
            self._trace = []
            super().step(endupdate=endupdate)
            if snap:
                byid = {a.unique_id: a for a in self._scientists}
                for uid, c, v, V, x_norm, _, _, _ in self._trace:
                    a = byid.get(uid)
                    if a is None or uid not in before:
                        continue
                    x = v if raw else x_norm
                    ce = np.array([float(b.curiosity) for b in self._scientists if b is not a])
                    sp, pr = _judges(x, V, ce)
                    self.rows.append((self.steps, c, x, V, float(a.prestige_visibility) - before[uid],
                                      float(a.prestige_visibility), a.tenure_steps, sp, pr))
            self._trace = []

    cell = dict(cell=f"{spec['refill']}_n50_{spec['landscape']}", refill=spec["refill"],
                n_agents=50, landscape=spec["landscape"], mutation_sd=0.1)
    m = M(**RS.params_for(cell, spec["seed"], steps=H))
    for _ in range(H):
        m.step(True)
    return np.array(m.rows, dtype=float)


def run_m1(spec: dict) -> np.ndarray:
    rr, Base = B.MOD["rr"], B.MOD["ADR0007Model"]
    holder: dict = {}

    class M(Base):
        def __init__(self, **kw):
            self.rows = []
            super().__init__(**kw)
            holder["m"] = self

        def _phase2_pool_and_credit_perceived(self):
            snap = self.steps % SNAP == 0
            before = {a.unique_id: float(a.fitness_stock) for a in self._scientists} if snap else {}
            super()._phase2_pool_and_credit_perceived()
            if not snap:
                return
            ag = list(self._scientists)
            vb, Vb = float(self._last_v_bar), float(self._last_V_bar)
            cs = np.array([float(a.curiosity) for a in ag])
            g = self.fitness_gamma
            for i, a in enumerate(ag):
                x = float(a._step_credit) / vb if vb > 0 else 0.0
                X = max(float(a.visibility), 0.0) / Vb if Vb > 0 else 1.0
                sp, pr = _judges(x, X, np.delete(cs, i))
                W = float(a.fitness_stock)
                self.rows.append((self.steps, cs[i], x, X, W - g * before[a.unique_id], W,
                                  a.tenure_steps, sp, pr))

    rr.ADR0007Model = M
    try:
        rr._run_one(B._m1_spec_task(dict(spec, arm="m1_std")))
    finally:
        rr.ADR0007Model = Base
    return np.array(holder["m"].rows, dtype=float)


def work(spec: dict):
    try:
        return spec, (run_m1(spec) if spec["arm"] == "m1_std" else run_eng(spec)), None
    except Exception as e:  # noqa: BLE001
        import traceback
        return spec, None, traceback.format_exc() + repr(e)


def init(arm: str) -> None:
    os.nice(19)
    if not B.MOD:
        B._setup(None, "eng_new_oldflow" if arm == "eng_oldflow" else arm)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    arms = {"eng_new": B.ENG_REFILLS, "eng_oldflow": B.ENG_REFILLS, "m1_std": B.M1_REFILLS}
    for arm, refills in arms.items():
        f = OUT / f"{arm}.npz"
        if f.exists():
            continue
        specs = [dict(arm=arm, landscape=ls, refill=rf, seed=s)
                 for ls in B.LANDSCAPES for rf in refills for s in SEEDS]
        out: dict[str, np.ndarray] = {}
        with ProcessPoolExecutor(12, initializer=init, initargs=(arm,)) as ex:
            for fut in as_completed([ex.submit(work, s) for s in specs]):
                spec, rows, err = fut.result()
                if err:
                    raise RuntimeError(err)
                out[f"{spec['landscape']}|{spec['refill']}|{spec['seed']}"] = rows
        np.savez_compressed(f, cols=np.array(COLS), **out)
        print(arm, "done", len(out), "runs", flush=True)
    summarise()


def _q(a: np.ndarray) -> dict:
    a = a[np.isfinite(a)]
    qs = (0.001, 0.01, 0.5, 0.99, 0.999)
    return {**{f"q{q}": float(np.quantile(a, q)) for q in qs}, "max": float(a.max()),
            "min": float(a.min()), "n": int(len(a))}


def summarise() -> None:
    res: dict = {}
    for arm in ("eng_oldflow", "eng_new", "m1_std"):
        z = np.load(OUT / f"{arm}.npz")
        cols = list(z["cols"])
        R = np.vstack([z[k] for k in z.files if k != "cols"])
        col = {k: R[:, i] for i, k in enumerate(cols)}
        x, X, c, r, w, ten, t = (col[k] for k in ("x", "X", "c", "r", "w", "tenure", "t"))
        # every term is a weighted geometric mean of x and X: below max(x, X)
        bound = np.nanmax(r / np.maximum(x, X))
        early = (t >= 10) & (t <= 240)
        # Each researcher against the mean of the same run and snapshot (the
        # old credit's overall scale differs several-fold between runs and
        # moments, so pooling raw values across them would confound bands).
        rel = {k: [] for k in ("c", "r", "w", "X", "x")}
        for key in (k for k in z.files if k != "cols"):
            Z = z[key]
            for tt in np.unique(Z[:, 0]):
                if not (10 <= tt <= 240):
                    continue
                S = Z[Z[:, 0] == tt]
                rel["c"].append(S[:, 1])
                for name, j in (("x", 2), ("X", 3), ("r", 4), ("w", 5)):
                    m = S[:, j].mean()
                    rel[name].append(S[:, j] / m if m > 0 else np.full(len(S), np.nan))
        rel = {k: np.concatenate(v) for k, v in rel.items()}
        bands = {}
        for name, m in (("c<0.2", rel["c"] < 0.2), ("c>=0.8", rel["c"] >= 0.8)):
            bands[name] = {"credit_rel": float(np.nanmean(rel["r"][m])),
                           "stock_rel": float(np.nanmean(rel["w"][m])),
                           "X_rel": float(np.nanmean(rel["X"][m])),
                           "x_rel": float(np.nanmean(rel["x"][m])), "n": int(m.sum())}
        # how much of the stock's spread is career age (early window, per snapshot)
        r2_age, r2_c = [], []
        for tt in np.unique(t[early]):
            s = early & (t == tt)
            if s.sum() > 5:
                r2_age.append(np.corrcoef(w[s], ten[s])[0, 1] ** 2)
                r2_c.append(np.corrcoef(w[s], c[s])[0, 1] ** 2)
        res[arm] = {
            "x": _q(x), "X": _q(X), "share_x_zero": float(np.mean(x == 0)),
            "share_x_gt2": float(np.mean(x > 2)), "share_x_gt5": float(np.mean(x > 5)),
            "share_X_gt2": float(np.mean(X > 2)), "mean_X": float(X.mean()),
            "judge_spread": _q(col["spread"]), "premium": _q(col["premium"]),
            "max_credit_over_max_input": float(bound),
            "bands_gen1_3": bands,
            "r2_stock_on_age_gen1_3": float(np.mean(r2_age)),
            "r2_stock_on_curiosity_gen1_3": float(np.mean(r2_c)),
            "rows": int(len(R)),
        }
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
