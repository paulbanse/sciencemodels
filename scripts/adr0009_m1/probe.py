"""Probe gates for the ADR-0009 suite: one M1 run checked against the standard.

G1  the worker's pinned settings equal ADR-0008 ``BASELINE``;
G2  the population is N = 50 at every step (``fixed_span``);
G3  founders span the unit interval (U(0, 1));
G4  arrivals per step equal g = N / tau_max = 0.625 on average;
G5  newcomers inherit: child - supervisor has SD 0.1 on interior supervisors;
G6  the non-heritable control draws newcomers independently of the supervisor.

Writes ``data/adr0009_m1_v1/probe.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.adr0007_recalc import run_recalc_all as rr  # noqa: E402
from scripts.adr0007_recalc.recalc_model import ADR0007Model  # noqa: E402
from scripts.adr0009_m1.standard import BASELINE, check_worker_pins, m1_task  # noqa: E402

OUT = REPO / "data" / "adr0009_m1_v1" / "probe.json"
H = 400


class _Probe(ADR0007Model):
    last: "_Probe | None" = None

    def __init__(self, **kw):
        super().__init__(**kw)
        self.founder_c = [float(a.curiosity) for a in self._scientists]
        self.pairs: list[tuple[float, float]] = []
        self.sizes: list[int] = []
        _Probe.last = self

    def _spawn_newcomer_from_supervisor(self, supervisor):
        a = super()._spawn_newcomer_from_supervisor(supervisor)
        self.pairs.append((float(supervisor.curiosity), float(a.curiosity)))
        return a

    def step(self, endupdate: bool = True):
        super().step(endupdate)
        self.sizes.append(len(self._scientists))


def _probe_run(**overrides):
    rr.ADR0007Model = _Probe
    try:
        rr._run_one(m1_task(landscape="mgstd5", horizon=H, seed=3, meta={}, **overrides))
    finally:
        rr.ADR0007Model = ADR0007Model
    return _Probe.last


def main() -> None:
    res: dict = {}
    check_worker_pins()
    res["G1_worker_pins"] = "PASS"

    m = _probe_run()
    n = int(BASELINE["n_agents"])
    res["G2_population"] = {"min": min(m.sizes), "max": max(m.sizes), "expected": n}
    assert min(m.sizes) == max(m.sizes) == n

    fc = np.array(m.founder_c)
    res["G3_founders"] = {"min": float(fc.min()), "max": float(fc.max()), "mean": float(fc.mean())}
    assert fc.min() < 0.1 and fc.max() > 0.9

    births = len(m.pairs)
    expected = int(np.floor(H * float(BASELINE["agent_generation_time"])))
    res["G4_arrivals"] = {"births": births, "expected": expected, "per_step": births / H}
    assert abs(births - expected) <= 1

    p = np.array(m.pairs)
    interior = p[(p[:, 0] > 0.3) & (p[:, 0] < 0.7)]
    sd = float(np.std(interior[:, 1] - interior[:, 0], ddof=1)) if len(interior) > 10 else float("nan")
    res["G5_inheritance"] = {"interior_pairs": int(len(interior)), "sd_child_minus_sup": sd,
                             "expected_sd": float(BASELINE["mutation_sd"])}
    assert len(interior) > 30 and abs(sd - float(BASELINE["mutation_sd"])) < 0.025

    mc = _probe_run(inherit_curiosity=False)
    pc = np.array(mc.pairs)
    r = float(np.corrcoef(pc[:, 0], pc[:, 1])[0, 1])
    res["G6_control"] = {"pairs": int(len(pc)), "corr_sup_child": r}
    assert abs(r) < 0.2

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print("ALL PROBE GATES PASS")


if __name__ == "__main__":
    main()
