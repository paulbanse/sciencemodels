"""Overlapping generations and the supervisor's age at a birth (founder-range runs).

Paul (2026-12-10): are the generations synchronised?

They are not.  ``fixed_span`` (ADR-0003): founders draw ages uniformly over
25-65, one newcomer arrives every N / 80 steps (0.625 per step for N = 50:
births at steps 0, 2, 4, 5, 7, ...), each arrival retires the oldest, so every
career lasts 80 steps and ages stay spread evenly over 25-65.  A "generation"
in the figures is a span of 80 steps, not a cohort.

What sets how fast curiosity can change along a lineage is the time between
a supervisor's own arrival and the arrival of their trainee: the supervisor's
age at the birth.  The births log (``_extra.npz`` of
``run_founder_ranges_population.py``) stores the supervisor's curiosity but
not their identity; this script finds the supervisor in the researcher
records by exact curiosity:

- in the last record at or before the birth step (the supervisor's age at the
  birth = recorded age + 0.5 year per step since the record);
- failing that, in the next record (a supervisor who arrived after the
  previous record; age = recorded age - 0.5 year per step to the record).

A birth is kept only when exactly one researcher of that record has the
supervisor's curiosity (supervisors at the clip value 0 are often ambiguous;
their share is reported, with the mean supervisor age by curiosity bin as a
check on the bias this leaves).  Founders are included.

Per arm (``pvis_<range>``, ``lottery_<range>`` for ranges recorded under
``population/``), births after step 80 (founders' ages no longer matter
much) and in generations 6-10: matched share; mean and quartiles of the
supervisor's age; mean lineage step in model steps,
T = (age - 25) / 0.5; lineage steps per 800 steps (800 / T); population mean
age at the births for reference (the record's mean: arrivals replace the
oldest, so it is stationary).

Writes ``data/article_founder_ranges/analysis/supervisor_age.json``.
"""
from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "data" / "article_founder_ranges"
POP = BASE / "population"
OUT_JSON = BASE / "analysis" / "supervisor_age.json"
AGE_ENTRY, YEARS_PER_STEP, RECORD, GEN, STEPS = 25.0, 0.5, 10, 80, 800
WINDOWS = {"steps_81_800": (81, 800), "generations_6_10": (401, 800)}


def read_seed(path: Path) -> tuple[dict, np.ndarray]:
    with gzip.open(path, "rt") as fh:
        header = fh.readline().strip().split(",")
        data = np.loadtxt(fh, delimiter=",", usecols=[header.index(k) for k in
                                                      ("step", "curiosity", "age")])
    step, c, age = data.T
    recs = {int(s): (c[step == s], age[step == s]) for s in np.unique(step)}
    births = np.load(path.with_name(path.name.replace("_agents.csv.gz", "_extra.npz")),
                     allow_pickle=True)["births"]
    return recs, births


def supervisor_ages(recs: dict, births: np.ndarray) -> tuple[list, int, int]:
    """Matched (birth step, supervisor age, population mean age); counts."""
    out, ambiguous, missing = [], 0, 0
    for t, c_sup, *_ in births:
        t = int(t)
        r0 = t // RECORD * RECORD
        found = None
        for r, sign in ((r0, 1), (r0 + RECORD, -1)):
            if r not in recs:
                continue
            c, age = recs[r]
            k = np.flatnonzero(c == c_sup)
            if k.size == 1:
                found = (age[k[0]] + YEARS_PER_STEP * (t - r) if sign == 1
                         else age[k[0]] - YEARS_PER_STEP * (r - t))
                pop_age = recs[r0][1].mean()  # stationary: arrivals replace the oldest
                break
            if k.size > 1:
                ambiguous += 1
                found = "ambiguous"
                break
        if found is None:
            missing += 1
        elif found != "ambiguous":
            out.append((t, float(found), float(pop_age), float(c_sup)))
    return out, ambiguous, missing


def summarise(rows: np.ndarray, total: int, ambiguous: int, missing: int) -> dict:
    age = rows[:, 1]
    T = (age - AGE_ENTRY) / YEARS_PER_STEP
    return {"births": total, "matched": int(rows.shape[0]),
            "ambiguous": ambiguous, "not_found": missing,
            "supervisor_age": {"mean": float(age.mean()),
                               "quartiles": [float(q) for q in np.percentile(age, [25, 50, 75])]},
            "population_mean_age_at_births": float(rows[:, 2].mean()),
            "lineage_step_T_steps": {"mean": float(T.mean()),
                                     "quartiles": [float(q) for q in np.percentile(T, [25, 50, 75])]},
            "lineage_steps_per_800_steps": float(STEPS / T.mean()),
            "share_supervisors_in_first_quarter_of_career": float(np.mean(T < 20)),
            "share_supervisors_in_last_quarter_of_career": float(np.mean(T >= 60)),
            "supervisor_age_by_curiosity": {
                name: {"births": int(k.sum()), "mean_age": float(age[k].mean()) if k.any() else None}
                for name, k in (("0", rows[:, 3] == 0), ("0-0.1", (rows[:, 3] > 0) & (rows[:, 3] < 0.1)),
                                ("0.1-0.3", (rows[:, 3] >= 0.1) & (rows[:, 3] < 0.3)),
                                (">=0.3", rows[:, 3] >= 0.3))}}


def main() -> None:
    out = {"written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "source": str(POP.relative_to(REPO)), "arms": {}}
    for arm_dir in sorted(p for p in POP.iterdir() if p.is_dir()):
        acc = {w: {"rows": [], "total": 0, "amb": 0, "miss": 0} for w in WINDOWS}
        for path in sorted(arm_dir.glob("seed_*_agents.csv.gz")):
            recs, births = read_seed(path)
            for w, (lo, hi) in WINDOWS.items():
                b = births[(births[:, 0] >= lo) & (births[:, 0] <= hi)]
                rows, amb, miss = supervisor_ages(recs, b)
                acc[w]["rows"] += rows
                acc[w]["total"] += b.shape[0]
                acc[w]["amb"] += amb
                acc[w]["miss"] += miss
        out["arms"][arm_dir.name] = {
            w: summarise(np.asarray(a["rows"]), a["total"], a["amb"], a["miss"])
            for w, a in acc.items()}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1))
    for arm, r in out["arms"].items():
        for w, d in r.items():
            print(f"{arm:12s} {w:17s} matched {d['matched']}/{d['births']} (amb {d['ambiguous']}, "
                  f"missing {d['not_found']})  sup age {d['supervisor_age']['mean']:.1f} "
                  f"q{[round(q, 1) for q in d['supervisor_age']['quartiles']]}  pop age "
                  f"{d['population_mean_age_at_births']:.1f}  T {d['lineage_step_T_steps']['mean']:.1f} "
                  f"steps -> {d['lineage_steps_per_800_steps']:.1f} per 800 steps; "
                  f"first quarter {d['share_supervisors_in_first_quarter_of_career']:.2f}, "
                  f"last quarter {d['share_supervisors_in_last_quarter_of_career']:.2f}")


if __name__ == "__main__":
    main()
