"""Do curious researchers have fewer students? (founder-range runs, 0-0.3)

Paul (2026-12-10): if there is always a proportion of curious people in the
0-0.3 runs, can you check if they are having less students than less
curious people?

Reads the researcher records and births of ``run_founder_ranges_population.py``
(``data/article_founder_ranges/population/<arm>/``, 40 seeds) for ``pvis_low``
(supervisor drawn in proportion to the cumulative ``prestige_visibility``
stock) and ``lottery_low`` (drawn at random).  Window: births at steps
401-800 (generations 6-10).  Curiosity bins: exactly 0 (the clip value),
0-0.1, 0.1-0.2, 0.2-0.3, 0.3-0.5, 0.5-1; "curious" = c >= 0.3.

1. Students per career by curiosity (all bins, no matching needed): births
   whose supervisor's curiosity is in the bin, divided by the expected count
   if every researcher had the same chance (sum over births of the bin's
   share of the researchers in the draw, rebuilt by ``roster_at``).  With 50
   births per 80 steps and 50 researchers whose careers last 80 steps, the
   average researcher has exactly one student per career, so the ratio reads
   as students per career.  95% interval: bootstrap over seeds (2000).
2. Per researcher (c > 0 only): each birth's supervisor is found in the
   records by exact curiosity (as in ``analyse_supervisor_age.py``);
   researchers at c = 0 cannot be told apart and are left out.  Researchers
   whose whole career lies in steps 401-800 (first record 410-720): number,
   mean students, share with none, with one, with 3 or more.
3. By career stage (0 < c < 1, matched births): students during each
   quarter of the career (ages 25-35, 35-45, 45-55, 55-65; 20 steps each),
   per researcher: 0.25 times the ratio of matched births to the births
   expected at equal chances, with everyone's age taken at the birth step
   (``roster_at``).  (Revised 2026-12-10: the first version counted
   researcher-steps from the records, each record standing for the next 10
   steps at the age it shows, which shifted births to older quarters than
   their exposure and missed arrivals and retirements between records.)
4. Mechanism (all bins): a researcher's ``prestige_visibility`` stock and
   ``visibility`` relative to the mean of the researchers of the same career
   quarter at the same record (selection draws in proportion to the stock).

Writes ``data/article_founder_ranges/analysis/students_by_curiosity.json``.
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
OUT_JSON = BASE / "analysis" / "students_by_curiosity.json"
ARMS = ("pvis_low", "lottery_low")
WINDOW = (401, 800)
RECORD, YEARS_PER_STEP = 10, 0.5
FULL_CAREER_FIRST_RECORD = (410, 720)
BIN_NAMES = ["0", "0-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.5", "0.5-1"]
GROUPS = {"c < 0.3": ["0", "0-0.1", "0.1-0.2", "0.2-0.3"], "c >= 0.3": ["0.3-0.5", "0.5-1"]}
QUARTERS = ["25-35", "35-45", "45-55", "55-65"]
COLS = ("step", "agent_id", "curiosity", "age", "prestige_visibility", "visibility")
N_BOOT = 2000


def cbin(c: np.ndarray) -> np.ndarray:
    """Bin index 0..5 (0 = exactly 0)."""
    c = np.asarray(c, float)
    return np.where(c == 0, 0, np.digitize(c, [0.1, 0.2, 0.3, 0.5], right=False) + 1)


def quarter(age: np.ndarray) -> np.ndarray:
    return np.clip(((np.asarray(age, float) - 25.0) // 10).astype(int), 0, 3)


def read_seed(path: Path) -> tuple[dict, np.ndarray]:
    with gzip.open(path, "rt") as fh:
        header = fh.readline().strip().split(",")
        data = np.loadtxt(fh, delimiter=",", usecols=[header.index(k) for k in COLS])
    recs = {}
    for s in np.unique(data[:, 0]).astype(int):
        d = data[data[:, 0] == s]
        recs[s] = {"id": d[:, 1].astype(int), "c": d[:, 2], "age": d[:, 3],
                   "stock": d[:, 4], "vis": d[:, 5]}
    births = np.load(path.with_name(path.name.replace("_agents.csv.gz", "_extra.npz")),
                     allow_pickle=True)["births"]
    births = births[(births[:, 0] >= WINDOW[0]) & (births[:, 0] <= WINDOW[1])]
    return recs, births


def match(recs: dict, t: int, c_sup: float):
    """(agent id, age at birth) of the supervisor, or None if not unique."""
    r0 = t // RECORD * RECORD
    for r, sign in ((r0, 1), (r0 + RECORD, -1)):
        if r not in recs:
            continue
        k = np.flatnonzero(recs[r]["c"] == c_sup)
        if k.size == 1:
            age = recs[r]["age"][k[0]] + sign * YEARS_PER_STEP * abs(t - r)
            return int(recs[r]["id"][k[0]]), float(age)
        if k.size > 1:
            return None
    return None


def roster_at(recs: dict, t: int) -> tuple[np.ndarray, ...]:
    """The researchers in the supervisor draw of step t, rebuilt from the records.

    Ages follow the records' end-of-step convention (a newcomer shows 25 at
    its arrival step; careers last 80 steps, so a researcher retires at the
    birth of the step where it reaches 65, after the draw).  Record r0, the
    last before t, aged by t - r0 steps, keeps those at most 65 at t; the
    next record adds those not in r0 who arrived before t (25.5 or more at
    t).  Returns ids, curiosity, age at t, index in record r0 (-1 for
    arrivals since r0).
    """
    r0 = (t - 1) // RECORD * RECORD
    a = recs[r0]
    age_a = a["age"] + YEARS_PER_STEP * (t - r0)
    keep = age_a <= 65.0
    parts = [(a["id"][keep], a["c"][keep], age_a[keep], np.flatnonzero(keep))]
    b = recs.get(r0 + RECORD)
    if b is not None:
        new = ~np.isin(b["id"], a["id"])
        age_b = b["age"][new] - YEARS_PER_STEP * (r0 + RECORD - t)
        arr = age_b >= 25.5
        parts.append((b["id"][new][arr], b["c"][new][arr], age_b[arr],
                      np.full(int(arr.sum()), -1)))
    return tuple(np.concatenate(x) for x in zip(*parts))


def seed_tables(recs: dict, births: np.ndarray) -> dict:
    nb = len(BIN_NAMES)
    obs, exp = np.zeros(nb), np.zeros(nb)
    stage_exp, roster_sizes = np.zeros((nb, 4)), []
    for t, c_sup, *_ in births:
        _, c, age, _ = roster_at(recs, int(t))
        roster_sizes.append(c.size)
        b = cbin(c)
        exp += np.bincount(b, minlength=nb) / b.size
        obs[cbin([c_sup])[0]] += 1
        k = (c > 0) & (c < 1)
        np.add.at(stage_exp, (b[k], quarter(age[k])), 1.0 / c.size)

    # matched births: per supervisor id, and per (bin, quarter)
    students, stage_births = {}, np.zeros((nb, 4))
    for t, c_sup, *_ in births:
        if c_sup in (0.0, 1.0):
            continue
        m = match(recs, int(t), c_sup)
        if m is None:
            continue
        sid, age = m
        students[sid] = students.get(sid, 0) + 1
        stage_births[cbin([c_sup])[0], quarter([age])[0]] += 1

    # relative stock/visibility at the records
    rel = {k: [[[] for _ in range(4)] for _ in range(nb)] for k in ("stock", "vis")}
    for s in range(WINDOW[0] - 1, WINDOW[1], RECORD):  # records 400..790
        r = recs[s]
        b, q = cbin(r["c"]), quarter(r["age"])
        for key in ("stock", "vis"):
            v = r[key]
            for qq in range(4):
                k = q == qq
                mu = v[k].mean() if k.any() else 0.0
                if mu > 0:
                    for bb, x in zip(b[k], v[k] / mu):
                        rel[key][bb][qq].append(x)

    # careers wholly inside the window (c > 0)
    careers = []
    first = {}
    for s in sorted(recs):
        for aid, c in zip(recs[s]["id"], recs[s]["c"]):
            first.setdefault(int(aid), (s, float(c)))
    for aid, (f, c) in first.items():
        if FULL_CAREER_FIRST_RECORD[0] <= f <= FULL_CAREER_FIRST_RECORD[1] and c > 0:
            careers.append((cbin([c])[0], students.get(aid, 0)))
    return {"obs": obs, "exp": exp, "stage_births": stage_births, "stage_exp": stage_exp,
            "roster_sizes": roster_sizes, "rel": rel, "careers": careers}


def analyse(arm: str) -> dict:
    tabs = [seed_tables(*read_seed(p)) for p in sorted((POP / arm).glob("seed_*_agents.csv.gz"))]
    obs = np.array([t["obs"] for t in tabs])
    exp = np.array([t["exp"] for t in tabs])
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(tabs), size=(N_BOOT, len(tabs)))

    def ratio(idx_bins: list[int]) -> dict:
        o, e = obs[:, idx_bins].sum(1), exp[:, idx_bins].sum(1)
        bs = o[boot].sum(1) / e[boot].sum(1)
        return {"students_per_career": float(o.sum() / e.sum()),
                "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "births": int(o.sum()), "population_share": float(e.sum() / exp.sum())}

    sizes = np.concatenate([t["roster_sizes"] for t in tabs])
    res = {"seeds": len(tabs), "births": int(obs.sum()),
           "roster_size_at_births": {"min": int(sizes.min()), "max": int(sizes.max())},
           "by_bin": {n: ratio([i]) for i, n in enumerate(BIN_NAMES)},
           "by_group": {g: ratio([BIN_NAMES.index(n) for n in ns]) for g, ns in GROUPS.items()}}

    careers = [c for t in tabs for c in t["careers"]]
    per = {}
    for i, n in enumerate(BIN_NAMES[1:], start=1):
        s = np.array([k for b, k in careers if b == i])
        if s.size:
            per[n] = {"researchers": int(s.size), "mean_students": float(s.mean()),
                      "share_none": float(np.mean(s == 0)), "share_one": float(np.mean(s == 1)),
                      "share_3_or_more": float(np.mean(s >= 3)), "max": int(s.max())}
    for g, ns in GROUPS.items():
        idx = [BIN_NAMES.index(n) for n in ns if n != "0"]
        s = np.array([k for b, k in careers if b in idx])
        per[g + " (c > 0)"] = {"researchers": int(s.size), "mean_students": float(s.mean()),
                               "share_none": float(np.mean(s == 0)),
                               "share_one": float(np.mean(s == 1)),
                               "share_3_or_more": float(np.mean(s >= 3)), "max": int(s.max())}
    res["per_researcher_full_careers_c_gt_0"] = per

    sb = sum(t["stage_births"] for t in tabs)
    se = sum(t["stage_exp"] for t in tabs)
    stage = {}
    for i, n in enumerate(BIN_NAMES[1:], start=1):
        stage[n] = {QUARTERS[q]: float(0.25 * sb[i, q] / se[i, q]) if se[i, q] else None
                    for q in range(4)}
    for g, ns in GROUPS.items():
        idx = [BIN_NAMES.index(n) for n in ns if n != "0"]
        stage[g + " (c > 0)"] = {QUARTERS[q]: float(0.25 * sb[idx, q].sum() / se[idx, q].sum())
                                 for q in range(4)}
    res["students_per_career_quarter_c_gt_0"] = stage

    mech = {}
    for key, name in (("stock", "prestige_visibility_rel_same_quarter"),
                      ("vis", "visibility_rel_same_quarter")):
        mech[name] = {}
        for i, n in enumerate(BIN_NAMES):
            vals = {QUARTERS[q]: [x for t in tabs for x in t["rel"][key][i][q]] for q in range(4)}
            mech[name][n] = {qn: float(np.mean(v)) if v else None for qn, v in vals.items()}
            allv = [x for v in vals.values() for x in v]
            mech[name][n]["all"] = float(np.mean(allv)) if allv else None
    res["mechanism"] = mech
    return res


def main() -> None:
    out = {"written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "source": str(POP.relative_to(REPO)), "window": f"births at steps {WINDOW[0]}-{WINDOW[1]}",
           "arms": {arm: analyse(arm) for arm in ARMS}}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1))
    for arm, r in out["arms"].items():
        print(f"\n== {arm}: {r['births']} births, {r['seeds']} seeds")
        print("students per career by curiosity (pop share, births, 95% CI)")
        for n, d in {**r["by_bin"], **r["by_group"]}.items():
            print(f"  {n:9s} {d['students_per_career']:.2f} [{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}]"
                  f"  share {d['population_share']:.3f}  births {d['births']}")
        print("full careers, c > 0: n, mean, none, one, >=3, max")
        for n, d in r["per_researcher_full_careers_c_gt_0"].items():
            print(f"  {n:16s} {d['researchers']:5d} {d['mean_students']:.2f} {d['share_none']:.2f} "
                  f"{d['share_one']:.2f} {d['share_3_or_more']:.2f} {d['max']}")
        print("students per career quarter (c > 0):", *QUARTERS)
        for n, d in r["students_per_career_quarter_c_gt_0"].items():
            print(f"  {n:16s} " + " ".join(f"{v:.2f}" if v is not None else "  - "
                                           for v in d.values()))
        for name, d in r["mechanism"].items():
            print(f"{name}:", *QUARTERS, "all")
            for n, v in d.items():
                print(f"  {n:9s} " + " ".join(f"{x:.2f}" if x is not None else "  - "
                                              for x in v.values()))


if __name__ == "__main__":
    main()
