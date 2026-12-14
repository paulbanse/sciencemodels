"""Who is favoured as supervisor under the cumulative and the vanishing stock?

Paul (2026-12-10): does it work the same with vanishing prestige, about older
supervisors being favoured, and visible ones being favoured?

Selection draws each supervisor in proportion to a ``prestige_visibility``
stock: cumulative over the career (``pvis``) or with the ADR-0003 vanishing
rule, 5-year half-life (``pvis_van``).  Lottery draws at random (reference).
Stored researcher records (every researcher every 10 steps) and births only:

- ``low``: founders in 0-0.3, ``data/article_founder_ranges/population/``
  (``pvis_low``, ``pvis_van_low``, ``lottery_low``), 800 steps, births at
  steps 401-800;
- ``hills`` and ``noise``: the article runs, founders in 0-1,
  ``data/article_figures{,_noise}/population/`` (``pvis``, ``pvis_van``,
  ``lottery``), 500 steps, births at steps 161-500.

Per arm:

1. Draw weight at each record (selection arms): w = stock / mean stock of
   the record, i.e. N times the chance of being drawn at that moment.  Mean
   w by career quarter (ages 25-35, 35-45, 45-55, 55-65), by visibility
   fifth (pooled quintiles of visibility / record mean) and by curiosity
   group; share of the variance of w explained by each of the three
   groupings (between-group variance / total, pooled over records); Spearman
   correlation of w with age, visibility and curiosity inside each record,
   averaged over records.
2. Realised students (all arms): births matched to their supervisor by
   exact curiosity (``analyse_students_by_curiosity.match``; supervisors at
   the clip values c = 0 and c = 1 cannot be told apart and are left out of
   births and of the expectation alike), divided by the births expected if
   everyone in the draw had the same chance (draw rebuilt at each birth by
   ``analyse_students_by_curiosity.roster_at``, ages at the birth step), by
   the supervisor's career quarter and by their visibility fifth at the last
   record before the birth (1 = the average researcher; with 50 births per
   80 steps this is also students per 80 steps); the supervisor's mean age
   at the birth and the lineage step T = (age - 25) / 0.5 steps.
3. Students per career by curiosity (all researchers, no matching):
   c < 0.3 and c >= 0.3, ratio of births to the births expected at equal
   chances (as in ``analyse_students_by_curiosity.py``).

4. ``low`` only: generation 10 (steps 721-800) mean curiosity, share on the
   most crowded tile and harvest per generation, from the sweep runs
   (``plot_founder_ranges.last_gen``), mean and 95% CI half-width over runs.

Writes ``data/article_founder_ranges/analysis/selection_stocks.json``.
"""
from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import analyse_students_by_curiosity as S  # noqa: E402  helpers (match, quarter, roster_at)
import plot_founder_ranges as PF  # noqa: E402  sweep runs (load, last_gen)

REPO = Path(__file__).resolve().parents[2]
OUT_JSON = REPO / "data" / "article_founder_ranges" / "analysis" / "selection_stocks.json"
SETTINGS = {
    "low": (REPO / "data" / "article_founder_ranges" / "population", (401, 800),
            {"cumulative": "pvis_low", "vanishing": "pvis_van_low", "lottery": "lottery_low"}),
    "hills": (REPO / "data" / "article_figures" / "population", (161, 500),
              {"cumulative": "pvis", "vanishing": "pvis_van", "lottery": "lottery"}),
    "noise": (REPO / "data" / "article_figures_noise" / "population", (161, 500),
              {"cumulative": "pvis", "vanishing": "pvis_van", "lottery": "lottery"}),
}
STOCK = {"cumulative": "prestige_visibility", "vanishing": "prestige_visibility_vanishing",
         "lottery": None}
COLS = ("step", "agent_id", "curiosity", "age", "visibility", "prestige_visibility",
        "prestige_visibility_vanishing")
QUARTERS = ["25-35", "35-45", "45-55", "55-65"]
CGROUPS = {"c < 0.3": lambda c: c < 0.3, "c >= 0.3": lambda c: c >= 0.3}
RECORD = 10


def read_seed(path: Path, window: tuple[int, int]) -> tuple[dict, np.ndarray]:
    with gzip.open(path, "rt") as fh:
        header = fh.readline().strip().split(",")
        cols = [k for k in COLS if k in header]  # older files lack the vanishing column
        data = np.loadtxt(fh, delimiter=",", usecols=[header.index(k) for k in cols])
    if len(cols) < len(COLS):
        data = np.column_stack([data, np.full(data.shape[0], np.nan)])
    recs = {}
    for s in np.unique(data[:, 0]).astype(int):
        d = data[data[:, 0] == s]
        recs[s] = {"id": d[:, 1].astype(int), "c": d[:, 2], "age": d[:, 3], "vis": d[:, 4],
                   "cum": d[:, 5], "van": d[:, 6]}
    births = np.load(path.with_name(path.name.replace("_agents.csv.gz", "_extra.npz")),
                     allow_pickle=True)["births"]
    births = births[(births[:, 0] >= window[0]) & (births[:, 0] <= window[1])]
    return recs, births


def eta2(w: np.ndarray, g: np.ndarray) -> float:
    tot = np.sum((w - w.mean()) ** 2)
    between = sum(np.sum(g == k) * (w[g == k].mean() - w.mean()) ** 2 for k in np.unique(g))
    return float(between / tot) if tot > 0 else float("nan")


def analyse(pop: Path, window: tuple[int, int], arm: str, kind: str) -> dict | None:
    files = sorted((pop / arm).glob("seed_*_agents.csv.gz"))
    if not files:
        return None
    seeds = [read_seed(p, window) for p in files]
    rec_steps = range(window[0] - 1, window[1], RECORD)

    # pooled visibility fifths (visibility / record mean)
    relv = np.concatenate([r[s]["vis"] / r[s]["vis"].mean() for r, _ in seeds for s in rec_steps
                           if r[s]["vis"].mean() > 0])
    v_edges = np.quantile(relv, [0.2, 0.4, 0.6, 0.8])

    def vfifth(rec):
        m = rec["vis"].mean()
        return np.digitize(rec["vis"] / m if m > 0 else np.ones_like(rec["vis"]), v_edges)

    res = {"seeds": len(seeds), "births_window": list(window),
           "visibility_fifth_edges_rel": [float(e) for e in v_edges]}

    # 1. draw weight at the records
    if STOCK[kind]:
        key = "cum" if kind == "cumulative" else "van"
        W, Q, V, C = [], [], [], []
        rho = {"age": [], "visibility": [], "curiosity": []}
        for recs, _ in seeds:
            for s in rec_steps:
                r = recs[s]
                stock = r[key]
                if not stock.mean() > 0:
                    continue
                w = stock / stock.mean()
                W.append(w), Q.append(S.quarter(r["age"])), V.append(vfifth(r)), C.append(r["c"])
                for name, x in (("age", r["age"]), ("visibility", r["vis"]), ("curiosity", r["c"])):
                    if np.ptp(x) > 0 and np.ptp(w) > 0:
                        rho[name].append(spearmanr(w, x)[0])
        W, Q, V, C = map(np.concatenate, (W, Q, V, C))
        Cg = (C >= 0.3).astype(int)
        res["draw_weight"] = {
            "by_career_quarter": {QUARTERS[q]: float(W[Q == q].mean()) for q in range(4)},
            "by_visibility_fifth": {f"fifth_{k + 1}": float(W[V == k].mean()) for k in range(5)},
            "by_curiosity": {g: float(W[f(C)].mean()) for g, f in CGROUPS.items()},
            "by_curiosity_same_quarter": {
                g: {QUARTERS[q]: float(W[f(C) & (Q == q)].mean()) for q in range(4)}
                for g, f in CGROUPS.items()},
            "variance_explained": {"career_quarter": eta2(W, Q), "visibility_fifth": eta2(W, V),
                                   "curiosity_group": eta2(W, Cg)},
            "spearman_within_record": {k: float(np.mean(v)) for k, v in rho.items()},
        }

    # 2. realised students by career quarter and visibility fifth (matched,
    # 0 < c < 1), against the births expected at equal chances in the draw
    # rebuilt at each birth (S.roster_at: ages at the birth step; visibility
    # fifth from the last record before the birth, arrivals since left out)
    nb_q, nb_v, exp_q, exp_v, ages = np.zeros(4), np.zeros(5), np.zeros(4), np.zeros(5), []
    for recs, births in seeds:
        for t, c_sup, *_ in births:
            t = int(t)
            ids, c, age, idx = S.roster_at(recs, t)
            r0 = recs[(t - 1) // RECORD * RECORD]
            fifth = np.where(idx >= 0, vfifth(r0)[np.maximum(idx, 0)], -1)
            ok = (c > 0) & (c < 1)
            np.add.at(exp_q, S.quarter(age[ok]), 1.0 / c.size)
            okv = ok & (fifth >= 0)
            np.add.at(exp_v, fifth[okv], 1.0 / c.size)
            if c_sup in (0.0, 1.0):
                continue
            m = S.match(recs, t, c_sup)
            if m is None:
                continue
            sid, a_sup = m
            nb_q[S.quarter([a_sup])[0]] += 1
            k = np.flatnonzero(ids == sid)
            if k.size and fifth[k[0]] >= 0:
                nb_v[fifth[k[0]]] += 1
            ages.append(a_sup)
    ages = np.asarray(ages)
    res["students_relative_chance"] = {
        "note": "matched births / births expected at equal chances; 1 = average researcher",
        "by_career_quarter": {QUARTERS[q]: float(nb_q[q] / exp_q[q]) for q in range(4)},
        "by_visibility_fifth": {f"fifth_{k + 1}": float(nb_v[k] / exp_v[k]) for k in range(5)},
        "matched_births": int(len(ages)),
        "supervisor_mean_age": float(ages.mean()),
        "lineage_step_T_steps": float(((ages - 25.0) / 0.5).mean()),
    }

    # 3. students per career by curiosity (no matching)
    obs, exp = {g: 0.0 for g in CGROUPS}, {g: 0.0 for g in CGROUPS}
    for recs, births in seeds:
        for t, c_sup, *_ in births:
            c = S.roster_at(recs, int(t))[1]
            for g, f in CGROUPS.items():
                exp[g] += np.mean(f(c))
                obs[g] += float(f(np.array([c_sup]))[0])
    res["students_per_career_by_curiosity"] = {
        g: {"ratio": obs[g] / exp[g] if exp[g] else None, "population_share":
            exp[g] / sum(exp.values())} for g in CGROUPS}
    if pop == SETTINGS["low"][0]:
        runs = PF.load(arm)
        lg = [PF.last_gen(runs[k]) for k in sorted(runs)]
        res["generation_10"] = {
            "runs": len(lg),
            **{k: [float(np.mean([d[k] for d in lg])),
                   float(1.96 * np.std([d[k] for d in lg], ddof=1) / np.sqrt(len(lg)))]
               for k in lg[0]}}
    return res


def main() -> None:
    out = {"written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "settings": {}}
    for setting, (pop, window, arms) in SETTINGS.items():
        out["settings"][setting] = {"source": str(pop.relative_to(REPO)), "arms": {}}
        for kind, arm in arms.items():
            r = analyse(pop, window, arm, kind)
            out["settings"][setting]["arms"][kind] = {"arm": arm, **(r or {"missing": True})}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1))

    f2 = lambda d: " ".join(f"{v:.2f}" for v in d.values())  # noqa: E731
    for setting, s in out["settings"].items():
        print(f"\n===== {setting} ({s['source']})")
        for kind, r in s["arms"].items():
            if r.get("missing"):
                print(f"  {kind:10s} {r['arm']}: no records yet")
                continue
            print(f"  {kind:10s} {r['arm']} ({r['seeds']} seeds)")
            if "draw_weight" in r:
                d = r["draw_weight"]
                print(f"    weight by career quarter   {f2(d['by_career_quarter'])}")
                print(f"    weight by visibility fifth {f2(d['by_visibility_fifth'])}")
                print(f"    weight by curiosity        {f2(d['by_curiosity'])}; same quarter: "
                      + "; ".join(f"{g} {f2(v)}" for g, v in d['by_curiosity_same_quarter'].items()))
                print(f"    variance explained         {f2(d['variance_explained'])}"
                      "  (quarter, visibility, curiosity)")
                print(f"    spearman in record         {f2(d['spearman_within_record'])}"
                      "  (age, visibility, curiosity)")
            st = r["students_relative_chance"]
            print(f"    students by career quarter {f2(st['by_career_quarter'])}")
            print(f"    students by visib. fifth   {f2(st['by_visibility_fifth'])}")
            print(f"    supervisor age {st['supervisor_mean_age']:.1f}, T {st['lineage_step_T_steps']:.1f} "
                  f"steps ({st['matched_births']} matched)")
            if "generation_10" in r:
                g = r["generation_10"]
                print("    generation 10              " + "; ".join(
                    f"{k} {v[0]:.3f} +- {v[1]:.3f}" for k, v in g.items() if k != "runs"))
            print("    students per career        " + "; ".join(
                f"{g} {v['ratio']:.2f} (share {v['population_share']:.2f})"
                for g, v in r["students_per_career_by_curiosity"].items()))


if __name__ == "__main__":
    main()
