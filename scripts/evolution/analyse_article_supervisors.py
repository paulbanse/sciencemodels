"""Who is likely to supervise?  Age against curiosity in the supervisor draw.

Paul (2026-12-10): the vanishing prestige-visibility stock changed little; is
age still what decides who supervises, once researchers less than 8 years into
their career (age < 33) are left out?

Reads the researcher records of ``run_article_population.py`` for the
selection arms ``pvis`` (cumulative ``prestige_visibility``) and ``pvis_van``
(the same credit with a 5-year half-life) on both landscapes.  At every
snapshot (every 10 steps) a researcher's chance of being drawn as the next
supervisor is exactly their stock over the total stock of all researchers, so
the analysis uses these draw probabilities, not sampled supervisors.  Steps
161-500 (generations 3 to 6.25), when every founder has retired and every
stock reflects a career inside the run.

Per arm and landscape:

- among researchers with at least 8 years of career: share of the variance of
  the relative draw weight (stock / mean stock of the snapshot) explained by
  career-age bands of 4 years, by curiosity bins of 0.1, and by both
  (additive); mean relative weight by career band;
- share of all draws going to each career band against its share of
  researchers;
- the expected selection differential on curiosity, sum_i p_i (c_i - mean c),
  split exactly into a between-age part (career bands that draw more hold a
  different mean curiosity) and a within-age part (inside a band, the draw
  favours lower or higher curiosity); checked against the realised mean of
  c_supervisor - mean c in the births logs;
- correlation of career age with curiosity (tenure >= 8 years).

Writes ``data/article_figures/analysis/supervisor_age.json`` and prints a table.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import plot_article_figure5 as G

OUT = G.F.REPO / "data" / "article_figures" / "analysis" / "supervisor_age.json"
STOCK = {"pvis": "prestige_visibility", "pvis_van": "prestige_visibility_vanishing"}
FIRST_STEP, LAST_STEP = 161, 500
MIN_TENURE = 8.0  # years
BAND = 4.0  # years


def r2_of(y: np.ndarray, groups: list[np.ndarray]) -> float:
    """R^2 of an additive least-squares fit on the dummies of ``groups``."""
    cols = [np.ones(len(y))]
    for g in groups:
        levels = np.unique(g)
        cols += [(g == v).astype(float) for v in levels[1:]]
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return float(1 - resid @ resid / np.sum((y - y.mean()) ** 2))


def analyse(arm: str, landscape: str) -> dict | None:
    d = G.load_population(arm, landscape=landscape)
    if d.empty or STOCK[arm] not in d:
        return None
    d = d[(d.step >= FIRST_STEP) & (d.step <= LAST_STEP)].copy()
    d["stock"] = d[STOCK[arm]]
    d["tenure"] = d.age - 25.0
    d["band"] = np.minimum(np.floor(d.tenure / BAND), 9).astype(int)  # 0-4, 4-8, ..., 36-40 years
    snap = d.groupby(["seed", "step"])
    d["p"] = d.stock / snap.stock.transform("sum")
    d["w"] = d.stock / snap.stock.transform("mean")
    d["c_dev"] = d.curiosity - snap.curiosity.transform("mean")

    # exact split of the expected selection differential per snapshot
    d["p_band"] = d.groupby(["seed", "step", "band"]).p.transform("sum")
    d["c_band_dev"] = d.groupby(["seed", "step", "band"]).c_dev.transform("mean")
    per_snap = d.groupby(["seed", "step"]).apply(
        lambda s: pd.Series({
            "S": float((s.p * s.c_dev).sum()),
            "between_age": float((s.groupby("band").p.sum()
                                  * s.groupby("band").c_dev.mean()).sum()),
        }), include_groups=False)
    per_snap["within_age"] = per_snap.S - per_snap.between_age

    old = d[d.tenure >= MIN_TENURE]
    y = old.w.to_numpy()
    cbin = np.clip((old.curiosity * 10).astype(int), 0, 9).to_numpy()
    r2 = {"age_bands": r2_of(y, [old.band.to_numpy()]),
          "curiosity_bins": r2_of(y, [cbin]),
          "both": r2_of(y, [old.band.to_numpy(), cbin])}
    labels = {b: f"{int(b * BAND)}-{int((b + 1) * BAND)}" for b in range(10)}
    draws = d.groupby("band").p.sum() / d.groupby(["seed", "step"]).ngroups
    people = d.groupby("band").size() / len(d)

    births = []
    for p in sorted((G.POP_DIRS[landscape] / arm).glob("seed_*_extra.npz")):
        b = np.load(p)["births"]
        b = b[(b[:, 0] >= FIRST_STEP) & (b[:, 0] <= LAST_STEP)]
        births.append(b[:, 1] - b[:, 2])
    realised = float(np.mean(np.concatenate(births))) if births else float("nan")

    return {
        "arm": arm, "landscape": landscape, "stock": STOCK[arm],
        "runs": int(d.seed.nunique()), "steps": [FIRST_STEP, LAST_STEP],
        "tenure_ge_8": {
            "share_of_researchers": float((d.tenure >= MIN_TENURE).mean()),
            "share_of_draws": float(d.loc[d.tenure >= MIN_TENURE, "p"].sum()
                                    / d.groupby(["seed", "step"]).ngroups),
            "r2_relative_weight": r2,
            "mean_relative_weight_by_career_years": {
                "8-16": float(old.loc[old.tenure < 16, "w"].mean()),
                "16-24": float(old.loc[(old.tenure >= 16) & (old.tenure < 24), "w"].mean()),
                "24-32": float(old.loc[(old.tenure >= 24) & (old.tenure < 32), "w"].mean()),
                "32-40": float(old.loc[old.tenure >= 32, "w"].mean()),
            },
            "corr_career_age_curiosity": float(np.corrcoef(old.tenure, old.curiosity)[0, 1]),
        },
        "share_of_draws_by_career_years": {labels[b]: float(v) for b, v in draws.items()},
        "share_of_researchers_by_career_years": {labels[b]: float(v) for b, v in people.items()},
        "selection_differential": {
            "expected": float(per_snap.S.mean()),
            "between_age": float(per_snap.between_age.mean()),
            "within_age": float(per_snap.within_age.mean()),
            "realised_births": realised,
        },
    }


def main() -> int:
    results = [r for land in ("mgstd5", "noise") for arm in ("pvis", "pvis_van")
               if (r := analyse(arm, land)) is not None]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1))
    for r in results:
        t, s = r["tenure_ge_8"], r["selection_differential"]
        print(f"{r['landscape']:6s} {r['arm']:8s} runs={r['runs']}  career>=8y: "
              f"{100 * t['share_of_researchers']:.0f}% of researchers, {100 * t['share_of_draws']:.0f}% of draws; "
              f"R2 age {t['r2_relative_weight']['age_bands']:.2f}, curiosity "
              f"{t['r2_relative_weight']['curiosity_bins']:.2f}, both {t['r2_relative_weight']['both']:.2f}; "
              f"weight by career {({k: round(v, 2) for k, v in t['mean_relative_weight_by_career_years'].items()})}; "
              f"corr(age, c) {t['corr_career_age_curiosity']:+.2f}")
        print(f"{'':16s}selection differential: expected {s['expected']:+.4f} = between-age "
              f"{s['between_age']:+.4f} + within-age {s['within_age']:+.4f}; realised {s['realised_births']:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
