"""Analysis for the Darwinian curiosity pilot (CONT8 / IE-0008).

Reads the checkpointed per-cell trajectory CSVs from
``data/darwinian_curiosity_v1/cells/`` (written by
``run_darwinian_curiosity.py``) and produces, under
``data/darwinian_curiosity_v1/analysis/``:

  part_a_trajectories.csv   per (fitness, landscape, sigma_c, inherit, step,
                            metric): seed mean and 95% CI
  part_a_final_summary.csv  per cell: final-step (t = 800) seed mean/CI of
                            every outcome plus the time-mean correlation
  part_a_metric_choice.json the strongest-drift ruling for Part B, with the
                            measured numbers behind it
  part_b_deltas.csv         per (metric, landscape, arm, outcome): paired
                            (same-seed) delta vs the Part-A baseline, mean
                            and 95% CI over 20 seeds, plus absolute levels

Every number is recomputed from the cell CSVs on each call (ADR-0002: a
reported number is computed, not remembered).

Run:  python3 scripts/darwinian_curiosity/analyse_darwinian_curiosity.py [--part A|B|all]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts" / "darwinian_curiosity") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts" / "darwinian_curiosity"))

from run_darwinian_curiosity import (  # noqa: E402
    CELLS_DIR,
    CLIFF,
    STATE_DIR,
    cell_tag,
    cell_list_part_a,
    cell_list_part_b,
    PART_B_ARMS,
    OUT,
)

ANALYSIS_DIR = OUT / "analysis"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

OUTCOMES = [
    "mean_curiosity",
    "std_curiosity",
    "pct_low_curiosity",
    "percentage_knowledge_harvested",
    "explored_percentage",
    "corr_prestige_ideal_merit",
    "top10pct_prestige_share",
]
#: the three headline outcomes the CONT8 countermeasure figure reports
HEADLINE = [
    "mean_curiosity",
    "percentage_knowledge_harvested",
    "corr_prestige_ideal_merit",
]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def load_cell(cell: dict) -> pd.DataFrame:
    """One cell's trajectory frame with its parameter columns attached."""
    tag = cell_tag(cell)
    path = CELLS_DIR / f"{tag}.csv"
    _require(path.is_file(), f"missing cell file {path.name}")
    d = pd.read_csv(path)
    _require(len(d) == 20 * 801, f"{tag}: expected 16020 rows, got {len(d)}")
    _require(d["agent_seed"].nunique() == 20, f"{tag}: not 20 seeds")
    for k, v in cell.items():
        d[k] = v
    return d


def load_cells(cells: list[dict]) -> pd.DataFrame:
    return pd.concat([load_cell(c) for c in cells], ignore_index=True)


def _mean_ci(v: np.ndarray) -> tuple[float, float, float]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    m = float(v.mean())
    ci = 1.96 * float(v.std(ddof=1)) / np.sqrt(len(v))
    return m, m - ci, m + ci


# ---------------------------------------------------------------- Part A
def part_a_trajectories(a: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["fitness", "landscape", "sigma_c", "inherit_curiosity", "step"]
    for (fit, land, sig, inh, step), g in a.groupby(keys):
        for metric in OUTCOMES:
            m, lo, hi = _mean_ci(g[metric].to_numpy())
            rows.append(dict(fitness=fit, landscape=land, sigma_c=sig,
                             inherit_curiosity=bool(inh), step=int(step),
                             metric=metric, value=m, ci_lo=lo, ci_hi=hi,
                             n=int(g["agent_seed"].nunique())))
    return pd.DataFrame(rows)


def part_a_final_summary(a: pd.DataFrame) -> pd.DataFrame:
    rows = []
    t_max = int(a["step"].max())
    keys = ["fitness", "landscape", "sigma_c", "inherit_curiosity"]
    for (fit, land, sig, inh), g in a.groupby(keys):
        fin = g[g["step"] == t_max]
        row = dict(fitness=fit, landscape=land, sigma_c=sig,
                   inherit_curiosity=bool(inh), n_seeds=int(fin["agent_seed"].nunique()))
        for metric in OUTCOMES:
            m, lo, hi = _mean_ci(fin[metric].to_numpy())
            row[f"{metric}_final"] = m
            row[f"{metric}_final_ci"] = m - lo   # symmetric half-width
        # time-mean correlation per run, then across seeds
        tm = g.groupby("agent_seed")["corr_prestige_ideal_merit"].mean()
        m, lo, hi = _mean_ci(tm.to_numpy())
        row["corr_prestige_ideal_merit_tmean"] = m
        row["corr_prestige_ideal_merit_tmean_ci"] = m - lo
        row["drift_final"] = 0.5 - row["mean_curiosity_final"]
        rows.append(row)
    return pd.DataFrame(rows)


def choose_part_b_metrics(summary: pd.DataFrame) -> dict:
    """Ruling rule for Part B, from the owner brief:

    strongest downward drift = lowest final mean_curiosity at sigma_c=0.05,
    averaged over the two landscapes; a metric "drifts" when the seed-level
    95% CI on that average sits entirely below the 0.5 founder mean.  If
    both "visibility" and "vis_x_prestige" drift, Part B runs on both.
    """
    s = summary[(summary["sigma_c"] == 0.05) & summary["inherit_curiosity"]]
    per_metric = {}
    for fit, g in s.groupby("fitness"):
        _require(set(g["landscape"]) == {"mgstd5", "noisypr5"},
                 f"{fit}: not both landscapes")
        m = float(g["mean_curiosity_final"].mean())
        ci = float((g["mean_curiosity_final_ci"] ** 2).mean() ** 0.5) / np.sqrt(2)
        per_metric[fit] = {"final_mean_curiosity": m, "ci95": ci,
                           "drifts": bool(m + 1.0 * ci < 0.5)}
    strongest = min(per_metric, key=lambda f: per_metric[f]["final_mean_curiosity"])
    vis_pair = [f for f in ("visibility", "vis_x_prestige")
                if per_metric[f]["drifts"]]
    if len(vis_pair) == 2:
        chosen = vis_pair
        rule = "both visibility metrics drift -> Part B on both"
    else:
        chosen = [strongest]
        rule = "strongest single drifter -> Part B on it alone"
    return {"rule": rule, "chosen": chosen, "per_metric": per_metric}


# ---------------------------------------------------------------- Part B
def part_b_deltas(b: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    """Paired (same-seed) intervention deltas vs the Part-A baseline."""
    t_max = int(b["step"].max())
    rows = []
    for (fit, land), g in b.groupby(["fitness", "landscape"]):
        base = a[(a["fitness"] == fit) & (a["landscape"] == land)
                 & (a["sigma_c"] == 0.05) & (a["inherit_curiosity"])]
        _require(len(base) == 20 * 801, f"baseline {fit}/{land} incomplete")
        base_fin = base[base["step"] == t_max].set_index("agent_seed")
        base_tm = base.groupby("agent_seed")["corr_prestige_ideal_merit"].mean()
        for arm in sorted(g["arm"].unique()):
            ga = g[g["arm"] == arm]
            fin = ga[ga["step"] == t_max].set_index("agent_seed")
            tm = ga.groupby("agent_seed")["corr_prestige_ideal_merit"].mean()
            for outcome in HEADLINE + ["pct_low_curiosity"]:
                if outcome == "corr_prestige_ideal_merit":
                    dv = tm - base_tm
                    lv, bv = tm.to_numpy(), base_tm.to_numpy()
                else:
                    dv = fin[outcome] - base_fin[outcome]
                    lv, bv = fin[outcome].to_numpy(), base_fin[outcome].to_numpy()
                common = dv.dropna()
                _require(len(common) == 20, f"{fit}/{land}/{arm}/{outcome}: "
                             f"{len(common)} paired seeds")
                m, lo, hi = _mean_ci(common.to_numpy())
                lm, _, _ = _mean_ci(lv)
                bm, _, _ = _mean_ci(bv)
                rows.append(dict(fitness=fit, landscape=land, arm=arm,
                                 outcome=outcome, delta=m, ci_lo=lo, ci_hi=hi,
                                 level_intervention=lm, level_baseline=bm,
                                 n=int(len(common))))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["all", "A", "B"])
    args = ap.parse_args()

    if args.part in ("all", "A"):
        cells_a = cell_list_part_a()
        a = load_cells(cells_a)
        traj = part_a_trajectories(a)
        traj.to_csv(ANALYSIS_DIR / "part_a_trajectories.csv", index=False)
        summ = part_a_final_summary(a)
        summ.to_csv(ANALYSIS_DIR / "part_a_final_summary.csv", index=False)
        choice = choose_part_b_metrics(summ)
        (ANALYSIS_DIR / "part_a_metric_choice.json").write_text(
            json.dumps(choice, indent=1))
        print("=== Part A: final mean_curiosity (t=800, sigma_c=0.05, heritable)")
        show = summ[(summ["sigma_c"] == 0.05) & summ["inherit_curiosity"]]
        for _, r in show.iterrows():
            print(f"  {r['fitness']:>20} {r['landscape']:>9}: "
                  f"c_final={r['mean_curiosity_final']:.3f} "
                  f"+-{r['mean_curiosity_final_ci']:.3f} | "
                  f"pct_low={r['pct_low_curiosity_final']:.3f} | "
                  f"harvest={r['percentage_knowledge_harvested_final']:.3f} | "
                  f"corr_tm={r['corr_prestige_ideal_merit_tmean']:+.3f}")
        print("  controls (inherit=False):")
        for _, r in summ[~summ["inherit_curiosity"]].iterrows():
            print(f"  {r['fitness']:>20} {r['landscape']:>9}: "
                  f"c_final={r['mean_curiosity_final']:.3f} "
                  f"+-{r['mean_curiosity_final_ci']:.3f}")
        print(f"=== Part-B metric ruling: {choice['rule']} -> {choice['chosen']}")

    if args.part in ("all", "B"):
        choice = json.loads(
            (ANALYSIS_DIR / "part_a_metric_choice.json").read_text())
        cells_b = cell_list_part_b(choice["chosen"])
        b = load_cells(cells_b)
        cells_a = cell_list_part_a()
        a = load_cells([c for c in cells_a
                        if c["fitness"] in choice["chosen"]
                        and c["sigma_c"] == 0.05 and c["inherit_curiosity"]])
        deltas = part_b_deltas(b, a)
        deltas.to_csv(ANALYSIS_DIR / "part_b_deltas.csv", index=False)
        print("=== Part B: paired deltas vs baseline (20 seeds)")
        for _, r in deltas.iterrows():
            print(f"  {r['fitness']:>15} {r['landscape']:>9} {r['arm']:>16} "
                  f"{r['outcome']:>33}: {r['delta']:+.4f} "
                  f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
