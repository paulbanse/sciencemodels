"""Analysis for the Darwinian curiosity v3 robustness + policy round.

Reads the checkpointed v3 cell CSVs from ``data/darwinian_v3_policy/cells/``
(plus the v1 Part-A/B cells from the MAIN worktree, read-only, as the N=20
references for Q2) and writes, under ``data/darwinian_v3_policy/analysis/``:

  q1_grid.csv          per (design, landscape, policy_x): final-step means
                       and 95% CIs of c_800, sub-cliff share, harvest, Corr
  q1_thresholds.json   per landscape: minimum f_lot* (mixed funding) and
                       maximum alpha* (damped) keeping c_800 >= 0.40, as
                       grid minimum + linear interpolation + 2000-rep
                       seed-bootstrap CI on the interpolated threshold
  q2_n50.csv           per (arm, landscape): N=50 vs N=20 final values
  q3_trajectories.csv  per (arm, landscape, step): seed mean/CI of
                       mean_curiosity over the 1600-step horizon
  q3_final.csv         per (arm, landscape): final values and cliff-crossing
                       statistics over 20 generations

Every number is recomputed from the cell CSVs on each call (ADR-0002).

Run:  python3 scripts/darwinian_curiosity/analyse_v3_robustness_policy.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (str(REPO), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_v3_robustness_policy import (  # noqa: E402
    ANALYSIS_DIR,
    CELLS_DIR,
    GRID_5,
    Q2_ARMS,
    Q3_ARMS,
    THRESHOLD_C,
    cell_list,
)

#: v1 data tree is gitignored, so it lives where the v1 sweep ran (the
#: since-merged v1 worktree), not in the main checkout; candidates in
#: order, read-only.
_MAIN_ROOT = Path(subprocess.run(
    ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
    capture_output=True, text=True, cwd=REPO, check=True).stdout.strip()).parent
_V1_CANDIDATES = [
    _MAIN_ROOT.parent / "wt-darwinian-curiosity" / "data"
    / "darwinian_curiosity_v1" / "cells",
    _MAIN_ROOT / "data" / "darwinian_curiosity_v1" / "cells",
]
V1_CELLS = next((p for p in _V1_CANDIDATES
                 if (p / "A_prestige_mgstd5_s005_inh1.csv").is_file()),
                _V1_CANDIDATES[-1])

OUTCOME_FINAL = ["mean_curiosity", "pct_low_curiosity",
                 "percentage_knowledge_harvested", "corr_prestige_ideal_merit"]
BOOT_REPS = 2000
BOOT_SEED = 20261212


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _mean_ci(v: np.ndarray) -> tuple[float, float]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    m = float(v.mean())
    hw = 1.96 * float(v.std(ddof=1)) / np.sqrt(len(v))
    return m, hw


def load_v3_cells() -> pd.DataFrame:
    frames = []
    for cell in cell_list():
        path = CELLS_DIR / f"{cell['tag']}.csv"
        _require(path.is_file(), f"missing cell file {path.name}")
        d = pd.read_csv(path)
        _require(len(d) == 20 * (cell["steps"] + 1),
                 f"{cell['tag']}: {len(d)} rows")
        for k, v in cell.items():
            d[k] = v
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def load_v1_reference() -> pd.DataFrame:
    """N=20, H=800 references from the v1 tree (same protocol)."""
    _require(V1_CELLS.is_dir(), f"v1 cell tree not found at {V1_CELLS}")
    mapping = {
        "prestige": "A_prestige_{land}_s005_inh1",
        "vis_x_prestige": "A_vis_x_prestige_{land}_s005_inh1",
        "visibility": "A_visibility_{land}_s005_inh1",
        "visibility_lottery": "B_visibility_{land}_lottery_a00",
    }
    frames = []
    for arm, tpl in mapping.items():
        for land in ("mgstd5", "noisypr5"):
            path = V1_CELLS / f"{tpl.format(land=land)}.csv"
            _require(path.is_file(), f"missing v1 reference {path.name}")
            d = pd.read_csv(path)
            d["arm"] = arm
            d["landscape"] = land
            frames.append(d)
    return pd.concat(frames, ignore_index=True)


# ------------------------------------------------------------------- Q1
def q1_grid(d: pd.DataFrame) -> pd.DataFrame:
    q1 = d[d["exp"] == "q1_lottery"]
    t_max = int(q1["step"].max())
    rows = []
    for (design, land), g in q1.groupby(["design", "landscape"]):
        level_col = "alpha" if design == "alpha_damped" else "f_lot"
        for level in GRID_5:
            gl = g[np.isclose(g[level_col], level)]
            _require(len(gl) == 20 * (t_max + 1),
                     f"{design}/{land}/{level}: {len(gl)} rows")
            fin = gl[gl["step"] == t_max]
            row = dict(design=design, landscape=land, level=level,
                       policy_x=level if design == "mixed_funding" else 1.0 - level)
            for outcome in OUTCOME_FINAL:
                m, hw = _mean_ci(fin[outcome].to_numpy())
                row[outcome] = m
                row[f"{outcome}_ci"] = hw
            tm = gl.groupby("agent_seed")["corr_prestige_ideal_merit"].mean()
            m, hw = _mean_ci(tm.to_numpy())
            row["corr_prestige_ideal_merit_tmean"] = m
            row["corr_prestige_ideal_merit_tmean_ci"] = hw
            rows.append(row)
    return pd.DataFrame(rows)


def _interp_threshold(xs: np.ndarray, ys: np.ndarray,
                      target: float = THRESHOLD_C) -> float | None:
    """Linear-interpolated x where the increasing curve y(x) hits target."""
    order = np.argsort(xs)
    xs, ys = np.asarray(xs)[order], np.asarray(ys)[order]
    for i in range(len(xs) - 1):
        y0, y1 = ys[i], ys[i + 1]
        if (y0 - target) * (y1 - target) <= 0 and y1 != y0:
            return float(xs[i] + (target - y0) * (xs[i + 1] - xs[i]) / (y1 - y0))
    return None


def q1_thresholds(grid: pd.DataFrame, d: pd.DataFrame) -> dict:
    """Minimum f_lot* and maximum alpha* keeping c_800 >= 0.40.

    Grid extremum + linear interpolation between the bracketing levels;
    bootstrap CI resamples the 20 seeds of each bracketing cell and
    re-interpolates (deterministic seed).
    """
    rng = np.random.default_rng(BOOT_SEED)
    q1 = d[d["exp"] == "q1_lottery"]
    t_max = int(q1["step"].max())
    out = {}
    for design in ("mixed_funding", "alpha_damped"):
        level_col = "alpha" if design == "alpha_damped" else "f_lot"
        for land in ("mgstd5", "noisypr5"):
            g = grid[(grid["design"] == design) & (grid["landscape"] == land)]
            g = g.sort_values("policy_x")
            xs = g["policy_x"].to_numpy()          # increasing lottery share
            ys = g["mean_curiosity"].to_numpy()
            above = g[g["mean_curiosity"] >= THRESHOLD_C]
            grid_min = (float(above["policy_x"].min())
                        if len(above) else None)
            interp = _interp_threshold(xs, ys)
            # bootstrap over seeds of all five cells
            raw = q1[(q1["design"] == design) & (q1["landscape"] == land)]
            level_vals = {}
            for level in GRID_5:
                fin = raw[np.isclose(raw[level_col], level)
                          & (raw["step"] == t_max)]
                level_vals[level] = fin.groupby(
                    "agent_seed")["mean_curiosity"].first().to_numpy()
            boots = []
            for _ in range(BOOT_REPS):
                yb = np.array([
                    rng.choice(level_vals[level], size=len(level_vals[level]),
                               replace=True).mean()
                    for level in GRID_5])
                xb = np.array([l if design == "mixed_funding" else 1.0 - l
                               for l in GRID_5])
                t_hat = _interp_threshold(xb, yb)
                if t_hat is not None:
                    boots.append(t_hat)
            ci = (None, None)
            if len(boots) >= 100:
                ci = (float(np.percentile(boots, 2.5)),
                      float(np.percentile(boots, 97.5)))
            key = f"{'flot' if design == 'mixed_funding' else 'alpha'}_{land}"
            out[key] = {
                "design": design, "landscape": land,
                "target": THRESHOLD_C,
                "grid_extremum": grid_min,
                "interp": interp,
                "boot_ci95": ci, "boot_reps_used": len(boots),
                "curve_x": xs.tolist(), "curve_c800": ys.tolist(),
            }
    return out


# ------------------------------------------------------------------- Q2
def q2_n50(d: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    t_max = 800
    rows = []
    q2 = d[d["exp"] == "q2_finitesize"]
    for arm in Q2_ARMS:
        for land in ("mgstd5", "noisypr5"):
            fin50 = q2[(q2["design"] == arm) & (q2["landscape"] == land)
                       & (q2["step"] == t_max)]
            fin20 = ref[(ref["arm"] == arm) & (ref["landscape"] == land)
                        & (ref["step"] == t_max)]
            _require(len(fin50) == 20 and len(fin20) == 20,
                     f"Q2 {arm}/{land}: {len(fin50)}/{len(fin20)} finals")
            row = dict(arm=arm, landscape=land)
            for outcome in OUTCOME_FINAL:
                m50, hw50 = _mean_ci(fin50[outcome].to_numpy())
                m20, hw20 = _mean_ci(fin20[outcome].to_numpy())
                row[f"{outcome}_n50"] = m50
                row[f"{outcome}_n50_ci"] = hw50
                row[f"{outcome}_n20"] = m20
                row[f"{outcome}_n20_ci"] = hw20
                row[f"{outcome}_delta"] = m50 - m20
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- Q3
def q3_trajectories(d: pd.DataFrame) -> pd.DataFrame:
    q3 = d[d["exp"] == "q3_longhorizon"]
    rows = []
    for (arm, land, step), g in q3.groupby(["design", "landscape", "step"]):
        m, hw = _mean_ci(g["mean_curiosity"].to_numpy())
        rows.append(dict(arm=arm, landscape=land, step=int(step),
                         value=m, ci_lo=m - hw, ci_hi=m + hw,
                         n=int(g["agent_seed"].nunique())))
    return pd.DataFrame(rows)


def q3_final(d: pd.DataFrame) -> pd.DataFrame:
    q3 = d[d["exp"] == "q3_longhorizon"]
    t_max = int(q3["step"].max())
    rows = []
    for (arm, land), g in q3.groupby(["design", "landscape"]):
        fin = g[g["step"] == t_max]
        row = dict(arm=arm, landscape=land)
        for outcome in OUTCOME_FINAL:
            m, hw = _mean_ci(fin[outcome].to_numpy())
            row[f"{outcome}_final"] = m
            row[f"{outcome}_final_ci"] = hw
        # per-seed first crossing of the Stage-2 cliff
        crossings, ever = [], 0
        for seed, gs in g.groupby("agent_seed"):
            below = gs[gs["mean_curiosity"] <= 0.2]
            if len(below):
                ever += 1
                crossings.append(int(below["step"].min()))
        row["seeds_ever_below_cliff"] = ever
        row["share_seeds_below_cliff"] = ever / 20
        row["mean_first_crossing_step"] = (float(np.mean(crossings))
                                           if crossings else None)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    d = load_v3_cells()
    grid = q1_grid(d)
    grid.to_csv(ANALYSIS_DIR / "q1_grid.csv", index=False)
    thr = q1_thresholds(grid, d)
    (ANALYSIS_DIR / "q1_thresholds.json").write_text(json.dumps(thr, indent=1))
    ref = load_v1_reference()
    q2 = q2_n50(d, ref)
    q2.to_csv(ANALYSIS_DIR / "q2_n50.csv", index=False)
    traj = q3_trajectories(d)
    traj.to_csv(ANALYSIS_DIR / "q3_trajectories.csv", index=False)
    q3f = q3_final(d)
    q3f.to_csv(ANALYSIS_DIR / "q3_final.csv", index=False)

    print("=== Q1: final mean_curiosity by policy intensity (x = lottery share)")
    for (design, land), g in grid.groupby(["design", "landscape"]):
        g = g.sort_values("policy_x")
        pts = " ".join(f"x={r.policy_x:.2f}:c={r.mean_curiosity:.3f}"
                       for r in g.itertuples())
        print(f"  {design:>13} {land:>9}: {pts}")
    print("=== Q1: thresholds (c_800 >= 0.40)")
    for k, v in thr.items():
        print(f"  {k}: grid={v['grid_extremum']} interp={v['interp']} "
              f"boot95={v['boot_ci95']}")
    print("=== Q2: N=50 vs N=20 (final mean_curiosity)")
    for r in q2.itertuples():
        print(f"  {r.arm:>19} {r.landscape:>9}: N20={r.mean_curiosity_n20:.3f}"
              f"+-{r.mean_curiosity_n20_ci:.3f} N50={r.mean_curiosity_n50:.3f}"
              f"+-{r.mean_curiosity_n50_ci:.3f} "
              f"delta={r.mean_curiosity_delta:+.3f}")
    print("=== Q3: 20-generation finals")
    for r in q3f.itertuples():
        print(f"  {r.arm:>17} {r.landscape:>9}: c1600={r.mean_curiosity_final:.3f}"
              f"+-{r.mean_curiosity_final_ci:.3f} "
              f"low={r.pct_low_curiosity_final:.3f} "
              f"cross={r.seeds_ever_below_cliff}/20 "
              f"(mean t={r.mean_first_crossing_step})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
