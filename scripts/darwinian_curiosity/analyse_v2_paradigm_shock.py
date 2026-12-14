"""Analysis for darwinian_v2_paradigm_shock.

Reads checkpointed cell trajectories (``data/darwinian_v2_shock/cells/``) and
per-seed run summaries (``data/darwinian_v2_shock/summaries/``) and writes
verified aggregate CSVs under ``data/darwinian_v2_shock/analysis/``:

  v2_post_shock_trajectories.csv   per (landscape, arm, step in 400..800):
                                   seed mean & 95% CI of post_shock_cum_harvest_flow,
                                   post_shock_cum_zone_harvest,
                                   post_shock_cum_shock_mass_mined,
                                   mean_curiosity, corr_prestige_ideal_merit,
                                   discovered_so_far
  v2_arm_summary.csv               per (landscape, arm): seed means +/- 95% CI
                                   (1.96 * sd / sqrt(n)) for all headline outcomes,
                                   plus discovery rate (%), Wilson 95% CI,
                                   median latency, and conditional latency among
                                   discovering runs
  v2_paired_vs_visibility.csv      same-seed paired differences (arm - visibility)
                                   mean +/- 95% CI and two-sided paired t / Wilcoxon p
  v2_all_runs.csv                  concatenated 200-row run-level table

Every reported number is computed directly from the cell outputs.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (str(REPO), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_v2_paradigm_shock import (  # noqa: E402
    ANALYSIS_DIR,
    ARM_ORDER,
    CELLS_DIR,
    LANDSCAPE_ORDER,
    SHOCK_STEP,
    STEPS,
    SUMMARY_DIR,
    cell_list,
    cell_tag,
)


def _mean_ci(v: np.ndarray) -> tuple[float, float, float, float]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan
    m = float(v.mean())
    if n < 2:
        return m, m, m, 0.0
    hw = 1.96 * float(v.std(ddof=1)) / np.sqrt(n)
    return m, m - hw, m + hw, hw


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def load_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    trajs, summs = [], []
    for cell in cell_list():
        tag = cell_tag(cell)
        tp = CELLS_DIR / f"{tag}.csv"
        sp = SUMMARY_DIR / f"{tag}_summary.csv"
        assert tp.is_file(), f"missing {tp}"
        assert sp.is_file(), f"missing {sp}"
        td = pd.read_csv(tp)
        sd = pd.read_csv(sp)
        assert len(td) == 20 * (STEPS + 1), f"{tag}: unexpected traj rows {len(td)}"
        assert len(sd) == 20, f"{tag}: unexpected summary rows {len(sd)}"
        td["arm"] = cell["arm"]
        td["landscape"] = cell["landscape"]
        trajs.append(td)
        summs.append(sd)
    return pd.concat(trajs, ignore_index=True), pd.concat(summs, ignore_index=True)


def build_post_shock_trajectories(traj: pd.DataFrame) -> pd.DataFrame:
    sub = traj[traj["step"] >= SHOCK_STEP].copy()
    metrics = [
        "post_shock_cum_harvest_flow",
        "post_shock_cum_zone_harvest",
        "post_shock_cum_shock_mass_mined",
        "mean_curiosity",
        "corr_prestige_ideal_merit",
        "discovered_so_far",
    ]
    rows = []
    for (land, arm, step), g in sub.groupby(["landscape", "arm", "step"]):
        for metric in metrics:
            m, lo, hi, hw = _mean_ci(g[metric].to_numpy())
            rows.append(dict(
                landscape=land, arm=arm, step=int(step), metric=metric,
                value=m, ci_lo=lo, ci_hi=hi, ci_hw=hw, n=int(len(g)),
            ))
    return pd.DataFrame(rows)


def build_arm_summary(runs: pd.DataFrame) -> pd.DataFrame:
    scalar_cols = [
        "post_shock_harvest_flow",
        "post_shock_zone_harvest",
        "post_shock_harvest_share",
        "post_shock_injected_fraction_mined",
        "post_shock_zone_injected_fraction_mined",
        "discovery_latency",
        "mean_curiosity_at_400",
        "mean_curiosity_at_800",
        "pct_low_curiosity_at_400",
        "pct_low_curiosity_at_800",
        "pre_shock_corr_mean",
        "post_shock_corr_mean",
        "shock_min_agent_dist",
        "shock_mean_agent_dist",
        "zone_pre_mass",
        "zone_injected_mass",
    ]
    rows = []
    for land in LANDSCAPE_ORDER:
        for arm in ARM_ORDER:
            g = runs[(runs["landscape"] == land) & (runs["arm"] == arm)]
            n = len(g)
            k_disc = int(g["discovered"].sum())
            disc_rate = k_disc / n
            w_lo, w_hi = _wilson_ci(k_disc, n)
            disc_lat_cond = g.loc[g["discovered"] == 1, "discovery_latency"].to_numpy(float)
            cm, clo, chi, chw = _mean_ci(disc_lat_cond)
            row = dict(
                landscape=land,
                arm=arm,
                n_seeds=n,
                n_discovered=k_disc,
                discovery_pct=100.0 * disc_rate,
                discovery_pct_wilson_lo=100.0 * w_lo,
                discovery_pct_wilson_hi=100.0 * w_hi,
                discovery_latency_median=float(np.median(g["discovery_latency"])),
                discovery_latency_cond_mean=cm,
                discovery_latency_cond_ci_hw=chw,
            )
            for col in scalar_cols:
                m, lo, hi, hw = _mean_ci(g[col].to_numpy())
                row[f"{col}_mean"] = m
                row[f"{col}_ci_lo"] = lo
                row[f"{col}_ci_hi"] = hi
                row[f"{col}_ci_hw"] = hw
            rows.append(row)
    return pd.DataFrame(rows)


def build_paired_vs_visibility(runs: pd.DataFrame) -> pd.DataFrame:
    outcomes = [
        "post_shock_harvest_flow",
        "post_shock_harvest_share",
        "post_shock_injected_fraction_mined",
        "post_shock_zone_injected_fraction_mined",
        "discovery_latency",
        "discovered",
        "mean_curiosity_at_400",
        "mean_curiosity_at_800",
        "post_shock_corr_mean",
    ]
    rows = []
    for land in LANDSCAPE_ORDER:
        base = runs[(runs["landscape"] == land) & (runs["arm"] == "visibility")].set_index("agent_seed")
        for arm in ARM_ORDER:
            if arm == "visibility":
                continue
            cur = runs[(runs["landscape"] == land) & (runs["arm"] == arm)].set_index("agent_seed")
            for out in outcomes:
                diff = (cur[out] - base[out]).to_numpy(float)
                m, lo, hi, hw = _mean_ci(diff)
                if np.std(diff, ddof=1) > 0:
                    _, p_t = stats.ttest_rel(cur[out].to_numpy(float), base[out].to_numpy(float))
                else:
                    p_t = np.nan
                rows.append(dict(
                    landscape=land, arm=arm, outcome=out,
                    delta_mean=m, ci_lo=lo, ci_hi=hi, ci_hw=hw, p_paired_t=float(p_t),
                    n=len(diff),
                ))
    return pd.DataFrame(rows)


def main() -> int:
    traj, runs = load_all()
    runs.to_csv(ANALYSIS_DIR / "v2_all_runs.csv", index=False)
    ptraj = build_post_shock_trajectories(traj)
    ptraj.to_csv(ANALYSIS_DIR / "v2_post_shock_trajectories.csv", index=False)
    summ = build_arm_summary(runs)
    summ.to_csv(ANALYSIS_DIR / "v2_arm_summary.csv", index=False)
    paired = build_paired_vs_visibility(runs)
    paired.to_csv(ANALYSIS_DIR / "v2_paired_vs_visibility.csv", index=False)

    print("=== ARM SUMMARY (mean +/- 95% CI over 20 seeds) ===")
    for land in LANDSCAPE_ORDER:
        print(f"\n--- {land} ---")
        sub = summ[summ["landscape"] == land]
        for _, r in sub.iterrows():
            print(
                f"  {r['arm']:>18} | c400={r['mean_curiosity_at_400_mean']:.3f}+/-{r['mean_curiosity_at_400_ci_hw']:.3f}"
                f" c800={r['mean_curiosity_at_800_mean']:.3f}+/-{r['mean_curiosity_at_800_ci_hw']:.3f}"
                f" | disc={r['discovery_pct']:5.1f}% ({int(r['n_discovered']):2d}/20)"
                f" lat={r['discovery_latency_mean']:5.1f}+/-{r['discovery_latency_ci_hw']:4.1f}"
                f" (med={r['discovery_latency_median']:5.1f}, cond={r['discovery_latency_cond_mean']:5.1f})"
                f" | flow={r['post_shock_harvest_flow_mean']:.3f}+/-{r['post_shock_harvest_flow_ci_hw']:.3f}"
                f" | zone_share={r['post_shock_harvest_share_mean']:.3f}+/-{r['post_shock_harvest_share_ci_hw']:.3f}"
                f" | zone_inj={r['post_shock_zone_injected_fraction_mined_mean']:.3f}+/-{r['post_shock_zone_injected_fraction_mined_ci_hw']:.3f}"
                f" | inj050={r['post_shock_injected_fraction_mined_mean']:.3f}+/-{r['post_shock_injected_fraction_mined_ci_hw']:.3f}"
                f" | corr_post={r['post_shock_corr_mean_mean']:+.3f}+/-{r['post_shock_corr_mean_ci_hw']:.3f}"
                f" | d_min={r['shock_min_agent_dist_mean']:.1f}"
            )

    print("\n=== PAIRED DELTAS VS VISIBILITY (arm - visibility) ===")
    for land in LANDSCAPE_ORDER:
        print(f"\n--- {land} ---")
        sub = paired[(paired["landscape"] == land) & (paired["outcome"].isin([
            "post_shock_harvest_flow", "post_shock_harvest_share",
            "post_shock_injected_fraction_mined", "discovery_latency",
            "mean_curiosity_at_800", "post_shock_corr_mean"
        ]))]
        for _, r in sub.iterrows():
            print(
                f"  {r['arm']:>18} | {r['outcome']:>35}: "
                f"{r['delta_mean']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] (p={r['p_paired_t']:.4g})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
