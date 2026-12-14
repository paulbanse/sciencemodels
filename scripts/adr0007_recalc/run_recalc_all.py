"""Parallel runner recalculating Paper 1 (Figs. 1, 1b, 2-6, 18) and Paper 2 Sec. 4
(Figs. 3, 4, 5) under accepted ADR-0006 + anchored ADR-0007 (§A.1-A.2, P-0014,
Module B B2/B3) for BOTH refill_mode="off" and refill_mode="random_cells".

Outputs CSVs & JSON artifacts into ``data/adr0007_recalc_v1/``.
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
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sciencemodels import landscapes, metrics
from sciencemodels.model import CANONICAL_VANISHING_FACTOR
from scripts.adr0007_recalc.recalc_model import ADR0007Model

OUT_DIR = REPO / "data" / "adr0007_recalc_v1"
GAMMA_CANON = float(CANONICAL_VANISHING_FACTOR)
REFILLS = ("off", "random_cells")


def _landscape_spec(name: str) -> tuple[Any, dict[str, Any]]:
    if name == "mgstd5":
        return landscapes.multipleGaussians, {"std": 5, "number_gaussians": 2, "seed": 1}
    if name == "mg6":
        return landscapes.multipleGaussians, {"std": 5, "number_gaussians": 6, "seed": 1}
    if name == "noisypr5":
        return landscapes.noisyGaussian, {"std": 5, "prop_random": 5, "seed": 1}
    if name == "randominit":
        return landscapes.randominit, {"seed": 1}
    raise ValueError(f"Unknown landscape: {name}")


def _mean_finite(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    return float(fin.mean()) if fin.size > 0 else float("nan")


def _first_step_reaching(series: list[float], threshold: float) -> float:
    for idx, v in enumerate(series, start=1):
        if v >= threshold:
            return float(idx)
    return float("nan")


def _run_one(task: dict[str, Any]) -> dict[str, Any]:
    """Worker entry point executing a single ADR0007Model simulation."""
    fn, gparams = _landscape_spec(task["landscape"])
    gen_fn = landscapes.uniform if task.get("curiosity_dist") == "uniform" else (
        lambda cur, rng, params: cur
    )
    kw: dict[str, Any] = dict(
        n_agents=task.get("n_agents", 20),
        grid_size=20,
        step_limit=task["horizon"],
        epsilon=0.1,
        harvest=0.02,
        use_distance=True,
        initial_curiosity=float(task.get("curiosity", 0.5)),
        cell_init_function=fn,
        generation_params=dict(gparams),
        agent_generation_function=gen_fn,
        agent_seed=int(task["seed"]),
        agent_generation_time=float(task.get("g", 0.0)),
        exit_mode=task.get("exit_mode", "none"),
        tau_max=80,
        vanishing_factor_for_prestige=GAMMA_CANON,
        use_visibility_reward=bool(task.get("use_vis_reward", True)),
        prestige_weight_in_visibility=task.get("delta", None),
        entry_prestige_stock=task.get("entry_stock", "prestige_vanishing"),
        dyadic_mode=task.get("dyadic_mode", "off"),
        dyadic_lambda=float(task.get("dyadic_lambda", 0.0)),
        dyadic_move_pull=float(task.get("dyadic_move_pull", 0.0)),
        credit_sharing=task.get("credit_sharing", "structural"),
        dyadic_visibility_stock=task.get("dyadic_stock", "prestige_visibility_vanishing"),
        refill_mode=task["refill"],
        refill_n_cells=1,
        evo_mode=bool(task.get("evo_mode", False)),
        inherit_curiosity=bool(task.get("inherit_curiosity", True)),
        evaluator_mode=task.get("evaluator_mode", "peer"),
        fitness_omega=float(task.get("fitness_omega", 0.0)),
        fitness_gamma=float(task.get("fitness_gamma", GAMMA_CANON)),
        sigma_c=float(task.get("sigma_c", 0.05)),
        f_lot=float(task.get("f_lot", 0.0)),
        shock_step=task.get("shock_step", None),
        shock_mass=0.50,
        shock_sigma=3.0,
    )

    m = ADR0007Model(**kw)
    H = int(task["horizon"])
    for _ in range(H):
        m.step(True)

    # Compute summary metrics
    row: dict[str, Any] = dict(task["meta"])
    row["seed"] = int(task["seed"])
    row["refill"] = task["refill"]
    row["harvest_success"] = m.harvest_success()
    row["explored_fin"] = float(m.explored_percentage)
    row["c_ideal_tm"] = _mean_finite(m.ts_corr_ideal)
    row["c_ideal_fin"] = float(m.ts_corr_ideal[-1]) if m.ts_corr_ideal else float("nan")
    row["c_van_tm"] = _mean_finite(m.ts_corr_van_ideal)
    row["c_pvis_van_tm"] = _mean_finite(m.ts_corr_pvis_van_ideal)
    row["c_local_tm"] = _mean_finite(m.ts_corr_local)
    row["wedge_tm"] = row["c_local_tm"] - row["c_ideal_tm"]
    row["team_tm"] = _mean_finite(m.ts_team_size)
    row["links_tm"] = _mean_finite([float(x) for x in m.ts_links])
    row["top10_prestige"] = m.top10_share("prestige")
    row["top10_vanishing"] = m.top10_share("prestige_vanishing")
    row["collapse_fin"] = m.collapse_index()
    row["move_rate"] = m._total_moves / max(1, m._total_agent_steps)
    row["ideal_loss_fin"] = float(m.ts_ideal_loss[-1]) if m.ts_ideal_loss else float("nan")
    row["ideal_loss_cum"] = float(sum(m.ts_ideal_loss))
    row["step_10pct"] = _first_step_reaching(m.ts_harvest_success, 0.10)
    row["max_stock_err"] = float(m._max_stock_error)

    if task.get("evo_mode"):
        row["c_fin"] = float(m.ts_mean_c[-1])
        row["c_late80"] = _mean_finite(m.ts_mean_c[-80:])
        row["subcliff_fin"] = float(m.ts_subcliff_share[-1])
        row["subcliff_late80"] = _mean_finite(m.ts_subcliff_share[-80:])
        row["c_t400"] = float(m.ts_mean_c[399]) if len(m.ts_mean_c) >= 400 else float("nan")

    if task.get("shock_step") is not None:
        sh = int(task["shock_step"])
        disc = m._shock_discovery_step
        row["shock_discovered"] = 1.0 if disc is not None else 0.0
        row["shock_latency"] = float(disc - sh) if disc is not None else float(H - sh)
        row["shock_peak_mined_frac"] = float(m._shock_peak_mass_mined) / 0.50
        row["shock_post_harvest"] = float(m._shock_post_harvest_total)

    if task.get("save_series"):
        stride = int(task.get("series_stride", 1))
        row["_ts_harvest"] = m.ts_harvest_success[::stride]
        row["_ts_explored"] = m.ts_explored[::stride]
        row["_ts_mean_c"] = m.ts_mean_c[::stride]
        row["_ts_corr_ideal"] = m.ts_corr_ideal[::stride]
        row["_ts_corr_van"] = m.ts_corr_van_ideal[::stride]

    if task.get("save_snapshot"):
        k_grid = m.grid.properties["knowledge"].data.tolist()
        positions = [[int(a.pos[0]), int(a.pos[1])] for a in m._scientists]
        row["_snapshot"] = {
            "k_grid": k_grid,
            "positions": positions,
            "harvest_success": m.harvest_success(),
            "explored": float(m.explored_percentage),
            "max_cluster": int(round(m.collapse_index() * len(m._scientists))),
        }

    return row


def _run_batch(name: str, tasks: list[dict[str, Any]], workers: int) -> list[dict[str, Any]]:
    t0 = time.time()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for f in as_completed(futs):
            results.append(f.result())
    dt = time.time() - t0
    max_err = max((r.get("max_stock_err", 0.0) for r in results), default=0.0)
    print(
        f"[{name}] {len(results)} runs finished in {dt:.1f}s "
        f"(max random_cells stock err = {max_err:.2e})",
        flush=True,
    )
    return results


def _save_table(out_dir: Path, name: str, rows: list[dict[str, Any]]) -> None:
    clean_rows = []
    series_rows = []
    snapshots = []
    for r in rows:
        rc = {k: v for k, v in r.items() if not k.startswith("_")}
        clean_rows.append(rc)
        if "_ts_harvest" in r:
            series_rows.append({
                "meta": rc,
                "ts_harvest": r["_ts_harvest"],
                "ts_explored": r["_ts_explored"],
                "ts_mean_c": r["_ts_mean_c"],
                "ts_corr_ideal": r["_ts_corr_ideal"],
                "ts_corr_van": r["_ts_corr_van"],
            })
        if "_snapshot" in r:
            snapshots.append({"meta": rc, "snapshot": r["_snapshot"]})

    df = pd.DataFrame(clean_rows)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    _js_default = lambda o: o.item() if hasattr(o, "item") else str(o)
    if series_rows:
        with open(out_dir / f"{name}_series.json", "w") as f:
            json.dump(series_rows, f, default=_js_default)
    if snapshots:
        with open(out_dir / f"{name}_snapshots.json", "w") as f:
            json.dump(snapshots, f, default=_js_default)


def build_all_batches(n_agents: int = 20) -> list[tuple[str, list[dict[str, Any]]]]:
    """Build all 11 recalculation batches for cohort size ``n_agents``.

    Preserves the ADR-0003 canonical 80-step (40-year) career generation by
    scaling baseline entry rate as ``g_base = n_agents / 80.0`` (0.25 at N=20;
    0.625 at N=50), matching scripts/evolution/ and scripts/darwinian_curiosity/.
    """
    batches: list[tuple[str, list[dict[str, Any]]]] = []
    g_base = float(n_agents) / 80.0

    # ------------------------------------------------------------------
    # 1. Paper 1 — Fig. 1 & Fig. 18 (5 tiers x 11 xi x 2 refills x 10 seeds)
    # ------------------------------------------------------------------
    tier_defs = {
        "M0": dict(exit_mode="none", g=0.0, horizon=200, dyadic_mode="off", dyadic_lambda=0.0, dyadic_move_pull=0.0, credit_sharing="structural"),
        "M1_fixed": dict(exit_mode="fixed_span", g=g_base, horizon=400, dyadic_mode="off", dyadic_lambda=0.0, dyadic_move_pull=0.0, credit_sharing="structural"),
        "M1_staggered": dict(exit_mode="age_hazard_staggered", g=g_base, horizon=400, dyadic_mode="off", dyadic_lambda=0.0, dyadic_move_pull=0.0, credit_sharing="structural"),
        "M2_l0": dict(exit_mode="fixed_span", g=g_base, horizon=200, dyadic_mode="logit", dyadic_lambda=0.0, dyadic_move_pull=1.0, credit_sharing="equal_split"),
        "M2_l1": dict(exit_mode="fixed_span", g=g_base, horizon=200, dyadic_mode="logit", dyadic_lambda=1.0, dyadic_move_pull=1.0, credit_sharing="equal_split"),
    }
    t_fig1 = []
    for refill in REFILLS:
        for tname, td in tier_defs.items():
            for xi_int in range(0, 11):
                xi = round(xi_int * 0.1, 1)
                c = round(1.0 - xi, 1)
                for seed in range(10):
                    t_fig1.append(dict(
                        n_agents=n_agents, landscape="mgstd5", curiosity=c, seed=seed, refill=refill,
                        meta={"n_agents": n_agents, "tier": tname, "xi": xi, "curiosity": c},
                        **td,
                    ))
    batches.append(("p1_fig1_fig18", t_fig1))

    # ------------------------------------------------------------------
    # 2. Paper 1 — Fig. 1b (Attraction heatmap: M0 & M1_fixed, 6 xi x 5 delta)
    # ------------------------------------------------------------------
    t_fig1b = []
    for refill in REFILLS:
        for tname, td in [
            ("M0", dict(exit_mode="none", g=0.0)),
            ("M1_fixed", dict(exit_mode="fixed_span", g=g_base)),
        ]:
            for xi in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                c = round(1.0 - xi, 1)
                for delta in (0.0, 0.25, 0.5, 0.75, 1.0):
                    for seed in range(10):
                        t_fig1b.append(dict(
                            n_agents=n_agents, landscape="mgstd5", horizon=200, curiosity=c, delta=delta,
                            seed=seed, refill=refill,
                            meta={"n_agents": n_agents, "tier": tname, "xi": xi, "delta": delta},
                            **td,
                        ))
    batches.append(("p1_fig1b", t_fig1b))

    # ------------------------------------------------------------------
    # 3. Paper 1 — Fig. 2 (Welfare / ideal-merit loss: M1_fixed, 3 g x 2 delta)
    # ------------------------------------------------------------------
    t_fig2 = []
    for refill in REFILLS:
        for g_mult in (0.5, 1.0, 2.0):
            g = round(g_mult * g_base, 6)
            for delta in (0.0, 1.0):
                for xi in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                    c = round(1.0 - xi, 1)
                    for seed in range(10):
                        t_fig2.append(dict(
                            n_agents=n_agents, landscape="mgstd5", horizon=200, curiosity=c, delta=delta,
                            exit_mode="fixed_span", g=g, seed=seed, refill=refill,
                            meta={"n_agents": n_agents, "g_mult": g_mult, "g": g, "delta": delta, "xi": xi},
                        ))
    batches.append(("p1_fig2", t_fig2))

    # ------------------------------------------------------------------
    # 4. Paper 1 — Fig. 3 (Spatial snapshots on Noisy2, M0, t=80)
    # ------------------------------------------------------------------
    t_fig3 = []
    for refill in REFILLS:
        for xi in (0.1, 0.7, 0.9):
            c = round(1.0 - xi, 1)
            t_fig3.append(dict(
                n_agents=n_agents, landscape="noisypr5", horizon=80, curiosity=c, exit_mode="none",
                g=0.0, seed=0, refill=refill, save_snapshot=True,
                meta={"n_agents": n_agents, "xi": xi, "curiosity": c},
            ))
    batches.append(("p1_fig3", t_fig3))

    # ------------------------------------------------------------------
    # 5. Paper 1 — Fig. 4 (Temporal trajectories on Noisy2, M0, H=200)
    # ------------------------------------------------------------------
    t_fig4 = []
    for refill in REFILLS:
        for xi in (0.1, 0.5, 0.7, 0.9):
            c = round(1.0 - xi, 1)
            for seed in range(10):
                t_fig4.append(dict(
                    n_agents=n_agents, landscape="noisypr5", horizon=200, curiosity=c, exit_mode="none",
                    g=0.0, seed=seed, refill=refill, save_series=True, series_stride=2,
                    meta={"n_agents": n_agents, "xi": xi, "curiosity": c},
                ))
    batches.append(("p1_fig4", t_fig4))

    # ------------------------------------------------------------------
    # 6. Paper 1 — Fig. 5 (Mixed U(0,1) vs homogeneous c=0.5 across 4 landscapes)
    # ------------------------------------------------------------------
    t_fig5 = []
    for refill in REFILLS:
        for ls in ("randominit", "mgstd5", "mg6", "noisypr5"):
            for cohort, dist in (("mixed", "uniform"), ("homog_0.5", "fixed")):
                for seed in range(10):
                    t_fig5.append(dict(
                        n_agents=n_agents, landscape=ls, horizon=200, curiosity=0.5, curiosity_dist=dist,
                        exit_mode="none", g=0.0, seed=seed, refill=refill,
                        meta={"n_agents": n_agents, "landscape": ls, "cohort": cohort},
                    ))
    batches.append(("p1_fig5", t_fig5))

    # ------------------------------------------------------------------
    # 7. Paper 1 — Fig. 6 (Closed-cohort equality + 400-step lifecycle, 4 landscapes)
    # ------------------------------------------------------------------
    t_fig6 = []
    for refill in REFILLS:
        for ls in ("randominit", "mgstd5", "mg6", "noisypr5"):
            for c in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                save_s = (c == 0.6)
                for seed in range(10):
                    t_fig6.append(dict(
                        n_agents=n_agents, landscape=ls, horizon=400, curiosity=c, exit_mode="none",
                        g=0.0, seed=seed, refill=refill,
                        save_series=save_s, series_stride=5,
                        meta={"n_agents": n_agents, "landscape": ls, "curiosity": c},
                    ))
    batches.append(("p1_fig6", t_fig6))

    # ------------------------------------------------------------------
    # 8. Paper 2 Sec. 4 — Fig. 3 (Selection bifurcation, H=800, 5 unified §A.2 arms)
    # ------------------------------------------------------------------
    p2_f3_arms = [
        ("omega0_output", dict(inherit_curiosity=True, evaluator_mode="planner", fitness_omega=0.0, fitness_gamma=GAMMA_CANON)),
        ("peer_default", dict(inherit_curiosity=True, evaluator_mode="peer", fitness_omega=0.0, fitness_gamma=GAMMA_CANON)),
        ("omega05_blend", dict(inherit_curiosity=True, evaluator_mode="planner", fitness_omega=0.5, fitness_gamma=GAMMA_CANON)),
        ("omega1_vis", dict(inherit_curiosity=True, evaluator_mode="planner", fitness_omega=1.0, fitness_gamma=GAMMA_CANON)),
        ("control", dict(inherit_curiosity=False, evaluator_mode="peer", fitness_omega=0.0, fitness_gamma=GAMMA_CANON)),
    ]
    t_p2_f3 = []
    for refill in REFILLS:
        for ls in ("mgstd5", "noisypr5"):
            for arm_name, arm_kw in p2_f3_arms:
                for seed in range(15):
                    t_p2_f3.append(dict(
                        n_agents=n_agents, landscape=ls, horizon=800, curiosity=0.5, curiosity_dist="uniform",
                        exit_mode="fixed_span", g=g_base, evo_mode=True, sigma_c=0.05,
                        seed=seed, refill=refill, save_series=True, series_stride=10,
                        meta={"n_agents": n_agents, "landscape": ls, "arm": arm_name},
                        **arm_kw,
                    ))
    batches.append(("p2_fig3", t_p2_f3))

    # ------------------------------------------------------------------
    # 9. Paper 2 Sec. 4 — Fig. 4a (Decay sensitivity at omega=1) & Fig. 4b (Tipping omega*)
    # ------------------------------------------------------------------
    t_p2_f4a = []
    for refill in REFILLS:
        for ls in ("mgstd5", "noisypr5"):
            for gname, gval in (("gamma_0.0", 0.0), ("gamma_0.5", 0.5), ("gamma_0.933", GAMMA_CANON)):
                for seed in range(15):
                    t_p2_f4a.append(dict(
                        n_agents=n_agents, landscape=ls, horizon=800, curiosity=0.5, curiosity_dist="uniform",
                        exit_mode="fixed_span", g=g_base, evo_mode=True, sigma_c=0.05,
                        inherit_curiosity=True, evaluator_mode="planner", fitness_omega=1.0,
                        fitness_gamma=gval, seed=seed, refill=refill,
                        save_series=True, series_stride=10,
                        meta={"n_agents": n_agents, "landscape": ls, "gamma_label": gname, "gamma": gval},
                    ))
    batches.append(("p2_fig4a", t_p2_f4a))

    t_p2_f4b = []
    for refill in REFILLS:
        for ls in ("mgstd5", "noisypr5"):
            for w_int in range(0, 11):
                omega = round(w_int * 0.1, 1)
                for seed in range(15):
                    t_p2_f4b.append(dict(
                        n_agents=n_agents, landscape=ls, horizon=800, curiosity=0.5, curiosity_dist="uniform",
                        exit_mode="fixed_span", g=g_base, evo_mode=True, sigma_c=0.05,
                        inherit_curiosity=True, evaluator_mode="planner", fitness_omega=omega,
                        fitness_gamma=GAMMA_CANON, seed=seed, refill=refill,
                        meta={"n_agents": n_agents, "landscape": ls, "omega": omega},
                    ))
    batches.append(("p2_fig4b", t_p2_f4b))

    # ------------------------------------------------------------------
    # 10. Paper 2 Sec. 4 — Fig. 5 (Paradigm-shift shock at t=400, H=800)
    # ------------------------------------------------------------------
    p2_f5_arms = [
        ("omega0_output", dict(inherit_curiosity=True, evaluator_mode="planner", fitness_omega=0.0, fitness_gamma=GAMMA_CANON, f_lot=0.0)),
        ("control", dict(inherit_curiosity=False, evaluator_mode="peer", fitness_omega=0.0, fitness_gamma=GAMMA_CANON, f_lot=0.0)),
        ("peer_default", dict(inherit_curiosity=True, evaluator_mode="peer", fitness_omega=0.0, fitness_gamma=GAMMA_CANON, f_lot=0.0)),
        ("omega05_blend", dict(inherit_curiosity=True, evaluator_mode="planner", fitness_omega=0.5, fitness_gamma=GAMMA_CANON, f_lot=0.0)),
        ("omega1_vis_g933", dict(inherit_curiosity=True, evaluator_mode="planner", fitness_omega=1.0, fitness_gamma=GAMMA_CANON, f_lot=0.0)),
        ("omega1_vis_g0", dict(inherit_curiosity=True, evaluator_mode="planner", fitness_omega=1.0, fitness_gamma=0.0, f_lot=0.0)),
        ("omega1_lottery", dict(inherit_curiosity=True, evaluator_mode="planner", fitness_omega=1.0, fitness_gamma=GAMMA_CANON, f_lot=1.0)),
    ]
    t_p2_f5 = []
    for refill in REFILLS:
        for ls in ("mgstd5", "noisypr5"):
            for arm_name, arm_kw in p2_f5_arms:
                for seed in range(15):
                    t_p2_f5.append(dict(
                        n_agents=n_agents, landscape=ls, horizon=800, curiosity=0.5, curiosity_dist="uniform",
                        exit_mode="fixed_span", g=g_base, evo_mode=True, sigma_c=0.05,
                        shock_step=400, seed=seed, refill=refill,
                        meta={"n_agents": n_agents, "landscape": ls, "arm": arm_name},
                        **arm_kw,
                    ))
    batches.append(("p2_fig5", t_p2_f5))

    return batches


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ADR-0007 recalculation suite.")
    parser.add_argument("--n-agents", type=int, default=20, help="Initial cohort size N (default: 20)")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (default: data/adr0007_recalc_v1 or _n<N>)")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (
        OUT_DIR if args.n_agents == 20 else REPO / "data" / f"adr0007_recalc_v1_n{args.n_agents}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = args.workers
    batches = build_all_batches(n_agents=args.n_agents)
    total_runs = sum(len(t) for _, t in batches)
    print(
        f"Launching ADR-0007 recalculation suite (N={args.n_agents}, g_base={args.n_agents/80.0:.3f}): "
        f"{len(batches)} batches, {total_runs} runs on {workers} workers -> {out_dir}",
        flush=True,
    )
    t_all = time.time()
    for name, tasks in batches:
        csv_path = out_dir / f"{name}.csv"
        needs_snap = any(t.get("save_snapshot") for t in tasks)
        needs_ser = any(t.get("save_series") for t in tasks)
        have_all = (
            csv_path.exists()
            and (not needs_snap or (out_dir / f"{name}_snapshots.json").exists())
            and (not needs_ser or (out_dir / f"{name}_series.json").exists())
        )
        if have_all:
            print(f"[{name}] already completed on disk — skipping", flush=True)
            continue
        rows = _run_batch(name, tasks, workers)
        _save_table(out_dir, name, rows)
    print(f"ALL {total_runs} RUNS COMPLETED in {time.time() - t_all:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
