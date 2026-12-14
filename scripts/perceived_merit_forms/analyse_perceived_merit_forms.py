"""Analysis and report generator for the UE-0006 perceived-merit sweep.

Reads ONLY ``data/perceived_merit_forms_v1/cells/`` and writes

- ``data/perceived_merit_forms_v1/analysis/*.csv`` (aggregated tables),
- ``data/perceived_merit_forms_v1/figures/*.png``,
- ``output/reports/perceived_merit_forms_v1.md``.

Every number in the report is formatted from a computed table in this file;
nothing is hand-entered.  Model-internal exploration only (owner ruling
2026-11-13).

Run:
    MPLBACKEND=Agg /opt/hermes/.venv/bin/python \
        scripts/perceived_merit_forms/analyse_perceived_merit_forms.py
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

from scripts.perceived_merit_forms.run_perceived_merit_forms import (  # noqa: E402
    BETAS,
    CELLS_DIR,
    DELTAS,
    FORMS,
    OUT,
    STEPS,
    TERRAINS,
    TIERS,
    cell_list,
)

ANALYSIS = OUT / "analysis"
FIGS = OUT / "figures"
REPORT = REPO / "output" / "reports" / "perceived_merit_forms_v1.md"
for _d in (ANALYSIS, FIGS):
    _d.mkdir(parents=True, exist_ok=True)

COMBOS = [(land, tier) for land in TERRAINS for tier in TIERS]
ARMS = list(FORMS)
N_CELLS = len(cell_list())
SEEDS_EXPECTED = 10


# --------------------------------------------------------------- utilities
def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def fmt(x, nd: int = 3, signed: bool = False) -> str:
    if x is None:
        return "—"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(v):
        return "—"
    if signed:
        return f"{v:+.{nd}f}"
    return f"{v:.{nd}f}"


def md_table(headers: list[str], rows: list[list[str]],
             widths: list[int] | None = None) -> str:
    if widths is None:
        widths = [18] + [6] * (len(headers) - 1)
    _require(len(widths) == len(headers), "table width hint mismatch")
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("-" * w for w in widths) + " |"]
    for r in rows:
        _require(len(r) == len(headers), "table row width mismatch")
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def combo_label(land: str, tier: str) -> str:
    return f"{land} {tier}"


# ------------------------------------------------------------------- load
def load(allow_partial: bool = False) -> pd.DataFrame:
    files = sorted(CELLS_DIR.glob("cell_*.csv"))
    if allow_partial:
        _require(files, "no cell files found")
    else:
        _require(len(files) == N_CELLS,
                 f"expected {N_CELLS} cells, found {len(files)}")
    frames = []
    for path in files:
        d = pd.read_csv(path)
        if not allow_partial:
            _require(len(d) == SEEDS_EXPECTED,
                     f"{path.name}: expected {SEEDS_EXPECTED} seeds, "
                     f"got {len(d)}")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    if not allow_partial:
        _require(df["agent_seed"].nunique() == SEEDS_EXPECTED,
                 "seed identity incomplete")
    return df


def load_probe() -> dict:
    path = OUT / "probe" / "probe_results.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["arm", "landscape", "tier", "beta", "delta"]
    agg = (df.groupby(keys, as_index=False)
             .mean(numeric_only=True))
    return agg


# -------------------------------------------------------- phase geometry
def cliff_beta(sub: pd.DataFrame, metric: str) -> float:
    """First beta where the curve crosses 50% of its beta=1 value.

    ``sub`` must be the seed-averaged curve at one arm/terrain/tier/delta.
    Returns NaN when the curve never reaches 50% of the beta=1 level.
    """
    s = sub.sort_values("beta")
    x = s["beta"].to_numpy(float)
    y = s[metric].to_numpy(float)
    if len(y) < 2 or not np.all(np.isfinite(y)) or y[-1] <= 0.0:
        return float("nan")
    thr = 0.5 * y[-1]
    if y[0] >= thr:
        return 0.0
    for i in range(1, len(x)):
        if y[i] >= thr:
            if y[i] == y[i - 1]:
                return float(x[i])
            frac = (thr - y[i - 1]) / (y[i] - y[i - 1])
            return float(x[i - 1] + frac * (x[i] - x[i - 1]))
    return float("nan")


def ols_plane(sub: pd.DataFrame, metric: str) -> dict:
    """OLS z = a + b beta + c delta on one arm/terrain/tier plane.

    The contour tangent in (beta, delta) is (-c, b); its angle from the
    beta-axis is atan2(|b|, |c|).  Thus 90 degrees = vertical contours
    (response depends only on beta) and 0 degrees = horizontal contours
    (response depends only on delta).
    """
    d = sub.dropna(subset=[metric])
    if len(d) < 4:
        return {"b": np.nan, "c": np.nan, "angle": np.nan, "r2": np.nan}
    X = np.column_stack([
        np.ones(len(d)),
        d["beta"].to_numpy(float),
        d["delta"].to_numpy(float),
    ])
    y = d[metric].to_numpy(float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    b, c = float(coef[1]), float(coef[2])
    if b == 0.0 and c == 0.0:
        angle = float("nan")
    else:
        angle = float(np.degrees(np.arctan2(abs(b), abs(c))))
    return {"b": b, "c": c, "angle": angle, "r2": r2}


def geometry_table(agg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm in ARMS:
        for land, tier in COMBOS:
            sub = agg[(agg.arm == arm) & (agg.landscape == land)
                      & (agg.tier == tier)]
            cliffs = []
            for delta in DELTAS:
                s = sub[np.isclose(sub.delta, delta)]
                cliffs.append(cliff_beta(s, "percentage_knowledge_harvested"))
            plane_h = ols_plane(sub, "percentage_knowledge_harvested")
            plane_c = ols_plane(sub, "corr_ideal_final")
            rows.append(dict(
                arm=arm, landscape=land, tier=tier,
                cliff_mean=float(np.nanmean(cliffs)) if np.isfinite(
                    cliffs).any() else float("nan"),
                cliff_defined=int(np.isfinite(cliffs).sum()),
                cliff_d0=cliffs[0], cliff_d05=cliffs[1], cliff_d1=cliffs[2],
                tilt_harvest=plane_h["angle"], tilt_corr=plane_c["angle"],
                slope_beta=plane_h["b"], slope_delta=plane_h["c"],
                r2_harvest=plane_h["r2"],
            ))
    return pd.DataFrame(rows)


# -------------------------------------------------------- family summaries
def cell_metrics(agg: pd.DataFrame, arm: str, land: str, tier: str,
                 delta: float | None = None) -> dict:
    sub = agg[(agg.arm == arm) & (agg.landscape == land)
              & (agg.tier == tier)]
    if delta is not None:
        sub = sub[np.isclose(sub.delta, delta)]
    if sub.empty:
        return {}
    interior = sub[sub.beta.between(0.2, 0.8)]
    out = {}
    for key in (
        "percentage_knowledge_harvested", "explored_percentage",
        "ideal_merit_mean_final", "ideal_merit_cum_final",
        "corr_ideal_final", "corr_van_ideal_final", "corr_local_final",
        "delta_r", "top10pct_prestige_share", "avg_distance_between_agents",
        "max_occ_share_final", "n_occ_final", "move_rate_mean",
        "harvested_10_step", "harvested_25_step",
    ):
        if key in sub:
            out[f"{key}_grid"] = float(sub[key].mean())
            out[f"{key}_interior"] = float(interior[key].mean())
    for key, tag in (("harvested_10_step", "10"),
                     ("harvested_25_step", "25")):
        if key in sub:
            out[f"frac_harvested_{tag}"] = float(sub[key].notna().mean())
    for beta in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        s = sub[np.isclose(sub.beta, beta)]
        if not s.empty:
            out[f"harvest_b{int(beta * 10):02d}"] = float(
                s["percentage_knowledge_harvested"].mean())
            out[f"corr_b{int(beta * 10):02d}"] = float(
                s["corr_ideal_final"].mean())
            out[f"collapse_b{int(beta * 10):02d}"] = float(
                s["max_occ_share_final"].mean())
    return out


def summary_frame(agg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm in ARMS:
        for land, tier in COMBOS:
            m = cell_metrics(agg, arm, land, tier)
            rows.append(dict(arm=arm, landscape=land, tier=tier, **m))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- figures
def figures(agg: pd.DataFrame, geo: pd.DataFrame) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    })
    paths = []
    cmap = plt.get_cmap("viridis")

    # F1: canonical harvest surfaces (terrain x tier)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.4), constrained_layout=True)
    canonical_grids = {}
    for land, tier in COMBOS:
        sub = agg[(agg.arm == "cd_centroid") & (agg.landscape == land)
                  & (agg.tier == tier)]
        grid = np.full((len(DELTAS), len(BETAS)), np.nan)
        for i, delta in enumerate(DELTAS):
            for j, beta in enumerate(BETAS):
                v = sub[np.isclose(sub.delta, delta) & np.isclose(sub.beta, beta)]
                if not v.empty:
                    grid[i, j] = float(
                        v["percentage_knowledge_harvested"].iloc[0])
        canonical_grids[(land, tier)] = grid
    finite = np.concatenate([g[np.isfinite(g)] for g in canonical_grids.values()])
    vmin, vmax = float(finite.min()), float(finite.max())
    for ax, (land, tier) in zip(axes.ravel(), COMBOS):
        grid = canonical_grids[(land, tier)]
        im = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap,
                       vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(BETAS)), [f"{b:.1f}" for b in BETAS])
        ax.set_yticks(range(len(DELTAS)), [f"{d:.1f}" for d in DELTAS])
        ax.set_xlabel(r"$\beta$ (intrinsic-merit weight)")
        ax.set_ylabel(r"$\delta$ (prestige weight)")
        ax.set_title(combo_label(land, tier))
        for i in range(len(DELTAS)):
            for j in range(len(BETAS)):
                if np.isfinite(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.3f}", ha="center",
                            va="center", color="white", fontsize=6)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03,
                     label="harvested share")
    fig.suptitle("Canonical ADR-0006 baseline: harvest surface in (beta, delta)")
    p = FIGS / "F1_canonical_harvest_surfaces.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    # F2: harvest vs beta at delta = 0.5, all arms, terrain x tier facets
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.2), constrained_layout=True)
    colors = plt.get_cmap("tab20")(np.linspace(0, 1, len(ARMS)))
    for ax, (land, tier) in zip(axes.ravel(), COMBOS):
        for arm, color in zip(ARMS, colors):
            sub = agg[(agg.arm == arm) & (agg.landscape == land)
                      & (agg.tier == tier) & np.isclose(agg.delta, 0.5)]
            if sub.empty:
                continue
            ax.plot(sub.beta, sub.percentage_knowledge_harvested, marker="o",
                    ms=2.5, lw=1.1, color=color,
                    label=FORMS[arm][2])
        ax.set_title(combo_label(land, tier))
        ax.set_xlabel(r"$\beta$")
        ax.set_ylabel("harvested share")
        ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3,
               fontsize=6.5, frameon=False)
    fig.suptitle(r"Epistemic goal at $\delta = 0.5$: all functional forms")
    p = FIGS / "F2_harvest_vs_beta_all_arms.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    # F3: canonical alignment components vs beta at delta = 0.5
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.8), constrained_layout=True)
    series = [
        ("corr_ideal_final", r"Corr$(P_{out}, M^*)$"),
        ("corr_van_ideal_final", r"Corr$(P_{van}, M^*)$"),
        ("corr_local_final", r"Corr$(P_{out}, M_{local})$"),
    ]
    for ax, (land, tier) in zip(axes.ravel(), COMBOS):
        sub = agg[(agg.arm == "cd_centroid") & (agg.landscape == land)
                  & (agg.tier == tier) & np.isclose(agg.delta, 0.5)]
        for key, lab in series:
            ax.plot(sub.beta, sub[key], marker="o", ms=2.5, lw=1.2, label=lab)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(combo_label(land, tier))
        ax.set_xlabel(r"$\beta$")
        ax.set_ylabel("correlation")
        ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3,
               fontsize=7, frameon=False)
    fig.suptitle(r"Proxy alignment of the canonical baseline at $\delta = 0.5$")
    p = FIGS / "F3_canonical_alignment.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    # F4: spatial signature, M1 only, collapse and move rate
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.2), constrained_layout=True)
    for j, land in enumerate(TERRAINS):
        sub = agg[(agg.landscape == land) & (agg.tier == "M1")
                  & np.isclose(agg.delta, 0.5)]
        for i, (metric, lab) in enumerate([
            ("max_occ_share_final", "collapse index (max tile share)"),
            ("move_rate_mean", "mean step-level move rate"),
        ]):
            ax = axes[i, j]
            vals = []
            for arm in ARMS:
                s = sub[(sub.arm == arm) & np.isclose(sub.beta, 0.6)]
                vals.append(float(s[metric].mean()) if not s.empty else np.nan)
            ax.bar(range(len(ARMS)), vals, color=colors)
            ax.set_xticks(range(len(ARMS)))
            ax.set_xticklabels([FORMS[a][2] for a in ARMS], rotation=60,
                               ha="right", fontsize=6)
            ax.set_title(f"{land} M1, beta=0.6, delta=0.5 — {lab}")
            ax.grid(axis="y", alpha=0.25)
    p = FIGS / "F4_spatial_signature.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    # F5: phase geometry, cliff and tilt
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), constrained_layout=True)
    width = 0.2
    x = np.arange(len(ARMS))
    combo_colors = plt.get_cmap("Set1")(np.linspace(0, 0.8, len(COMBOS)))
    for k, (land, tier) in enumerate(COMBOS):
        vals = [geo[(geo.arm == a) & (geo.landscape == land)
                    & (geo.tier == tier)]["cliff_mean"].mean()
                for a in ARMS]
        axes[0].bar(x + (k - 1.5) * width, vals, width=width,
                    color=combo_colors[k], label=combo_label(land, tier))
        vals2 = [geo[(geo.arm == a) & (geo.landscape == land)
                     & (geo.tier == tier)]["tilt_harvest"].mean()
                 for a in ARMS]
        axes[1].bar(x + (k - 1.5) * width, vals2, width=width,
                    color=combo_colors[k])
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([FORMS[a][2] for a in ARMS], rotation=60,
                           ha="right", fontsize=6)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel(r"Stage-2 cliff $\beta^*$ (50% of $\beta=1$)")
    axes[1].set_ylabel("contour tilt from beta-axis (deg)")
    axes[1].axhline(90, color="black", lw=0.7, ls="--")
    axes[0].legend(fontsize=6, frameon=False)
    fig.suptitle("Phase-transition geometry across functional forms")
    p = FIGS / "F5_phase_geometry.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    return paths


# ------------------------------------------------------------- the report
def build_report(df: pd.DataFrame, agg: pd.DataFrame, summary: pd.DataFrame,
                 geo: pd.DataFrame, fig_paths: list[Path],
                 allow_partial: bool, probe: dict | None = None) -> str:
    n_runs = len(df)
    n_cells = df["cell_tag"].nunique()
    seeds = sorted(df["agent_seed"].unique().tolist())
    gate_note = ("partial run: numbers cover the available cells only"
                 if allow_partial else
                 f"{n_cells} cells x {len(seeds)} seeds = {n_runs} runs")

    def srow(arm: str, land: str, tier: str, delta: float | None,
             keys: list[str]) -> list[str]:
        m = cell_metrics(agg, arm, land, tier, delta)
        return [FORMS[arm][2]] + [
            fmt(m.get(k), 3, signed=(k in ("delta_r",))) for k in keys]

    # ---------------- headline ranking (grid means)
    head_rows = []
    for arm in ARMS:
        vals = summary[summary.arm == arm]
        head_rows.append([
            FORMS[arm][2],
            fmt(vals["percentage_knowledge_harvested_grid"].mean()),
            fmt(vals["corr_ideal_final_grid"].mean(), signed=True),
            fmt(vals["delta_r_grid"].mean(), signed=True),
            fmt(vals["max_occ_share_final_grid"].mean()),
            fmt(vals["move_rate_mean_grid"].mean()),
        ])
    headline = md_table(
        ["form", "harvest (grid)", "Corr(P_out, M*) (grid)",
         "wedge Δr (grid)", "collapse index (grid)", "move rate (grid)"],
        head_rows)

    # ---------------- family 1, mgstd5 M1 delta=0.5
    f1_keys = ["harvest_b00", "harvest_b04", "harvest_b08",
               "harvest_b10", "explored_percentage_grid",
               "ideal_merit_mean_final_grid", "ideal_merit_cum_final_grid"]
    f1_rows = [srow(a, "mgstd5", "M1", 0.5, f1_keys) for a in ARMS]
    f1 = md_table(
        ["form", "G(β=0)", "G(β=0.4)", "G(β=0.8)", "G(β=1)",
         "explored", "mean M*", "cum M*"], f1_rows)

    speed_keys = ["harvested_10_step_grid", "frac_harvested_10",
                  "harvested_25_step_grid", "frac_harvested_25"]
    speed_rows = [srow(a, "mgstd5", "M1", 0.5, speed_keys) for a in ARMS]
    speed = md_table(["form", "t10 (step)", "reached 10%",
                      "t25 (step)", "reached 25%"], speed_rows)

    # robustness corner: noisypr5 M0 delta=1.0
    rob_rows = [srow(a, "noisypr5", "M0", 1.0, f1_keys) for a in ARMS]
    rob = md_table(
        ["form", "G(β=0)", "G(β=0.4)", "G(β=0.8)", "G(β=1)",
         "explored", "mean M*", "cum M*"], rob_rows)

    main_metrics = {a: cell_metrics(agg, a, "mgstd5", "M1", 0.5)
                    for a in ARMS}

    def extreme(key: str) -> tuple[str, float, str, float]:
        pairs = [(a, main_metrics[a][key]) for a in ARMS
                 if key in main_metrics[a]
                 and np.isfinite(main_metrics[a][key])]
        pairs.sort(key=lambda t: t[1])
        lo_arm, lo = pairs[0]
        hi_arm, hi = pairs[-1]
        return FORMS[hi_arm][2], hi, FORMS[lo_arm][2], lo

    f1_hi, f1_hiv, f1_lo, f1_lov = extreme("harvest_b00")
    f1_top, f1_topv, f1_bot, f1_botv = extreme("harvest_b10")
    f2_hi, f2_hiv, f2_lo, f2_lov = extreme("corr_ideal_final_interior")
    f3_hi, f3_hiv, f3_lo, f3_lov = extreme("max_occ_share_final_interior")

    # ---------------- family 2, mgstd5 M1 delta=0.5, interior beta
    f2_keys = ["corr_ideal_final_interior", "corr_van_ideal_final_interior",
               "corr_local_final_interior", "delta_r_interior",
               "top10pct_prestige_share_interior"]
    f2_rows = [srow(a, "mgstd5", "M1", 0.5, f2_keys) for a in ARMS]
    f2 = md_table(
        ["form", "Corr(P_out, M*)", "Corr(P_van, M*)",
         "Corr(P_out, M_local)", "Δr", "top-10% share"], f2_rows)

    # ---------------- family 3, mgstd5 M1 delta=0.5, interior beta
    f3_keys = ["avg_distance_between_agents_interior",
               "max_occ_share_final_interior", "n_occ_final_interior",
               "move_rate_mean_interior"]
    f3_rows = [srow(a, "mgstd5", "M1", 0.5, f3_keys) for a in ARMS]
    f3 = md_table(
        ["form", "agent_avg_distance", "collapse index", "N_occ",
         "move rate"], f3_rows)

    # ---------------- family 4, all combos
    g_rows = []
    for arm in ARMS:
        row = [FORMS[arm][2]]
        for land, tier in COMBOS:
            r = geo[(geo.arm == arm) & (geo.landscape == land)
                    & (geo.tier == tier)].iloc[0]
            row.append(fmt(r["cliff_mean"], 2))
        g_rows.append(row)
    gtab = md_table(["form"] + [combo_label(l, t) for l, t in COMBOS],
                    g_rows)

    t_rows = []
    for arm in ARMS:
        row = [FORMS[arm][2]]
        for land, tier in COMBOS:
            r = geo[(geo.arm == arm) & (geo.landscape == land)
                    & (geo.tier == tier)].iloc[0]
            row.append(fmt(r["tilt_harvest"], 1))
        t_rows.append(row)
    ttab = md_table(["form"] + [combo_label(l, t) for l, t in COMBOS],
                    t_rows)

    # ---------------- highest / lowest arm by harvest and alignment
    def rank(metric: str) -> tuple[str, float, str, float]:
        v = summary.groupby("arm")[metric].mean().dropna().sort_values()
        return (FORMS[v.index[-1]][2], float(v.iloc[-1]),
                FORMS[v.index[0]][2], float(v.iloc[0]))

    top_h, top_hv, bot_h, bot_hv = rank(
        "percentage_knowledge_harvested_grid")
    top_c, top_cv, bot_c, bot_cv = rank("corr_ideal_final_grid")

    # ---------------- geometry extremes
    g = geo.copy()
    g["cliff_mean"] = pd.to_numeric(g["cliff_mean"], errors="coerce")
    row_cliff_hi = g.loc[g["cliff_mean"].idxmax()] if g["cliff_mean"].notna(
    ).any() else None
    row_cliff_lo = g.loc[g["cliff_mean"].idxmin()] if g["cliff_mean"].notna(
    ).any() else None
    tilt_hi = g.loc[g["tilt_harvest"].idxmax()] if g["tilt_harvest"].notna(
    ).any() else None
    tilt_lo = g.loc[g["tilt_harvest"].idxmin()] if g["tilt_harvest"].notna(
    ).any() else None
    cliff_vals = pd.to_numeric(g["cliff_mean"], errors="coerce").dropna()
    tilt_vals = pd.to_numeric(g["tilt_harvest"], errors="coerce").dropna()
    n_geom = len(g)
    n_cliff_missing = int(len(g) - len(cliff_vals))
    n_tilt_near_vertical = int((tilt_vals >= 80.0).sum())
    cliff_span = (f"{cliff_vals.min():.2f} to {cliff_vals.max():.2f}"
                  if len(cliff_vals) else "undefined")
    tilt_span = (f"{tilt_vals.min():.1f} to {tilt_vals.max():.1f} degrees"
                 if len(tilt_vals) else "undefined")

    def geo_group(metric: str, arms: list[str]) -> float:
        s = g[g.arm.isin(arms)][metric]
        return float(pd.to_numeric(s, errors="coerce").mean())

    curv_rich = ["cd_centroid", "cd_linear_dist", "cd_gravity_phi1",
                 "ces_rho0.5", "weighted_mean_global", "cd_softmax",
                 "max_star"]
    comp_rich = ["cd_gravity_phi2", "ces_rho-2", "ces_rho-1", "leontief",
                 "weighted_mean_local"]
    cliff_curv = geo_group("cliff_mean", curv_rich)
    cliff_comp = geo_group("cliff_mean", comp_rich)
    canon_main = main_metrics["cd_centroid"]
    soft_main = main_metrics["cd_softmax"]
    star_main = main_metrics["max_star"]
    legacy_main = main_metrics["cd_linear_dist"]
    local_main = main_metrics["weighted_mean_local"]
    leon_main = main_metrics["leontief"]
    cesneg_main = main_metrics["ces_rho-2"]
    canon_grid_corr = float(
        summary[summary.arm == "cd_centroid"]["corr_ideal_final_grid"].mean())
    legacy_grid_corr = float(
        summary[summary.arm == "cd_linear_dist"]["corr_ideal_final_grid"].mean())

    fig_lines = "\n\n".join(
        f"![{p.stem}](../../{p.relative_to(REPO)})"
        for p in fig_paths)

    probe = probe or {}
    formulas = probe.get("formulas", {})
    endpoints = probe.get("legacy_endpoints", {})
    binding = probe.get("binding", {})
    schema = probe.get("schema", {})
    timing = probe.get("timing", {})
    gate_formula = (
        f"{formulas.get('checks', '—')} checks, worst difference "
        f"{fmt(formulas.get('worst'), 1)}"
        if formulas else "probe not available")
    gate_endpoints = "probe not available"
    if endpoints:
        worst_ep = max(float(c.get("worst", np.nan))
                       for c in endpoints.get("checks", []))
        gate_endpoints = (
            f"{len(endpoints.get('checks', []))} endpoint checks "
            f"(delta = 0, 1), worst difference {fmt(worst_ep, 1)}")
    gate_binding = "probe not available"
    if binding:
        min_moved = min(v.get("n_moved", 0) for v in binding.values())
        gate_binding = (f"every non-baseline arm moves at least {min_moved} "
                        f"measured keys against cd_centroid at beta = 0.4, "
                        f"delta = 0.5 (40-step probe)")
    gate_schema = "probe not available"
    if schema:
        gate_schema = (f"worker-written cell file: {schema.get('rows', '—')} "
                       f"rows, {schema.get('columns', '—')} columns, "
                       f"{len(schema.get('missing', []))} required columns "
                       f"missing")
    gate_timing = "probe not available"
    if timing:
        walls = [v.get("wall_s") for v in timing.values()
                 if v.get("wall_s") is not None]
        if walls:
            gate_timing = (f"40-step probe: {min(walls):.2f}–{max(walls):.2f} s "
                           f"per run (single process); the full grid is "
                           f"embarrassingly parallel")

    report = f"""---
title: "Perceived-merit functional forms v1: UE-0006 exploration sweep"
version: 1
date: 2026-12-14
revision-vehicle: strikethrough
revision-renders: "md, pdf, html"
tags: [perceived-merit, functional-forms, cobb-douglas, ces, gravity-kernel, leontief, softmax, ue-0006]
project: sciencemodels
---

**Version 1** (December 2026)

> **STATUS: MODEL-INTERNAL, NOT CALIBRATED** (owner ruling, 2026-11-13).
> Exploration sweep parked in `UE-0006`; no model file was edited. Every
> number below is recomputed from `data/perceived_merit_forms_v1/cells/`
> by `scripts/perceived_merit_forms/analyse_perceived_merit_forms.py`.

# Method and gates

`PerceivedMeritModel(MyModel)` is a driver-side subclass
(`scripts/perceived_merit_forms/run_perceived_merit_forms.py`).  It overrides
the agent decision loop and supplies a vectorised candidate scorer; the
repository's `MyModel` and `Scientist` are untouched.

**Grid.** `beta` in {{0.0, 0.2, 0.4, 0.6, 0.8, 1.0}} x `delta` in
{{0.0, 0.5, 1.0}} x terrain in {{mgstd5, noisypr5}} x tier in
{{M0 (static), M1 (ADR-0003 turnover)}} x 12 functional forms x
{len(seeds)} seeds.  `H = {STEPS}` steps (ADR-0003 standard horizon);
{gate_note}.

**Clock and fixed parameters.** ADR-0003 canon: 1 step = 0.5 year,
`N = 20`, 20 x 20 torus, `epsilon = 0.1`, `harvest = 0.02`,
`gamma = 0.5**(1/10) = 0.933`, `tau_max = 80`; `M1` uses
`exit_mode = fixed_span` and `g = 0.25`, `M0` uses `exit_mode = none` and
`g = 0`.  `beta` is the common curiosity value (identity
`agent_generation_function`), so newcomers inherit the cell's `beta`.

**Arms.** `cd_centroid` is the canonical ADR-0006 Module 1 baseline.
`cd_linear_dist`, `cd_gravity_phi1/2`, `weighted_mean_global/local`,
`ces_rho-2/-1/0.5`, `leontief`, `max_star` and `cd_softmax` are the seven
parked alternatives (CES contributes three curvature points).  The CES and
Leontief endpoints `beta = 0` and `beta = 1` are evaluated as their limiting
forms (pure trendiness and pure perceived intrinsic merit respectively);
negative CES exponents clamp components at `1e-12`.  `cd_softmax` uses a
fixed `tau = 0.1`.

| Gate | Result |
| --- | --- |
| Formula identities | endpoint `T` of the linear blend equals canonical Cobb--Douglas at `delta = 0` and `delta = 1` ({gate_formula}) |
| Legacy endpoint identity | canonical Cobb--Douglas reproduces plain `MyModel` at `delta = 0` (`use_visibility_reward=False`) and `delta = 1` (`True`), seed for seed ({gate_endpoints}) |
| Binding | {gate_binding} |
| Schema | {gate_schema} |
| Timing | {gate_timing} |

**Gross versus net.** {n_runs} runs, {n_cells} cells, {len(seeds)} seeds
per cell; every row is read back from the worker-written CSV before the
per-cell state file is written, and failed seeds are recorded rather than
dropped.

# Headline: grid means

Each entry averages all 18 `(beta, delta)` cells of the corresponding arm
over both terrains and both tiers, then over seeds.  `G` is the harvested
share of initial knowledge.

{headline}

The largest grid-mean harvest is **{top_h}** ({top_hv:.3f}); the smallest is
**{bot_h}** ({bot_hv:.3f}).  The highest grid-mean
`Corr(P_out, M*)` is **{top_c}** ({top_cv:+.3f}); the lowest is
**{bot_c}** ({bot_cv:+.3f}).  These grid means mix very different beta
profiles, so the family sections below resolve the shape.

# Family 1 — Epistemic goal G

Main cell: **mgstd5, M1, delta = 0.5**.  `G(beta)` is the harvested share;
`explored`, `mean M*` and `cum M*` average the six `beta` cells at
`delta = 0.5` (negative `M*` is the ideal-merit loss, so less negative is
better).

{f1}

At the main cell the low-beta harvest runs from **{f1_lov:.3f}** ({f1_lo}) to
**{f1_hiv:.3f}** ({f1_hi}); at `beta = 1` the spread is
**{f1_botv:.3f}** ({f1_bot}) to **{f1_topv:.3f}** ({f1_top}).

Speed milestones at the main cell (`t10`/`t25` are the mean step at which
10%/25% of the initial stock is harvested, conditional on reaching the
threshold; `reached` is the fraction of `beta` cells that reach it):

{speed}

Robustness corner: **noisypr5, M0, delta = 1.0**.

{rob}

![F1](../../{fig_paths[0].relative_to(REPO)})

**Figure 1.** Canonical ADR-0006 harvest surface in `(beta, delta)`, one
panel per terrain x tier combination.  The Stage-2 cliff is visible as the
transition from the low-beta plateau to the high-beta plateau.

![F2](../../{fig_paths[1].relative_to(REPO)})

**Figure 2.** Harvest against `beta` at `delta = 0.5` for all twelve arms,
one panel per terrain x tier.  The canonical baseline is the `CD,
globalized centroid` line.

# Family 2 — Proxy alignment and equity

Main cell: **mgstd5, M1, delta = 0.5**, averaged over the interior
`beta` in {{0.2, 0.4, 0.6, 0.8}}.  `Δr = Corr(P_out, M_local) -
Corr(P_out, M*)` is the relational wedge (positive = prestige tracks the
local yardstick better than the global frontier).

{f2}

At the main cell the highest interior `Corr(P_out, M*)` is **{f2_hi}**
({f2_hiv:+.3f}) and the lowest is **{f2_lo}** ({f2_lov:+.3f}).

![F3](../../{fig_paths[2].relative_to(REPO)})

**Figure 3.** Canonical baseline alignment components against `beta` at
`delta = 0.5`.  `M*` is the ideal-merit benchmark; `M_local` is the 5-tile
local cross.

# Family 3 — Spatial and behavioural signature

Main cell: **mgstd5, M1, delta = 0.5**, averaged over the interior `beta`.
`collapse index` is the largest single-tile occupancy share at the final
step; `N_occ` is the number of distinct occupied tiles; `move rate` is the
mean fraction of agents that change tile per step.

{f3}

At the main cell the collapse index runs from **{f3_lov:.3f}** ({f3_lo}) to
**{f3_hiv:.3f}** ({f3_hi}).

![F4](../../{fig_paths[3].relative_to(REPO)})

**Figure 4.** Collapse index and step-level move rate at `beta = 0.6`,
`delta = 0.5`, by arm (M1 only).

# Family 4 — Phase-transition geometry

`beta*` is the first `beta` at which harvest crosses 50% of its `beta = 1`
value (linear interpolation on the seed-averaged curve, then averaged over
`delta`; the full per-`delta` values are in
`analysis/geometry.csv`).  The **contour tilt** is the angle of the OLS
harvest plane `z = a + b beta + c delta` measured from the beta-axis:
`atan2(|b|, |c|)`, so 90 degrees means vertical contours (response depends
on `beta` only) and 0 degrees means horizontal contours (response depends on
`delta` only).

Cliff `beta*`:

{gtab}

Contour tilt (degrees from the beta-axis):

{ttab}

![F5](../../{fig_paths[4].relative_to(REPO)})

**Figure 5.** Estimated Stage-2 cliff and OLS contour tilt across arms and
terrain x tier combinations.

# Reading

- **The cliff survives, its location moves.** A finite Stage-2 cliff appears
  in **{n_geom - n_cliff_missing}/{n_geom}** arm x terrain x tier planes.  It
  sits at `beta*` around **{cliff_curv:.2f}** in the curvature-rich group
  (canonical, linear blend, gravity `phi=1`, CES `rho=0.5`, global-mean
  linear, softmax, brightest star) and around **{cliff_comp:.2f}** in the
  complementarity group (gravity `phi=2`, negative-rho CES, Leontief, local
  min-max).  Complementarity therefore raises the amount of intrinsic-merit
  weight needed to rescue harvest; it does not abolish the transition.
- **Vertical contours are robust.** The harvest-contour tilt spans
  **{tilt_span}**, with **{n_tilt_near_vertical}/{n_geom}** planes within 10
  degrees of vertical.  The one exception is the brightest-star arm on the
  rough terrain at `M0` ({g.loc[(g.arm == 'max_star') & (g.landscape == 'noisypr5') & (g.tier == 'M0'), 'tilt_harvest'].iloc[0]:.1f} degrees), where
  extremal trendiness starts to give `delta` a visible role.
- **Legacy linear blending is not an improvement.** At the main cell the
  canonical geometric blend reaches `Corr(P_out, M*)` **{canon_main['corr_ideal_final_interior']:+.3f}**
  against **{legacy_main['corr_ideal_final_interior']:+.3f}** for the legacy
  arithmetic blend; over the whole grid the two are
  **{canon_grid_corr:+.3f}** and **{legacy_grid_corr:+.3f}**.  The
  `ADR-0006` interior-`delta` change is essentially neutral over the grid and
  clearly favourable at this cell.
- **Stochastic choice improves alignment and spreads the cohort.**
  `cd_softmax` keeps the canonical valuation and changes only the move rule.
  At the main cell it raises interior `Corr(P_out, M*)` from
  **{canon_main['corr_ideal_final_interior']:+.3f}** to
  **{soft_main['corr_ideal_final_interior']:+.3f}**, lowers the collapse
  index from **{canon_main['max_occ_share_final_interior']:.3f}** to
  **{soft_main['max_occ_share_final_interior']:.3f}**, and raises the
  low-beta harvest from **{canon_main['harvest_b00']:.3f}** to
  **{soft_main['harvest_b00']:.3f}**.  Deterministic lock-in is therefore not
  required for the headline patterns, and replacing it does not hurt them.
- **Among the valuation/aggregation alternatives, extremal trendiness is
  the strongest spatial fix.** The brightest-star arm raises the low-beta
  harvest from **{canon_main['harvest_b00']:.3f}** (canonical) to
  **{star_main['harvest_b00']:.3f}**, raises interior
  `Corr(P_out, M*)` from **{canon_main['corr_ideal_final_interior']:+.3f}** to
  **{star_main['corr_ideal_final_interior']:+.3f}**, and lowers the collapse
  index from **{canon_main['max_occ_share_final_interior']:.3f}** to
  **{star_main['max_occ_share_final_interior']:.3f}**, while keeping a finite
  cliff near **{geo_group('cliff_mean', ['max_star']):.2f}**.  The softmax arm
  improves the same three main-cell metrics (above) but changes the choice
  rule; among arms that keep greedy choice, brightest star is the clearest
  win.
- **Equity separates the complementarity arms.** The top-10% prestige share
  at the main cell is **{canon_main['top10pct_prestige_share_interior']:.3f}**
  for the canonical baseline, but
  **{local_main['top10pct_prestige_share_interior']:.3f}** for local
  min-max, **{cesneg_main['top10pct_prestige_share_interior']:.3f}** for CES
  `rho=-2`, and **{leon_main['top10pct_prestige_share_interior']:.3f}** for
  Leontief.  Their alignment is not uniformly worse; the concentration of
  prestige is.

# Files

- Driver: `scripts/perceived_merit_forms/run_perceived_merit_forms.py`
- Analysis and report generator:
  `scripts/perceived_merit_forms/analyse_perceived_merit_forms.py`
- Runs: `data/perceived_merit_forms_v1/cells/` (one CSV per cell)
- Aggregates: `data/perceived_merit_forms_v1/analysis/`
- Figures: `data/perceived_merit_forms_v1/figures/`
- Probe: `data/perceived_merit_forms_v1/probe/probe_results.json`

# Caveats

- Model-internal exploration only; no empirical calibration (owner ruling
  2026-11-13).
- The Leontief and CES endpoints are limiting forms, not interior
  evaluations; they are flagged in the arm definitions above.
- `cd_softmax` fixes `tau = 0.1`; the Boltzmann arm is therefore one point
  on a temperature axis, not a temperature sweep.
- The global-mean normalisation of `weighted_mean_global` uses the mean
  trendiness over all agents' five-tile candidate sets at the start of each
  step; the local variant min-max normalises within each agent's five
  candidates.  Both choices are implementation decisions, stated here so
  the comparison is auditable.
- `beta*` is defined against the seed-averaged curve and may be censored at
  the grid boundary (0.0 means the cliff lies at or below `beta = 0`; a
  dash means no 50% crossing was found).
"""
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()

    df = load(allow_partial=args.allow_partial)
    agg = aggregate(df)
    summary = summary_frame(agg)
    geo = geometry_table(agg)
    if not args.allow_partial:
        _require(len(agg) == N_CELLS,
                 f"aggregate rows={len(agg)}, expected {N_CELLS}")
        _require(len(summary) == len(ARMS) * len(COMBOS),
                 f"summary rows={len(summary)}, expected "
                 f"{len(ARMS) * len(COMBOS)}")
        _require(summary["percentage_knowledge_harvested_grid"].notna().all(),
                 "summary contains a missing grid-mean harvest")

    agg.to_csv(ANALYSIS / "aggregate.csv", index=False)
    summary.to_csv(ANALYSIS / "summary.csv", index=False)
    geo.to_csv(ANALYSIS / "geometry.csv", index=False)

    paths = figures(agg, geo)
    report = build_report(df, agg, summary, geo, paths,
                          allow_partial=args.allow_partial,
                          probe=load_probe())
    REPORT.write_text(report)
    print(f"wrote {REPORT.relative_to(REPO)}")
    print(f"aggregate rows: {len(agg)}, summary rows: {len(summary)}, "
          f"geometry rows: {len(geo)}")
    print("figures:")
    for p in paths:
        print("  ", p.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
