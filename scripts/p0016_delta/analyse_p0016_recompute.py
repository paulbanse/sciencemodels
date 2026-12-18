"""Analysis of ``run_p0016_recompute.py``: P-0016's two tables under the current standard.

- Gate G-REP: the ``base`` lever on ``mgstd5`` reruns Fig. 1b runs (same tasks
  and seeds), so it must equal them in every shared column:
  ``M0`` and ``M1`` against ``data/adr0009_zscore_v1/p1_fig1b.csv`` (CONT12,
  z-scored credit), ``M1_lvl`` against ``data/adr0009_m1_v1/p1_fig1b.csv``
  (CONT11, ``random_cells`` rows).
- Table 1 (P-0016 section 1): the decision-level diagnostic of the canonical
  ``V`` against ``Pi``, every 10 steps, both ``delta`` runs pooled.
- Table 2 (P-0016 section 2): for every lever, harvest and time-mean
  Corr(prestige, ideal merit) at ``delta = 0`` and ``1``, and their paired
  change (same seed), with SE; for ``M1`` also the mean curiosity at step 200.
- Figure ``figures/p0016_levers.{png,pdf}``: the change of harvest (%) and of
  the correlation, and how often ``T0`` and ``T1`` pick different tiles.

Writes ``data/p0016_delta_v1/summary.json``.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

D = REPO / "data" / "p0016_delta_v1"
FIG = D / "figures"
MECHS = ("base", "star6", "top20", "grav_e1", "grav_e3", "elder4")
MECH_LABEL = {
    "base": "Canonical centroid (ADR-0006)",
    "star6": "B: star weights P⁶",
    "top20": "B: top-20% centroid",
    "grav_e1": "C: gravity κ=2, η=1",
    "grav_e3": "C: gravity κ=2, η=3",
    "elder4": "D: elder weights (cum. P)⁴",
}
LANDSCAPES = ("mgstd5", "mg6", "noisypr5")
CELLS = [("M0", 0.4), ("M0", 0.6), ("M0", 0.8), ("M1", None)]
DIAG = ("dg_pv_cv", "dg_pv_top10", "dg_rel_median", "dg_corr_mean", "dg_argdiff", "dg_argdiff_strict")


def _cell(df: pd.DataFrame, tier: str, xi: float | None, ls: str, mech: str) -> pd.DataFrame:
    s = df[(df["tier"] == tier) & (df["landscape"] == ls) & (df["mech"] == mech)]
    if xi is not None:
        s = s[np.isclose(s["xi"], xi)]
    return s


def _paired(s: pd.DataFrame, col: str) -> dict[str, float]:
    a = s[s["delta"] == 0.0].set_index("seed")[col]
    b = s[s["delta"] == 1.0].set_index("seed")[col]
    d = (b - a.reindex(b.index)).dropna()
    n = len(d)
    return {"d0": float(a.mean()), "d1": float(b.mean()), "diff": float(d.mean()),
            "se": float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan"), "n": int(n)}


def gate_rep(df: pd.DataFrame) -> dict[str, Any]:
    z = pd.read_csv(REPO / "data" / "adr0009_zscore_v1" / "p1_fig1b.csv")
    s = pd.read_csv(REPO / "data" / "adr0009_m1_v1" / "p1_fig1b.csv")
    s = s[s["refill"] == "random_cells"]
    mine = df[(df["mech"] == "base") & (df["landscape"] == "mgstd5")]
    cols = ["harvest_success", "explored_fin", "c_ideal_tm", "c_van_tm", "c_pvis_van_tm", "collapse_fin",
            "move_rate", "top10_prestige", "ideal_loss_cum"]
    out: dict[str, Any] = {}
    for tier, ref, keys in (("M0", z[z["tier"] == "M0"], ["xi", "delta", "seed"]),
                            ("M1", z[z["tier"] == "M1"], ["delta", "seed"]),
                            ("M1_lvl", s[s["tier"] == "M1"], ["delta", "seed"])):
        m = mine[mine["tier"] == tier].copy()
        r = ref.copy()
        if "xi" in keys:
            m["xi"] = m["xi"].round(1)
            r["xi"] = r["xi"].round(1)
        j = m.merge(r, on=keys, suffixes=("", "_ref"))
        bad = [c for c in cols if not ((j[c] == j[f"{c}_ref"]) | (j[c].isna() & j[f"{c}_ref"].isna())).all()]
        out[tier] = {"runs_matched": int(len(j)), "runs_here": int(len(m)), "differing_columns": bad}
    out["all_identical"] = all(not v["differing_columns"] and v["runs_matched"] == v["runs_here"]
                               for v in out.values())
    return out


def table1(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tier, xi in [("M0", 0.4), ("M0", 0.6), ("M0", 0.8), ("M1", None), ("M1_lvl", None)]:
        for ls in LANDSCAPES:
            s = _cell(df, tier, xi, ls, "base")
            key = f"{tier}{'' if xi is None else f'_xi{xi}'}_{ls}"
            out[key] = {c: float(s[c].mean()) for c in DIAG}
            out[key]["decisions"] = int(s["dg_n_dec"].sum())
            out[key]["runs"] = int(len(s))
    return out


def table2(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mech in MECHS:
        for tier, xi in CELLS:
            for ls in LANDSCAPES:
                s = _cell(df, tier, xi, ls, mech)
                key = f"{mech}|{tier}{'' if xi is None else f'_xi{xi}'}|{ls}"
                rec = {"harvest": _paired(s, "harvest_success"), "c_ideal_tm": _paired(s, "c_ideal_tm"),
                       "collapse_fin": _paired(s, "collapse_fin")}
                if tier == "M1":
                    rec["c_fin"] = _paired(s, "c_fin")
                rec["diag"] = {c: float(s[c].mean()) for c in DIAG}
                h0 = rec["harvest"]["d0"]
                rec["harvest_pct"] = 100.0 * rec["harvest"]["diff"] / h0 if h0 else float("nan")
                rec["harvest_pct_se"] = 100.0 * rec["harvest"]["se"] / h0 if h0 else float("nan")
                out[key] = rec
    return out


def figure(t2: dict[str, Any]) -> None:
    cols = [(t, x, ls) for (t, x) in CELLS for ls in LANDSCAPES]
    col_lbl = [f"{'M0 ξ=' + str(x) if t == 'M0' else 'M1'}\n{ls}" for t, x, ls in cols]
    panels = [
        ("Strict argmax disagreement, T(δ=0) vs T(δ=1) (% of decisions)",
         lambda r: (100 * r["diag"]["dg_argdiff_strict"], None), "Greys", False),
        ("Harvest change δ: 0 → 1 (% of the δ = 0 harvest)",
         lambda r: (r["harvest_pct"], r["harvest_pct_se"]), "PuOr", True),
        ("Change of time-mean Corr(prestige, ideal merit), δ: 0 → 1",
         lambda r: (r["c_ideal_tm"]["diff"], r["c_ideal_tm"]["se"]), "PuOr", True),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(15.5, 11.5))
    for ax, (title, get, cmap, div) in zip(axes, panels):
        M = np.full((len(MECHS), len(cols)), np.nan)
        S = np.full_like(M, np.nan)
        for i, mech in enumerate(MECHS):
            for j, (t, x, ls) in enumerate(cols):
                r = t2[f"{mech}|{t}{'' if x is None else f'_xi{x}'}|{ls}"]
                M[i, j], se = get(r)
                S[i, j] = np.nan if se is None else se
        if div:
            lim = float(np.nanmax(np.abs(M)))
            im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        else:
            lim = float(np.nanmax(M)) * 1.6
            im = ax.imshow(M, cmap=cmap, vmin=0, vmax=lim, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v, se = M[i, j], S[i, j]
                sig = np.isfinite(se) and abs(v) > 2 * se
                txt = f"{v:+.1f}" if div and "Harvest" in title else (f"{v:+.3f}" if div else f"{v:.0f}")
                dark = abs(v) / lim > 0.6
                ax.text(j, i, txt + ("*" if sig else ""), ha="center", va="center", fontsize=7.6,
                        fontweight="bold" if sig else "normal", color="white" if dark else "black")
        ax.set_yticks(range(len(MECHS)))
        ax.set_yticklabels([MECH_LABEL[m] for m in MECHS], fontsize=8.4)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(col_lbl, fontsize=7.4)
        for b in (3, 6, 9):
            ax.axvline(b - 0.5, color="white", lw=2.5)
        ax.set_title(title + ("   (* |change| > 2 SE, paired by seed)" if div else ""), fontsize=10)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    fig.suptitle("P-0016 recomputed: does δ matter? [N = 50, random_cells, H = 200; M1 = ADR-0009 with the "
                 "z-scored credit of ADR-0010; 10 seeds M0, 20 seeds M1]", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "p0016_levers.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "p0016_levers.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(D / "p0016.csv")
    summary: dict[str, Any] = {
        "runs": int(len(df)),
        "zero_inputs": int(df["n_zero_v"].sum() + df["n_zero_V"].sum()),
        "max_stock_err": float(df["max_stock_err"].max()),
        "gate_rep": gate_rep(df),
        "table1_diagnostic": table1(df),
        "table2_levers": table2(df),
    }
    figure(summary["table2_levers"])
    with open(D / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps({k: summary[k] for k in ("runs", "zero_inputs", "max_stock_err", "gate_rep")}, indent=1))


if __name__ == "__main__":
    main()
