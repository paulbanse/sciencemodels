"""Summary and figures for ``run_trap_check.py`` (is visibility selection a trap under M1?).

Reads ``data/adr0009_trap_check_v1/{A,B,C}.jsonl`` (or the committed
``.jsonl.gz`` copies) and the stored CONT9 refill
screen runs (``data/refill_screen_v1/runs``, old ``prestige_visibility``
definition) as the reference for the evolution engine before ADR-0006.

Writes ``summary.json`` and ``figures/trap_*.{png,pdf}`` in the same folder.

Windows: "generation 10" = snapshots at steps 730-800; the reward-by-curiosity
tables pool the snapshots from step 170 on (generations 3-10), weighted by the
number of researchers in each band.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
D = REPO / "data" / "adr0009_trap_check_v1"
FIG = D / "figures"
T = np.arange(10, 801, 10)
GEN10 = T > 720
LATE = T > 160
BAND_X = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
BAND_LABELS = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1"]
RANGES = ("full", "low", "mid", "high")
RANGE_LABEL = {"full": "founders 0-1", "low": "founders 0-0.3", "mid": "founders 0.3-0.7",
               "high": "founders 0.7-1"}
# Default validated categorical slots 1-4 (dataviz palette), fixed order.
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
RANGE_COLOR = dict(zip(RANGES, SLOT))
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
REFILL_LABEL = {"off": "no refill (off)", "random_cells": "refill (random_cells)"}
MIN_BAND_N = 200  # researcher-snapshots per band before a band value is drawn

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
    "legend.frameon": False, "axes.titlesize": 9.5, "axes.titlecolor": INK,
})


def load(part: str) -> list[dict]:
    """Run records of one part: ``<part>.jsonl`` (driver output) or its committed ``.jsonl.gz``."""
    import gzip

    plain, packed = D / f"{part}.jsonl", D / f"{part}.jsonl.gz"
    text = plain.read_text() if plain.exists() else gzip.decompress(packed.read_bytes()).decode()
    out = []
    for line in text.splitlines():
        d = json.loads(line)
        if "error" not in d:
            out.append(d)
    return out


def snap_matrix(runs: list[dict], key: str) -> np.ndarray:
    return np.array([[np.nan if s.get(key) is None else s[key] for s in r["snaps"]] for r in runs],
                    dtype=float)


def mci(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float(np.mean(x)) if len(x) else float("nan"), float("nan")
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def pick(runs: list[dict], **kw) -> list[dict]:
    return [r for r in runs if all(r[k] == v for k, v in kw.items())]


def gen10(runs: list[dict], key: str = "c_mean") -> np.ndarray:
    return np.nanmean(snap_matrix(runs, key)[:, GEN10], axis=1)


def band_table(runs: list[dict], keys: tuple[str, ...]) -> dict[str, list]:
    """Band means over snapshots in LATE, weighted by researchers per band."""
    out: dict[str, list] = {}
    num = {k: np.zeros(5) for k in keys}
    den = {k: np.zeros(5) for k in keys}
    for r in runs:
        for s, late in zip(r["snaps"], LATE):
            if not late:
                continue
            b = s["bands"]
            for k in keys:
                for i in range(5):
                    v = b[k][i]
                    if v is not None and b["n"][i] > 0:
                        num[k][i] += b["n"][i] * v
                        den[k][i] += b["n"][i]
    for k in keys:
        out[k] = [None if den[k][i] < MIN_BAND_N else round(float(num[k][i] / den[k][i]), 4)
                  for i in range(5)]
    out["n_researcher_snapshots"] = [int(x) for x in den[keys[0]]]
    return out


def pull_by_generation(runs: list[dict]) -> list[float | None]:
    """Expected selection differential per unit curiosity variance, per generation."""
    s = snap_matrix(runs, "s_exp")
    v = snap_matrix(runs, "c_var")
    out = []
    for g in range(10):
        m = (T > g * 80) & (T <= (g + 1) * 80)
        num, den = np.nanmean(s[:, m]), np.nanmean(v[:, m])
        out.append(round(float(num / den), 4) if den > 1e-6 else None)
    return out


def births_table(runs: list[dict]) -> dict[str, list]:
    out = {}
    for k in ("s_real", "mut"):
        arr = np.array([[np.nan if x is None else x for x in r["births"][k]] for r in runs], dtype=float)
        out[k] = [round(float(x), 5) for x in np.nanmean(arr, axis=0)]
    return out


def cont9_reference() -> dict[str, np.ndarray]:
    """Stored CONT9 refill-screen runs (old prestige_visibility), mgstd5, N = 50."""
    ref = {}
    for refill in ("off", "random_cells"):
        mats = []
        for f in sorted((REPO / "data/refill_screen_v1/runs" / f"{refill}_n50_mgstd5").glob("seed_*.json")):
            t = json.loads(f.read_text())["traj"]
            idx = {s: i for i, s in enumerate(t["step"])}
            mats.append([t["mean_c"][idx[s]] for s in T])
        ref[refill] = np.array(mats, dtype=float)
    return ref


def _save(fig, stem: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=170 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ figures
def fig_trap_test(A: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True, sharey=True)
    for i, ls in enumerate(("mgstd5", "noisypr5")):
        for j, refill in enumerate(("off", "random_cells")):
            ax = axes[i, j]
            for rg in RANGES:
                for rule, style in (("sel", "-"), ("lot", "--")):
                    mat = snap_matrix(pick(A, landscape=ls, refill=refill, range=rg, rule=rule), "c_mean")
                    m = np.nanmean(mat, axis=0)
                    ax.plot(T, m, ls=style, color=RANGE_COLOR[rg], lw=2.0 if rule == "sel" else 1.4)
                    if rule == "sel":
                        ci = 1.96 * np.nanstd(mat, axis=0, ddof=1) / np.sqrt(len(mat))
                        ax.fill_between(T, m - ci, m + ci, color=RANGE_COLOR[rg], alpha=0.13, lw=0)
            ax.set_ylim(0, 1)
            ax.set_xlim(0, 800)
            ax.set_xticks(range(0, 801, 160))
            ax.set_title(f"{ls}, {REFILL_LABEL[refill]}", loc="left")
            if i == 1:
                ax.set_xlabel("Step (80 steps = one generation)")
            if j == 0:
                ax.set_ylabel("Mean curiosity of the population")
    handles = [Line2D([], [], color=RANGE_COLOR[rg], lw=2, label=RANGE_LABEL[rg]) for rg in RANGES]
    handles += [Line2D([], [], color=INK2, lw=2, ls="-", label="selection on fitness (M1 standard)"),
                Line2D([], [], color=INK2, lw=1.4, ls="--", label="lottery supervisor (no selection)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Does visibility selection lock curiosity in? M1 standard (ADR-0009), N = 50, "
                 "mutation SD 0.1, 20 seeds (band: 95% CI of the selection mean)", fontsize=10, color=INK)
    fig.tight_layout(rect=[0, 0.05, 1, 0.97])
    _save(fig, "trap_test")


def fig_who_is_rewarded(A: list[dict]) -> None:
    metrics = [("w_rel", "(a) Draw weight\n(fitness stock / population mean)"),
               ("tv", "(b) Output this step\n(harvest / population mean)"),
               ("tV", "(c) Visibility this step\n(/ population mean)"),
               ("near", "(d) On or next to the\nmost crowded tile (share)")]
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.4), sharex=True)
    combos = [("full", "mgstd5", "-"), ("low", "mgstd5", "--"),
              ("full", "noisypr5", "-"), ("low", "noisypr5", "--")]
    for i, refill in enumerate(("off", "random_cells")):
        for j, (key, title) in enumerate(metrics):
            ax = axes[i, j]
            for rg, ls, style in combos:
                tab = band_table(pick(A, landscape=ls, refill=refill, range=rg, rule="sel"), (key,))
                y = np.array([np.nan if v is None else v for v in tab[key]], dtype=float)
                color = SLOT[0] if ls == "mgstd5" else SLOT[1]
                ax.plot(BAND_X, y, ls=style, color=color, marker="o", ms=4.5)
            if key != "near":
                ax.axhline(1.0, color=INK2, lw=0.8, ls=":")
            ax.set_xticks(BAND_X)
            ax.set_xticklabels(BAND_LABELS, fontsize=7.5)
            if i == 0:
                ax.set_title(title, loc="left")
            if i == 1:
                ax.set_xlabel("Curiosity band of the researcher")
            if j == 0:
                ax.set_ylabel(REFILL_LABEL[refill])
    handles = [Line2D([], [], color=SLOT[0], lw=2, label="mgstd5"),
               Line2D([], [], color=SLOT[1], lw=2, label="noisypr5"),
               Line2D([], [], color=INK2, lw=2, ls="-", label="founders 0-1"),
               Line2D([], [], color=INK2, lw=2, ls="--", label="founders 0-0.3")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Who is rewarded under the M1 rule? Selection runs, steps 170-800, pooled over 20 seeds "
                 f"(bands with fewer than {MIN_BAND_N} researcher-snapshots not drawn)", fontsize=10, color=INK)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    _save(fig, "trap_who_is_rewarded")


def fig_attribution(A: list[dict], B: list[dict], C: list[dict], ref: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), sharex=True, sharey=True)
    arms = [("M1 standard (fitness stock, 5-year half-life)", SLOT[0], A, {"rule": "sel"}),
            ("M1, fitness stock never decays", SLOT[1], B, {}),
            ("evolution engine, prestige_visibility (current)", SLOT[2], C, {})]
    for i, rg in enumerate(("full", "low")):
        for j, refill in enumerate(("off", "random_cells")):
            ax = axes[i, j]
            for label, color, runs, kw in arms:
                mat = snap_matrix(pick(runs, landscape="mgstd5", refill=refill, range=rg, **kw), "c_mean")
                ax.plot(T, np.nanmean(mat, axis=0), color=color, label=label)
            if rg == "full":
                ax.plot(T, ref[refill].mean(axis=0), color=SLOT[3],
                        label="evolution engine, prestige_visibility (old, CONT9)")
            ax.set_ylim(0, 1)
            ax.set_xlim(0, 800)
            ax.set_xticks(range(0, 801, 160))
            ax.set_title(f"{RANGE_LABEL[rg]}, {REFILL_LABEL[refill]}", loc="left")
            if i == 1:
                ax.set_xlabel("Step")
            if j == 0:
                ax.set_ylabel("Mean curiosity of the population")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Which change matters? mgstd5, N = 50, mutation SD 0.1 "
                 "(M1 arms 20 seeds, current evolution engine 15, CONT9 20)", fontsize=10, color=INK)
    fig.tight_layout(rect=[0, 0.07, 1, 0.97])
    _save(fig, "trap_attribution")


# ------------------------------------------------------------------ main
def main() -> None:
    A, B, C = load("A"), load("B"), load("C")
    ref = cont9_reference()
    summ: dict = {"n_runs": {"A": len(A), "B": len(B), "C": len(C)},
                  "max_stock_err": max([r.get("max_stock_err", 0.0) for r in A + B] or [0.0]),
                  "max_reward_recompute_err": max([r.get("flow_err", 0.0) for r in A + B] or [0.0]),
                  "trap_test": {}, "mechanism": {}, "attribution": {}}
    for ls in ("mgstd5", "noisypr5"):
        for refill in ("off", "random_cells"):
            for rg in RANGES:
                cell = {}
                for rule in ("sel", "lot"):
                    runs = pick(A, landscape=ls, refill=refill, range=rg, rule=rule)
                    m, e = mci(gen10(runs))
                    cell[rule] = {
                        "n": len(runs), "c_start": round(float(np.mean([r["founder_c_mean"] for r in runs])), 4),
                        "c_gen10": round(m, 4), "c_gen10_ci": round(e, 4),
                        "share_le02_gen10": round(float(np.nanmean(gen10(runs, "share_le02"))), 4),
                        "pile_gen10": round(float(np.nanmean(gen10(runs, "pile"))), 4),
                        "near_pile_gen10": round(float(np.nanmean(gen10(runs, "near_pile"))), 4),
                        "harvest_success": round(float(np.mean([r["harvest_success"] for r in runs])), 4),
                        "c_by_generation": [round(float(x), 4) for x in
                                            np.nanmean(snap_matrix(runs, "c_mean"), axis=0)[7::8]],
                    }
                    if rule == "sel":
                        cell[rule]["pull_per_var_by_generation"] = pull_by_generation(runs)
                        cell[rule]["births_by_generation"] = births_table(runs)
                summ["trap_test"][f"{ls}|{refill}|{rg}"] = cell
                if rg in ("full", "low"):
                    runs = pick(A, landscape=ls, refill=refill, range=rg, rule="sel")
                    tab = band_table(runs, ("w_rel", "tv", "tV", "r", "on", "near"))
                    pop = {k: round(float(np.nanmean(snap_matrix(runs, k)[:, LATE])), 4)
                           for k in ("corr_c_w", "corr_c_tv", "corr_c_tV", "corr_c_r", "pile", "near_pile")}
                    summ["mechanism"][f"M1|{ls}|{refill}|{rg}"] = {"bands": tab, "population": pop}
    for refill in ("off", "random_cells"):
        for rg in ("full", "low"):
            row = {}
            for name, runs, kw in (("M1_standard", A, {"rule": "sel"}), ("M1_no_decay", B, {}),
                                   ("evo_pvis_current", C, {})):
                sub = pick(runs, landscape="mgstd5", refill=refill, range=rg, **kw)
                m, e = mci(gen10(sub))
                row[name] = {"n": len(sub), "c_gen10": round(m, 4), "c_gen10_ci": round(e, 4),
                             "pull_per_var_by_generation": pull_by_generation(sub)}
            if rg == "full":
                m, e = mci(np.nanmean(ref[refill][:, GEN10], axis=1))
                row["evo_pvis_old_cont9"] = {"n": int(len(ref[refill])), "c_gen10": round(m, 4),
                                             "c_gen10_ci": round(e, 4)}
            summ["attribution"][f"mgstd5|{refill}|{rg}"] = row
            sub = pick(C, landscape="mgstd5", refill=refill, range=rg)
            tab = band_table(sub, ("w_rel", "tV", "r", "on", "near"))
            pop = {k: round(float(np.nanmean(snap_matrix(sub, k)[:, LATE])), 4)
                   for k in ("corr_c_w", "corr_c_tV", "corr_c_r", "pile", "near_pile")}
            summ["mechanism"][f"evo_current|mgstd5|{refill}|{rg}"] = {"bands": tab, "population": pop}
    (D / "summary.json").write_text(json.dumps(summ, indent=1))
    fig_trap_test(A)
    fig_who_is_rewarded(A)
    fig_attribution(A, B, C, ref)
    print(json.dumps({k: summ[k] for k in ("n_runs", "max_stock_err", "max_reward_recompute_err")}))


if __name__ == "__main__":
    main()
