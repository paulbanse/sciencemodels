"""Curiosity diversity and crowding in the 0-0.3 founder-range runs.

Paul (2026-12-10): what curiosity diversity does the 0-0.3 population have,
and why is there so little crowding?

Reads the researcher records of ``run_founder_ranges_population.py``
(``data/article_founder_ranges/population/<arm>/``, every researcher every
10 steps) for ``pvis_low`` and ``lottery_low``.  Window: generation 10
(records at steps 730-800), all seeds, every researcher at every record.

1. Curiosity distribution: share at exactly 0 and by bin; percentiles.
2. Crowding structure: at each record the tiles are ranked by how many
   researchers they hold; share of researchers on the most crowded tile, on
   the second, on other shared tiles, alone; how often the second tile is a
   neighbour of the first (torus, 8 neighbours); size and mean curiosity of
   the second tile; how often the most crowded tile is the same tile 10 steps
   later.
3. Where researchers sit by curiosity.  Places, in this order of priority:
   on the most crowded tile; next to it (one of its 8 neighbours); on another
   shared tile; alone.  Per curiosity bin, the share in each place; mean
   curiosity on and off the most crowded tile; share of the researchers off
   it with c >= 0.3.

Reference (homogeneous populations, N = 50, same world, steps 421-500, from
``data/article_figures/runs/homog_cXX``): share on the most crowded tile.

Writes ``data/article_founder_ranges/analysis/low_crowding.json`` and the
figure ``data/article_founder_ranges/figures/low_crowding_by_curiosity.{pdf,png}``.
"""
from __future__ import annotations

import gzip
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import plot_article_figures as F  # noqa: E402  style

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "data" / "article_founder_ranges"
POP = BASE / "population"
OUT_JSON = BASE / "analysis" / "low_crowding.json"
FIG = BASE / "figures" / "low_crowding_by_curiosity"
ARMS = ("pvis_low", "lottery_low")
LABELS = {"pvis_low": "Selection (supervisor drawn by prestige-visibility)",
          "lottery_low": "Lottery (supervisor drawn at random)"}
WINDOW = (721, 800)
BINS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0001]
BIN_NAMES = ["0-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.4", "0.4-0.5", "0.5-1"]
HIST_EDGES = np.round(np.arange(0.0, 1.0001, 0.05), 2)
PLACES = ("main", "next", "other_shared", "alone")
PLACE_LABELS = {"main": "On the most crowded tile", "next": "On a tile next to it",
                "other_shared": "Elsewhere, on a shared tile", "alone": "Elsewhere, alone"}
PLACE_COLORS = {"main": "#1d4f91", "next": "#4a86d4", "other_shared": "#93b9e8",
                "alone": "#cfdff3"}
GRID_N = 20


def read_records(arm: str) -> list[dict]:
    """One dict of arrays per (seed, record step) in the window."""
    out = []
    for path in sorted((POP / arm).glob("seed_*_agents.csv.gz")):
        with gzip.open(path, "rt") as fh:
            header = fh.readline().strip().split(",")
            data = np.loadtxt(fh, delimiter=",", usecols=[header.index(k) for k in
                                                          ("step", "curiosity", "x", "y")])
        step, c, x, y = data.T
        for s in np.unique(step):
            if not WINDOW[0] <= s <= WINDOW[1]:
                continue
            k = step == s
            out.append({"seed": path.name[:7], "step": int(s), "c": c[k],
                        "tile": list(zip(x[k].astype(int), y[k].astype(int)))})
    return out


def chebyshev(a: tuple[int, int], b: tuple[int, int]) -> int:
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(min(dx, GRID_N - dx), min(dy, GRID_N - dy))


def classify(rec: dict) -> tuple[np.ndarray, list]:
    """Place of each researcher and the tiles ranked by size (largest first)."""
    counts = Counter(rec["tile"])
    ranked = counts.most_common()
    main_tile = ranked[0][0]

    def place(t):
        if t == main_tile:
            return "main"
        if chebyshev(t, main_tile) == 1:
            return "next"
        return "alone" if counts[t] == 1 else "other_shared"

    return np.array([place(t) for t in rec["tile"]]), ranked


def homog_reference() -> dict:
    ref = {}
    for k in range(6):
        piles = []
        for p in sorted((REPO / "data" / "article_figures" / "runs" / f"homog_c{k:02d}").glob(
                "seed_*.json")):
            t = json.loads(p.read_text())["traj"]
            st = np.asarray(t["step"])
            piles.append(float(np.mean(np.asarray(t["largest_cluster"])[st > 420] / 50)))
        ref[f"c={k / 10:.1f}"] = float(np.mean(piles)) if piles else None
    return ref


def analyse(arm: str) -> dict:
    recs = read_records(arm)
    c_all = np.concatenate([r["c"] for r in recs])
    places, ranked = zip(*(classify(r) for r in recs))
    place_all = np.concatenate(places)
    n = np.array([len(r["c"]) for r in recs], float)
    first = np.array([rk[0][1] for rk in ranked]) / n
    second = np.array([rk[1][1] if len(rk) > 1 else 0 for rk in ranked]) / n
    alone = np.array([sum(1 for _t, v in rk if v == 1) for rk in ranked]) / n
    other = 1.0 - first - second - alone
    two = [(r, rk) for r, rk in zip(recs, ranked) if len(rk) > 1]
    adjacent = [chebyshev(rk[0][0], rk[1][0]) == 1 for _r, rk in two]
    c_second = [float(np.mean([c for c, t in zip(r["c"], r["tile"]) if t == rk[1][0]]))
                for r, rk in two]
    same_main = [a[1][0][0] == b[1][0][0] for a, b in zip(
        zip(recs, ranked), list(zip(recs, ranked))[1:])
        if a[0]["seed"] == b[0]["seed"] and b[0]["step"] - a[0]["step"] == 10]
    by_bin = {}
    idx = np.digitize(c_all, BINS) - 1
    for b, name in enumerate(BIN_NAMES):
        k = idx == b
        by_bin[name] = {"share_of_researchers": float(k.mean()),
                        **{f"share_{p}": (float(np.mean(place_all[k] == p)) if k.any() else None)
                           for p in PLACES}}
    off = place_all != "main"
    hist = {p: np.histogram(c_all[place_all == p], bins=HIST_EDGES)[0] / c_all.size
            for p in PLACES}
    return {
        "records": len(recs), "researcher_records": int(c_all.size),
        "curiosity": {
            "mean": float(c_all.mean()), "sd": float(c_all.std()),
            "p10": float(np.quantile(c_all, 0.1)), "p50": float(np.quantile(c_all, 0.5)),
            "p90": float(np.quantile(c_all, 0.9)), "max_mean_over_records":
                float(np.mean([r["c"].max() for r in recs])),
            "share_exactly_0": float(np.mean(c_all == 0.0)),
            "share_above_0p3": float(np.mean(c_all >= 0.3)),
            "share_above_0p5": float(np.mean(c_all >= 0.5)),
        },
        "crowding": {"share_most_crowded_tile": float(first.mean()),
                     "share_second_tile": float(second.mean()),
                     "share_other_shared_tiles": float(other.mean()),
                     "share_alone": float(alone.mean()),
                     "share_on_or_next_to_most_crowded_tile": float(
                         np.mean(np.isin(place_all, ("main", "next")))),
                     "second_tile_is_neighbour_of_first": float(np.mean(adjacent)),
                     "second_tile_size_mean": float(np.mean([rk[1][1] for _r, rk in two])),
                     "second_tile_mean_c": float(np.mean(c_second)),
                     "most_crowded_tile_same_10_steps_later": float(np.mean(same_main))},
        "by_curiosity_bin": by_bin,
        "mean_c_on_main_tile": float(c_all[~off].mean()),
        "mean_c_off_main_tile": float(c_all[off].mean()),
        "share_of_off_main_with_c_ge_0p3": float(np.mean(c_all[off] >= 0.3)),
        "share_of_off_main_with_c_lt_0p2": float(np.mean(c_all[off] < 0.2)),
        "_hist": {p: h.tolist() for p, h in hist.items()},
    }


def figure(res: dict) -> None:
    fig, axes = plt.subplots(1, len(ARMS), figsize=(10, 3.6), sharey=True)
    centers = HIST_EDGES[:-1] + 0.025
    for ax, arm in zip(axes, ARMS):
        bottom = np.zeros(len(centers))
        for p in PLACES:
            h = np.asarray(res[arm]["_hist"][p])
            ax.bar(centers, h, width=0.05, bottom=bottom, color=PLACE_COLORS[p],
                   edgecolor="white", linewidth=1.0, label=PLACE_LABELS[p])
            bottom += h
        ax.axvline(0.3, color=F.TEXT2, lw=0.8, ls=":")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Curiosity")
        cr = res[arm]["crowding"]
        ax.set_title(f"{LABELS[arm]}\nmean curiosity {res[arm]['curiosity']['mean']:.2f}; "
                     f"{cr['share_most_crowded_tile']:.0%} on the most crowded tile, "
                     f"{cr['share_on_or_next_to_most_crowded_tile']:.0%} on it or next to it",
                     fontsize=8.5)
    axes[0].set_ylabel("Share of researchers")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    fig.text(0.5, -0.03, "Founders' curiosity drawn in 0-0.3 (dotted line: upper end). "
             "Generation 10 (steps 721-800), every researcher every 10 steps, 40 runs per arm; "
             "N = 50, hill landscape, mutation SD 0.1.", ha="center", fontsize=7.5,
             color=F.TEXT2)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    res = {arm: analyse(arm) for arm in ARMS}
    figure(res)
    out = {"written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "source": str(POP.relative_to(REPO)), "window_steps": list(WINDOW),
           "homogeneous_reference_share_most_crowded_tile": homog_reference(),
           **{arm: {k: v for k, v in r.items() if not k.startswith("_")} for arm, r in res.items()}}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "written_at"}, indent=1))


if __name__ == "__main__":
    main()
