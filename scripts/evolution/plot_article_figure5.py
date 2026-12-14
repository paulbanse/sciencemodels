"""Article figure 5: behaviours inside the population (lottery vs selection).

Reads the researcher-level records of ``run_article_population.py``
(``data/article_figures[_noise]/population/<arm>/seed_XX_agents.csv.gz``) and
writes ``fig5_population_behaviours.{pdf,png}`` into each variant folder
``drafts/article_latex_files/figures/reproduction/<landscape>_<stock>/``
whose records exist (variants as in ``plot_article_figures.py``: landscape
``hills`` or ``noise``; selection on the ``cumulative`` or ``vanishing``
prestige-visibility stock).

Panels (N = 50, 500 steps, runs pooled; selection = supervisor drawn by the
prestige-visibility stock of the variant, lottery = supervisor drawn at random,
both with inherited curiosity):

(a) Curiosity distribution in generations 1, 3, 5 and in the last 80 steps:
    share of researchers per curiosity bin of 0.1, over all snapshots
    (every 10 steps) in the window.
(b) Last 80 steps: share of researchers by the number of researchers on
    their tile (themselves included).
(c) Last 80 steps: mean number of researchers on a researcher's tile, by the
    researcher's own curiosity.
(d) Last 80 steps: knowledge a researcher harvested over the 10 steps before
    each snapshot (the growth of their prestige stock, which accrues exactly
    the harvest), relative to a researcher on a tile holding the average
    knowledge (harvest rate 0.02 x stock 1 / 400 tiles per step), by the
    researcher's own curiosity.  Same reference on both landscapes.

Intervals in (b)-(d): 95% confidence interval over runs (each run's mean
first); a curiosity bin is drawn only where at least 5 runs have researchers
in it.  ``load_population`` returns the records as a DataFrame for other views.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import plot_article_figures as F  # noqa: E402  style, paths, save(), variants

plt = F.plt
POP = F.REPO / "data" / "article_figures" / "population"
POP_DIRS = {k: d.parent / "population" for k, d in F.RUNS_DIRS.items()}
WINDOWS = [((0, 80), "Generation 1"), ((160, 240), "Generation 3"),
           ((320, 400), "Generation 5"), ((420, 500), "Last 80 steps")]
LATE = (420, 500)
FLAT_HARVEST_PER_STEP = 0.02 / 400  # harvest rate x average tile (stock 1 over 400 tiles)
PILE_CLASSES = [(1, 1, "1\n(alone)"), (2, 2, "2"), (3, 5, "3-5"), (6, 10, "6-10"),
                (11, 20, "11-20"), (21, 50, "21+")]
C_BINS = np.linspace(0, 1, 11)
MIN_RUNS = 5


def load_population(arm: str, seeds=None, landscape: str = "mgstd5") -> pd.DataFrame:
    """All researcher records of one arm (columns of ``run_article_population.COLUMNS``
    plus ``seed``); ``landscape`` is ``"mgstd5"`` or ``"noise"``."""
    frames = []
    for p in sorted((POP_DIRS[landscape] / arm).glob("seed_*_agents.csv.gz")):
        seed = int(p.name.split("_")[1])
        if seeds is None or seed in seeds:
            frames.append(pd.read_csv(p).assign(seed=seed))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def with_recent_harvest(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``harvest_10`` (harvest over the 10 steps before the snapshot) for
    researchers present at the previous snapshot."""
    prev = df[["seed", "agent_id", "step", "prestige"]].copy()
    prev["step"] += 10
    out = df.merge(prev, on=["seed", "agent_id", "step"], how="left", suffixes=("", "_prev"))
    out["harvest_10"] = out["prestige"] - out["prestige_prev"]
    return out


def ci_over_runs(per_run: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.array(per_run.notna().sum(axis=0), dtype=float)
    m = np.array(per_run.mean(axis=0), dtype=float)
    h = 1.96 * np.array(per_run.std(axis=0, ddof=1), dtype=float) / np.sqrt(np.maximum(n, 1))
    m[n < MIN_RUNS] = np.nan
    return m, h, n


def draw(landscape: str, stock: str) -> tuple[str, dict] | None:
    """Figure 5 for one variant; ``None`` if its records are missing."""
    sel = F.SELECTIONS[stock]
    arms = {"lottery": dict(color=F.GREY, label=F.LOTTERY_LABEL),
            sel["arm"]: dict(color=F.BLUE, label=sel["label"])}
    data = {a: load_population(a, landscape=landscape) for a in arms}
    if not all(len(d) for d in data.values()):
        return None
    seeds = sorted(set.intersection(*(set(d.seed) for d in data.values())))
    if not seeds:
        return None
    data = {a: d[d.seed.isin(seeds)] for a, d in data.items()}

    fig = plt.figure(figsize=(7.4, 5.8))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.2], hspace=0.55)
    gtop = outer[0].subgridspec(1, 4, wspace=0.18)
    gbot = outer[1].subgridspec(1, 3, wspace=0.62, width_ratios=[1.3, 1, 1])
    top = [fig.add_subplot(gtop[0, i]) for i in range(4)]
    bottom = [fig.add_subplot(gbot[0, i]) for i in range(3)]
    for ax in top[1:]:
        ax.sharey(top[0])
        ax.tick_params(labelleft=False)

    # (a) curiosity distribution
    centres = (C_BINS[:-1] + C_BINS[1:]) / 2
    for ax, ((lo, hi), title) in zip(top, WINDOWS):
        for a, st in arms.items():
            w = data[a][(data[a].step > lo) & (data[a].step <= hi)]
            share = np.histogram(w.curiosity.clip(0, 1), bins=C_BINS)[0] / len(w) * 100
            if a != "lottery":
                ax.bar(centres, share, width=0.092, color=st["color"], alpha=0.85, label=st["label"])
            else:
                ax.stairs(share, C_BINS, color=st["color"], lw=1.4, ls="--", label=st["label"])
        ax.set_title(title, fontsize=8, loc="left", color=F.TEXT)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_xlabel("Curiosity", fontsize=8)
        ax.grid(axis="x", visible=False)
    top[0].set_ylabel("Researchers (%)")
    top[0].text(-0.38, 1.12, "(a)", transform=top[0].transAxes, fontsize=9, fontweight="bold")

    late = {a: with_recent_harvest(d)[lambda x: (x.step > LATE[0]) & (x.step <= LATE[1])]
            for a, d in data.items()}
    numbers = {}

    # (b) researchers by the size of their pile
    ax = bottom[0]
    xs = np.arange(len(PILE_CLASSES))
    for k, (a, st) in enumerate(arms.items()):
        d = late[a]
        per_run = pd.DataFrame({lab: d.groupby("seed").pile.apply(lambda s: ((s >= lo) & (s <= hi)).mean() * 100)
                                for lo, hi, lab in PILE_CLASSES})
        m, h, _ = ci_over_runs(per_run)
        ax.bar(xs + (k - 0.5) * 0.4, m, width=0.38, yerr=h, color=st["color"],
               alpha=0.85 if a != "lottery" else 0.55, capsize=1.5,
               error_kw=dict(lw=0.7, ecolor=F.TEXT2))
        numbers[f"{a}_share_by_pile_class_pct"] = dict(zip([c[2].replace("\n", " ") for c in PILE_CLASSES],
                                                           np.round(m, 2).tolist()))
    ax.set_xticks(xs)
    ax.set_xticklabels([c[2].replace("\n", " ") for c in PILE_CLASSES], fontsize=7,
                       rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Researchers on the same tile")
    ax.set_ylabel("Researchers (%)")
    ax.grid(axis="x", visible=False)

    # (c) pile size and (d) harvest, by own curiosity
    for ax, col, ylabel in ((bottom[1], "pile", "Researchers on the same\ntile (mean)"),
                            (bottom[2], "harvest_ratio", "Harvest relative to\nan average tile")):
        for a, st in arms.items():
            d = late[a].copy()
            d["harvest_ratio"] = d["harvest_10"] / (10 * FLAT_HARVEST_PER_STEP)
            d["cbin"] = np.clip(np.digitize(d.curiosity, C_BINS) - 1, 0, 9)
            per_run = d.dropna(subset=[col]).groupby(["seed", "cbin"])[col].mean().unstack().reindex(columns=range(10))
            m, h, n = ci_over_runs(per_run)
            ax.fill_between(centres, m - h, m + h, color=st["color"], alpha=0.18, lw=0)
            ax.plot(centres, m, color=st["color"], marker="o", ms=3,
                    ls="-" if a != "lottery" else "--")
            numbers[f"{a}_{col}_by_curiosity_bin"] = np.round(m, 3).tolist()
        ax.set_xlabel("Own curiosity")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_ylim(0, None)
    bottom[2].axhline(1.0, color=F.TEXT2, lw=0.8, ls=":")
    for ax, letter in zip(bottom, "bcd"):
        ax.text(-0.38, 1.06, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold")
    handles, labels = top[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    name = f"{F.variant_name(landscape, stock)}/fig5_population_behaviours"
    F.save(fig, name)
    return name, {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "scripts/evolution/plot_article_figure5.py",
        "landscape": landscape, "world": F.WORLDS[landscape], "selection_stock": sel["stock"],
        "data": f"{POP_DIRS[landscape].relative_to(F.REPO)} (scripts/evolution/run_article_population.py)",
        "arms": list(arms), "runs_per_arm": len(seeds), "late_window_steps": list(LATE),
        "numbers": numbers}


def main() -> int:
    entries = {}
    for landscape in POP_DIRS:
        for stock in F.SELECTIONS:
            out = draw(landscape, stock)
            if out is not None:
                entries[out[0]] = out[1]
    if not entries:
        print("no population records yet")
        return 1
    F.update_manifest(entries)
    print(json.dumps({k: v["runs_per_arm"] for k, v in entries.items()}, indent=0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
