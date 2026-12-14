"""Article figures 1-4 from the runs of ``run_article_figures.py``.

Writes to ``drafts/article_latex_files/figures/``:

- ``fig1_curiosity_vs_harvest``: knowledge harvested per generation, averaged
  over the 500 steps, against curiosity; homogeneous populations c = 0, 0.1,
  ..., 1 and the heterogeneous population (c ~ U(0, 1), drawn at its mean 0.5).
  Hill landscape (``mgstd5``).
- ``fig2_harvest_over_time``: the same runs over time.
- ``reproduction/<landscape>_<stock>/``: figures 3-5 (5 from
  ``plot_article_figure5.py``), one folder per variant, drawn for every variant
  whose runs exist.  Inherited curiosity; the supervisor is drawn by lottery or
  in proportion to a prestige-visibility stock.  ``<landscape>``: ``hills``
  (``mgstd5``) or ``noise`` (``randominit``); ``<stock>``: ``cumulative``
  (the ``prestige_visibility`` stock, arm ``pvis``) or ``vanishing`` (the same
  credit with the ADR-0003 vanishing rule, 5-year half-life, arm ``pvis_van``).

  - ``fig3_harvest_with_reproduction``: harvest over time, lottery vs selection.
  - ``fig4_curiosity_with_reproduction``: the same runs, mean curiosity over time.

- ``potential_landscape/`` (Paul, 2026-12-14, ``IE-0009``, called new_peak
  there; ``ADR-0005`` mode 5): the same figures with potential-landscape
  refilling in place of the Gaussian refill (runs of
  ``run_article_figures.py --refill potential_landscape``, hills only,
  selection on the vanishing stock): ``potential_landscape/fig1_curiosity_vs_harvest``,
  ``potential_landscape/fig2_harvest_over_time``,
  ``potential_landscape/reproduction/hills_vanishing/fig3``-``fig5``.

- ``figures_manifest.json``: per figure, the landscape, runs and arms used,
  key numbers; units and smoothing.  Entries whose files are gone are dropped.

Each figure as PDF (for LaTeX) and PNG (preview).  Units: the knowledge stock
is normalised to 1 and conserved by the refill, so harvest is a share of the
stock; one generation is 80 steps (40 years).  Harvest over time: the flow of
each 10-step record, scaled to a generation (x 8), smoothed per run by a
centred moving average over 5 records (50 steps; shorter windows at the
edges), then averaged over runs.  Bands and bars: 95% confidence interval of
the mean over runs.  Works on a partial sweep: each figure uses the seeds
finished for all of its arms.  Every plotted value comes from the run files.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "data" / "article_figures" / "runs"
RUNS_DIRS = {"mgstd5": RUNS, "noise": REPO / "data" / "article_figures_noise" / "runs",
             "mgstd5_potential_landscape": REPO / "data" / "article_figures_potential_landscape" / "runs"}
WORLDS = {
    "mgstd5": "N = 50, 20 x 20 torus, mgstd5 landscape (two von Mises hills), "
              "Gaussian refill sigma 5, 500 steps",
    "noise": "N = 50, 20 x 20 torus, noise landscape (randominit: i.i.d. U(0, 1) per tile, "
             "share-normalised), Gaussian refill sigma 5, 500 steps",
    "mgstd5_potential_landscape": "N = 50, 20 x 20 torus, mgstd5 landscape (two von Mises hills), "
                                  "potential_landscape refill (ADR-0005 mode 5, IE-0009: each "
                                  "harvest spread over the tiles in proportion to a hidden "
                                  "potential landscape, a new one drawn each time a full stock "
                                  "has been harvested), 500 steps",
}
POTENTIAL = "potential_landscape"  # ADR-0005 mode 5; world suffix and figure folder
FIGDIR = REPO / "drafts" / "article_latex_files" / "figures"
LANDSCAPE_DIR = {"mgstd5": "hills", "noise": "noise"}
SELECTIONS = {
    "cumulative": dict(arm="pvis", stock="prestige_visibility (cumulative)",
                       label="Selection (supervisor drawn by prestige-visibility)"),
    "vanishing": dict(arm="pvis_van", stock="prestige_visibility_vanishing (5-year half-life)",
                      label="Selection (supervisor drawn by vanishing\nprestige-visibility, "
                            "5-year half-life)"),
}
LOTTERY_LABEL = "Lottery (supervisor drawn at random)"
GEN, RECORD, STEPS = 80, 10, 500
SMOOTH = 5  # records (50 steps)
HOMOG = [f"homog_c{k:02d}" for k in range(11)]

BLUE, ORANGE, GREY = "#2370cd", "#f47230", "#6e6e6e"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.6,
    "pdf.fonttype": 42,
})
SIZE = (5.5, 3.4)  # inches, about 140 mm wide
HARVEST_LABEL = "Knowledge harvested per generation\n(share of the knowledge stock)"
TIME_LABEL = "Time (generations of 40 years)"


def prefix_of(world: str) -> str:
    """Folder of a world's figures relative to ``FIGDIR``: '' (Gaussian refill) or 'potential_landscape/'."""
    return f"{POTENTIAL}/" if world.endswith(f"_{POTENTIAL}") else ""


def variant_name(landscape: str, stock: str) -> str:
    """Folder of one variant of figures 3-5, relative to ``FIGDIR``."""
    base = landscape.removesuffix(f"_{POTENTIAL}")
    return f"{prefix_of(landscape)}reproduction/{LANDSCAPE_DIR[base]}_{stock}"


def source_of(landscape: str) -> dict:
    return {"landscape": landscape, "world": WORLDS[landscape],
            "runs": f"{RUNS_DIRS[landscape].relative_to(REPO)} (scripts/evolution/run_article_figures.py)"}


def load(arm: str, landscape: str = "mgstd5") -> dict[int, dict]:
    out = {}
    for p in sorted((RUNS_DIRS[landscape] / arm).glob("seed_*.json")):
        d = json.loads(p.read_text())
        out[d["seed"]] = d
    return out


def common_seeds(runs: dict[str, dict[int, dict]], arms: list[str]) -> list[int]:
    seeds = None
    for a in arms:
        s = set(runs[a])
        seeds = s if seeds is None else seeds & s
    return sorted(seeds or [])


def smooth(x: np.ndarray, w: int = SMOOTH) -> np.ndarray:
    num = np.convolve(x, np.ones(w), mode="same")
    den = np.convolve(np.ones_like(x), np.ones(w), mode="same")
    return num / den


def harvest_series(run: dict) -> np.ndarray:
    return smooth(np.asarray(run["traj"]["flow_window"], float) * (GEN / RECORD))


def window_value(run: dict, figure: str, records: slice) -> float:
    """Harvest over the window (fig 3, share of the stock) or its mean curiosity (fig 4)."""
    if figure.startswith("fig3"):
        return float(np.sum(np.asarray(run["traj"]["flow_window"][records], float)))
    return float(np.mean(np.asarray(run["traj"]["mean_c"][records], float)))


def mean_ci(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = mat.mean(axis=0)
    h = 1.96 * mat.std(axis=0, ddof=1) / np.sqrt(len(mat)) if len(mat) > 1 else np.zeros_like(m)
    return m, h


def save(fig, name: str) -> None:
    """``name`` relative to ``FIGDIR``, without extension."""
    (FIGDIR / name).parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def update_manifest(entries: dict, header: dict | None = None) -> dict:
    """Merge ``entries`` into ``figures_manifest.json``; drop entries whose PDF is gone."""
    mpath = FIGDIR / "figures_manifest.json"
    old = json.loads(mpath.read_text()) if mpath.is_file() else {}
    figures = {k: v for k, v in old.get("figures", {}).items() if (FIGDIR / f"{k}.pdf").is_file()}
    figures.update(entries)
    manifest = {**{k: v for k, v in old.items() if k != "figures"}, **(header or {}),
                "figures": dict(sorted(figures.items()))}
    mpath.write_text(json.dumps(manifest, indent=1))
    return manifest


def figures_1_2(entries: dict, world: str = "mgstd5") -> None:
    runs = {a: load(a, world) for a in HOMOG + ["hetero"]}
    pre = prefix_of(world)
    static = HOMOG + ["hetero"]
    seeds = common_seeds(runs, static)
    if not seeds:
        return
    c_vals = np.array([k / 10 for k in range(11)])
    per_gen = {a: np.array([runs[a][s]["traj"]["cumulative_flow"][-1] / (STEPS / GEN)
                            for s in seeds]) for a in static}
    m = np.array([per_gen[a].mean() for a in HOMOG])
    h = np.array([1.96 * per_gen[a].std(ddof=1) / np.sqrt(len(seeds)) if len(seeds) > 1 else 0.0
                  for a in HOMOG])
    mh, hh = per_gen["hetero"].mean(), (1.96 * per_gen["hetero"].std(ddof=1) / np.sqrt(len(seeds))
                                        if len(seeds) > 1 else 0.0)
    fig, ax = plt.subplots(figsize=SIZE)
    ax.errorbar(c_vals, m, yerr=h, color=BLUE, marker="o", ms=5, capsize=2,
                label="Homogeneous population (every researcher has curiosity c)")
    ax.errorbar([0.5], [mh], yerr=[hh], color=ORANGE, marker="D", ms=7, capsize=2, ls="none",
                label="Heterogeneous population (c drawn uniformly in [0, 1])")
    ax.set_xlabel("Curiosity c")
    ax.set_ylabel(HARVEST_LABEL)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks(c_vals)
    ax.set_ylim(0, None)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, f"{pre}fig1_curiosity_vs_harvest")

    t = np.asarray(runs["hetero"][seeds[0]]["traj"]["step"]) / GEN
    fig, ax = plt.subplots(figsize=SIZE)
    cmap = plt.get_cmap("Blues")
    for k, a in enumerate(HOMOG):
        mm, _ = mean_ci(np.array([harvest_series(runs[a][s]) for s in seeds]))
        ax.plot(t, mm, color=cmap(0.25 + 0.75 * k / 10), lw=1.3)
    mm, _ = mean_ci(np.array([harvest_series(runs["hetero"][s]) for s in seeds]))
    ax.plot(t, mm, color=ORANGE, lw=2.2, ls="--",
            label="Heterogeneous population\n(c drawn uniformly in [0, 1])")
    sm = matplotlib.cm.ScalarMappable(cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "ramp", [cmap(0.25 + 0.75 * k / 10) for k in range(11)]), norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, pad=0.02)
    cb.set_label("Curiosity c (homogeneous populations)")
    cb.outline.set_edgecolor(TEXT2)
    ax.set_xlabel(TIME_LABEL)
    ax.set_ylabel(HARVEST_LABEL)
    ax.set_xlim(0, STEPS / GEN)
    ax.set_ylim(0, None)
    ax.legend(loc="upper right", fontsize=8)
    save(fig, f"{pre}fig2_harvest_over_time")
    entries[f"{pre}fig1_curiosity_vs_harvest"] = {
        **source_of(world), "arms": static, "runs_per_arm": len(seeds),
        "harvest_per_generation_mean": {a: float(per_gen[a].mean()) for a in static}}
    entries[f"{pre}fig2_harvest_over_time"] = {**source_of(world), "arms": static,
                                               "runs_per_arm": len(seeds)}


def figures_3_4(landscape: str, stock: str, entries: dict) -> None:
    sel = SELECTIONS[stock]
    evo = ["lottery", sel["arm"]]
    runs = {a: load(a, landscape) for a in evo}
    seeds = common_seeds(runs, evo)
    if not seeds:
        return
    t = np.asarray(runs["lottery"][seeds[0]]["traj"]["step"]) / GEN
    style = {"lottery": dict(color=GREY, ls="--", label=LOTTERY_LABEL),
             sel["arm"]: dict(color=BLUE, ls="-", label=sel["label"])}
    folder = variant_name(landscape, stock)
    for name, series, ylabel, loc in (
            ("fig3_harvest_with_reproduction", harvest_series, HARVEST_LABEL, "upper right"),
            ("fig4_curiosity_with_reproduction",
             lambda r: np.asarray(r["traj"]["mean_c"], float), "Mean curiosity of the population",
             "lower left")):
        fig, ax = plt.subplots(figsize=SIZE)
        for a in evo:
            mm, hh = mean_ci(np.array([series(runs[a][s]) for s in seeds]))
            ax.fill_between(t, mm - hh, mm + hh, color=style[a]["color"], alpha=0.18, lw=0)
            ax.plot(t, mm, **style[a])
        ax.set_xlabel(TIME_LABEL)
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, STEPS / GEN)
        ax.set_ylim(0, None)
        ax.legend(loc=loc, fontsize=8)
        save(fig, f"{folder}/{name}")
        entries[f"{folder}/{name}"] = {
            **source_of(landscape), "selection_stock": sel["stock"], "arms": evo,
            "runs_per_arm": len(seeds),
            "selection_source": sorted({runs[sel["arm"]][s].get("source", "run") for s in seeds}),
            **{f"{label}_mean_over_runs": {
                a: float(np.mean([window_value(runs[a][s], name, sl) for s in seeds])) for a in evo}
               for label, sl in (("first_80_steps", slice(0, 8)), ("last_80_steps", slice(-8, None)))}}


def main() -> int:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    entries: dict = {}
    figures_1_2(entries)
    figures_1_2(entries, f"mgstd5_{POTENTIAL}")
    for landscape in RUNS_DIRS:
        for stock in SELECTIONS:
            figures_3_4(landscape, stock, entries)
    header = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "script": "scripts/evolution/plot_article_figures.py (figures 1-4), "
                        "plot_article_figure5.py (figure 5)",
              "worlds": WORLDS,
              "units": "harvest as share of the knowledge stock (normalised to 1, conserved); "
                       "1 generation = 80 steps = 40 years",
              "smoothing": f"centred moving average over {SMOOTH} records of 10 steps, per run",
              "intervals": "95% CI of the mean over runs"}
    update_manifest(entries, header)
    print(json.dumps({k: v["runs_per_arm"] for k, v in entries.items()}, indent=0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
