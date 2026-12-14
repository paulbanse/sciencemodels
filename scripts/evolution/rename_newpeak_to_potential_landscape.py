"""Rename the new-peak data to the ``ADR-0005`` mode name, without rerunning (Paul, 2026-12-14).

``IE-0009`` "new_peak" refilling is ``ADR-0005`` mode 5, ``potential_landscape``.
Paul (2026-12-14): "don't rerun experiment, if the problem is naming, just adapt
the naming in the data".

This script changes names only:

- moves ``data/article_figures_newpeak`` to ``data/article_figures_potential_landscape``;
- in every run JSON, sets ``"refill": "new_peak"`` to ``"potential_landscape"``;
- in ``design.json``, does the same in each arm dict, rewrites the refill
  description and the model name as ``run_article_figures.py`` now writes
  them, and adds a ``renamed`` block that keeps the model the runs were made
  with;
- in ``population/design.json``, rewrites the refill description and adds a
  ``renamed`` block;
- in the ``meta`` string of every ``population/*/seed_*_extra.npz``, sets the
  refill name (the arrays are written back unchanged);
- appends one line to each ``run_log.txt``.

Numbers are untouched.  The script compares every number before and after:
JSON floats round-trip exactly, and each npz array is compared after it is
written.  The script can be run again: files already renamed are skipped.
``analysis/comparison.json`` is not edited here; rerun
``analyse_potential_landscape_article.py`` to rebuild it.

The runs were made by ``newpeak_model.NewPeakModel`` (commit ``043fa2b``).
``check_adr0005_equivalence.py`` shows that
``SelectionModel(refill_mode="potential_landscape")`` reproduces them exactly.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "data" / "article_figures_newpeak"
DST = REPO / "data" / "article_figures_potential_landscape"
OLD, NEW = "new_peak", "potential_landscape"
NOW = datetime.now(timezone.utc).isoformat(timespec="seconds")
RENAMED = {
    "from": OLD, "to": NEW, "at": NOW,
    "by": "scripts/evolution/rename_newpeak_to_potential_landscape.py",
    "old_folder": "data/article_figures_newpeak",
    "model_at_run": "newpeak_model.NewPeakModel (commit 043fa2b)",
    "why": "ADR-0005 mode name; Paul 2026-12-14: adapt the naming in the data, no rerun",
    "equivalence": "data/adr0005_checks/ (SelectionModel(refill_mode='potential_landscape') "
                   "reproduces the stored runs exactly)",
}
MODEL_NOW = "evolution_model.SelectionModel(refill_mode='potential_landscape')"
# identical to run_article_figures.POTENTIAL_REFILL_TEXT, so the driver accepts the renamed design.json
REFILL_TEXT = ("potential_landscape (ADR-0005 mode 5; called new_peak in IE-0009 until "
               "2026-12-14): each harvest spread over all tiles in proportion to a hidden "
               "potential landscape of total 1; a new potential, drawn with the initial "
               "landscape's recipe, each time a full stock has been harvested since the last")


def _write_json(path: Path, obj, indent) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=indent))
    os.replace(tmp, path)


def _numbers(obj):
    """Every number in a JSON object, in document order."""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _numbers(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield obj


def runs(root: Path) -> tuple[int, int]:
    done = skipped = 0
    for path in sorted((root / "runs").glob("*/seed_*.json")):
        d = json.loads(path.read_text())
        if d.get("refill") != OLD:
            skipped += 1
            continue
        before = list(_numbers(d))
        d["refill"] = NEW
        _write_json(path, d, None)  # the sweep wrote compact JSON
        assert list(_numbers(json.loads(path.read_text()))) == before, path
        done += 1
    return done, skipped


def design(root: Path) -> str:
    path = root / "design.json"
    d = json.loads(path.read_text())
    if "renamed" in d:
        return "skipped"
    for a in d["arms"]:
        if a.get("refill") == OLD:
            a["refill"] = NEW
    d["refill"] = REFILL_TEXT
    d["model"] = MODEL_NOW  # as run_article_figures.py now writes it; see renamed.model_at_run
    d["renamed"] = RENAMED
    _write_json(path, d, 1)
    return "renamed"


def population(root: Path) -> tuple[str, int, int]:
    path = root / "population" / "design.json"
    d = json.loads(path.read_text())
    status = "skipped"
    if "renamed" not in d:
        d["refill"] = ("potential_landscape (ADR-0005 mode 5; called new_peak in IE-0009 until "
                       "2026-12-14; runs made by newpeak_model.NewPeakModel)")
        d["renamed"] = RENAMED
        _write_json(path, d, 1)
        status = "renamed"
    done = skipped = 0
    for npz in sorted((root / "population").glob("*/seed_*_extra.npz")):
        with np.load(npz, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        meta = json.loads(str(arrays["meta"]))
        if meta.get("refill") != OLD:
            skipped += 1
            continue
        meta["refill"] = NEW
        arrays["meta"] = np.array(json.dumps(meta))
        tmp = npz.with_name(npz.stem + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        with np.load(tmp, allow_pickle=False) as z:
            assert set(z.files) == set(arrays)
            for k in arrays:
                if k != "meta":
                    assert np.array_equal(z[k], arrays[k]), (npz, k)
        os.replace(tmp, npz)
        done += 1
    return status, done, skipped


def main() -> int:
    if SRC.is_dir() and DST.exists():
        raise SystemExit(f"both {SRC} and {DST} exist; refusing to merge")
    if SRC.is_dir():
        os.rename(SRC, DST)
    if not DST.is_dir():
        raise SystemExit(f"{DST} not found")
    n_runs, n_runs_skip = runs(DST)
    d_status = design(DST)
    p_status, n_npz, n_npz_skip = population(DST)
    line = (f"[{NOW}] RENAMED new_peak -> potential_landscape (ADR-0005 mode 5), names only, "
            f"by rename_newpeak_to_potential_landscape.py; folder was data/article_figures_newpeak\n")
    for log in (DST / "run_log.txt", DST / "population" / "run_log.txt"):
        if "RENAMED new_peak" not in log.read_text():
            with log.open("a") as fh:
                fh.write(line)
    print(json.dumps({"folder": str(DST.relative_to(REPO)), "runs_renamed": n_runs,
                      "runs_skipped": n_runs_skip, "design": d_status, "population_design": p_status,
                      "npz_renamed": n_npz, "npz_skipped": n_npz_skip}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
