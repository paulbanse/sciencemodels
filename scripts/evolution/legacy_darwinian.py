"""Jakob's ``DarwinianModel``, loaded from git history for equivalence checks.

``scripts/darwinian_curiosity/`` was fused into ``scripts/evolution/`` on
2026-12-14 (Paul): its selection loop is ``SelectionModel`` here, and its
extensions are parked in ``AdmiralsLog/proposals/P-0015``.  The folder was
deleted; commit ``PIN`` is the last one that holds it.  ``load()`` reads
``run_darwinian_curiosity.py`` from that commit into a temporary folder and
imports it, so the checks that compare the two implementations
(``check_darwinian_fusion.py``, case 4b of ``check_adr0005_equivalence.py``)
keep running without the folder.

Two lines are rewritten on import, both paths only: the repository root
(the file located it from its own position) and its output folder, which
goes to the temporary folder so that importing creates nothing under
``data/``.  The model code itself is imported byte for byte.
"""
from __future__ import annotations

import atexit
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PIN = "499a9301aeecff90db8fb6fd1e430ffcbeab3549"
SOURCE = "scripts/darwinian_curiosity/run_darwinian_curiosity.py"

_REPO_LINE = "REPO = Path(__file__).resolve().parents[2]"
_OUT_LINE = 'OUT = REPO / "data" / "darwinian_curiosity_v1"'
_module = None


def load():
    """Return the ``run_darwinian_curiosity`` module of commit ``PIN`` (cached)."""
    global _module
    if _module is not None:
        return _module
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{PIN}:{SOURCE}"],
                         capture_output=True, text=True, check=True).stdout
    tmp = Path(tempfile.mkdtemp(prefix="legacy_darwinian_"))
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)
    for old, new in ((_REPO_LINE, f"REPO = Path({str(REPO)!r})"),
                     (_OUT_LINE, f"OUT = Path({str(tmp / 'out')!r})")):
        if src.count(old) != 1:
            raise RuntimeError(f"expected one {old!r} in {SOURCE} at {PIN}")
        src = src.replace(old, new)
    path = tmp / "run_darwinian_curiosity.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("legacy_run_darwinian_curiosity", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _module = module
    return module
