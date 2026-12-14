"""Canonical stock-conserving refill modes (``ADR-0005``).

``MyModel(refill_mode=...)`` selects one of five modes. ``K_tot`` is the
initial stock (1 under ``share`` normalisation).

- ``"off"``: no refill; the default. Nothing is drawn, so ``MyModel`` stays
  bit-identical to the model before ``ADR-0005``.
- ``"random_cells"``: the knowledge harvested during a step is spread equally
  over ``refill_n_cells`` tiles. The tiles are drawn without replacement at
  the end of the step.
- ``"gaussian_neighbour"``: each harvest goes to one other tile, drawn from a
  discretised torus Gaussian around the source (``refill_sigma``, source
  excluded). The kernel and the draw are those of
  ``scripts/refill_gaussian/run_refill_gaussian.py`` (one draw of the model's
  generator per harvest), so the mode reproduces that code's runs exactly.
- ``"periodic_peak"``: the harvested mass accumulates. Every ``refill_period``
  steps it comes back as one torus Gaussian peak (``refill_peak_sigma``)
  holding exactly that mass. The peak is placed at the ``"maximin"`` tile (the
  tile farthest from every active scientist, Manhattan torus distance,
  deterministic ties, as in ``darwinian_v2_paradigm_shock``) or at a
  ``"random"`` tile.
- ``"potential_landscape"``: each harvest is spread over all tiles in
  proportion to a hidden potential landscape of unit mass. Once ``K_tot`` has
  been harvested since that potential was drawn, a new one is drawn with the
  initial landscape's recipe. A harvest that crosses the line is split
  between the old and the new potential. Identical to Paul's "new-peak
  refilling" (``IE-0009``), first built as
  ``scripts/evolution/newpeak_model.py`` (commit ``043fa2b``; retired on
  2026-12-14 once this mode reproduced its runs exactly).

Random draws:

- ``gaussian_neighbour`` uses the model's generator, as the legacy code did.
- ``random_cells``, a ``"random"`` peak placement and the potentials use
  dedicated generators seeded from ``agent_seed``. Every arm of one seed then
  sees the same refill draws.

Refills applied at the end of a step (``random_cells``, ``periodic_peak``)
resynchronise ``previous_knowledge``, so the next step's ideal merit is scored
against the refilled map (as ``darwinian_v2_paradigm_shock`` did).

The engine keeps all its state; ``MyModel`` stores only ``_refill_engine``.
Its private name keeps it out of ``io.build_report`` and away from the
``refill_mode`` / ``refill_sigma`` attributes of the legacy subclasses.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

REFILL_MODES = ("off", "random_cells", "gaussian_neighbour", "periodic_peak", "potential_landscape")
PEAK_PLACEMENTS = ("maximin", "random")
#: Seed tag of the potential landscapes. It keeps the value of
#: the retired ``newpeak_model.POTENTIAL_TAG``, so the stored runs are reproduced.
POTENTIAL_TAG = 20261214
RANDOM_CELLS_TAG = 50001
PEAK_PLACEMENT_TAG = 50002


# ---------------------------------------------------------------- kernels
def torus_gaussian_probs(size: int, sigma: float) -> np.ndarray:
    """Weights of the ``gaussian_neighbour`` kernel over the torus offsets (source excluded).

    The float operations are those of
    ``GaussianRefillModel._torus_gaussian_probs``, so the CDF is bit-identical.
    """
    n = size
    weights = np.empty((n, n), dtype=np.float64)
    for ox in range(n):
        dx = ox if ox <= n // 2 else ox - n
        for oy in range(n):
            dy = oy if oy <= n // 2 else oy - n
            weights[ox, oy] = np.exp(-0.5 * (dx * dx + dy * dy) / (sigma * sigma))
    weights[0, 0] = 0.0
    total = weights.sum()
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"degenerate Gaussian kernel for sigma={sigma!r}")
    return weights.ravel() / total


def draw_potential(cell_init_function: Callable, generation_params: dict, size: int,
                   agent_seed: int, cycle: int) -> np.ndarray:
    """Potential landscape number ``cycle`` of run ``agent_seed``, as a share map (sums to 1).

    Same recipe as the initial landscape: ``cell_init_function`` over the grid
    with the run's generation parameters, but with a fresh ``seed`` parameter
    (the peak positions of ``multipleGaussians``) and a fresh generator (the
    per-tile draws of ``randominit`` and ``noisyGaussian``).
    """
    rng = np.random.default_rng(np.random.SeedSequence([int(agent_seed), int(cycle), POTENTIAL_TAG]))
    params = dict(generation_params)
    params["seed"] = int(rng.integers(np.iinfo(np.int32).max))
    values = np.empty((size, size), dtype=np.float64)
    for x in range(size):
        for y in range(size):
            values[x, y] = cell_init_function(x, y, size, params, rng)
    total = values.sum()
    if not np.all(np.isfinite(values)) or np.any(values < 0.0) or total <= 0.0:
        raise ValueError(f"degenerate potential landscape (seed {agent_seed}, cycle {cycle})")
    return values / total


def maximin_tile(size: int, positions: list[tuple[int, int]]) -> tuple[int, int]:
    """Tile maximising the minimum Manhattan torus distance to ``positions``.

    Ties go to the larger mean distance, then to the first ``(x, y)``. No
    random draw. Same rule as ``choose_shock_center`` in
    ``scripts/darwinian_curiosity/run_v2_paradigm_shock.py`` (folder fused
    into ``scripts/evolution/`` on 2026-12-14; commit ``499a930`` holds it).
    """
    pos = np.asarray(positions, dtype=np.int64)
    xs = np.arange(size)[:, None, None]
    ys = np.arange(size)[None, :, None]
    dx = np.abs(xs - pos[:, 0][None, None, :])
    dx = np.minimum(dx, size - dx)
    dy = np.abs(ys - pos[:, 1][None, None, :])
    dy = np.minimum(dy, size - dy)
    dists = dx + dy
    min_d = dists.min(axis=2)
    mean_d = dists.mean(axis=2)
    cand = min_d == min_d.max()
    best = np.argwhere(cand & (mean_d >= float(mean_d[cand].max()) - 1e-12))
    return int(best[0, 0]), int(best[0, 1])


def torus_gaussian_mass(size: int, center: tuple[int, int], std: float, total_mass: float) -> np.ndarray:
    """Discretised torus Gaussian peak with sum ``total_mass`` (``build_torus_gaussian_mass``)."""
    cx, cy = center
    xs = np.arange(size)[:, None]
    ys = np.arange(size)[None, :]
    dx = np.abs(xs - cx)
    dx = np.minimum(dx, size - dx)
    dy = np.abs(ys - cy)
    dy = np.minimum(dy, size - dy)
    w = np.exp(-0.5 * (dx * dx + dy * dy) / (std * std))
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"degenerate Gaussian peak for std={std!r}")
    return (total_mass / total) * w


# ---------------------------------------------------------------- engine
class RefillEngine:
    """State and hooks of one ``ADR-0005`` refill mode for one model."""

    def __init__(self, model: Any, mode: str = "off", *, n_cells: int = 1,
                 sigma: float | None = None, period: int = 100, peak_sigma: float = 3.0,
                 placement: str = "maximin", cell_init_function: Callable | None = None):
        if mode not in REFILL_MODES:
            raise ValueError(f"refill_mode must be one of {REFILL_MODES}, got {mode!r}")
        self.model = model
        self.mode = mode
        size = model.size
        # flow accounting (ADR-0005 measurement rule), kept in every mode
        self.harvested = np.float64(0.0)   # cumulative harvest flow, sum of removed amounts
        self.added = np.float64(0.0)       # cumulative refill
        self.events: list[tuple] = []      # potential draws (step, cycle, harvested) / peaks
        self.stock_total = float(np.sum(model.grid.properties["knowledge"].data))
        self.n_cells = int(n_cells)
        self.sigma = None if sigma is None else float(sigma)
        self.period = int(period)
        self.peak_sigma = float(peak_sigma)
        self.placement = placement
        self._step_acc = np.float64(0.0)
        if mode == "random_cells":
            if not 1 <= self.n_cells <= size * size:
                raise ValueError(f"refill_n_cells must be in [1, {size * size}], got {n_cells!r}")
            self._rng = np.random.default_rng(
                np.random.SeedSequence([int(model._seed), RANDOM_CELLS_TAG]))
        elif mode == "gaussian_neighbour":
            if self.sigma is None or not np.isfinite(self.sigma) or self.sigma <= 0.0:
                raise ValueError("gaussian_neighbour needs a positive finite refill_sigma")
            self._cdf = np.cumsum(torus_gaussian_probs(size, self.sigma))
        elif mode == "periodic_peak":
            if self.period < 1 or not np.isfinite(self.peak_sigma) or self.peak_sigma <= 0.0:
                raise ValueError("periodic_peak needs refill_period >= 1 and refill_peak_sigma > 0")
            if placement not in PEAK_PLACEMENTS:
                raise ValueError(f"refill_peak_placement must be one of {PEAK_PLACEMENTS}")
            self._rng = np.random.default_rng(
                np.random.SeedSequence([int(model._seed), PEAK_PLACEMENT_TAG]))
        elif mode == "potential_landscape":
            if cell_init_function is None:
                raise ValueError("potential_landscape needs the model's cell_init_function")
            self._cell_init_function = cell_init_function
            self.potential_cycle = 0
            self.potential_left = 0.0
            self._potential: np.ndarray | None = None
            self._next_potential()

    # ------------------------------------------------------------ hooks
    def on_harvest(self, pos: tuple[int, int], removed: np.float64) -> None:
        """Called by ``MyModel.farm`` after every harvest, with the amount removed."""
        self.harvested += removed
        mode = self.mode
        if mode == "off" or not removed > 0.0:
            return
        if mode == "gaussian_neighbour":
            n = self.model.size
            idx = int(np.searchsorted(self._cdf, self.model.rng.random(), side="right"))
            idx = min(idx, n * n - 1)
            ox, oy = divmod(idx, n)
            x, y = pos
            self.model.grid.properties["knowledge"].data[((x + ox) % n, (y + oy) % n)] += removed
            self.added += removed
        elif mode == "potential_landscape":
            self._spread_on_potential(removed)
        else:  # random_cells, periodic_peak: returned at the end of the step / epoch
            self._step_acc += removed

    def on_step_end(self) -> None:
        """Called by ``MyModel.end_loop_update`` once per step, after the legacy question refill."""
        mode = self.mode
        if mode in ("off", "gaussian_neighbour", "potential_landscape"):
            return
        knowledge = self.model.grid.properties["knowledge"].data
        if mode == "random_cells":
            if self._step_acc > 0.0:
                n = self.model.size
                cells = self._rng.choice(n * n, size=self.n_cells, replace=False)
                knowledge.flat[cells] += self._step_acc / self.n_cells
                self.added += self._step_acc
                self._step_acc = np.float64(0.0)
                self._sync_previous()
        elif mode == "periodic_peak":
            step = int(self.model.steps)
            if step > 0 and step % self.period == 0 and self._step_acc > 0.0:
                n = self.model.size
                if self.placement == "maximin":
                    center = maximin_tile(n, [a.pos for a in self.model._scientists])
                else:
                    center = (int(self._rng.integers(n)), int(self._rng.integers(n)))
                mass = float(self._step_acc)
                knowledge += torus_gaussian_mass(n, center, self.peak_sigma, mass)
                self.added += self._step_acc
                self.events.append((step, center, mass))
                self._step_acc = np.float64(0.0)
                self._sync_previous()

    # ------------------------------------------------------------ helpers
    def _sync_previous(self) -> None:
        self.model.grid.properties["previous_knowledge"].data = (
            self.model.grid.properties["knowledge"].data.copy())

    def _next_potential(self) -> None:
        m = self.model
        self.potential_cycle += 1
        self._potential = draw_potential(self._cell_init_function, m.generation_params, m.size,
                                         m._seed, self.potential_cycle)
        self.potential_left = self.stock_total
        self.events.append((int(getattr(m, "steps", 0)), self.potential_cycle, float(self.harvested)))

    def _spread_on_potential(self, amount: np.float64) -> None:
        # The float operations of the retired newpeak_model.NewPeakModel._refill, in the same order.
        knowledge = self.model.grid.properties["knowledge"].data
        left = float(amount)
        while left > 0.0:
            a = min(left, self.potential_left)
            knowledge += a * self._potential
            self.potential_left -= a
            left -= a
            self.added += a
            if self.potential_left <= 0.0:
                self._next_potential()
