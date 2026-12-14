"""New-peak refilling (``IE-0009``, Paul 2026-12-14) on top of ``EvolutionModel``.

The rule:

- ``T`` is the total knowledge of the initial landscape (1 under the
  ``share`` normalisation).
- A hidden *potential* landscape ``P_n`` of total ``T`` is drawn at the start.
  Researchers never see it.
- Every harvested amount goes back onto the visible map at once, spread over
  every tile in proportion to ``P_n``.
- Once the harvest since ``P_n`` was drawn reaches ``T``, ``P_n`` has been
  turned entirely into visible knowledge. ``P_{n+1}`` is then drawn and takes
  any remainder of the harvest that crossed the line.
- Knowledge that is not harvested stays where it is. The stock stays at ``T``
  at every step, as with the Gaussian refill, so the harvest-flow measures are
  unchanged.

Paul's rulings (2026-12-14):

- Spread each harvest over all tiles, rather than dropping it on one drawn
  tile.
- Draw each potential fresh, with the same recipe as the initial landscape:
  the same ``cell_init_function`` and generation parameters, a new seed, and
  no regard for where the researchers are.

Each potential comes from its own generator, seeded by
``(agent_seed, cycle, POTENTIAL_TAG)`` (``draw_potential``). The model's random
stream is therefore untouched, and every arm of one seed sees the same
sequence of potentials, so selection and lottery stay paired.

Nothing under ``sciencemodels/`` is edited. ``EvolutionModel`` is reused as
is: with ``refill_sigma=None`` its ``farm`` only removes the harvest and counts
the flow, and this class adds the refill afterwards.
"""
from __future__ import annotations

import numpy as np

from evolution_model import EvolutionModel

POTENTIAL_TAG = 20261214  # keeps the potentials' seeds apart from any other use of agent_seed


def draw_potential(cell_init_function, generation_params: dict, size: int,
                   agent_seed: int, cycle: int) -> np.ndarray:
    """Potential landscape number ``cycle`` of run ``agent_seed``, as a share map (sums to 1).

    Same recipe as the initial landscape: ``cell_init_function`` over the
    ``size x size`` grid with the run's generation parameters, but with a fresh
    ``seed`` parameter (peak positions of ``multipleGaussians``) and a fresh
    generator (per-tile draws of ``randominit``).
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


class NewPeakModel(EvolutionModel):
    """``EvolutionModel`` with new-peak refilling in place of the Gaussian refill."""

    def __init__(self, **kwargs):
        if kwargs.get("refill_sigma") is not None:
            raise ValueError("new-peak refilling replaces the Gaussian refill: pass refill_sigma=None")
        if kwargs.get("refill_mode", "off") != "off":
            raise ValueError("new-peak refilling needs refill_mode 'off'")
        self._cell_init_function = kwargs["cell_init_function"]
        self._potential: np.ndarray | None = None
        self._stock_total: float | None = None
        self.potential_cycle = 0
        self.potential_left = 0.0
        # (step, cycle, cumulative harvest flow) each time a potential is drawn
        self.potential_switches: list[tuple[int, int, float]] = []
        super().__init__(**kwargs)
        if self._potential is None:
            self._next_potential()

    # ------------------------------------------------------------ potential
    def _next_potential(self) -> None:
        if self._stock_total is None:
            # the initial map as built by MyModel._init_grid (normalised)
            self._stock_total = float(np.sum(self.grid.properties["initial_knowledge"].data))
        self.potential_cycle += 1
        self._potential = draw_potential(
            self._cell_init_function, self.generation_params, self.size,
            self._seed, self.potential_cycle)
        self.potential_left = self._stock_total
        self.potential_switches.append(
            (int(getattr(self, "steps", 0)), self.potential_cycle, float(self.cumulative_harvest_flow)))

    def _refill(self, amount: float) -> None:
        knowledge = self.grid.properties["knowledge"].data
        left = float(amount)
        while left > 0.0:
            if self._potential is None:
                self._next_potential()
            a = min(left, self.potential_left)
            knowledge += a * self._potential
            self.potential_left -= a
            left -= a
            self.cumulative_refill_added += a
            if self.potential_left <= 0.0:
                self._next_potential()

    # ------------------------------------------------------------ harvest
    def farm(self, pos, agent=None):
        knowledge = self.grid.properties["knowledge"].data
        before = np.float64(knowledge[pos])
        super().farm(pos, agent)  # refill_sigma None: harvest and flow accounting only
        removed = before - np.float64(knowledge[pos])
        if removed > 0.0:
            self._refill(removed)

    # ------------------------------------------------------------ records
    def step(self, endupdate=True):
        n = len(self.trajectory)
        super().step(endupdate=endupdate)
        if len(self.trajectory) > n:
            self.trajectory[-1]["potential_cycle"] = int(self.potential_cycle)
            self.trajectory[-1]["potential_left"] = float(self.potential_left)
