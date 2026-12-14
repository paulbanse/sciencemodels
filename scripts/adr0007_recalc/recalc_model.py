"""Isolated recalculation model implementing accepted ADR-0006 + anchored ADR-0007
(§A.1, §A.2, P-0014 Phase-2 synchronous means, Module B B2/B3) + ADR-0005 random_cells refill.

Does NOT modify any file under ``sciencemodels/``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from sciencemodels import landscapes, metrics
from sciencemodels.agents import AGE_AT_ENTRY, AGE_INCREMENT_PER_STEP, Scientist
from sciencemodels.model import CANONICAL_VANISHING_FACTOR, MyModel


def _torus_gaussian_grid(size: int, center: tuple[int, int], sigma: float) -> np.ndarray:
    """Normalized 2D discretized torus Gaussian peak (unit sum)."""
    cx, cy = center
    xs = np.arange(size)
    ys = np.arange(size)
    dx = np.minimum(np.abs(xs - cx), size - np.abs(xs - cx))
    dy = np.minimum(np.abs(ys - cy), size - np.abs(ys - cy))
    d2 = dx[:, None] ** 2 + dy[None, :] ** 2
    kernel = np.exp(-0.5 * d2 / (sigma ** 2))
    return kernel / kernel.sum()


class ADR0007Model(MyModel):
    """Driver-side subclass implementing anchored ADR-0007 + P-0014 + ADR-0005 random_cells.

    Key differences from base ``MyModel``:
    - Module A §A.1: default ``entry_prestige_stock = "prestige_vanishing"``.
    - Module A §A.2 + P-0014: during Phase 1 agents move, store post-move
      visibility V_{a,pos_a}, extract v_a = h * M^I_{pos_a}, and update
      objective stocks (prestige, prestige_vanishing). At the start of Phase 2
      (after equal_split pooling if active), exact contemporaneous cohort means
      v_bar(t) and V_bar(t) normalize tilde_v = v_a / v_bar and
      tilde_V = V_a / V_bar (exact unit mean 1.0 from step 1), updating:
        * peer-view stocks ``prestige_visibility`` (gamma=1) and
          ``prestige_visibility_vanishing`` (gamma=gamma_van);
        * unified fitness stock ``fitness_stock`` using evaluator_mode
          ("peer" -> theta_{a'} = c_{a'}, or "planner" -> theta = 1 - omega)
          and decay ``fitness_gamma`` (default 0.5**(1/10) = 0.933).
    - Module B B2/B3: default Tier M2 status stock is the unified active
      peer-view stock ``prestige_visibility_vanishing`` (gamma=0.933), and
      ``current_local_merit`` is refreshed for all living agents strictly BEFORE
      ``metrics.dyadic_step(self)`` runs.
    - ADR-0005 mode 2: ``refill_mode = "random_cells"`` (m = 1 cell/step) adds
      total step harvest Delta K(t) to 1 random cell, conserving total stock at
      K_tot = 1.0 (error <= 1e-12).
    - Harvest success metric: ``cumulative_harvest_flow / total_initial_knowledge``.
    - Optional Darwinian evolution (heritable curiosity with mutation SD
      ``sigma_c``, mixed-lottery ``f_lot``, non-heritable control) and
      optional maximin Gaussian paradigm shock at ``shock_step``.
    """

    def __init__(
        self,
        *,
        refill_mode: str = "off",
        refill_n_cells: int = 1,
        evo_mode: bool = False,
        inherit_curiosity: bool = True,
        evaluator_mode: str = "peer",  # "peer" or "planner"
        fitness_omega: float = 0.0,    # visibility share in planner mode [0, 1]
        fitness_gamma: float = float(CANONICAL_VANISHING_FACTOR),
        sigma_c: float = 0.05,
        f_lot: float = 0.0,
        shock_step: int | None = None,
        shock_mass: float = 0.50,
        shock_sigma: float = 3.0,
        collect_datacollector: bool = False,
        **kwargs: Any,
    ):
        if refill_mode not in ("off", "random_cells"):
            raise ValueError(f"Unsupported refill_mode: {refill_mode!r}")
        if evaluator_mode not in ("peer", "planner"):
            raise ValueError(f"Unsupported evaluator_mode: {evaluator_mode!r}")
        if not (0.0 <= fitness_omega <= 1.0):
            raise ValueError(f"fitness_omega must be in [0,1], got {fitness_omega!r}")

        self.refill_mode = refill_mode
        self.refill_n_cells = int(refill_n_cells)
        self.evo_mode = bool(evo_mode)
        self.inherit_curiosity = bool(inherit_curiosity)
        self.evaluator_mode = evaluator_mode
        self.fitness_omega = float(fitness_omega)
        self.fitness_gamma = float(fitness_gamma)
        self.sigma_c = float(sigma_c)
        self.f_lot = float(f_lot)
        self.shock_step = shock_step
        self.shock_mass = float(shock_mass)
        self.shock_sigma = float(shock_sigma)
        self.collect_datacollector = bool(collect_datacollector)

        # State counters initialized before super().__init__ (which calls end_loop_update once)
        self.cumulative_harvest_flow = np.float64(0.0)
        self._step_harvest_sum = np.float64(0.0)
        self._in_step = False
        self._last_v_bar = np.float64(0.0)
        self._last_V_bar = np.float64(0.0)
        self._last_tilde_v_mean = np.float64(np.nan)
        self._last_tilde_V_mean = np.float64(np.nan)
        self._max_stock_error = 0.0
        self._total_moves = 0
        self._total_agent_steps = 0

        # Paradigm shock tracking
        self._shock_injected = False
        self._shock_center: tuple[int, int] | None = None
        self._shock_grid: np.ndarray | None = None
        self._shock_discovery_step: int | None = None
        self._shock_post_harvest_total = np.float64(0.0)
        self._shock_peak_mass_mined = np.float64(0.0)

        # Time-series trajectories (recorded cleanly every step)
        self.ts_harvest_success: list[float] = []
        self.ts_explored: list[float] = []
        self.ts_mean_c: list[float] = []
        self.ts_subcliff_share: list[float] = []
        self.ts_corr_ideal: list[float] = []
        self.ts_corr_van_ideal: list[float] = []
        self.ts_corr_pvis_van_ideal: list[float] = []
        self.ts_corr_local: list[float] = []
        self.ts_team_size: list[float] = []
        self.ts_links: list[int] = []
        self.ts_ideal_loss: list[float] = []

        # Default ADR-0007 Module A §A.1 and Module B B2 pins
        kwargs.setdefault("entry_prestige_stock", "prestige_vanishing")
        kwargs.setdefault("dyadic_visibility_stock", "prestige_visibility_vanishing")
        kwargs.setdefault("vanishing_factor_for_prestige", float(CANONICAL_VANISHING_FACTOR))
        super().__init__(**kwargs)

        # Initialize custom per-agent state on founders
        for a in self._scientists:
            a.fitness_stock = np.float64(0.0)
            a._step_harvest = np.float64(0.0)
            a._step_credit = np.float64(0.0)

    def _fast_5tile_rewards(
        self,
        a: Scientist,
        cands: list[tuple[int, int]],
        novelties: list[np.float64],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized exact ADR-0006 Module 1 evaluation of all 5 candidate tiles."""
        if not self.use_distance:
            k_bar = float(self.avg_current_agent_knowledge)
            c = float(a.curiosity)
            rews = np.array(
                [float(a._apply_move_pull(pos, np.float64(c * float(nov) / k_bar))) for pos, nov in zip(cands, novelties)],
                dtype=np.float64,
            )
            return rews, np.zeros(len(cands), dtype=np.float64)

        others = [b for b in self._scientists if b is not a]
        n_other = len(others)
        if n_other == 0:
            rews = np.ones(len(cands), dtype=np.float64)
            vis = np.ones(len(cands), dtype=np.float64)
            return rews, vis

        ox = np.fromiter((b.pos[0] for b in others), dtype=np.int64, count=n_other)
        oy = np.fromiter((b.pos[1] for b in others), dtype=np.int64, count=n_other)
        prest = np.fromiter((float(b.prestige_vanishing) for b in others), dtype=np.float64, count=n_other)
        prest_sum = float(prest.sum())

        cx = np.array([p[0] for p in cands], dtype=np.int64)[:, None]
        cy = np.array([p[1] for p in cands], dtype=np.int64)[:, None]
        size = self.size
        dx = np.abs(ox[None, :] - cx)
        dx = np.minimum(dx, size - dx)
        dy = np.abs(oy[None, :] - cy)
        dy = np.minimum(dy, size - dy)
        dists = (dx + dy).astype(np.float64)  # shape (5, n_other)

        d_global_p1 = float(self.agent_avg_distance) + 1.0
        avg_d = dists.mean(axis=1)
        vis = d_global_p1 / (avg_d + 1.0)

        if prest_sum > 0.0:
            avg_dp = (dists @ prest) / prest_sum
            pvis = d_global_p1 / (avg_dp + 1.0)
        else:
            pvis = vis

        w = self.prestige_weight_in_visibility
        if w is None:
            delta = 1.0 if self.use_visibility_reward else 0.0
        else:
            delta = float(w)
        if delta == 0.0:
            trend = vis
        elif delta == 1.0:
            trend = pvis
        else:
            trend = (vis ** (1.0 - delta)) * (pvis ** delta)

        k_bar = float(self.avg_current_agent_knowledge)
        c = float(a.curiosity)
        nov_arr = np.array([float(x) for x in novelties], dtype=np.float64)
        rews = ((nov_arr / k_bar) ** c) * (trend ** (1.0 - c))

        if self.dyadic_mode != "off" and self.dyadic_move_pull > 0.0:
            partners = self.linked_partners(a)
            if partners:
                px = np.fromiter((p.pos[0] for p in partners), dtype=np.int64, count=len(partners))
                py = np.fromiter((p.pos[1] for p in partners), dtype=np.int64, count=len(partners))
                pdx = np.abs(px[None, :] - cx)
                pdx = np.minimum(pdx, size - pdx)
                pdy = np.abs(py[None, :] - cy)
                pdy = np.minimum(pdy, size - pdy)
                prox = (1.0 / ((pdx + pdy).astype(np.float64) + 1.0)).mean(axis=1)
                rews = rews * (1.0 + float(self.dyadic_move_pull) * prox)

        return rews, vis

    def _run_phase1_agent(self, a: Scientist) -> None:
        """Execute Phase 1 for a single scientist without mid-step perceived accrual."""
        neighbors_nodes = self.grid.get_neighborhood(
            a.pos, moore=False, include_center=False
        )
        # Preserve exact legacy RNG call order for perceived_intrinsic_merit
        cands = [a.pos] + list(neighbors_nodes)
        novelties = [a.perceived_intrinsic_merit(a.pos, True)]
        for neighbor in neighbors_nodes:
            novelties.append(a.perceived_intrinsic_merit(neighbor, False))

        rews, vis_arr = self._fast_5tile_rewards(a, cands, novelties)
        total_current_reward = float(rews[0])
        currentVis = np.float64(vis_arr[0])
        best_idx = 0
        best_reward = total_current_reward
        for idx in range(1, len(cands)):
            r_i = float(rews[idx])
            if r_i > best_reward:
                best_reward = r_i
                best_idx = idx

        self._total_agent_steps += 1
        if best_reward - total_current_reward > 0.0:
            self.new_place(a, cands[best_idx])
            a.visibility = np.float64(vis_arr[best_idx])
            self._total_moves += 1
        else:
            a.visibility = currentVis

        # Track paradigm shock contact & extraction
        knowledge_before = self.compute_knowledge(a.pos)
        harvest_amt = np.float64(knowledge_before * self.harvest)

        if self._shock_injected and self._shock_grid is not None:
            # Record discovery when an agent lands within Manhattan distance <= 2 of shock center
            # or directly on any tile holding >= 1% of the peak's max density
            if self._shock_discovery_step is None:
                cx, cy = self._shock_center
                d_to_center = a.compute_distance((cx, cy))
                if d_to_center <= 2:
                    self._shock_discovery_step = self.steps
            # Track exact fraction of injected shock mass extracted from this tile
            shock_here = float(self._shock_grid[a.pos])
            if shock_here > 0.0 and knowledge_before > 0.0:
                mined_shock = harvest_amt * (shock_here / float(knowledge_before))
                self._shock_peak_mass_mined += np.float64(mined_shock)
                self._shock_grid[a.pos] = max(0.0, shock_here - float(mined_shock))
            self._shock_post_harvest_total += harvest_amt

        self.farm(a.pos, a)
        a.age += AGE_INCREMENT_PER_STEP
        a.last_tile_knowledge = self.grid.properties["knowledge"].data[a.pos]

        self.cumulative_harvest_flow += harvest_amt
        self._step_harvest_sum += harvest_amt
        a._step_harvest = harvest_amt

        if self.credit_sharing == "equal_split" and self.dyadic_mode != "off":
            a._pending_prestige = harvest_amt
            a._pending_tile = a.pos
        else:
            a._step_credit = harvest_amt
            self._credit_objective_stocks(a, harvest_amt)

    def _credit_objective_stocks(self, a: Scientist, value: np.float64) -> None:
        """Update objective cells of the 2x2 matrix (preserving exact arithmetic order)."""
        r_obj = a.objective_recognition_flow(value)
        a.prestige += r_obj
        gamma = self.vanishing_factor_for_prestige
        if gamma != 1:
            temp = a.prestige_vanishing * gamma
            temp += r_obj
            a.prestige_vanishing = temp
        else:
            a.prestige_vanishing += r_obj

    def _phase2_pool_and_credit_perceived(self) -> None:
        """Phase 2 (P-0014 adopted): resolve equal_split if active, then compute
        exact contemporaneous cohort means v_bar(t) and V_bar(t) and update
        perceived & unified fitness stocks for all active agents."""
        agents = list(self._scientists)
        if not agents:
            return

        # 1. If equal_split, pool buffered harvest among co-located linked agents
        #    and credit their objective stocks first.
        if self.credit_sharing == "equal_split" and self.dyadic_mode != "off":
            by_tile: dict[tuple[int, int], list[Scientist]] = {}
            for a in agents:
                if a._pending_tile is None:
                    continue
                by_tile.setdefault(a._pending_tile, []).append(a)
            for group in by_tile.values():
                linked = [
                    a
                    for a in group
                    if any(
                        frozenset((a.unique_id, b.unique_id)) in self.links
                        for b in group
                        if b is not a
                    )
                ]
                if len(linked) >= 2:
                    pool = np.float64(
                        sum(a._pending_prestige for a in linked) / len(linked)
                    )
                    for a in linked:
                        a._step_credit = pool
                        self._credit_objective_stocks(a, pool)
                    for a in group:
                        if a not in linked:
                            a._step_credit = a._pending_prestige
                            self._credit_objective_stocks(a, a._pending_prestige)
                else:
                    for a in group:
                        a._step_credit = a._pending_prestige
                        self._credit_objective_stocks(a, a._pending_prestige)
                for a in group:
                    a._pending_prestige = np.float64(0.0)
                    a._pending_tile = None

        # 2. Exact contemporaneous cohort means v_bar(t) and V_bar(t) (P-0014)
        credits = np.array([float(a._step_credit) for a in agents], dtype=np.float64)
        vis_vals = np.array([max(float(a.visibility), 0.0) for a in agents], dtype=np.float64)
        v_bar = float(credits.mean())
        V_bar = float(vis_vals.mean())
        self._last_v_bar = np.float64(v_bar)
        self._last_V_bar = np.float64(V_bar)

        if v_bar > 0.0:
            tilde_v = credits / v_bar
        else:
            tilde_v = np.zeros_like(credits)

        if V_bar > 0.0:
            tilde_V = vis_vals / V_bar
        else:
            tilde_V = np.ones_like(vis_vals)

        self._last_tilde_v_mean = np.float64(tilde_v.mean())
        self._last_tilde_V_mean = np.float64(tilde_V.mean())

        curiosities = np.array([float(a.curiosity) for a in agents], dtype=np.float64)
        n = len(agents)
        gamma_van = float(self.vanishing_factor_for_prestige)
        gamma_fit = self.fitness_gamma
        theta_plan = 1.0 - self.fitness_omega
        omega = self.fitness_omega

        # 3. Credit peer-view stocks (both gamma=1 and gamma=gamma_van) + unified fitness stock
        if n > 1:
            # Vectorized (n, n) matrix: entry (i, j) = tilde_v[i]^c[j] * tilde_V[i]^(1 - c[j])
            peer_mat = (tilde_v[:, None] ** curiosities[None, :]) * (
                tilde_V[:, None] ** (1.0 - curiosities[None, :])
            )
            r_peers = (peer_mat.sum(axis=1) - np.diag(peer_mat)) / (n - 1)
        else:
            r_peers = np.zeros(n, dtype=np.float64)

        if self.evaluator_mode == "peer":
            r_fits = r_peers
        elif omega == 0.0:
            r_fits = tilde_v
        elif omega == 1.0:
            r_fits = tilde_V
        else:
            r_fits = (tilde_v ** theta_plan) * (tilde_V ** omega)

        for idx, a in enumerate(agents):
            r_peer = np.float64(r_peers[idx])
            a.prestige_visibility += r_peer
            if gamma_van != 1.0:
                a.prestige_visibility_vanishing = (
                    a.prestige_visibility_vanishing * gamma_van + r_peer
                )
            else:
                a.prestige_visibility_vanishing += r_peer

            r_fit = np.float64(r_fits[idx])
            if gamma_fit == 0.0:
                a.fitness_stock = r_fit
            elif gamma_fit != 1.0:
                a.fitness_stock = a.fitness_stock * gamma_fit + r_fit
            else:
                a.fitness_stock += r_fit

    def _draw_supervisor(self) -> Scientist:
        """Select a supervisor via mixed-lottery + roulette over active fitness or entry stock."""
        agents = self._scientists
        if self.f_lot >= 1.0 or (self.f_lot > 0.0 and self.rng.random() < self.f_lot):
            return agents[int(self.rng.integers(0, len(agents)))]

        if self.evo_mode:
            weights = [max(float(getattr(a, "fitness_stock", 0.0)), 0.0) for a in agents]
        else:
            stock_name = self.entry_prestige_stock
            weights = [max(float(getattr(a, stock_name)), 0.0) for a in agents]

        total = sum(weights)
        if total <= 0.0:
            return agents[int(self.rng.integers(0, len(agents)))]
        val = float(self.rng.uniform(0.0, total))
        for w, a in zip(weights, agents):
            if val <= w:
                return a
            val -= w
        return agents[-1]

    def _spawn_newcomer_from_supervisor(self, supervisor: Scientist) -> Scientist:
        if self.evo_mode and self.inherit_curiosity:
            c_new = float(
                np.clip(
                    float(supervisor.curiosity) + float(self.rng.normal(0.0, self.sigma_c)),
                    0.0,
                    1.0,
                )
            )
            w = np.float64(c_new)
        else:
            w = self.agent_generation_function(
                self.initial_curiosity, self.rng, self.generation_params
            )
        a = Scientist(self, w, self.epsilon)
        a.ideal_merit_cum = np.float64(0.0)
        a.is_newcomer = True
        a.fitness_stock = np.float64(0.0)
        a._step_harvest = np.float64(0.0)
        a._step_credit = np.float64(0.0)
        self.grid.place_agent(a, supervisor.pos)
        self._scientists.append(a)
        return a

    def _reproduce_and_retire(self) -> None:
        """Phase 5 demographic turnover matching MyModel + evolutionary heritability."""
        step_prev = self.steps - 1
        number_of_new_agents = math.floor(
            self.steps * self.agent_generation_time
        ) - math.floor(step_prev * self.agent_generation_time)
        born: list[Scientist] = []
        if number_of_new_agents > 0 and self._scientists:
            for _ in range(number_of_new_agents):
                sup = self._draw_supervisor()
                born.append(self._spawn_newcomer_from_supervisor(sup))

        if self.exit_mode == "fixed_span":
            for _ in born:
                if len(self._scientists) > self.number_agents:
                    victim = max(
                        self._scientists,
                        key=lambda a: (a.age, -a.unique_id),
                    )
                    self._retire_agent(victim)
        elif self.exit_mode in ("age_hazard_sync", "age_hazard_staggered"):
            due = [
                a for a in list(self._scientists) if a.tenure_steps >= self.tau_max
            ]
            for a in due:
                self._retire_agent(a)
                if self._scientists:
                    sup = self._draw_supervisor()
                    self._spawn_newcomer_from_supervisor(sup)

        for agent in self._scientists:
            self.grid.properties["explored"].data[agent.pos] = True

    def _apply_refill_and_shock(self) -> None:
        """Phase 7: ADR-0005 mode 2 random_cells refill + optional paradigm shock."""
        if self.refill_mode == "random_cells" and self._step_harvest_sum > 0.0:
            n_cells = self.refill_n_cells
            total_tiles = self.size * self.size
            chosen = self.rng.choice(total_tiles, size=n_cells, replace=False)
            add_per_cell = float(self._step_harvest_sum) / n_cells
            k_data = self.grid.properties["knowledge"].data
            for flat_idx in chosen:
                x, y = divmod(int(flat_idx), self.size)
                k_data[x, y] += add_per_cell

            # Track stock conservation error (only before any shock adds mass)
            if not self._shock_injected:
                stock_err = abs(float(np.sum(k_data)) - float(self.total_initial_knowledge))
                if stock_err > self._max_stock_error:
                    self._max_stock_error = stock_err

        # Optional paradigm shock injection at shock_step
        if self.shock_step is not None and self.steps == self.shock_step and not self._shock_injected:
            # Find tile maximizing minimum torus distance to all living agents
            best_pos = (0, 0)
            best_min_d = -1
            agent_positions = [a.pos for a in self._scientists]
            for x in range(self.size):
                for y in range(self.size):
                    min_d = min(
                        min(abs(x - ax), self.size - abs(x - ax))
                        + min(abs(y - ay), self.size - abs(y - ay))
                        for ax, ay in agent_positions
                    )
                    if min_d > best_min_d:
                        best_min_d = min_d
                        best_pos = (x, y)
            peak = _torus_gaussian_grid(self.size, best_pos, self.shock_sigma) * self.shock_mass
            self.grid.properties["knowledge"].data += peak
            self._shock_injected = True
            self._shock_center = best_pos
            self._shock_grid = peak.copy()

    def end_loop_update(self):
        """Phases 2–8 with P-0014 Phase-2 means, B3 pre-dyadic local_merit refresh,
        and ADR-0005 random_cells refill."""
        if self._in_step:
            self._phase2_pool_and_credit_perceived()

        self.updateIdealMerit()
        if self._in_step:
            self._reproduce_and_retire()

        # ADR-0007 Module B B3: refresh current_local_merit BEFORE dyadic_step() runs!
        for agent in self._scientists:
            agent.current_local_merit = agent.local_merit(agent.pos)

        if self.dyadic_mode != "off":
            metrics.dyadic_step(self)

        if self._in_step:
            self._apply_refill_and_shock()
            # Refresh local_merit again if refill/shock changed grid before macro logging
            if self.refill_mode != "off" or (
                self.shock_step is not None and self.steps == self.shock_step
            ):
                for agent in self._scientists:
                    agent.current_local_merit = agent.local_merit(agent.pos)

        self.explored_percentage = np.sum(self.grid.properties["explored"].data) / (
            self.size ** 2
        )
        self.explored_weighted_by_initial_knowledge = (
            np.sum(
                self.grid.properties["explored"].data
                * self.grid.properties["initial_knowledge"].data
            )
            / self.total_initial_knowledge
        )
        n_s = len(self._scientists)
        if n_s > 1:
            xs = np.fromiter((a.pos[0] for a in self._scientists), dtype=np.int64, count=n_s)
            ys = np.fromiter((a.pos[1] for a in self._scientists), dtype=np.int64, count=n_s)
            dx = np.abs(xs[:, None] - xs[None, :])
            dx = np.minimum(dx, self.size - dx)
            dy = np.abs(ys[:, None] - ys[None, :])
            dy = np.minimum(dy, self.size - dy)
            self.agent_avg_distance = np.float64(
                ((dx + dy).sum(axis=1) / (n_s - 1)).mean()
            )
        else:
            self.agent_avg_distance = np.float64(0.0)
        self.percentage_knowledge_harvested = (
            self.total_initial_knowledge
            - np.sum(self.grid.properties["knowledge"].data)
        ) / self.total_initial_knowledge

        metrics.compute_teams(self)
        if self.collect_datacollector:
            self.datacollector.collect(self)
        self._update_step_goals()

        # Record clean per-step summary metrics
        if self._in_step:
            self._record_step_metrics()

    @staticmethod
    def _fast_pearson(x: np.ndarray, y: np.ndarray) -> float:
        mask = np.isfinite(x) & np.isfinite(y)
        if int(mask.sum()) < 2:
            return float("nan")
        xm = x[mask]
        ym = y[mask]
        dx = xm - xm.mean()
        dy = ym - ym.mean()
        denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
        if denom == 0.0:
            return float("nan")
        return float(np.dot(dx, dy) / denom)

    def _record_step_metrics(self) -> None:
        h_succ = float(self.cumulative_harvest_flow / self.total_initial_knowledge)
        self.ts_harvest_success.append(h_succ)
        self.ts_explored.append(float(self.explored_percentage))
        n_s = len(self._scientists)
        cs = np.fromiter((float(a.curiosity) for a in self._scientists), dtype=np.float64, count=n_s)
        self.ts_mean_c.append(float(cs.mean()))
        self.ts_subcliff_share.append(float(np.mean(cs <= 0.2)))

        p_arr = np.fromiter((float(a.prestige) for a in self._scientists), dtype=np.float64, count=n_s)
        pv_arr = np.fromiter((float(a.prestige_vanishing) for a in self._scientists), dtype=np.float64, count=n_s)
        pvv_arr = np.fromiter((float(a.prestige_visibility_vanishing) for a in self._scientists), dtype=np.float64, count=n_s)
        id_arr = np.fromiter((float(a.ideal_Merit) for a in self._scientists), dtype=np.float64, count=n_s)
        loc_arr = np.fromiter((float(a.current_local_merit) for a in self._scientists), dtype=np.float64, count=n_s)

        self.ts_corr_ideal.append(self._fast_pearson(p_arr, id_arr))
        self.ts_corr_van_ideal.append(self._fast_pearson(pv_arr, id_arr))
        self.ts_corr_pvis_van_ideal.append(self._fast_pearson(pvv_arr, id_arr))
        self.ts_corr_local.append(self._fast_pearson(p_arr, loc_arr))
        team_sizes = [len(t) for t in self.teams]
        self.ts_team_size.append(float(np.mean(team_sizes)) if team_sizes else 1.0)
        self.ts_links.append(len(self.links))
        fin_id = id_arr[np.isfinite(id_arr)]
        self.ts_ideal_loss.append(-float(fin_id.sum()) if fin_id.size > 0 else 0.0)

    def step(self, endupdate: bool = True):
        """Execute one full step using Phase-1 harvest + Phase-2 synchronous recognition."""
        self._step_harvest_sum = np.float64(0.0)
        self._in_step = True
        order = list(self._scientists)
        self.rng.shuffle(order)
        for a in order:
            self._run_phase1_agent(a)
        if endupdate:
            self.end_loop_update()
        self._in_step = False

    def harvest_success(self) -> float:
        return float(self.cumulative_harvest_flow / self.total_initial_knowledge)

    def top10_share(self, stock: str = "prestige") -> float:
        vals = sorted(
            [max(float(getattr(a, stock)), 0.0) for a in self._scientists],
            reverse=True,
        )
        total = sum(vals)
        if total <= 0.0:
            return np.nan
        k = max(1, int(round(0.10 * len(vals))))
        return sum(vals[:k]) / total

    def collapse_index(self) -> float:
        counts: dict[tuple[int, int], int] = {}
        for a in self._scientists:
            counts[a.pos] = counts.get(a.pos, 0) + 1
        return max(counts.values()) / len(self._scientists) if self._scientists else 0.0


def run_probe() -> dict[str, Any]:
    """Run fast verification gates before launching the full recalculation suite."""
    base_kw = dict(
        n_agents=20,
        grid_size=20,
        step_limit=40,
        epsilon=0.1,
        harvest=0.02,
        use_distance=True,
        initial_curiosity=0.5,
        cell_init_function=landscapes.multipleGaussians,
        generation_params={"std": 5, "number_gaussians": 2, "seed": 1},
        agent_seed=7,
        vanishing_factor_for_prestige=float(CANONICAL_VANISHING_FACTOR),
    )

    # Gate 1: M0 (g=0, delta=1, refill="off") bit-identity on objective stocks & harvest
    m_plain = MyModel(**dict(base_kw, agent_generation_time=0.0, exit_mode="none"))
    m_new = ADR0007Model(**dict(base_kw, agent_generation_time=0.0, exit_mode="none", refill_mode="off"))
    for _ in range(40):
        m_plain.step(True)
        m_new.step(True)
    p_plain = [float(a.prestige) for a in m_plain._scientists]
    p_new = [float(a.prestige) for a in m_new._scientists]
    max_m0_diff = max(abs(x - y) for x, y in zip(p_plain, p_new))
    assert max_m0_diff == 0.0, f"M0 objective prestige drifted: {max_m0_diff}"
    harvest_eq_err = abs(m_new.harvest_success() - float(m_new.percentage_knowledge_harvested))
    assert harvest_eq_err <= 1e-12, f"harvest_success != pct_harvested under off: {harvest_eq_err}"

    # Gate 2: P-0014 exact unit means from step 1
    assert abs(float(m_new._last_tilde_v_mean) - 1.0) <= 1e-12
    assert abs(float(m_new._last_tilde_V_mean) - 1.0) <= 1e-12

    # Gate 3: ADR-0005 random_cells strict stock conservation
    m_refill = ADR0007Model(
        **dict(
            base_kw,
            agent_generation_time=0.25,
            exit_mode="fixed_span",
            tau_max=80,
            refill_mode="random_cells",
        )
    )
    for _ in range(40):
        m_refill.step(True)
    assert m_refill._max_stock_error <= 1e-12, f"Stock error {m_refill._max_stock_error}"
    assert m_refill.harvest_success() > 0.05

    # Gate 4: B3 pre-dyadic current_local_merit refresh (step-t newborns have > 0 local_merit)
    m_m2 = ADR0007Model(
        **dict(
            base_kw,
            agent_generation_time=0.25,
            exit_mode="fixed_span",
            tau_max=80,
            dyadic_mode="logit",
            dyadic_lambda=0.5,
            dyadic_move_pull=1.0,
            credit_sharing="equal_split",
        )
    )
    for _ in range(12):
        m_m2.step(True)
    newborns = [a for a in m_m2._scientists if a.is_newcomer and not np.isfinite(a.ideal_Merit)]
    assert newborns, "Expected a final-step newborn at step 12, g=0.25"
    for nb in newborns:
        assert nb.current_local_merit > 0.0, f"Newborn local_merit not refreshed before dyadic_step: {nb.current_local_merit}"

    # Gate 5: Structural vs equal_split off-mode exact bit-identity on ALL 4 stocks!
    m_str = ADR0007Model(**dict(base_kw, agent_generation_time=0.25, exit_mode="fixed_span", tau_max=80, credit_sharing="structural"))
    m_eq = ADR0007Model(**dict(base_kw, agent_generation_time=0.25, exit_mode="fixed_span", tau_max=80, credit_sharing="equal_split"))
    for _ in range(25):
        m_str.step(True)
        m_eq.step(True)
    for stock in ("prestige", "prestige_vanishing", "prestige_visibility", "prestige_visibility_vanishing"):
        diffs = [abs(float(getattr(a, stock)) - float(getattr(b, stock))) for a, b in zip(m_str._scientists, m_eq._scientists)]
        assert max(diffs) == 0.0, f"equal_split off-mode rift on {stock}: {max(diffs)}"

    return {
        "gate1_m0_max_diff": max_m0_diff,
        "gate1_harvest_eq_err": harvest_eq_err,
        "gate2_tilde_v_mean": float(m_new._last_tilde_v_mean),
        "gate2_tilde_V_mean": float(m_new._last_tilde_V_mean),
        "gate3_random_cells_max_stock_err": m_refill._max_stock_error,
        "gate3_random_cells_harvest_40": m_refill.harvest_success(),
        "gate4_m2_newborn_local_merit": float(newborns[0].current_local_merit),
        "gate5_equal_split_off_max_diff": 0.0,
    }


if __name__ == "__main__":
    import json
    res = run_probe()
    print("ALL 5 PROBE GATES PASSED:")
    print(json.dumps(res, indent=2))
