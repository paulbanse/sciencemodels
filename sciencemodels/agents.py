r"""Agent level: the Scientist agent.

Extracted from the pre-restructure ``mesa_model.py`` (class ``Scientist``);
``local_merit`` delegates to ``sciencemodels.metrics.local_merit``. Tile
valuation is decomposed along the canonical constructs of ``ADR-0006``
Module 1 (``true_intrinsic_merit`` $M^I_t$, ``perceived_intrinsic_merit``
$\hat{M}^I_{a,t}$, ``centroid_visibility`` $V_{a,t}, \Pi_{a,t}$,
``tile_trendiness`` $T_{a,t}$, ``perceived_tile_merit`` $M^P_{a,t}$);
``compute_all_rewards`` stays the thin compatibility wrapper of the agent
step and the driver-side subclasses.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import mesa
import numpy as np
from mesa.space import Coordinate

from . import metrics

if TYPE_CHECKING:
    from .model import MyModel


#: ADR-0003 canonical clock: 1 step = 0.5 academic years (6 months).
AGE_AT_ENTRY = np.float64(25.0)
AGE_AT_RETIREMENT = np.float64(65.0)
AGE_INCREMENT_PER_STEP = np.float64(0.5)
STEPS_PER_YEAR = np.float64(2.0)


class Scientist(mesa.Agent):
    curiosity: np.float64
    epsilon: np.float64
    prestige: np.float64
    prestige_visibility: np.float64
    prestige_vanishing: np.float64
    prestige_visibility_vanishing: np.float64
    age: np.float64
    last_tile_knowledge: np.float64
    model: MyModel
    visibility: np.float64
    current_local_merit: np.float64
    pos: Coordinate
    is_newcomer: bool
    harvest_profile: np.ndarray

    def __init__(self, model, curiosity, epsilon):
        super().__init__(model)
        self.curiosity = curiosity
        self.epsilon = epsilon
        self.prestige = np.float64(0.0)
        self.prestige_visibility = np.float64(0.0)
        self.prestige_vanishing = np.float64(0.0)
        self.prestige_visibility_vanishing = np.float64(0.0)
        self.age = AGE_AT_ENTRY
        self.last_tile_knowledge = np.float64(0.0)
        self.model = model
        self.visibility = 0
        self.current_local_merit = 0
        self.ideal_Merit = np.nan  # BUG-0006: unscored until update_ideal_merit runs
        # Path B dyadic state. The zero/false initialisation is
        # dynamics-neutral (no rng, no feedback into the step rule): every
        # reader is guarded behind dyadic_mode != "off" or
        # closeness_mode == "profile_overlap".
        self.is_newcomer = False
        self.harvest_profile = np.zeros(model.size**2, dtype=np.float64)
        self._pending_prestige = np.float64(0.0)
        self._pending_tile = None
        # ADR-0010: this step's harvest credit v_a, read once per step by
        # MyModel._credit_perceived_cohort (unused under credit_inputs="adr0006").
        self._step_credit_v = np.float64(0.0)

    @property
    def tenure_steps(self) -> np.float64:
        """Career tenure in model steps under the ADR-0003 clock.

        Entry age is 25 and one step is six months, so
        ``tenure_steps = 2 * (age - 25)``; at age 65 a scientist has
        completed ``tau_max = 80`` steps.
        """
        return np.float64(
            STEPS_PER_YEAR * (self.age - AGE_AT_ENTRY)
        )

    @property
    def tenure(self) -> np.float64:
        """Alias for :attr:`tenure_steps` (P-0009's ``agent.tenure``)."""
        return self.tenure_steps

    def compute_distance(self, other_pos: tuple[int, int]) -> int:
        x1, y1 = self.pos
        x2, y2 = other_pos
        n = self.model.size  # torus width/height

        dx = abs(x2 - x1)
        dy = abs(y2 - y1)

        # on a torus: shortest wrap distance in each dimension
        dx = min(dx, n - dx)
        dy = min(dy, n - dy)

        return (
            dx + dy
        )  # Manhattan distance on a torus

    def objective_recognition_flow(self, value) -> np.float64:
        r"""ADR-0006 Module 2.3 objective output flow $r^{\mathrm{obj}}_a(t)$.

        The unfiltered epistemic discovery credit is exactly the scientist's
        own physical harvest flow $v_a(t) = h M^I_{\text{pos}_a}$.
        """
        return np.float64(value)

    def perceived_recognition_flow(self, value) -> np.float64:
        r"""ADR-0006 Module 2.3 peer-filtered recognition flow $r^{\mathrm{perc}}_a(t)$.

        Legacy path, used only under ``credit_inputs="adr0006"``.  The
        default since ``ADR-0010`` (2026-12-18) computes the perceived flow
        once per step for the whole cohort, from log z-scored inputs, in
        ``MyModel._credit_perceived_cohort``.

        Normalizes the focal harvest flow by the population reference flow
        $\bar{v}(t) = h\bar{k}$ before applying each peer's Cobb--Douglas
        attention filter:
        $$r^{\mathrm{perc}}_a(t) = \frac{1}{N-1}\sum_{a' \neq a}
        \tilde{v}_a(t)^{c_{a'}} V_{a,\text{pos}_a}(t)^{1-c_{a'}},
        \qquad \tilde{v}_a(t) = \frac{v_a(t)}{\bar{v}(t)}.$$
        The normalization puts raw harvest ($\sim 10^{-5}$) on the same
        $O(1)$ scale as visibility, removing the legacy distortion in which
        the lowest-curiosity peer dominated numerically.  A non-positive
        reference flow returns exactly ``0.0`` (the ADR's zero guard).
        """
        v_bar = (
            self.model.harvest * self.model.avg_current_agent_knowledge
        )
        if v_bar <= 0.0:
            return np.float64(0.0)
        tilde_v = np.float64(value) / v_bar
        flows = [
            tilde_v ** (a.curiosity) * self.visibility ** (1 - a.curiosity)
            for a in self.model._scientists
            if a != self
        ]
        if not flows:
            return np.float64(0.0)
        return np.mean(flows)

    def increase_prestige(self, value):
        r"""Update the canonical ADR-0006 Module 2.4 $2 \times 2$ stock matrix.

        Every harvest step credits two recognition flows and advances all
        four stocks under the unified recurrence $P \leftarrow \gamma P + r$:
        ``prestige`` ($r^{\mathrm{obj}}$, $\gamma=1$),
        ``prestige_vanishing`` ($r^{\mathrm{obj}}$, $\gamma=\gamma_{\mathrm{van}}$),
        ``prestige_visibility`` ($r^{\mathrm{perc}}$, $\gamma=1$), and
        ``prestige_visibility_vanishing`` ($r^{\mathrm{perc}}$,
        $\gamma=\gamma_{\mathrm{van}}$).  The objective cells keep the exact
        pre-edit arithmetic order for bit-identity; only the intentionally
        renormalized perceived cells change scale.

        This is the legacy ``credit_inputs="adr0006"`` path, which the agent
        step reaches through :meth:`credit_harvest`.  Under the default
        (``ADR-0010``) the step credits only the objective cells here and
        the model credits the perceived cells at the end of the step.
        """
        r_obj = self.objective_recognition_flow(value)
        r_perc = self.perceived_recognition_flow(value)
        self.prestige += r_obj
        self.prestige_visibility += r_perc
        gamma = self.model.vanishing_factor_for_prestige
        if gamma != 1:
            temp = self.prestige_vanishing
            temp = temp * gamma  # vanishes past values
            temp += r_obj  # adds the new one
            self.prestige_vanishing = temp
            temp = self.prestige_visibility_vanishing
            temp = temp * gamma
            temp += r_perc
            self.prestige_visibility_vanishing = temp
        else:
            self.prestige_vanishing += r_obj
            self.prestige_visibility_vanishing += r_perc

    def credit_harvest(self, value):
        r"""Credit one step's harvest flow $v_a(t)$ under ``model.credit_inputs``.

        ``"adr0006"`` (legacy): :meth:`increase_prestige`, all four stocks now,
        bit-identical to the core before ``ADR-0010``.

        ``"logz1"`` (default, ``ADR-0010``) and ``"lvl"`` (``ADR-0007``
        §A.2 with ``P-0014``): the objective cells ``prestige`` and
        ``prestige_vanishing`` are credited now, with the same arithmetic as
        :meth:`increase_prestige`, so they and the movement they feed are
        unchanged.  The flow is stored for the model's end-of-step perceived
        credit (``MyModel._credit_perceived_cohort``), which needs every
        scientist's flow and visibility of the step at once.
        """
        if self.model.credit_inputs == "adr0006":
            self.increase_prestige(value)
            return
        r_obj = self.objective_recognition_flow(value)
        self.prestige += r_obj
        gamma = self.model.vanishing_factor_for_prestige
        if gamma != 1:
            temp = self.prestige_vanishing
            temp = temp * gamma
            temp += r_obj
            self.prestige_vanishing = temp
        else:
            self.prestige_vanishing += r_obj
        self._step_credit_v = r_obj
        self.model._perceived_credit_pending = True

    def credit_perceived(self, r_perc):
        r"""Advance the two perceived cells by a flow computed for the cohort.

        $P \leftarrow \gamma P + r^{\mathrm{perc}}$ with $\gamma = 1$
        (``prestige_visibility``) and $\gamma = \gamma_{\mathrm{van}}$
        (``prestige_visibility_vanishing``), the arithmetic of
        :meth:`increase_prestige`.
        """
        r_perc = np.float64(r_perc)
        self.prestige_visibility += r_perc
        gamma = self.model.vanishing_factor_for_prestige
        if gamma != 1:
            temp = self.prestige_visibility_vanishing
            temp = temp * gamma
            temp += r_perc
            self.prestige_visibility_vanishing = temp
        else:
            self.prestige_visibility_vanishing += r_perc

    def _compute_visibility(self, avg_agent_distance: np.float64) -> np.float64:
        return (self.model.agent_avg_distance + 1.0) / (avg_agent_distance + 1.0)

    def partner_proximity(self, pos: Coordinate) -> np.float64:
        """Mean inverse torus distance from ``pos`` to this agent's linked partners.

        ``1/(d+1)``: a co-located partner scores 1.0, the term decays with
        distance and never reaches 0 for a finite grid. Returns ``0.0`` when
        the agent holds no active link, which leaves the dyadic movement
        multiplier at exactly 1.0.

        Path B v2 (movement coupling). The link set is updated at the END of a
        step (``metrics.dyadic_step``), so the pull reads the previous step's
        links: a one-step lag, disclosed in the round's report.
        """
        partners = self.model.linked_partners(self)
        if not partners:
            return np.float64(0.0)
        total = np.float64(0.0)
        for partner in partners:
            total = total + np.float64(1.0) / np.float64(
                partner.compute_distance(pos) + 1
            )
        return total / np.float64(len(partners))

    def true_intrinsic_merit(self, pos: Coordinate) -> np.float64:
        r"""ADR-0006 Module 1.1 true intrinsic merit $M^I_t = k_t$.

        The amount of harvestable knowledge remaining on tile ``pos``:
        under multiplicative depletion $k_t \leftarrow (1-h)k_t$ the tile's
        total remaining harvest equals its standing stock.
        """
        return self.model.compute_knowledge(pos)

    def perceived_intrinsic_merit(
        self, pos: Coordinate, is_occupied: bool
    ) -> np.float64:
        r"""ADR-0006 Module 1.1 perceived intrinsic merit $\hat{M}^I_{a,t}$.

        Exact read $M^I_t$ on the focal agent's own occupied tile
        (``is_occupied``); on the 4 von Neumann candidates a noisy
        multiplicative estimate ``max(0, M^I_t * (1 + epsilon_a * noise))``
        with ``noise ~ U(-1, 1)`` drawn once per candidate step (the single
        epsilon dynamics site ``scripts/typology/`` canaries). The defensive
        lower clamp is inert at the baseline ``epsilon_a = 0.1`` (the factor
        stays in $[0.9, 1.1]$) and binds only for extensions that push
        ``epsilon_a >= 1`` (e.g. crowding-amplified noise in
        ``scripts/typology/``), where it keeps $\hat{M}^I_{a,t} \ge 0$
        instead of letting a negative factor raise to a fractional power.
        """
        if is_occupied:
            return self.true_intrinsic_merit(pos)
        neighbor_rw_novelty = self.model.compute_knowledge(pos)
        noise = self.rng.uniform(-1.0, 1.0)
        return max(0.0, neighbor_rw_novelty * (1 + self.epsilon * noise))

    def centroid_visibility(
        self, pos: Coordinate
    ) -> tuple[np.float64, np.float64]:
        r"""ADR-0006 Module 1.2 globalized-centroid visibilities $(V, \Pi)$.

        Returns ``(V_{a,t}, Pi_{a,t})`` with
        $V_{a,t} = (\bar{d}_{\text{global}}+1)/(d_{\text{own}}(a,t)+1)$ and
        $\Pi_{a,t} = (\bar{d}_{\text{global}}+1)/(d_{\text{own},P}(a,t)+1)$,
        where $\bar{d}_{\text{global}}$ is ``model.agent_avg_distance`` from
        the end of step $t-1$ and $d_{\text{own}}, d_{\text{own},P}$ are the
        mean unweighted / prestige-weighted peer distances from ``pos``.

        The normalized peer prestige $\tilde{P}_{a'} = (P_{a'} + \varepsilon_P)
        / (\bar{P} + \varepsilon_P)$ of the ADR cancels identically out of the
        weighted mean $d_{\text{own},P}$, so the raw ``prestige_vanishing``
        stocks ($\varepsilon_P = 0$) weight the average directly -
        bit-identical to the legacy ``np.average(dists, weights=prest)`` at
        $\delta = 1$. The $\bar{P} = 0$ fallback $\tilde{P}_{a'} \equiv 1$
        reuses $d_{\text{own}}$ exactly, so $\Pi_{a,t} = V_{a,t}$ there.
        """
        others = [a for a in self.model._scientists if a is not self]
        dists = np.fromiter(
            (a.compute_distance(pos) for a in others),
            dtype=np.float64,
            count=len(others),
        )
        prest = np.fromiter(
            (a.prestige_vanishing for a in others), dtype=np.float64, count=len(others)
        )

        avg_agent_distance = dists.mean()
        visibility = self._compute_visibility(avg_agent_distance)

        avg_agent_distance_p = avg_agent_distance
        if prest.sum() > 0.0:
            avg_agent_distance_p = np.average(
                dists,
                weights=prest,
            )
        prestige_visibility = (self.model.agent_avg_distance + 1) / (
            avg_agent_distance_p + 1
        )
        return visibility, prestige_visibility

    def tile_trendiness(
        self, pos: Coordinate
    ) -> tuple[np.float64, np.float64, np.float64]:
        r"""ADR-0006 Module 1.3 trendiness $(T_{a,t}, V_{a,t}, \Pi_{a,t})$.

        Cobb--Douglas $T_{a,t} = V_{a,t}^{1-\delta} \cdot \Pi_{a,t}^{\delta}$
        with $\delta$ the peer-prestige weight: ``prestige_weight_in_visibility``
        when set, else 1.0 under ``use_visibility_reward=True`` and 0.0 under
        ``False`` (both legacy switches stay bit-identical). At the endpoints
        $V_{a,t}$ / $\Pi_{a,t}$ are returned directly, so $\delta \in \{0, 1\}$
        is bit-identical to the legacy code path; interior $\delta$ takes the
        geometric mean (the legacy linear distance blend $d_{\text{eff}}(w)$
        is parked as alternative 1 in ``UE-0006`` and kept runnable as the
        ``cd_linear_dist`` arm of ``scripts/perceived_merit_forms/``).
        """
        visibility, prestige_visibility = self.centroid_visibility(pos)
        w = self.model.prestige_weight_in_visibility
        if w is None:
            delta = np.float64(1.0 if self.model.use_visibility_reward else 0.0)
        else:
            delta = np.float64(w)
        if delta == 0.0:
            trendiness = visibility
        elif delta == 1.0:
            trendiness = prestige_visibility
        else:
            trendiness = visibility ** (1.0 - delta) * prestige_visibility ** delta
        return trendiness, visibility, prestige_visibility

    def perceived_tile_merit(
        self, pos: Coordinate, perceived_mi: np.float64
    ) -> tuple[np.float64, np.float64]:
        r"""ADR-0006 Module 1.4 perceived tile merit $(M^P_{a,t}, V_{a,t})$.

        $M^P_{a,t} = (\tilde{M}^I_{a,t})^{\beta} \cdot T_{a,t}^{1-\beta}$
        with $\beta$ = ``curiosity`` and the dimensionless perceived merit
        $\tilde{M}^I_{a,t} = \hat{M}^I_{a,t} / \bar{k}$ (the population
        reference ``model.avg_current_agent_knowledge`` cancels identically
        out of every 5-tile comparison). ``perceived_mi`` is
        $\hat{M}^I_{a,t}$ as produced by ``perceived_intrinsic_merit``.
        Returns the unweighted visibility $V_{a,t}$ alongside; the step rule
        stores it on the agent.
        """
        trendiness, visibility, _ = self.tile_trendiness(pos)
        merit = (perceived_mi / self.model.avg_current_agent_knowledge) ** (
            self.curiosity
        ) * trendiness ** (1 - self.curiosity)
        return merit, visibility

    def compute_all_rewards(
        self, pos: Coordinate, novelty: np.float64
    ) -> tuple[np.float64, np.float64]:
        r"""Thin compatibility wrapper over the ADR-0006 Module 1 constructs.

        Returns ``(M^P_{a,t} after the dyadic move pull, V_{a,t})`` for the
        candidate tile ``pos``, where ``novelty`` is the perceived intrinsic
        merit $\hat{M}^I_{a,t}$. The signature and return order are the
        legacy agent-step / driver-subclass interface and stay unchanged.
        """
        if not self.model.use_distance:
            # Legacy no-distance fallback (pre-ADR parametrization: curiosity
            # is a linear multiplier and V := 0), deliberately kept out of the
            # canonical M^P of ADR-0006 Module 1. For any c > 0 the factor
            # c / k_bar cancels across the 5 candidates; at c = 0 every
            # candidate scores 0 and the agent freezes in place.
            reward = self.curiosity * novelty / self.model.avg_current_agent_knowledge
            visibility = np.float64(0.0)
            return self._apply_move_pull(pos, reward), visibility

        reward, visibility = self.perceived_tile_merit(pos, novelty)

        # currently we use only the above. however, we could employ three options:
        # (1) the above, where I am dragged towards others,
        # (2) an alternative version, where closeness of others impacts on the attractiveness of grids,
        # (3) some version of either (1) or (2) where the pull effect is weighted by prestige
        # else:
        #    reward = self.curiosity * Novelty/ self.model.avgcurrentAgentKnowledge + (1-self.curiosity) * visibility
        # (3) is the Path B v2 movement coupling: see _apply_move_pull.
        return self._apply_move_pull(pos, reward), visibility

    def _apply_move_pull(self, pos: Coordinate, reward: np.float64) -> np.float64:
        """Path B v2: multiply a candidate tile's reward by the partner pull.

        ``reward *= 1 + dyadic_move_pull * partner_proximity(pos)`` makes tiles
        nearer the agent's declared partners more attractive, which is the one
        channel from the choice layer (``model.links``) to movement and hence
        to the co-harvest production layer. Skipped entirely when the pull is
        0.0 or the agent has no link, so ``dyadic_move_pull=0.0`` is
        bit-identical to Path B v1 (not merely equal to printed precision):
        no multiplication by 1.0 is performed at all.
        """
        if self.model.dyadic_mode == "off" or self.model.dyadic_move_pull <= 0.0:
            return reward
        proximity = self.partner_proximity(pos)
        if proximity <= 0.0:
            return reward
        return reward * (
            np.float64(1.0) + self.model.dyadic_move_pull * proximity
        )

    def local_merit(self, pos) -> np.float64:
        return metrics.local_merit(self.model, pos)

    def step(self):
        """pick a random node and check if according to the agent preference it is better to move to that node"""
        neighbors_nodes = self.model.grid.get_neighborhood(
            self.pos, moore=False, include_center=False
        )
        # optionpos = self.model.rng.choice(neighbors_nodes)
        current_rw_novelty = self.perceived_intrinsic_merit(self.pos, True)
        total_current_reward, currentVis = self.compute_all_rewards(
            self.pos, current_rw_novelty
        )
        best_reward = total_current_reward
        optionpos = self.pos  # fallback to current position
        best_vis = currentVis

        for neighbor in neighbors_nodes:
            # one perception-noise draw per candidate, in the legacy rng order
            neighbor_rw_novelty = self.perceived_intrinsic_merit(neighbor, False)
            total_reward, visibility = self.compute_all_rewards(
                neighbor, neighbor_rw_novelty
            )

            if total_reward > best_reward:
                best_reward = total_reward
                optionpos = neighbor
                best_vis = visibility

        if best_reward - total_current_reward > 0:
            self.model.new_place(self, optionpos)
            self.visibility = best_vis
        else:
            self.visibility = currentVis

        knowledge_before = self.model.compute_knowledge(self.pos)
        self.model.farm(self.pos, self)  # farming also updates AvgAgentKnowledge

        self.age += AGE_INCREMENT_PER_STEP
        self.last_tile_knowledge = self.model.grid.properties["knowledge"].data[
            self.pos
        ]
        if self.model.credit_sharing == "equal_split":
            # Path B Q8: buffer this step's accrual; the model pools and
            # splits it among linked co-located agents in end_loop_update.
            # (Accrual is therefore deferred to end-of-step under this rule
            # only - a mechanics change inherent to pooling, disclosed.)
            self._pending_prestige = np.float64(
                knowledge_before * self.model.harvest
            )
            self._pending_tile = self.pos
        else:
            # ADR-0006 Module 2.1 canonical harvested flow
            # (knowledge just before farming * harvest rate), credited
            # under model.credit_inputs (ADR-0010).
            self.credit_harvest(knowledge_before * self.model.harvest)
