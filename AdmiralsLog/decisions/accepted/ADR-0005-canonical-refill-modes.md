---
title: "ADR-0005 - Canonical refill modes (stock-conserving open-endedness specification)"
author: "Jakob Kapeller"
date: "2026-12-14"
tags: [adr, refill, open-endedness, epistemic-landscape, conservation, paradigm-renewal]
project: "sciencemodels"
---

- **Status:** accepted (ruled 2026-12-14)
- **Date:** 2026-12-14
- **Supersedes:** legacy non-conserving `occupied` / `frontier` refill contrast for new refill experiments (archived in `interventions_v1/v2` and `refill_gaussian_v1/v2`)
- **Related:** `IDEA.md`, `AdmiralsLog/decisions/accepted/ADR-0003-time-scale-anchoring.md`, `AdmiralsLog/ideas/IE-0006-endless-epistemic-space.md`, `output/reports/refill_gaussian_v1.md`, `output/reports/refill_gaussian_v2.md`, `output/reports/darwinian_v2_paradigm_shock.md`
- **Spawned:** unified stock-conserving refill implementation & comparison sweep (to be scoped); 2026-12-14: the five modes in core `MyModel` (`sciencemodels/refill.py`, `refill_mode`, default `"off"`), checked by `scripts/evolution/check_adr0005_equivalence.py`; first comparison sweep `scripts/evolution/run_refill_screen.py` (`output/reports/refill_screen_v1.md`)

## Context

Earlier refill experiments (`interventions_v1/v2`, `refill_gaussian_v1/v2`)
compared non-conserving `occupied` and `frontier` tile injections (which
inflated total grid stock by $4.5\times$ to $57.5\times$) against
stock-conserving Gaussian neighbour redistribution (`IE-0006` Option 5) and a
one-shot distant paradigm shock (`darwinian_v2_paradigm_shock`). Mixing
stock-inflating and stock-conserving regimes conflated spatial topology with
raw knowledge supply.

On 2026-12-14, the Admiral ruled an intermediate canonical set of **five
refill modes** so all future open-endedness and Darwinian-refill experiments
share one clean, strictly **stock-conserving** vocabulary.

## Decision

Every refill experiment shall select `refill_mode` from the following five
canonical modes (with total initial landscape stock $K_{\text{tot}} = \sum_{x,y} K^{(0)}_{x,y}$, equal to $1.0$ under `"share"` normalization):

1. **`"off"` (Depletable baseline):**
   No refilling. Total knowledge on the grid declines monotonically as agents
   harvest $\Delta k = h \cdot K(x, y)$.

2. **`"random_cells"` (Random-cell redistribution; replaces legacy `occupied` and `frontier`):**
   At each step $t$, total knowledge harvested across all agents, $\Delta K(t) = \sum_i \Delta k_i(t)$, is distributed equally across $m = \texttt{refill\_n\_cells}$ randomly drawn tiles on the $L \times L$ torus (default **`refill_n_cells = 1`**, assigning all of $\Delta K(t)$ to a single random cell; parameterized so $m \in \{1, 2, \dots, L^2\}$ can be varied cleanly, sampling without replacement when $m \le L^2$). Total stock is conserved at $K_{\text{tot}}$ at every step.

3. **`"gaussian_neighbour"` (Local torus-Gaussian redistribution; `IE-0006` Option 5):**
   Each individual harvest $\Delta k$ removed from tile $(x, y)$ is added to a
   single other tile $(x', y') \neq (x, y)$ drawn from a discretized 2D torus
   Gaussian kernel centered at $(x, y)$ (source excluded, renormalized) with
   dispersion `refill_sigma` ($\sigma > 0$, e.g. $\sigma \in \{1, 3, 6\}$).
   Total stock is conserved at $K_{\text{tot}}$ at every step.

4. **`"periodic_peak"` (Periodic stock-conserving paradigm respawn):**
   Accumulate all harvested mass $M_{\text{acc}} \leftarrow M_{\text{acc}} + \Delta k$
   between respawn epochs. Every `refill_period` steps (default **`100`
   steps**), inject a fresh 2D torus Gaussian peak (dispersion
   `refill_peak_sigma = 3.0`) whose total added mass equals **exactly
   $M_{\text{acc}}$** (all knowledge harvested since the previous respawn),
   then reset $M_{\text{acc}} \leftarrow 0$. Peak placement defaults to
   `refill_peak_placement = "maximin"` (maximizing minimum torus distance to
   active agents, matching `darwinian_v2_paradigm_shock`), with `"random"`
   available as an option. Total stock returns exactly to $K_{\text{tot}}$ at
   every respawn step.

5. **`"potential_landscape"` (Continuous latent-paradigm conversion):**
   - At initialization ($t = 0$), generate the initial landscape $K^{(0)}$ and
     record $K_{\text{tot}} = \sum_{x,y} K^{(0)}_{x,y}$.
   - Simultaneously generate a **potential landscape** $\Pi(x, y)$ from the
     same landscape family (`cell_init_function`, fresh seeded RNG draw),
     normalized to unit mass ($\sum_{x,y} \Pi(x, y) = 1.0$), and initialize
     the cycle harvest counter $H_{\text{cycle}} \leftarrow 0$.
   - Whenever an amount $\Delta k$ is harvested, continuously convert that
     amount from the potential landscape into harvestable knowledge on the
     grid:
     $$K(x, y) \leftarrow K(x, y) + \Delta k \cdot \Pi(x, y) \qquad \forall (x, y),$$
     and update $H_{\text{cycle}} \leftarrow H_{\text{cycle}} + \Delta k$.
   - **Epoch rollover:** As soon as $H_{\text{cycle}} \ge K_{\text{tot}}$ (so
     the entire potential landscape $\Pi$ has been converted into harvestable
     knowledge), draw a **new** seeded potential landscape $\Pi'$ (normalized
     to unit mass) and carry over any overshoot cleanly: if a single harvest
     $\Delta k$ crosses the boundary ($H_{\text{cycle}} + \Delta k > K_{\text{tot}}$),
     allocate $\Delta k_1 = K_{\text{tot}} - H_{\text{cycle}}$ using the old
     $\Pi$, draw $\Pi'$, allocate $\Delta k_2 = \Delta k - \Delta k_1$ using
     $\Pi'$, and set $H_{\text{cycle}} \leftarrow \Delta k_2$.
   - Total stock is strictly conserved at $K_{\text{tot}}$ at every single
     step, while coherent new multi-peak paradigms smoothly materialize as
     existing ones are mined out.

## Measurement & Implementation Rules

- **Flow metric mandatory:** Because active modes 2--5 conserve total stock,
  `percentage_knowledge_harvested` $(K_{\text{tot}} - \sum K) / K_{\text{tot}}$
  is identically $0$ (or sawtooth in mode 4) and cannot be used as an output
  metric. Every refill runner must record `cumulative_harvest_flow`
  ($\sum \Delta k$), windowed flow rates (e.g. `late_window_flow_rate`),
  `explored_percentage`, and `Corr(prestige, ideal_merit)`.
- **Backward compatibility:** Core `MyModel` defaults to `refill_mode = "off"`,
  preserving bit-identity for all existing `tests/test_smoke.py` canaries and
  historical archives.
- **Seeded reproducibility:** All refill draws (`random_cells`,
  `gaussian_neighbour`, `periodic_peak`, and `potential_landscape` epoch
  regenerations) must consume the model's seeded RNG (or a dedicated seeded
  sub-generator derived from `agent_seed`).

## Consequences

- Provides one clean, stock-conserving experimental axis separating *random
  point injection* (`random_cells`), *local diffusion* (`gaussian_neighbour`),
  *discrete Kuhnian revolutions* (`periodic_peak`), and *continuous latent
  paradigm emergence* (`potential_landscape`).
- Legacy `occupied` and `frontier` results remain preserved in the historical
  archives (`interventions_v1/v2`, `refill_gaussian_v1/v2`) and are not
  overwritten.

## Enforcement

New refill experiments must use these five mode names and verify total-stock
conservation (error $\le 10^{-12}$ per step for modes 2, 3, 5 and at each
respawn epoch for mode 4) in their `--probe` gate before running grids.
