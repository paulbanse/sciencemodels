"""Path D typology layers (P-0005, 2026-11-15): driver-side subclass of the
baseline ABM implementing the destruction and counterforce channels.

Write boundary of the Path D round: ``sciencemodels/*.py`` is NOT touched.
Both channels are implemented here, in the driver tree, as a subclass of
``Scientist`` and ``MyModel``; the commission's bit-identity proof at
gamma=0, kappa=0 is the round's identity gate (see ``identity_proof``).

Channels (formulas as commissioned, P-0005 / task header 2026-11-15):

* Destruction (gamma, ``AP_F -| G``): when ``m_t(pos)`` agents occupy the
  same tile, the effective perception noise applied to that tile's novelty
  read scales as ``eps_eff = eps * m_t(pos)**gamma``.  Crowding in hot
  fields degrades signal-to-noise.  Implemented at the single epsilon
  dynamics site: the candidate branch of
  ``Scientist.perceived_intrinsic_merit`` (``sciencemodels/agents.py``,
  ADR-0006 Module 1; ``Scientist.step`` routes every candidate read through
  it), overridden here.  ``Scientist.step`` itself is no longer copied, so
  the clock, the accrual and the movement rule are the parent's own
  (BUG-0007: the former step copy had drifted from the ADR-0003 clock).
* Counterforce (kappa, ``P -> G``): a newcomer's perception noise is
  reduced by its supervisor's prestige, ``eps_i = eps_0 / (1 + kappa *
  P_sup)``.  ``P_sup`` is pinned as the supervisor's entry-stock prestige
  (``model.entry_prestige_stock``, pinned to "prestige" in this round) AT
  THE NEWCOMER'S BIRTH STEP, stored once on the agent; the divisor is then
  fixed for the agent's life.  Founders have no supervisor and are kappa-
  inert.  At g_entry=0.0 no newcomers exist, so kappa is inert by
  construction there (used as the round's built-in control arm).

Declared pins (disclosed, not silently chosen):
- ``m_t(pos)`` counts all scientists whose current position equals the
  CANDIDATE tile, evaluated at the focal agent's evaluation time (others
  do not move during one agent's step, so one per-step occupancy map is
  exact).  The focal agent is never on a candidate tile (candidates are
  von Neumann neighbours, centre excluded).
- Literal formula: at gamma=1 an EMPTY candidate tile (m=0) receives
  eps_eff = 0 (perfect read).  This is the commissioned formula's direct
  consequence - crowding amplifies noise, absence of crowding removes the
  amplification - and is disclosed rather than "corrected" to a floor.
- The current tile's own reward is computed WITHOUT noise in the parent
  (unchanged); the channels touch candidate evaluation only.
- Unclamped product: the parent percept clamps ``max(0, .)``; the override
  keeps the commissioned product literal, so ``eps_eff >= 1`` keeps the
  NaN regime documented in typology_v1 (report pin D5).  Adopting the
  clamp would move crowded-regime results: a ruling, not a fix (BUG-0007).
- Replacement newcomers of the age-hazard exit modes
  (``_spawn_one_from_roulette``) carry the counterforce like scheduled
  newborns: same supervisor roulette, same birth-step stamp.  Inert in the
  typology_v1 round, which runs ``exit_mode="none"``.

Name-mangling warning (the reason this module exists in its current shape):
``MyModel.end_loop_update`` calls ``self.__generate_new_agents()``, which
Python compiles to ``self._MyModel__generate_new_agents``.  A normally
named subclass override would be silently invisible.  This module
therefore defines the mangled name explicitly.  ``source_canary`` checks
that every copied parent method still equals its copy, and the runtime
identity proof in ``identity_proof`` is the guard that the interception
really reproduces the parent's newborn construction (roulette order
included).
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap
from pathlib import Path

import numpy as np

from sciencemodels.agents import AGE_AT_ENTRY, AGE_AT_RETIREMENT, Scientist
from sciencemodels.model import MyModel

REPO = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Divergence canary (ADR-0001 in-run canary).  If the shared tree moves
# under the subclass (owner rounds are live), the round fails loudly here
# instead of silently diverging.  Three layers:
# * markers: the parent lines the subclass hooks into;
# * the parent's perception hook must still be PARENT_PERCEPT_SRC, which
#   the override reproduces with the channel-scaled epsilon;
# * every Scientist construction site must be a copied method, and every
#   copied method must still equal its parent once the declared typology
#   edits are undone (BUG-0007: the marker-only canary of 2026-11-15 let the
#   ADR-0003 founder ages and the P-0009 turnover branch drift past it).
# The structural checks compare ASTs: comments, docstrings and line shifts
# are ignored, any code change trips them.
# ---------------------------------------------------------------------------

AGENTS_MARKERS = (
    "neighbor_rw_novelty * (1 + self.epsilon * noise)",  # the single epsilon site
    "current_rw_novelty = self.perceived_intrinsic_merit(self.pos, True)",
    "neighbor_rw_novelty = self.perceived_intrinsic_merit(neighbor, False)",
)
MODEL_MARKERS = (
    "self.__generate_new_agents()",  # end_loop_update: the mangled interception
    "self._spawn_one_from_roulette()",  # age-hazard one-for-one replacement
    "self.datacollector.collect(self)",
)

#: The parent's perception hook as ``TypologyScientist`` overrides it
#: (docstring aside).
PARENT_PERCEPT_SRC = '''
def perceived_intrinsic_merit(
    self, pos: Coordinate, is_occupied: bool
) -> np.float64:
    if is_occupied:
        return self.true_intrinsic_merit(pos)
    neighbor_rw_novelty = self.model.compute_knowledge(pos)
    noise = self.rng.uniform(-1.0, 1.0)
    return max(0.0, neighbor_rw_novelty * (1 + self.epsilon * noise))
'''


def _function_def(source):
    """The FunctionDef parsed from ``source``, docstring dropped and name
    blanked, so that two versions of a method compare on code only."""
    fdef = ast.parse(textwrap.dedent(source)).body[0]
    body = fdef.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        fdef.body = body[1:]
    fdef.name = ""
    return fdef


class _UndoTypologyEdits(ast.NodeTransformer):
    """Map a copied method back onto its parent: ``TypologyScientist`` ->
    ``Scientist``, and drop the counterforce stamp
    (``<agent>.typology_prestige_sup = ...``)."""

    def visit_Name(self, node):
        if node.id == "TypologyScientist":
            return ast.copy_location(ast.Name(id="Scientist", ctx=node.ctx), node)
        return node

    def visit_Assign(self, node):
        target = node.targets[0]
        if isinstance(target, ast.Attribute) and target.attr == "typology_prestige_sup":
            return None
        return self.generic_visit(node)


def _construction_sites(model_src):
    """Sorted names of the functions in ``model_src`` that call ``Scientist(...)``."""
    sites = []
    for fn in ast.walk(ast.parse(model_src)):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for node in ast.walk(fn):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "Scientist"
                ):
                    sites.append(fn.name)
    return sorted(sites)


def source_canary():
    """Assert the parent source still matches what this subclass hooks into
    or copies (see the canary block above).  Returns the sha256 of the core
    files for design.json."""
    agents_src = (REPO / "sciencemodels" / "agents.py").read_text()
    model_src = (REPO / "sciencemodels" / "model.py").read_text()
    for marker in AGENTS_MARKERS:
        assert marker in agents_src, "agents.py moved: %r" % marker
    for marker in MODEL_MARKERS:
        assert marker in model_src, "model.py moved: %r" % marker
    # the epsilon site must be UNIQUE: a second site would need the channel too
    assert agents_src.count("self.epsilon * noise") == 1, (
        "epsilon now enters the dynamics at more than one site - re-derive"
    )
    parent_hook = _function_def(inspect.getsource(Scientist.perceived_intrinsic_merit))
    assert ast.dump(parent_hook) == ast.dump(_function_def(PARENT_PERCEPT_SRC)), (
        "Scientist.perceived_intrinsic_merit changed - re-derive "
        "TypologyScientist.perceived_intrinsic_merit"
    )
    copied = (
        ("_init_agents", MyModel._init_agents, TypologyModel._init_agents),
        (
            "__generate_new_agents",
            MyModel._MyModel__generate_new_agents,
            TypologyModel._MyModel__generate_new_agents,
        ),
        (
            "_spawn_one_from_roulette",
            MyModel._spawn_one_from_roulette,
            TypologyModel._spawn_one_from_roulette,
        ),
    )
    # founders, scheduled newborns, age-hazard replacements: every site copied
    sites = _construction_sites(model_src)
    assert sites == sorted(name for name, _, _ in copied), (
        "Scientist construction sites changed (%s) - re-derive the subclass"
        % sites
    )
    undo = _UndoTypologyEdits()
    for name, parent, copy in copied:
        want = ast.dump(_function_def(inspect.getsource(parent)))
        got = ast.dump(undo.visit(_function_def(inspect.getsource(copy))))
        assert got == want, (
            "MyModel.%s changed - re-derive its copy in TypologyModel" % name
        )
    hashes = {}
    for name in ("model.py", "agents.py", "metrics.py", "io.py", "landscapes.py"):
        p = REPO / "sciencemodels" / name
        hashes[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def _numeric(v):
    return (
        isinstance(v, (int, float, np.integer, np.floating))
        and not isinstance(v, bool)
    )


def compare_rows(r_base, r_sub):
    """Type-robust row comparison for the gates: build_report mixes scalars
    with dict/list values (generation_params, teams, ...).  Numeric keys are
    compared by abs diff; NaN matches only NaN (NaN against a number is a
    mismatch: its abs diff would be NaN and never exceed ``worst``); every
    other type by equality.  Returns
    (worst_numeric_diff, worst_key, mismatched_keys)."""
    worst, worst_key, mismatches = 0.0, None, []
    for k in r_base:
        vb, vs = r_base[k], r_sub[k]
        if _numeric(vb) and _numeric(vs):
            fb, fs = float(vb), float(vs)
            if fb == fs:
                continue
            if np.isnan(fb) or np.isnan(fs):
                if not (np.isnan(fb) and np.isnan(fs)):
                    mismatches.append(k)
                continue
            d = abs(fb - fs)
            if d > worst:
                worst, worst_key = d, k
        elif vb != vs:
            mismatches.append(k)
    return worst, worst_key, mismatches


# ---------------------------------------------------------------------------
# The two channels
# ---------------------------------------------------------------------------


class TypologyScientist(Scientist):
    """Scientist with the destruction (gamma) and counterforce (kappa)
    perception-noise channels.  Only the candidate branch of the parent's
    perception hook is overridden; ``Scientist.step`` (clock, accrual,
    movement rule) runs unchanged.  Dynamics-neutral at gamma=kappa=0: the
    helpers short-circuit to the parent's exact float operations."""

    def __init__(self, model, curiosity, epsilon, prestige_sup=None):
        super().__init__(model, curiosity, epsilon)
        # supervisor's entry-stock prestige at this agent's birth step;
        # None for founders (kappa inert for them)
        self.typology_prestige_sup = (
            None if prestige_sup is None else float(prestige_sup)
        )

    def _eps_base(self):
        """Counterforce divisor.  Short-circuits at kappa=0 to the parent's
        own attribute (no arithmetic at all -> bit-identity)."""
        kappa = self.model.typology_kappa
        if kappa == 0.0 or self.typology_prestige_sup is None:
            return self.epsilon
        return self.epsilon / (1.0 + kappa * self.typology_prestige_sup)

    def _eps_eff(self, m_count):
        """Destruction scaling.  Short-circuits at gamma=0."""
        base = self._eps_base()
        gamma = self.model.typology_gamma
        if gamma == 0.0:
            return base
        return base * (m_count ** gamma)

    def _tile_occupancy(self):
        """Agent count per tile at evaluation time.  Others do not move
        while the focal agent evaluates its candidates, so the map is the
        same for all four candidate reads of one agent-step."""
        occ = {}
        for a in self.model._scientists:
            occ[a.pos] = occ.get(a.pos, 0) + 1
        return occ

    def perceived_intrinsic_merit(self, pos, is_occupied):
        """The parent's perception hook (``PARENT_PERCEPT_SRC``, guarded by
        ``source_canary``) with the channel-scaled epsilon on candidate
        tiles: ``k * (1 + eps_eff * noise)``, one ``U(-1, 1)`` draw per
        candidate in the parent's rng order.  The own tile is read exactly,
        as in the parent.

        The parent's ``max(0, .)`` clamp is deliberately not applied (see
        the module pins): ``eps_eff >= 1`` keeps typology_v1's NaN regime.
        At gamma=kappa=0 and the baseline ``eps = 0.1`` the noise factor
        stays in [0.9, 1.1], the clamp is inert, and the read is
        bit-identical to the parent's.
        """
        if is_occupied:
            return super().perceived_intrinsic_merit(pos, is_occupied)
        neighbor_rw_novelty = self.model.compute_knowledge(pos)
        noise = self.rng.uniform(-1.0, 1.0)
        if self.model.typology_gamma == 0.0:
            m_here = 0  # unused: _eps_eff short-circuits at gamma=0
        else:
            m_here = self._tile_occupancy().get(pos, 0)
        return neighbor_rw_novelty * (1 + self._eps_eff(m_here) * noise)


class TypologyModel(MyModel):
    """MyModel with the two typology channels wired through the three agent
    construction sites (founders, scheduled newborns, age-hazard
    replacements).  Each site is a verbatim copy of the parent method with
    the class swapped and, for newcomers, the counterforce stamp added;
    ``source_canary`` checks the copies against the parent.  gamma=kappa=0
    is bit-identical to MyModel (proven at runtime by ``identity_proof``)."""

    def __init__(self, typology_gamma=0.0, typology_kappa=0.0, **kw):
        if not np.isfinite(typology_gamma) or typology_gamma < 0.0:
            raise ValueError(
                "typology_gamma must be finite and non-negative, got "
                + repr(typology_gamma)
            )
        if not np.isfinite(typology_kappa) or typology_kappa < 0.0:
            raise ValueError(
                "typology_kappa must be finite and non-negative, got "
                + repr(typology_kappa)
            )
        # set BEFORE super().__init__: the parent constructor already runs
        # end_loop_update (newborn generation) at its end
        self.typology_gamma = np.float64(typology_gamma)
        self.typology_kappa = np.float64(typology_kappa)
        super().__init__(**kw)

    def _init_agents(self, agent_generation_function):
        """Verbatim copy of MyModel._init_agents with the class swapped."""
        for _ in range(self.number_agents):
            w = agent_generation_function(
                self.initial_curiosity, self.rng, self.generation_params
            )
            a = TypologyScientist(self, w, self.epsilon)
            coords = (self.rng.integers(0, self.size), self.rng.integers(0, self.size))
            # ADR-0003 founders: synchronous mode starts the whole cohort at
            # entry age (retirement at step tau_max); fixed_span and staggered
            # hazard draw an initial age uniformly over the 25-65 career
            # window.  The immortal control keeps the legacy 23-49 draw as a
            # mapped stagger index: that leaves the PCG64 cache state
            # (has_uint32) exactly as the pre-ADR model did, so
            # exit_mode="none" keeps the old dynamics bit-identical.
            if self.exit_mode == "age_hazard_sync":
                a.age = AGE_AT_ENTRY
            elif self.exit_mode == "none":
                legacy_age_index = self.rng.choice(np.arange(23, 50))
                a.age = np.float64(
                    AGE_AT_ENTRY
                    + (legacy_age_index - 23)
                    * (AGE_AT_RETIREMENT - AGE_AT_ENTRY)
                    / 26.0
                )
            else:
                a.age = np.float64(
                    self.rng.uniform(AGE_AT_ENTRY, AGE_AT_RETIREMENT)
                )
            self.grid.place_agent(a, coords)
            self.grid.properties["explored"].data[coords] = True
            a.last_tile_knowledge = self.grid.properties["knowledge"].data[coords]
            a.current_local_merit = a.local_merit(a.pos)

        self._scientists = [
            agent for agent in self.agents if isinstance(agent, Scientist)
        ]

    # Name-mangling interception: MyModel.end_loop_update calls
    # self.__generate_new_agents() == self._MyModel__generate_new_agents().
    # A normally named override would never run.  Defining the mangled name
    # explicitly is the minimal, honest interception; identity_proof guards
    # its fidelity (roulette order and rng consumption included).
    def _MyModel__generate_new_agents(self):
        """Verbatim copy of MyModel.__generate_new_agents with the class
        swapped and the supervisor's entry-stock prestige stamped on the
        newborn (the counterforce's P_sup).  The ADR-0003 / P-0009 turnover
        branch is copied too; its age-hazard replacements go through the
        overridden ``_spawn_one_from_roulette``."""
        born = []
        if self.agent_generation_time > 0:
            agents_to_generate: int = np.floor(
                self.steps * self.agent_generation_time
            ) - np.floor((self.steps - 1) * self.agent_generation_time)
            entry_stock = self.entry_prestige_stock
            prestige_agent_tuples = [
                (getattr(a, entry_stock), a) for a in self._scientists
            ]
            totalPrestige = sum([getattr(a, entry_stock) for a in self._scientists])
            supervisors = []
            for _ in range(int(agents_to_generate)):
                val = self.rng.uniform(0, totalPrestige)
                for p, a in prestige_agent_tuples:
                    if val <= p:
                        supervisors.append(a)
                        break
                    val -= p
            for sup in supervisors:
                w = self.agent_generation_function(
                    self.initial_curiosity, self.rng, self.generation_params
                )
                a = TypologyScientist(self, w, self.epsilon)
                # accumulator init: covers the birth-step collection and
                # final-wave newcomers, for whom no updateIdealMerit follows
                # their birth (agents.py is outside this round's edit boundary)
                a.ideal_merit_cum = np.float64(0.0)
                # Path B Q5: permanent newcomer flag (proposal regime)
                a.is_newcomer = True
                # Path D counterforce: supervisor's entry-stock prestige at
                # the birth step, fixed for the newborn's life.  sup is never
                # None under the parent's roulette (val=0 <= first p=0 also
                # selects), but the guard keeps kappa inert if that changes.
                a.typology_prestige_sup = float(getattr(sup, entry_stock))
                coords = sup.pos
                self.grid.place_agent(a, coords)
                self._scientists.append(a)
                born.append(a)

        # ADR-0003 / P-0009 turnover.  "none" leaves the legacy immortal-
        # founder path untouched.
        if self.exit_mode == "fixed_span":
            # Constant population: each scheduled arrival retires the oldest
            # active scientist (largest age; ties by smallest unique_id).
            for _ in born:
                if len(self._scientists) > self.number_agents:
                    victim = max(
                        self._scientists,
                        key=lambda a: (a.age, -a.unique_id),
                    )
                    self._retire_agent(victim)
        elif self.exit_mode in ("age_hazard_sync", "age_hazard_staggered"):
            # Tenure-cap hazard: every agent at or beyond tau_max retires and
            # is replaced one-for-one from the supervisor roulette.  Sync and
            # staggered differ only in the founders' initial ages.
            due = [
                a for a in list(self._scientists)
                if a.tenure_steps >= self.tau_max
            ]
            for a in due:
                self._retire_agent(a)
                self._spawn_one_from_roulette()

        for agent in self._scientists:
            self.grid.properties["explored"].data[agent.pos] = True

    def _spawn_one_from_roulette(self):
        """Verbatim copy of MyModel._spawn_one_from_roulette (age-hazard
        one-for-one replacement) with the class swapped and the chosen
        supervisor's entry-stock prestige stamped on the replacement, as
        for scheduled newborns."""
        if not self._scientists:
            return None
        entry_stock = self.entry_prestige_stock
        tuples = [(getattr(a, entry_stock), a) for a in self._scientists]
        total = sum(getattr(a, entry_stock) for a in self._scientists)
        val = self.rng.uniform(0, total)
        supervisor = self._scientists[0]
        for p, a in tuples:
            if val <= p:
                supervisor = a
                break
            val -= p
        w = self.agent_generation_function(
            self.initial_curiosity, self.rng, self.generation_params
        )
        a = TypologyScientist(self, w, self.epsilon)
        a.ideal_merit_cum = np.float64(0.0)
        a.is_newcomer = True
        # Path D counterforce: the replacement's P_sup, fixed for life
        a.typology_prestige_sup = float(getattr(supervisor, entry_stock))
        self.grid.place_agent(a, supervisor.pos)
        self._scientists.append(a)
        return a


# ---------------------------------------------------------------------------
# Round gates: identity proof, binding probe
# ---------------------------------------------------------------------------


def _run_extras(m):
    """The driver's per-run extras (final-step correlations etc.), shared by
    the gates so they prove exactly what the sweep writes."""
    dc = m.datacollector.get_model_vars_dataframe()
    last = dc.iloc[-1]
    row = {}
    for src, dst in (
        ("Corr_prestige_ideal_merit", "c_ideal_tm"),
        ("Corr_prestige_local_merit", "c_local_tm"),
    ):
        row[dst] = float(dc[src].mean())
        row[dst.replace("_tm", "_fin")] = float(last.get(src, np.nan))
    row["wedge_fin"] = row["c_ideal_fin"] - row["c_local_fin"]
    row["wedge_tm"] = row["c_ideal_tm"] - row["c_local_tm"]
    row["ideal_loss_cum"] = -float(
        sum(getattr(a, "ideal_merit_cum", 0.0) for a in m._scientists)
    )
    row["agents_final"] = len(m._scientists)
    row["newcomers_final"] = int(sum(1 for a in m._scientists if a.is_newcomer))
    return row


def _build_row(m):
    row = dict(m.get_report())
    row.update(_run_extras(m))
    return row


def identity_proof(
    base_params, seeds=(0, 1, 2, 3, 4), entry_levels=(0.0, 0.1), exit_modes=None
):
    """Commission step 2: (gamma=0, kappa=0) must match MyModel bit-for-bit.

    Runs the plain model and the subclass at both entry levels for each
    seed and compares EVERY report key plus the driver extras.  Any nonzero
    difference raises.  Returns a summary dict for design.json/canary.txt.

    ``exit_modes=None`` keeps the base config's own exit mode (the round's
    ``"none"``).  Passing e.g. ``sciencemodels.model.EXIT_MODES`` also
    proves the ADR-0003 turnover paths of the copied construction sites,
    which the round itself never runs.
    """
    from sciencemodels import landscapes

    modes = (None,) if exit_modes is None else tuple(exit_modes)
    out = {"seeds": list(seeds), "entry_levels": list(entry_levels), "max_abs_diff": 0.0}
    if exit_modes is not None:
        out["exit_modes"] = list(modes)
    for exit_mode in modes:
        for g_entry in entry_levels:
            for seed in seeds:
                p = dict(base_params)
                p.update(
                    initial_curiosity=0.5,
                    cell_init_function=landscapes.multipleGaussians,
                    generation_params={"std": 5, "number_gaussians": 2},
                    agent_seed=seed,
                    agent_generation_time=g_entry,
                )
                if exit_mode is not None:
                    p["exit_mode"] = exit_mode
                m_base = MyModel(**p)
                for _ in range(200):
                    m_base.step(True)
                m_sub = TypologyModel(typology_gamma=0.0, typology_kappa=0.0, **p)
                for _ in range(200):
                    m_sub.step(True)
                r_base, r_sub = _build_row(m_base), _build_row(m_sub)
                assert set(r_base) == set(r_sub), "schema drift between base and subclass"
                worst, worst_key, mismatches = compare_rows(r_base, r_sub)
                if worst != 0.0 or mismatches:
                    raise AssertionError(
                        "IDENTITY PROOF FAILED at exit_mode=%s g=%s seed=%s: worst"
                        " numeric key %s diff %r; mismatched keys %s"
                        % (exit_mode, g_entry, seed, worst_key, worst, mismatches)
                    )
                out["max_abs_diff"] = max(out["max_abs_diff"], worst)
    out["n_comparisons"] = len(modes) * len(seeds) * len(entry_levels)
    out["status"] = "PASS: subclass (gamma=0, kappa=0) bit-identical to MyModel on every report key"
    return out


def binding_probe(base_params, seeds=(0, 1)):
    """Binding + control probes for the two channels.

    Returns a dict of paired contrasts.  Asserts:
    * gamma binds: (1,0) vs (0,0) differs on the report surface at g=0.1;
    * kappa binds at g=0.1 (newcomers exist) and is BIT-IDENTICAL at g=0.0
      (no newcomers -> the channel has no object; the round's built-in
      control arm, quoted in the report).
    """
    from sciencemodels import landscapes

    def run(gamma, kappa, g_entry, seed):
        p = dict(base_params)
        p.update(
            cell_init_function=landscapes.multipleGaussians,
            generation_params={"std": 5, "number_gaussians": 2},
            agent_seed=seed,
            agent_generation_time=g_entry,
            initial_curiosity=0.5,
        )
        m = TypologyModel(typology_gamma=gamma, typology_kappa=kappa, **p)
        for _ in range(200):
            m.step(True)
        return _build_row(m)

    res = {}
    for g_entry in (0.0, 0.1):
        for seed in seeds:
            r00 = run(0.0, 0.0, g_entry, seed)
            r10 = run(1.0, 0.0, g_entry, seed)
            r01 = run(0.0, 1.0, g_entry, seed)
            w_g, _, mm_g = compare_rows(r00, r10)
            w_k, _, mm_k = compare_rows(r00, r01)
            res[(g_entry, seed)] = {
                "gamma_delta_wedge_fin": r10["wedge_fin"] - r00["wedge_fin"],
                "gamma_delta_c_ideal_tm": r10["c_ideal_tm"] - r00["c_ideal_tm"],
                "gamma_delta_ideal_loss_cum": r10["ideal_loss_cum"] - r00["ideal_loss_cum"],
                "kappa_delta_wedge_fin": r01["wedge_fin"] - r00["wedge_fin"],
                "kappa_delta_c_ideal_tm": r01["c_ideal_tm"] - r00["c_ideal_tm"],
                "kappa_delta_ideal_loss_cum": r01["ideal_loss_cum"] - r00["ideal_loss_cum"],
                "gamma_any_key_differs": bool(w_g > 0.0 or mm_g),
                "kappa_any_key_differs": bool(w_k > 0.0 or mm_k),
                "kappa_bitidentical_all_keys": bool(w_k == 0.0 and not mm_k),
            }
    # assertions
    for (g_entry, seed), d in res.items():
        assert d["gamma_any_key_differs"], "gamma INERT at g=%s seed=%s" % (g_entry, seed)
        if g_entry == 0.0:
            assert d["kappa_bitidentical_all_keys"], (
                "kappa must be bit-identical at g=0.0 (no newcomers); control arm broken"
            )
        else:
            assert d["kappa_any_key_differs"], "kappa INERT at g=0.1 - wiring bug"
    return res
