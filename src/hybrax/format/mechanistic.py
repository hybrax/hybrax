"""Mechanistic API for hybrax.format.

JAX/Equinox-compatible modules for building continuous-time control functions
and ODE right-hand sides directly from a :class:`~hybrax.format.BioProcess`. All
modules are fully JAX-jittable via ``equinox.filter_jit``.

Public API: :func:`get_process_ordering`, :func:`get_control_splines`,
:func:`build_rhs_ode`, :func:`extract_volume_events`, :func:`discrete_events`,
:func:`solver_stops`, :func:`build_state_splines`, :func:`build_algebraic_func`.
See each function's own docstring for its call signature and output layout.

Forward integration of the process lives in ``hybrax.train``; this module does
not integrate. Rate inversion (recovering rate values from state splines)
is not implemented.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from .dataclasses import (
    BioProcess,
    Inflow,
    Outflow,
    ProcessOrdering,
    StaticVariable,
    TimeSeries,
    _check_outflow_retention,
)
from .splines import (
    _MIN_REACTOR_VOLUME,
    build_backtransform_spline,
    make_cubic_ppoly,
)
from .time_series import PPoly

# ---------------------------------------------------------------------------
# Spline helpers
# ---------------------------------------------------------------------------


def _timeseries_to_ppoly(series: TimeSeries) -> PPoly:
    """Return a hybrax.format PPoly for a TimeSeries carrier.

    When the carrier already stores spline state, return that PPoly directly
    (no copy, no refit) so mechanistic consumers use the same canonical
    representation that was fit/serialized. Fall back to a cubic refit only
    for sample-only series without spline coefficients.
    """
    if series.poly is not None:
        return series.poly
    if series.times is not None and series.values is not None:
        return make_cubic_ppoly(
            jnp.asarray(series.times, dtype=float),
            jnp.asarray(series.values, dtype=float),
        )
    raise ValueError("TimeSeries must provide spline state or discrete samples.")


def _value_to_ppoly(
    value: TimeSeries | StaticVariable,
    *,
    t_start: float,
    t_end: float,
) -> PPoly:
    """Return a hybrax.format PPoly for a dynamic or static state carrier."""
    if isinstance(value, TimeSeries):
        return _timeseries_to_ppoly(value)
    v = float(value.value)
    return PPoly(
        jnp.array([t_start, t_end], dtype=float),
        jnp.array([[v, 0.0, 0.0, 0.0]], dtype=float),
    )


# ---------------------------------------------------------------------------
# Reactor mass balance: feed inflow + sample outflow + dilution
# ---------------------------------------------------------------------------


def _apply_feed_dilution(
    c_RMCs: jnp.ndarray,
    V: jnp.ndarray,
    u_controlled_Inflows: jnp.ndarray,
    u_controlled_Outflows: jnp.ndarray,
    f_modeled_Inflows: jnp.ndarray,
    f_modeled_Outflows: jnp.ndarray,
    Cin_controlled_Inflows: jnp.ndarray,
    Cin_modeled_Inflows: jnp.ndarray,
    retention_controlled_Outflows: jnp.ndarray,
    retention_modeled_Outflows: jnp.ndarray,
    n_RMCs: int,
    V_min: float | jnp.ndarray = _MIN_REACTOR_VOLUME,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Reactor-component mass balance from feed/sample flows + ``dV/dt``.

    Convention: every flow-rate vector carries the storage sign of its
    underlying volume change. Inflow values are stored as cumulative volumes
    with ``values >= 0``, so ``u_controlled_Inflows`` and ``f_modeled_Inflows``
    are non-negative. Outflow values are stored as ``values <= 0``, so
    ``u_controlled_Outflows`` and ``f_modeled_Outflows`` are non-positive.

    Standard well-mixed reactor mass balance: a species leaving with an
    outflow at the reactor's own bulk concentration does not, by itself,
    change that concentration. Only feeding (which adds material at a
    *different* concentration, ``Cin``) does. So an unretained outflow
    (retention sigma=0, the default) contributes no dilution term of its
    own; it only shrinks `V` and removes species at the bulk concentration, so
    concentrations are unchanged. Each Outflow's per-component `retention`
    (sigma in [0, 1]) inverts this: the retained fraction of a component
    does *not* leave with the flow, so as volume drops around it, its
    concentration rises. Sigma=1 means
    that component is fully retained (e.g. cells in perfusion; solutes in
    evaporation) and concentrates exactly in step with the volume loss.

    - Inflows contribute dilution (``-q/V·c``) **and** species addition
      (``q·Cin/V``); they push ``dV`` upward.
    - Outflows contribute a dilution term only through what they *retain*
      (``+retained_q/V·c``); an outflow with sigma=0 everywhere has no
      effect on ``dilution`` at all. They push ``dV`` downward regardless
      of retention: retention changes what leaves with the flow, not how
      much volume the flow removes.
    """
    # Clamp only the divisor. The vector field is evaluated once per Runge-Kutta
    # stage, including stages of TRIAL steps the step-size controller is about to
    # reject, so a non-positive `V` here is usually numerical scratch rather than a
    # physical state; erroring on it aborted otherwise-valid solves.
    #
    # What the clamp does depends on whether anything is being fed. With an inflow,
    # `dilution`/`addition` divide by `V_safe`, so a trial step that undershoots
    # produces a huge derivative, the controller sees a large error estimate and
    # rejects the step -- the mechanism that is supposed to handle this. With only an
    # unretained outflow (sigma=0), `total_in` and `retained_out_per_rmc` are both
    # zero, so `dilution` vanishes and the transport terms do not depend on `V` at
    # all: there is nothing to reject and the solve integrates straight through zero
    # into negative volume.
    #
    # Detecting that belongs on ACCEPTED states, not here. `hybrax.train.physical_solve`
    # checks the initial state, every post-sample state, and every accepted solver
    # step, so depletion driven purely by a continuous outflow mid-segment is
    # reported as an error.
    V_safe = jnp.maximum(V, V_min)

    total_in = jnp.sum(u_controlled_Inflows) + jnp.sum(f_modeled_Inflows)  # >= 0
    total_out = -(jnp.sum(u_controlled_Outflows) + jnp.sum(f_modeled_Outflows))  # >= 0
    dV = total_in - total_out

    retained_out_per_rmc = jnp.sum(
        retention_controlled_Outflows * (-u_controlled_Outflows)[:, None], axis=0
    ) + jnp.sum(retention_modeled_Outflows * (-f_modeled_Outflows)[:, None], axis=0)

    dilution = -(total_in - retained_out_per_rmc) * c_RMCs / V_safe

    addition = jnp.zeros(n_RMCs)
    if Cin_controlled_Inflows.shape[0] > 0:
        addition = (
            addition
            + jnp.sum(u_controlled_Inflows[:, None] * Cin_controlled_Inflows, axis=0)
            / V_safe
        )
    if Cin_modeled_Inflows.shape[0] > 0:
        addition = (
            addition
            + jnp.sum(f_modeled_Inflows[:, None] * Cin_modeled_Inflows, axis=0) / V_safe
        )

    return dilution + addition, dV


# ---------------------------------------------------------------------------
# Sympy helpers used by the RhsOde builder
# ---------------------------------------------------------------------------


def _lambdify_with_array_arg(expr, ordered_names: tuple[str, ...]) -> Callable:
    """Return ``f(args)`` that evaluates *expr* with the symbol values
    supplied as a flat 1-D array indexed by *ordered_names*.

    Adapts the flat array to :func:`sympy.lambdify`'s positional arguments.
    Unpacking works under ``jax.jit`` because the array length is static.
    """
    import sympy

    syms = [sympy.Symbol(n) for n in ordered_names]
    fn_raw = sympy.lambdify(syms, expr, modules="jax")
    n = len(ordered_names)

    def fn(args):
        return fn_raw(*args[:n])

    return fn


def _topo_sort_algebraic(algebraic_exprs: dict[str, Any]) -> list[str]:
    """Topologically sort algebraic names by mutual dependencies. Assumes
    expressions have already been parsed (sympy)."""
    algebraic_names = set(algebraic_exprs.keys())
    deps = {
        name: {str(s) for s in expr.free_symbols} & algebraic_names
        for name, expr in algebraic_exprs.items()
    }
    order: list[str] = []
    remaining = set(algebraic_names)
    while remaining:
        ready = sorted(n for n in remaining if not (deps[n] & remaining))
        if not ready:
            raise ValueError(
                "Cyclic algebraic dependencies detected during topo-sort: "
                f"{sorted(remaining)}"
            )
        order.extend(ready)
        remaining -= set(ready)
    return order


def _parse_reaction_ode_expressions(
    bo,
    allowed_names: set,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sympify ``ReactionOde.algebraic`` and ``derivatives`` strings.

    Returns ``(algebraic_exprs, derivative_exprs)`` keyed by name. Raises
    ``ValueError`` on parse failure.

    Every process of a collection usually shares one reaction ODE, and each
    process parses it several times while it is set up, so successful parses
    are cached on the ordered expression strings and the allowed names.
    """
    algebraic_items, derivative_items = _parse_expression_items(
        tuple(bo.algebraic.items()),
        tuple(bo.derivatives.items()),
        frozenset(allowed_names),
    )
    return dict(algebraic_items), dict(derivative_items)


@functools.lru_cache(maxsize=128)
def _parse_expression_items(
    algebraic_items: tuple[tuple[str, str], ...],
    derivative_items: tuple[tuple[str, str], ...],
    allowed_names: frozenset[str],
) -> tuple[tuple[tuple[str, Any], ...], tuple[tuple[str, Any], ...]]:
    """Cached core of :func:`_parse_reaction_ode_expressions`.

    Takes and returns tuples so cached results stay immutable. Failed parses
    raise and are therefore not cached.
    """
    import sympy

    symbol_table = {n: sympy.Symbol(n) for n in allowed_names}

    def parse(group: str, items):
        parsed = []
        for name, expr_str in items:
            try:
                parsed.append((name, sympy.sympify(expr_str, locals=symbol_table)))
            except Exception as exc:
                raise ValueError(
                    f"reaction_ode.{group}[{name!r}] failed to parse: {exc}"
                ) from exc
        return tuple(parsed)

    return parse("algebraic", algebraic_items), parse("derivatives", derivative_items)


# ---------------------------------------------------------------------------
# ProcessOrdering factory
# ---------------------------------------------------------------------------


def get_process_ordering(process: BioProcess) -> ProcessOrdering:
    """Build the canonical :class:`ProcessOrdering` for a process.

    All other mechanistic factories (``get_control_splines``,
    ``build_rhs_ode``, ``extract_volume_events``, ``build_state_splines``)
    consume this object so every state/control/rate vector has the same
    layout.

    Validations performed here:

    - Every continuous ``Inflow`` must define ``feed_medium`` and
      every component in that medium must exist in
      ``reactor_medium.components``.
    - Every ``Outflow.retention`` key must name a reactor component, every
      value must be in ``[0, 1]``, and discrete Outflows cannot set retention.
    - Every non-controlled ``ProcessVariable`` must have a ``TimeSeries``
      value carrier (static PVs must be ``is_controlled=True``).
    - The ``ReactionOde.algebraic`` graph must be acyclic.
    - All names across every group must be unique (no shared names between
      states, rates, algebraic, controlled PVs, Inflows, Outflows).
    """
    # ---- Reactor components (RMCs), alphabetical
    name_modeled_RMCs = tuple(sorted(process.reactor_medium.components.keys()))

    # ---- Process variables: partition into controlled vs modeled, alphabetical
    name_modeled_PVs = tuple(
        sorted(n for n, pv in process.process_variables.items() if not pv.is_controlled)
    )
    name_controlled_PVs = tuple(
        sorted(n for n, pv in process.process_variables.items() if pv.is_controlled)
    )

    # Static PVs must be is_controlled=True; modeled PVs must carry a TimeSeries.
    for pv_name in name_modeled_PVs:
        pv = process.process_variables[pv_name]
        if isinstance(pv.values, StaticVariable):
            raise ValueError(
                f"Process variable {pv_name!r} has StaticVariable values but "
                "is_controlled=False. Static (non-time-varying) process "
                "variables must be flagged is_controlled=True so they live "
                "in name_controlled_PVs, not name_modeled_PVs."
            )

    # ---- Volume changes: Inflow/Outflow × controlled/modeled, alphabetical
    name_modeled_Inflows = tuple(
        sorted(
            n
            for n, vc in process.volume.volume_changes.items()
            if (isinstance(vc, Inflow) and vc.is_continuous and not vc.is_controlled)
        )
    )
    name_controlled_Inflows = tuple(
        sorted(
            n
            for n, vc in process.volume.volume_changes.items()
            if isinstance(vc, Inflow) and vc.is_continuous and vc.is_controlled
        )
    )
    name_modeled_Outflows = tuple(
        sorted(
            n
            for n, vc in process.volume.volume_changes.items()
            if (isinstance(vc, Outflow) and vc.is_continuous and not vc.is_controlled)
        )
    )
    name_controlled_Outflows = tuple(
        sorted(
            n
            for n, vc in process.volume.volume_changes.items()
            if isinstance(vc, Outflow) and vc.is_continuous and vc.is_controlled
        )
    )

    # Inflow feed-medium validation (across modeled and controlled)
    rmc_set = set(name_modeled_RMCs)
    for vc_name in name_modeled_Inflows + name_controlled_Inflows:
        vc = process.volume.volume_changes[vc_name]
        if vc.feed_medium is None:
            raise ValueError(f"Inflow {vc_name!r} has no feed_medium defined.")
        unknown = [c for c in vc.feed_medium.components if c not in rmc_set]
        if unknown:
            raise ValueError(
                f"Inflow {vc_name!r} references unknown reactor "
                f"component(s) in its feed_medium: {unknown}. All feed "
                "components must exist in process.reactor_medium.components."
            )

    # Validate retention here because mechanistic factories must not silently
    # turn invalid component names into zero-retention rows. BioProcess is a
    # mutable dataclass, so __post_init__ having already checked this once
    # does not guarantee it still holds.
    retention_errors = [
        error
        for vc_name, vc in process.volume.volume_changes.items()
        if isinstance(vc, Outflow)
        for error in _check_outflow_retention(vc_name, vc, rmc_set)
    ]
    if retention_errors:
        raise ValueError("\n".join(retention_errors))

    # ---- Reaction ODE: rates (insertion order) and algebraic (topo-sorted)
    bo = process.reaction_ode
    if bo is None:
        name_modeled_rates: tuple[str, ...] = ()
        name_modeled_algebraic: tuple[str, ...] = ()
    else:
        name_modeled_rates = tuple(bo.rates.keys())
        # Need parsed algebraic expressions for topo-sort. Build a minimal
        # allowed-symbol set that lets sympify recognise every name. The
        # full validation is done by validate_reaction_ode.
        allowed = (
            set(name_modeled_RMCs)
            | set(name_modeled_PVs)
            | set(name_controlled_PVs)
            | set(bo.algebraic.keys())
            | set(name_modeled_rates)
        )
        algebraic_exprs, _ = _parse_reaction_ode_expressions(bo, allowed)
        name_modeled_algebraic = tuple(_topo_sort_algebraic(algebraic_exprs))

    # ---- Cross-group name-collision check
    groups = {
        "name_modeled_RMCs": name_modeled_RMCs,
        "name_modeled_PVs": name_modeled_PVs,
        "name_controlled_PVs": name_controlled_PVs,
        "name_modeled_Inflows": name_modeled_Inflows,
        "name_controlled_Inflows": name_controlled_Inflows,
        "name_modeled_Outflows": name_modeled_Outflows,
        "name_controlled_Outflows": name_controlled_Outflows,
        "name_modeled_rates": name_modeled_rates,
        "name_modeled_algebraic": name_modeled_algebraic,
    }
    seen: dict[str, str] = {}
    duplicates: list[str] = []
    for group_name, names in groups.items():
        for n in names:
            if n in seen:
                duplicates.append(f"{n!r} appears in both {seen[n]} and {group_name}")
            else:
                seen[n] = group_name
    if duplicates:
        raise ValueError(
            "Name collisions across ProcessOrdering groups:\n  - "
            + "\n  - ".join(duplicates)
        )

    return ProcessOrdering(
        name_modeled_rates=name_modeled_rates,
        name_modeled_algebraic=name_modeled_algebraic,
        name_modeled_RMCs=name_modeled_RMCs,
        name_modeled_PVs=name_modeled_PVs,
        name_modeled_Inflows=name_modeled_Inflows,
        name_modeled_Outflows=name_modeled_Outflows,
        name_controlled_PVs=name_controlled_PVs,
        name_controlled_Inflows=name_controlled_Inflows,
        name_controlled_Outflows=name_controlled_Outflows,
    )


# ---------------------------------------------------------------------------
# ControlSplines module
# ---------------------------------------------------------------------------


class ControlSplines(eqx.Module):
    """JAX/Equinox module that evaluates all controlled signals at time *t*.

    Created by :func:`get_control_splines`.

    Output layout of ``__call__(t)``::

        u = [Inflow_flow_rates... | Outflow_flow_rates... | PV_values...]

    The first ``len(name_controlled_Inflows) + len(name_controlled_Outflows)``
    entries are spline derivatives (flow rates carrying the storage sign of
    the underlying cumulative-volume series). The remaining entries are
    direct PV values.
    """

    name_controlled_Inflows: tuple[str, ...] = eqx.field(static=True)
    name_controlled_Outflows: tuple[str, ...] = eqx.field(static=True)
    name_controlled_PVs: tuple[str, ...] = eqx.field(static=True)
    # Original control PPolys in canonical [Inflow | Outflow | PV] order.
    _splines: tuple[PPoly, ...]

    def __call__(self, t: jnp.ndarray) -> jnp.ndarray:
        """Evaluate all controlled signals at ``t``; see the class
        docstring for layout.
        """
        if not self._splines:
            return jnp.zeros(jnp.shape(t) + (0,))
        n_flows = len(self.name_controlled_Inflows) + len(self.name_controlled_Outflows)
        values = [
            spline(t, nu=1) if i < n_flows else spline(t)
            for i, spline in enumerate(self._splines)
        ]
        return jnp.stack(values, axis=-1)


def get_control_splines(
    process: BioProcess,
    ordering: ProcessOrdering | None = None,
) -> ControlSplines:
    """Build a :class:`ControlSplines` module for *process*.

    Block layout (Inflows → Outflows → PVs) is enforced by the canonical ordering
    in :class:`ProcessOrdering`.
    """
    if ordering is None:
        ordering = get_process_ordering(process)

    t_start = float(process.time_axis.start)
    t_end = float(process.time_axis.end)
    splines: list[PPoly] = []

    for vc_name in ordering.name_controlled_Inflows:
        vc = process.volume.volume_changes[vc_name]
        splines.append(_timeseries_to_ppoly(vc.values))
    for vc_name in ordering.name_controlled_Outflows:
        vc = process.volume.volume_changes[vc_name]
        splines.append(_timeseries_to_ppoly(vc.values))
    for pv_name in ordering.name_controlled_PVs:
        pv = process.process_variables[pv_name]
        splines.append(_value_to_ppoly(pv.values, t_start=t_start, t_end=t_end))

    return ControlSplines(
        name_controlled_Inflows=ordering.name_controlled_Inflows,
        name_controlled_Outflows=ordering.name_controlled_Outflows,
        name_controlled_PVs=ordering.name_controlled_PVs,
        _splines=tuple(splines),
    )


# ---------------------------------------------------------------------------
# Cin matrix builder
# ---------------------------------------------------------------------------


def _build_cin(
    process: BioProcess,
    vc_names: tuple[str, ...],
    name_modeled_RMCs: tuple[str, ...],
) -> jnp.ndarray:
    """Build a ``(len(vc_names), len(RMCs))`` feed-composition matrix.

    Each row is the static feed concentration of every reactor component in
    the corresponding ``Inflow.feed_medium``. Components omitted from the
    sparse feed mapping remain zero in the preinitialized row.
    """

    def cell(vc: Inflow, vc_name: str, sp_name: str) -> float | None:
        if vc.feed_medium is None or sp_name not in vc.feed_medium.components:
            return None
        conc = vc.feed_medium.components[sp_name].concentration
        if isinstance(conc, StaticVariable):
            return float(conc.value)
        raise NotImplementedError(
            "TimeSeries feed concentrations are not yet supported. "
            f"Found TimeSeries for species {sp_name!r} in feed "
            f"{vc.feed_medium.name!r} of volume change {vc_name!r}."
        )

    return _build_vc_matrix(process, vc_names, name_modeled_RMCs, Inflow, cell)


def _build_retention(
    process: BioProcess,
    vc_names: tuple[str, ...],
    name_modeled_RMCs: tuple[str, ...],
) -> jnp.ndarray:
    """Build a ``(len(vc_names), len(RMCs))`` retention matrix.

    Each row is the per-component retention fraction (sigma in [0, 1]) of
    the corresponding `Outflow.retention`. As in `_build_cin`, a missing
    entry is deliberately left at 0 (not an error). An
    empty/partial ``retention`` is the ordinary, correct state for
    the overwhelming majority of processes (no perfusion/evaporation
    modeling), not a data gap standing in for something unknown.
    """

    def cell(vc: Outflow, vc_name: str, sp_name: str) -> float | None:
        if sp_name in vc.retention:
            return float(vc.retention[sp_name])
        return None

    return _build_vc_matrix(process, vc_names, name_modeled_RMCs, Outflow, cell)


def _build_vc_matrix(
    process: BioProcess,
    vc_names: tuple[str, ...],
    name_modeled_RMCs: tuple[str, ...],
    vc_type: type,
    cell_value: Callable[[Any, str, str], float | None],
) -> jnp.ndarray:
    """Shared ``(len(vc_names), len(RMCs))`` matrix builder.

    For each ``vc_name`` whose volume change is an instance of ``vc_type``,
    fills row ``k`` with ``cell_value(vc, vc_name, sp_name)`` for every RMC
    column where it returns a value; other cells stay 0. Used by
    ``_build_cin``/``_build_retention``, which differ only in per-cell
    extraction semantics (see their docstrings for why a missing entry means
    different things in each).
    """
    # Filled on the host: per-cell JAX updates dispatch one op per cell.
    matrix = np.zeros((len(vc_names), len(name_modeled_RMCs)), dtype=np.float64)
    for k, vc_name in enumerate(vc_names):
        vc = process.volume.volume_changes[vc_name]
        if not isinstance(vc, vc_type):
            continue
        for j, sp_name in enumerate(name_modeled_RMCs):
            value = cell_value(vc, vc_name, sp_name)
            if value is not None:
                matrix[k, j] = value
    return jnp.asarray(matrix)


# ---------------------------------------------------------------------------
# RhsOde module
# ---------------------------------------------------------------------------


class RhsOde(eqx.Module):
    """JAX/Equinox module that evaluates the RHS for a process.

    Built by :func:`build_rhs_ode` from ``process.reaction_ode``
    (auto-generated in :meth:`BioProcess.__post_init__` when not
    user-supplied). The reaction ``dc/dt`` per state comes from user-written
    expression strings; hybrax.format adds the transport contributions (feed,
    dilution, dV) on top.

    Call signature::

        dc_dt = rhs_ode(c, rates, u, f_modeled_Inflows, f_modeled_Outflows)

    where:

    - ``c = [name_modeled_RMCs... | name_modeled_PVs... | V]``.
    - ``rates`` aligns with :attr:`name_modeled_rates`.
    - ``u`` is the full control vector (output of ``ControlSplines``):
      ``[Inflow_flows | Outflow_flows | PV_values]``.
    - ``f_modeled_Inflows`` are uncontrolled Inflow flow rates aligned with
      :attr:`name_modeled_Inflows` (non-negative).
    - ``f_modeled_Outflows`` are uncontrolled Outflow flow rates aligned with
      :attr:`name_modeled_Outflows` (non-positive, signed).

    Returns ``dc/dt`` of shape ``(len(RMCs) + len(PVs) + 1,)``.
    """

    # --- Names (deterministic ordering)
    name_modeled_rates: tuple = eqx.field(static=True)
    name_modeled_algebraic: tuple = eqx.field(static=True)
    name_modeled_RMCs: tuple = eqx.field(static=True)
    name_modeled_PVs: tuple = eqx.field(static=True)
    name_modeled_Inflows: tuple = eqx.field(static=True)
    name_modeled_Outflows: tuple = eqx.field(static=True)
    name_controlled_PVs: tuple = eqx.field(static=True)
    name_controlled_Inflows: tuple = eqx.field(static=True)
    name_controlled_Outflows: tuple = eqx.field(static=True)

    # --- Compiled callables
    algebraic_funcs: tuple = eqx.field(static=True)
    derivative_funcs: tuple = eqx.field(static=True)

    # --- Feed compositions
    Cin_controlled_Inflows: jnp.ndarray
    Cin_modeled_Inflows: jnp.ndarray

    # --- Outflow component retention (sigma in [0, 1], default 0)
    retention_controlled_Outflows: jnp.ndarray
    retention_modeled_Outflows: jnp.ndarray

    def __call__(
        self,
        c: jnp.ndarray,
        rates: jnp.ndarray,
        u: jnp.ndarray,
        f_modeled_Inflows: jnp.ndarray,
        f_modeled_Outflows: jnp.ndarray,
        V_min: float | jnp.ndarray = _MIN_REACTOR_VOLUME,
    ) -> jnp.ndarray:
        """Evaluate ``dc/dt``; see the class docstring for the call signature."""
        n_RMCs = len(self.name_modeled_RMCs)
        n_PVs = len(self.name_modeled_PVs)
        n_inflow_ctrl = len(self.name_controlled_Inflows)
        n_outflow_ctrl = len(self.name_controlled_Outflows)

        # Unpack state
        c_RMCs = c[:n_RMCs]
        c_PVs = c[n_RMCs : n_RMCs + n_PVs]
        V = c[n_RMCs + n_PVs]

        # Unpack control vector (Inflow flows | Outflow flows | PV values)
        u_controlled_Inflows = u[:n_inflow_ctrl]
        u_controlled_Outflows = u[n_inflow_ctrl : n_inflow_ctrl + n_outflow_ctrl]
        ctrl_PVs = u[n_inflow_ctrl + n_outflow_ctrl :]

        state_and_ctrl = jnp.concatenate([c_RMCs, c_PVs, ctrl_PVs])

        # 1. Algebraic variables in topo order
        n_algebraic = len(self.name_modeled_algebraic)
        algebraic_arr = jnp.zeros(n_algebraic) if n_algebraic > 0 else jnp.zeros(0)
        for i, fn in enumerate(self.algebraic_funcs):
            args = jnp.concatenate([state_and_ctrl, algebraic_arr, rates])
            algebraic_arr = algebraic_arr.at[i].set(fn(args))

        # 2. Reaction derivatives per dynamic state
        full_args = jnp.concatenate([state_and_ctrl, algebraic_arr, rates])
        biol_dc_list = [fn(full_args) for fn in self.derivative_funcs]
        biol_dc = jnp.stack(biol_dc_list) if biol_dc_list else jnp.zeros(0)

        # 3. Transport contributions on RMC states (PV states are reaction-only).
        feed_term, dV = _apply_feed_dilution(
            c_RMCs,
            V,
            u_controlled_Inflows,
            u_controlled_Outflows,
            f_modeled_Inflows,
            f_modeled_Outflows,
            self.Cin_controlled_Inflows,
            self.Cin_modeled_Inflows,
            self.retention_controlled_Outflows,
            self.retention_modeled_Outflows,
            n_RMCs,
            V_min,
        )

        dc_RMCs = biol_dc[:n_RMCs] + feed_term
        dc_PVs = biol_dc[n_RMCs : n_RMCs + n_PVs] if n_PVs > 0 else jnp.zeros(0)

        return jnp.concatenate([dc_RMCs, dc_PVs, jnp.array([dV])])


# ---------------------------------------------------------------------------
# RhsOde builder
# ---------------------------------------------------------------------------


def build_rhs_ode(
    process: BioProcess,
    ordering: ProcessOrdering | None = None,
) -> RhsOde:
    """Build a :class:`RhsOde` from a process whose ``reaction_ode`` is
    set (auto-generated in :meth:`BioProcess.__post_init__` when not
    user-supplied). Raises ``ValueError`` if the block is missing or
    fails validation.
    """
    import sympy

    bo = process.reaction_ode
    if bo is None:
        raise ValueError("build_rhs_ode requires process.reaction_ode to be set.")

    if ordering is None:
        ordering = get_process_ordering(process)

    # Canonical args order: every lambdified expression consumes a single
    # flat array indexed in this exact order. Must match the concatenation
    # order in RhsOde.__call__.
    args_order: tuple[str, ...] = (
        ordering.name_modeled_RMCs
        + ordering.name_modeled_PVs
        + ordering.name_controlled_PVs
        + ordering.name_modeled_algebraic
        + ordering.name_modeled_rates
    )

    allowed_names = set(args_order)
    algebraic_exprs, derivative_exprs = _parse_reaction_ode_expressions(
        bo, allowed_names
    )

    algebraic_funcs = tuple(
        _lambdify_with_array_arg(algebraic_exprs[n], args_order)
        for n in ordering.name_modeled_algebraic
    )

    state_names = ordering.name_modeled_RMCs + ordering.name_modeled_PVs
    zero_expr = sympy.Integer(0)
    derivative_funcs = tuple(
        _lambdify_with_array_arg(derivative_exprs.get(n, zero_expr), args_order)
        for n in state_names
    )

    Cin_controlled_Inflows = _build_cin(
        process, ordering.name_controlled_Inflows, ordering.name_modeled_RMCs
    )
    Cin_modeled_Inflows = _build_cin(
        process, ordering.name_modeled_Inflows, ordering.name_modeled_RMCs
    )
    retention_controlled_Outflows = _build_retention(
        process, ordering.name_controlled_Outflows, ordering.name_modeled_RMCs
    )
    retention_modeled_Outflows = _build_retention(
        process, ordering.name_modeled_Outflows, ordering.name_modeled_RMCs
    )

    return RhsOde(
        name_modeled_rates=ordering.name_modeled_rates,
        name_modeled_algebraic=ordering.name_modeled_algebraic,
        name_modeled_RMCs=ordering.name_modeled_RMCs,
        name_modeled_PVs=ordering.name_modeled_PVs,
        name_modeled_Inflows=ordering.name_modeled_Inflows,
        name_modeled_Outflows=ordering.name_modeled_Outflows,
        name_controlled_PVs=ordering.name_controlled_PVs,
        name_controlled_Inflows=ordering.name_controlled_Inflows,
        name_controlled_Outflows=ordering.name_controlled_Outflows,
        algebraic_funcs=algebraic_funcs,
        derivative_funcs=derivative_funcs,
        Cin_controlled_Inflows=Cin_controlled_Inflows,
        Cin_modeled_Inflows=Cin_modeled_Inflows,
        retention_controlled_Outflows=retention_controlled_Outflows,
        retention_modeled_Outflows=retention_modeled_Outflows,
    )


# ---------------------------------------------------------------------------
# Algebraic-variable inspector
# ---------------------------------------------------------------------------


def build_algebraic_func(
    process: BioProcess,
    ordering: ProcessOrdering | None = None,
) -> Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], dict[str, jnp.ndarray]]:
    """Build a callable that evaluates the ``reaction_ode.algebraic``
    quantities from concrete ``(state_values, ctrl_pv_values, rates)``
    arrays.

    ``state_values`` is the non-volume state in canonical order
    (``name_modeled_RMCs`` followed by ``name_modeled_PVs``);
    ``ctrl_pv_values`` aligns with ``name_controlled_PVs``; ``rates``
    aligns with ``name_modeled_rates``.

    Returns ``{name: scalar}`` keyed by ``name_modeled_algebraic`` (topo
    order). Useful for plotting / loss computation.
    """
    bo = process.reaction_ode
    if bo is None:
        raise ValueError(
            "build_algebraic_func requires process.reaction_ode to be set."
        )
    rhs_ode = build_rhs_ode(process, ordering=ordering)
    name_modeled_algebraic = rhs_ode.name_modeled_algebraic
    n_algebraic = len(name_modeled_algebraic)
    algebraic_funcs = rhs_ode.algebraic_funcs

    def algebraic_func(state_values, ctrl_pv_values, rates):
        algebraic_arr = jnp.zeros(n_algebraic) if n_algebraic > 0 else jnp.zeros(0)
        for i, fn in enumerate(algebraic_funcs):
            args = jnp.concatenate([state_values, ctrl_pv_values, algebraic_arr, rates])
            algebraic_arr = algebraic_arr.at[i].set(fn(args))
        return {name: algebraic_arr[i] for i, name in enumerate(name_modeled_algebraic)}

    return algebraic_func


# ---------------------------------------------------------------------------
# Discrete events
# ---------------------------------------------------------------------------


def _discrete_volume_changes(process: BioProcess):
    """Yield ``(t, kind, dV, name, change)`` for each discrete volume change.

    This is the one place that classifies discrete (``is_continuous=False``)
    volume changes: values with ``|dV| < 1e-15`` are dropped, a positive ``dV``
    on an `Inflow` is a ``"bolus"``, and everything else is a ``"sample"``.
    Times and volumes are Python floats.
    """
    for name, change in process.volume.volume_changes.items():
        if change.is_continuous:
            continue
        # Iterate host arrays: looping over JAX arrays dispatches per element.
        times = np.asarray(change.values.times, dtype=np.float64)
        volumes = np.asarray(change.values.values, dtype=np.float64)
        for t, dV in zip(times, volumes):
            if abs(dV) < 1e-15:
                continue
            kind = "bolus" if dV > 0 and isinstance(change, Inflow) else "sample"
            yield float(t), kind, float(dV), name, change


def extract_volume_events(
    process: BioProcess,
    ordering: ProcessOrdering,
) -> list[dict[str, Any]]:
    """Extract the sampling and bolus events of *process*'s volume changes.

    Each event dict carries:

    - ``t`` (float): event time
    - ``kind`` (str): ``'sample'`` or ``'bolus'``
    - ``dV`` (float): signed volume change (positive = add, negative = remove)
    - ``Cin`` (jnp.ndarray | None): feed composition aligned with
      ``ordering.name_modeled_RMCs`` (None for sampling events)
    - ``source`` (str): originating volume-change name

    Events are sorted by time; sampling precedes bolus feeds at the same
    timestamp. At most one sample and one bolus per timestamp. A bolus needs
    its Inflow's ``feed_medium``.
    """
    events: list[dict[str, Any]] = []
    # Every bolus of one Inflow uses the same static feed medium.
    feed_compositions: dict[str, Any] = {}
    for t, kind, dV, name, change in _discrete_volume_changes(process):
        Cin = None
        if kind == "bolus":
            if name not in feed_compositions:
                if change.feed_medium is None:
                    raise ValueError(
                        f"Inflow {name!r} has a positive discrete (bolus) "
                        "event but no feed_medium defined. There's no "
                        "reasonable way to fabricate an entire medium's "
                        "identity from nothing. Define feed_medium explicitly."
                    )
                feed_compositions[name] = _build_cin(
                    process, (name,), ordering.name_modeled_RMCs
                )[0]
            Cin = feed_compositions[name]
        events.append({"t": t, "kind": kind, "dV": dV, "Cin": Cin, "source": name})

    events.sort(key=lambda e: (e["t"], 0 if e["kind"] == "sample" else 1))

    # At a single timestamp at most one sample and one bolus.
    per_time_counts: dict[float, dict[str, int]] = {}
    for ev in events:
        per_time_counts.setdefault(ev["t"], {"sample": 0, "bolus": 0})
        per_time_counts[ev["t"]][ev["kind"]] += 1

    duplicate_kinds = []
    for t, counts in per_time_counts.items():
        if counts["sample"] > 1:
            duplicate_kinds.append((t, "sample", counts["sample"]))
        if counts["bolus"] > 1:
            duplicate_kinds.append((t, "bolus", counts["bolus"]))
    if duplicate_kinds:
        details = ", ".join(
            f"t={t}: {kind} x{count}" for t, kind, count in duplicate_kinds
        )
        raise ValueError(
            "At most one discrete event per kind is allowed at a given time "
            f"(allowed: one sample and one bolus). Found duplicates: {details}."
        )
    return events


@dataclass(frozen=True)
class DiscreteEvent:
    """One discrete time of a process, as listed by :func:`discrete_events`.

    `kind` is ``"bolus"`` or ``"sample"`` for a discrete volume change,
    ``"jump"`` or ``"kink"`` for a time in a control's `jump_times` or
    `kink_times`, and ``"other"`` for an entry of
    `BioProcess.other_discrete_events`. `source` is the volume change's or
    control trace's name, or ``"other_discrete_events"``. `label` is the label of
    an ``"other"`` event and ``None`` otherwise.
    """

    time: float
    kind: Literal["bolus", "sample", "jump", "kink", "other"]
    source: str
    label: str | None = None


def discrete_events(process: BioProcess) -> list[DiscreteEvent]:
    """List every discrete time of *process*.

    These are the times where its state or ODE right-hand side jumps or kinks:

    - ``"bolus"`` and ``"sample"``: the discrete volume changes, which the solve
      applies as state jumps between segments.
    - ``"kink"``: the `kink_times` of controlled continuous Inflows and Outflows.
      A kink in a cumulative flow is a jump in the rate the right-hand side
      uses. Their `jump_times` are not read: `hybrax.format.validate_breaks`
      requires them to be empty, because the solve cannot apply a value step in
      a continuous flow.
    - ``"jump"`` and ``"kink"``: the `jump_times` and `kink_times` of controlled
      process variables: a jump or kink there is one in the right-hand side's
      input.
    - ``"other"``: the entries of `process.other_discrete_events`.

    Only controls stored as a `TimeSeries` count. Ordinary spline knots are not
    listed, as they are smooth enough, and neither are the samples of a control
    stored as raw samples: its linear interpolation can change the rate at every
    sample, but only its declared `jump_times`/`kink_times` are listed. Times
    outside the closed time axis are dropped.

    Unlike :func:`get_process_ordering` and :func:`extract_volume_events`, this
    runs no other checks (e.g. a bolus without `feed_medium` is listed), so that
    inspecting a broken process still works.

    Returns:
        The events sorted by time. Ties keep source order: volume changes, then
        flows, then process variables (each in the process's order), then
        `other_discrete_events`. A time can appear several times.
    """
    events = [
        DiscreteEvent(t, kind, name)
        for t, kind, _, name, _ in _discrete_volume_changes(process)
    ]
    # The controls as `get_process_ordering` categorises them.
    flows = [
        (name, change.values, ("kink",))
        for name, change in process.volume.volume_changes.items()
        if isinstance(change, Inflow | Outflow)
        and change.is_controlled
        and change.is_continuous
    ]
    variables = [
        (name, variable.values, ("jump", "kink"))
        for name, variable in process.process_variables.items()
        if variable.is_controlled
    ]
    for name, values, kinds in flows + variables:
        if not isinstance(values, TimeSeries):
            continue
        for kind in kinds:
            times = np.asarray(getattr(values, f"{kind}_times"), dtype=np.float64)
            events += [DiscreteEvent(float(t), kind, name) for t in times]
    events += [
        DiscreteEvent(float(e.time), "other", "other_discrete_events", e.label)
        for e in process.other_discrete_events
    ]
    start = float(process.time_axis.start)
    end = float(process.time_axis.end)
    return sorted((e for e in events if start <= e.time <= end), key=lambda e: e.time)


def solver_stops(process: BioProcess) -> np.ndarray:
    """Return the times an adaptive solver must step onto.

    At these times the ODE right-hand side jumps or kinks, so the solver should
    stop exactly there instead of stepping across them (``hybrax.train`` passes
    them to diffrax as ``PIDController(jump_ts=...)``). They are the
    ``"jump"``, ``"kink"`` and ``"other"`` entries of :func:`discrete_events`:
    the `kink_times` of controlled continuous flows (not their `jump_times`,
    which must be empty), the `jump_times` and `kink_times` of controlled
    process variables, and `process.other_discrete_events`. See
    :func:`discrete_events` for details, including controls stored as raw
    samples, whose samples are not stops: fit such a control, or declare its
    critical times (as `kink_times` of a cumulative flow, which must have no
    `jump_times`, or as `jump_times`/`kink_times` of a process variable).

    Bolus and sampling times are not stops: the solve applies them as state
    jumps between segments. Times outside the closed time axis are dropped.

    Returns:
        The sorted unique stop times as a float64 array, empty if there are none.
    """
    times = [
        e.time for e in discrete_events(process) if e.kind in ("jump", "kink", "other")
    ]
    return np.unique(np.asarray(times, dtype=np.float64))


# ---------------------------------------------------------------------------
# State splines + pseudobatch validation
# ---------------------------------------------------------------------------


def _is_pseudobatch_carrier(value: Any) -> bool:
    """Whether a TimeSeries carries lightweight pseudobatch metadata."""
    if not isinstance(value, TimeSeries) or not isinstance(value.metadata, dict):
        return False
    transform = value.metadata.get("transform")
    return isinstance(transform, dict) and transform.get("name") == "pseudo_batch"


def _reject_orphan_pseudobatch_metadata(value: Any, species_name: str) -> None:
    """Fail when pseudobatch metadata exists without process-level transform bundle."""
    if _is_pseudobatch_carrier(value):
        raise ValueError(
            f"Species {species_name!r} carries pseudobatch metadata but is "
            "not present in process.pseudobatch_transform."
        )


def _timeseries_samples_match(left: TimeSeries, right: TimeSeries) -> bool:
    """Compare TimeSeries sample anchors used by mechanistic initial states."""
    import numpy as np

    if left.times is None or left.values is None:
        return False
    if right.times is None or right.values is None:
        return False
    left_times = np.asarray(left.times, dtype=float)
    right_times = np.asarray(right.times, dtype=float)
    left_values = np.asarray(left.values, dtype=float)
    right_values = np.asarray(right.values, dtype=float)
    return (
        left_times.shape == right_times.shape
        and left_values.shape == right_values.shape
        and np.allclose(left_times, right_times, rtol=0.0, atol=1e-12)
        and np.allclose(left_values, right_values, rtol=1e-10, atol=1e-12)
    )


def _validate_process_pseudobatch_transform(
    process: BioProcess,
    ordering: ProcessOrdering,
):
    """Validate the process-level pseudobatch bundle before runtime use."""
    transform = getattr(process, "pseudobatch_transform", None)
    if transform is None:
        for sp_name in ordering.name_modeled_RMCs:
            comp = process.reactor_medium.components[sp_name]
            _reject_orphan_pseudobatch_metadata(comp.pseudobatch_concentration, sp_name)
        return None

    for sp_name in ordering.name_modeled_RMCs:
        comp = process.reactor_medium.components[sp_name]
        if comp.pseudobatch_concentration is None:
            if sp_name in transform.feed_corrections:
                raise ValueError(
                    f"Pseudobatch species {sp_name!r} has a feed_corrections "
                    "entry but no pseudobatch_concentration."
                )
            _reject_orphan_pseudobatch_metadata(comp.concentration, sp_name)
            continue
        if sp_name not in transform.feed_corrections:
            raise ValueError(
                f"Pseudobatch species {sp_name!r} has pseudobatch_concentration "
                "but no matching feed_corrections entry."
            )
        if not isinstance(comp.pseudobatch_concentration, (TimeSeries, StaticVariable)):
            raise TypeError(
                f"Pseudobatch species {sp_name!r} pseudobatch_concentration must be "
                "a TimeSeries or StaticVariable."
            )

    for species_key in transform.feed_corrections:
        if species_key not in process.reactor_medium.components:
            raise ValueError(
                f"Pseudobatch feed correction {species_key!r} is not a reactor "
                "component."
            )
        comp = process.reactor_medium.components[species_key]
        if comp.pseudobatch_concentration is None:
            raise ValueError(
                f"Pseudobatch feed correction {species_key!r} has no matching "
                "pseudobatch_concentration."
            )

    return transform


def build_state_splines(
    process: BioProcess,
    ordering: ProcessOrdering,
) -> dict[str, Any]:
    """Build state splines from stored TimeSeries spline state.

    Pseudobatch-transformed reactor components (identified through the
    process-level ``pseudobatch_transform`` bundle) are returned as
    real-space backtransform splines. Other reactor-component and
    process-variable states are converted directly from their TimeSeries
    or StaticVariable carriers.

    Returns ``{state_name: spline_callable}`` for every non-volume state
    in ``ordering.name_modeled_RMCs + ordering.name_modeled_PVs``.
    """
    state_splines: dict[str, Any] = {}
    pseudobatch_transform = _validate_process_pseudobatch_transform(process, ordering)

    for sp_name in ordering.name_modeled_RMCs:
        comp = process.reactor_medium.components[sp_name]
        concentration = comp.concentration
        if (
            pseudobatch_transform is not None
            and comp.pseudobatch_concentration is not None
            and sp_name in pseudobatch_transform.feed_corrections
        ):
            state_splines[sp_name] = build_backtransform_spline(process, sp_name)
        else:
            _reject_orphan_pseudobatch_metadata(comp.pseudobatch_concentration, sp_name)
            _reject_orphan_pseudobatch_metadata(concentration, sp_name)
            state_splines[sp_name] = _value_to_ppoly(
                concentration,
                t_start=float(process.time_axis.start),
                t_end=float(process.time_axis.end),
            )

    for pv_name in ordering.name_modeled_PVs:
        pv = process.process_variables[pv_name]
        state_splines[pv_name] = _value_to_ppoly(
            pv.values,
            t_start=float(process.time_axis.start),
            t_end=float(process.time_axis.end),
        )

    return state_splines
