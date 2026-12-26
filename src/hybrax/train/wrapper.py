"""``HybridOdeWrapper``: RAW physical-state ODE wrapper around a user
reaction module.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from hybrax.format.dataclasses import BioProcess
from hybrax.format.mechanistic import RhsOde, build_rhs_ode

from ._static_indexing import with_static_indexing
from .controls_store import PerProcessControls
from .model_api import (
    RateModule,
    ReactionInputs,
    ReactionOutputs,
    UserLossModule,
    _scale_axis_shapes,
)


class SaveOutputs(eqx.Module):
    """Diffrax-saveable wrapper outputs.

    ``SCL_states`` are in the solver's scaled state space; rates are RAW. Use
    ``module.unscale_state`` to convert ``SCL_states`` to physical units when
    exporting to CSV/JSONL.
    """

    SCL_states: jax.Array
    RAW_V_export: jax.Array
    RAW_V: jax.Array
    RAW_modeled_ReactionOde_rates: jax.Array
    RAW_modeled_Inflows_rates: jax.Array
    RAW_modeled_Outflows_rates: jax.Array
    auxiliary: dict[str, jax.Array] | None = None


class _PhysicalSlices(NamedTuple):
    """RAW state slices and control values behind one ``ReactionInputs``.

    Returned by ``HybridOdeWrapper._reaction_inputs`` alongside the inputs
    themselves. ``RAW_RMCs`` is unclipped; ``physical_rhs`` applies the
    ``RhsOde`` safety clip itself.
    """

    RAW_phys: jax.Array
    RAW_RMCs: jax.Array
    RAW_PVs: jax.Array
    RAW_V: jax.Array
    RAW_controlled_Inflows_rates: jax.Array
    RAW_controlled_Outflows_rates: jax.Array
    RAW_controlled_PVs: jax.Array


class _ReactionEvaluation(NamedTuple):
    """RAW state slices, controls and rates from one reaction-module call.

    Returned by ``HybridOdeWrapper._evaluate_reaction``; the leading fields are
    the :class:`_PhysicalSlices` the module was called on.
    """

    RAW_phys: jax.Array
    RAW_RMCs: jax.Array
    RAW_PVs: jax.Array
    RAW_V: jax.Array
    RAW_controlled_Inflows_rates: jax.Array
    RAW_controlled_Outflows_rates: jax.Array
    RAW_controlled_PVs: jax.Array
    RAW_modeled_ReactionOde_rates: jax.Array
    RAW_modeled_Inflows_rates: jax.Array
    RAW_modeled_Outflows_rates: jax.Array
    outputs: ReactionOutputs


def _normalize_auxiliary_outputs(
    auxiliary: Any,
) -> dict[str, jax.Array] | None:
    """Validate and normalize reaction auxiliary outputs.

    Conservative contract for now:

    - ``None`` or ``dict[str, array]``
    - values must be scalar or 1D arrays at a single save time
    """
    if auxiliary is None:
        return None
    if not isinstance(auxiliary, dict):
        raise TypeError("ReactionOutputs.auxiliary must be None or dict[str, array]")

    normalized: dict[str, jax.Array] = {}
    for key, value in auxiliary.items():
        if not isinstance(key, str):
            raise TypeError("ReactionOutputs.auxiliary keys must be strings")
        arr = jnp.asarray(value)
        if arr.ndim not in (0, 1):
            raise ValueError(
                "ReactionOutputs.auxiliary values must be scalars or 1D arrays, "
                f"got key {key!r} with shape {tuple(arr.shape)}"
            )
        normalized[key] = arr
    return normalized


def _validate_reaction_output_shapes(
    module: RateModule, outputs: ReactionOutputs
) -> ReactionOutputs:
    expected_shapes = {
        "SCL_modeled_ReactionOde_rates": (module.n_modeled_ReactionOde_rates,),
        "SCL_modeled_Inflows_rates": (module.n_modeled_Inflows,),
        "SCL_modeled_Outflows_rates": (module.n_modeled_Outflows,),
        "SCL_latent_derivative": (module.n_latent,),
    }
    for name, expected_shape in expected_shapes.items():
        actual_shape = tuple(jnp.shape(getattr(outputs, name)))
        if actual_shape != expected_shape:
            raise ValueError(
                f"ReactionOutputs.{name} has shape {actual_shape}, "
                f"expected {expected_shape}"
            )
    return outputs


class HybridOdeWrapper(eqx.Module):
    """RAW physical-state wrapper around a rate module.

    ``physical_solve`` owns the scaled ODE reparameterization. This wrapper sees
    RAW integrated state ``[RMCs | PVs | V | modeled_cum | latent]``, builds
    scaled ``ReactionInputs`` for the module, and returns RAW derivatives/save
    outputs. Save-time ``SCL_states`` stay physical-only; latent-derived
    observables must use ``ReactionOutputs.auxiliary``.

    The wrapper holds **no scale fields of its own** — every scale comes from
    ``self.reaction_module.SCALE_*``.

    The wrapper applies one safety clip — ``RAW_RMC_rhs = max(RAW_RMCs, 0)`` —
    only on the path into ``RhsOde``. The module receives the **unclipped** SCL
    slice so MLP gradient flow survives transient negative excursions.
    """

    rhs_ode: RhsOde
    reaction_module: RateModule
    controls: PerProcessControls

    modeled_RMC_names: tuple[str, ...] = eqx.field(static=True)
    modeled_PV_names: tuple[str, ...] = eqx.field(static=True)
    modeled_Inflow_names: tuple[str, ...] = eqx.field(static=True)
    modeled_Outflow_names: tuple[str, ...] = eqx.field(static=True)

    # Cached slice sizes for the canonical controls vector; sourced from
    # PerProcessControls at construction time so the runtime path doesn't have
    # to introspect ``self.controls`` (which may be swapped to a
    # ``_BatchIndexedControls`` adapter that doesn't expose name tuples).
    n_controlled_Inflows: int = eqx.field(static=True)
    n_controlled_Outflows: int = eqx.field(static=True)
    n_controlled_PVs: int = eqx.field(static=True)

    target_state_indices: jax.Array  # which state columns are loss targets

    # User loss module (a UserLossModule). Untagged so the whole-wrapper
    # partition_trainable walk reads its own trainable_field()/frozen_field()
    # tags. Default None for direct constructors / forward-only paths; the
    # train harness always attaches a real module.
    loss_module: UserLossModule | None = None

    @classmethod
    def from_process(
        cls,
        *,
        reaction_module: RateModule,
        process: BioProcess,
        controls: PerProcessControls,
        target_state_indices: jax.Array | None = None,
        loss_module: UserLossModule | None = None,
    ) -> HybridOdeWrapper:
        """Build a wrapper from a BioProcess and per-process controls.

        Args:
            reaction_module: Trained/untrained reaction module; its
                ``SCALE_*`` fields are validated against ``process``.
            process: Process the ``RhsOde`` template is built from.
            controls: This process's controls; see :func:`from_rhs_ode`.
            target_state_indices: Forwarded to :func:`from_rhs_ode`.
            loss_module: Forwarded to :func:`from_rhs_ode`.

        Returns:
            The constructed wrapper.
        """
        return cls.from_rhs_ode(
            reaction_module=reaction_module,
            rhs_ode=build_rhs_ode(process),
            controls=controls,
            target_state_indices=target_state_indices,
            loss_module=loss_module,
        )

    @classmethod
    def from_rhs_ode(
        cls,
        *,
        reaction_module: RateModule,
        rhs_ode: RhsOde,
        controls: PerProcessControls,
        target_state_indices: jax.Array | None = None,
        loss_module: UserLossModule | None = None,
    ) -> HybridOdeWrapper:
        """Build a wrapper from an existing RhsOde runtime template.

        Scales are read from ``reaction_module`` (a ``RateModule``
        subclass with ``SCALE_*`` fields). The constructor validates each
        ``SCALE_*`` shape against the RhsOde / controls layout.

        Args:
            reaction_module: Reaction module supplying every ``SCALE_*``
                field and the model's ``__call__``.
            rhs_ode: Canonical ODE structure this process's controls must
                agree with.
            controls: This process's controls; its categorized name tuples
                must match ``rhs_ode``'s.
            target_state_indices: State columns that are loss targets, or
                ``None`` to default to ``[RMCs | PVs]`` plus the modeled
                cumulative-flow columns (excluding ``V``).
            loss_module: Loss module attached to the wrapper, or ``None`` for
                a forward-only wrapper.

        Returns:
            The constructed wrapper.

        Raises:
            ValueError: If ``rhs_ode`` and ``controls`` disagree on
                controlled-name categorization, a ``SCALE_*`` field has the
                wrong shape, a rate-axis scaler has a non-zero offset, or a
                stateful latent observable is not emitted via
                ``ReactionOutputs.auxiliary``.
            TypeError: If ``reaction_module`` is missing a required
                ``SCALE_*`` field.
        """
        for field_name in (
            "name_controlled_Inflows",
            "name_controlled_Outflows",
            "name_controlled_PVs",
        ):
            rhs_names = getattr(rhs_ode, field_name)
            control_names = getattr(controls, field_name)
            if rhs_names != control_names:
                raise ValueError(
                    f"RhsOde and controls disagree on {field_name}: "
                    f"{rhs_names} vs {control_names}"
                )

        n_RMCs = len(rhs_ode.name_modeled_RMCs)
        n_PVs = len(rhs_ode.name_modeled_PVs)
        n_Inflows = len(rhs_ode.name_modeled_Inflows)

        # Validate reaction_module SCALE_* shapes match the layout we'll feed.
        # The controlled names were checked equal to the RhsOde's above.
        for field_name, expected in _scale_axis_shapes(rhs_ode).items():
            if not hasattr(reaction_module, field_name):
                raise TypeError(
                    f"reaction_module is missing SCALE field {field_name!r}; "
                    "subclass RateModule and pass all SCALE_* fields "
                    "to super().__init__(...)."
                )
            arr = getattr(reaction_module, field_name)
            if tuple(arr.shape) != expected:
                raise ValueError(
                    f"reaction_module.{field_name} has shape {tuple(arr.shape)}, "
                    f"expected {expected}"
                )
        # Rate derivatives are offset-free. This boundary catches the common
        # built-in AffineScaler mistake; custom scalers may omit offset metadata.
        for field_name in (
            "SCALE_controlled_Inflows_rates",
            "SCALE_controlled_Outflows_rates",
            "SCALE_modeled_ReactionOde_rates",
            "SCALE_modeled_Inflows_rates",
            "SCALE_modeled_Outflows_rates",
        ):
            scaler = getattr(reaction_module, field_name)
            offset = getattr(scaler, "offset", None)
            if offset is not None and bool(jnp.any(offset != 0)):
                raise ValueError(
                    f"{field_name} is a rate axis and cannot have a non-zero "
                    "offset; rate scaling is offset-free"
                )
        if (
            reaction_module.n_latent > 0
            and reaction_module.latent_observables
            and type(reaction_module).observe is RateModule.observe
        ):
            names = ", ".join(reaction_module.latent_observables)
            raise ValueError(
                "Stateful latent observables must be emitted via "
                f"ReactionOutputs.auxiliary during the solve: {names}"
            )

        n_modeled = n_Inflows + len(rhs_ode.name_modeled_Outflows)

        # Default target_state_indices: the [RMCs | PVs] leading block + the
        # modeled cumulative-flow columns. V (at index
        # n_RMCs + n_PVs) is in the state but not a loss target.
        if target_state_indices is None:
            n_leading = n_RMCs + n_PVs
            default_indices = list(range(n_leading)) + list(
                range(n_leading + 1, n_leading + 1 + n_modeled)
            )
            _target_state_indices = jnp.asarray(default_indices, dtype=jnp.int32)
        else:
            _target_state_indices = jnp.asarray(target_state_indices, dtype=jnp.int32)

        return cls(
            rhs_ode=rhs_ode,
            reaction_module=reaction_module,
            controls=controls,
            modeled_RMC_names=rhs_ode.name_modeled_RMCs,
            modeled_PV_names=rhs_ode.name_modeled_PVs,
            modeled_Inflow_names=rhs_ode.name_modeled_Inflows,
            modeled_Outflow_names=rhs_ode.name_modeled_Outflows,
            n_controlled_Inflows=len(controls.name_controlled_Inflows),
            n_controlled_Outflows=len(controls.name_controlled_Outflows),
            n_controlled_PVs=len(controls.name_controlled_PVs),
            target_state_indices=_target_state_indices,
            loss_module=loss_module,
        )

    @property
    def _n_phys(self) -> int:
        """Width of the physical state block ``[RMCs | PVs | V | modeled cum]``."""
        return (
            len(self.modeled_RMC_names)
            + len(self.modeled_PV_names)
            + 1
            + len(self.modeled_Inflow_names)
            + len(self.modeled_Outflow_names)
        )

    @property
    def _input_names(self) -> tuple[tuple[str, ...], ...]:
        return (
            self.modeled_RMC_names,
            self.modeled_PV_names,
            self.rhs_ode.name_controlled_PVs,
        )

    # ------ Physical-state RHS (continuous part of the diffrax_callbacks solve) ------
    #
    # Integrates the *physical* state
    # ``y = [RAW_RMCs | RAW_PVs | RAW_V | RAW_modeled_Inflows_cumulative |
    # RAW_modeled_Outflows_cumulative | RAW_latent]``. Save/loss state omits
    # only the latent suffix.
    # Bolus/sample events are applied as state jumps between
    # segments (``physical_solve.solve_physical_states``), not folded into the
    # vector field. Between events only continuous dynamics act
    # (biology, plus continuous feeds/dilution if any), so the integrated state stays
    # O(C) and the reverse-mode adjoint is well-conditioned. (Replaces the earlier
    # pseudobatch state, whose unbounded accumulator corrupted the gradient.)

    def physical_rhs(
        self,
        t: float | jax.Array,
        y_phys: jax.Array,
        *,
        control_time: float | jax.Array | None = None,
    ) -> jax.Array:
        """Return the derivative of the physical and latent state vector.

        Continuous part only — discrete boluses/samples are handled as jumps.

        `control_time`, if given, is the time used to evaluate the controls
        (controlled inflows/outflows and PVs) instead of `t`. The reaction module
        still sees `t`. `solve_physical_states` passes `t` clipped to the solve
        window: some implicit solvers (e.g. Kvaerno4/5) evaluate stages past
        the step end, so in the final step the RHS can be queried after t1.
        Control splines would extrapolate their last cubic there, and those
        values leak into the accepted state at t1 and its gradients. Clipping
        holds the controls (values and rates) at their t0/t1 values instead.
        """
        dtype = y_phys.dtype
        t_arr = jnp.asarray(t, dtype=dtype)
        control_t = t_arr if control_time is None else jnp.asarray(control_time, dtype)
        ev = self._evaluate_reaction(t_arr, y_phys, control_t)

        # RhsOde state c = [RMCs | PVs | V]; PVs pass through unclipped (they need
        # not be non-negative). RhsOde owns continuous feed transport and dilution.
        RAW_RMC_rhs = jnp.maximum(ev.RAW_RMCs, 0.0)
        RAW_RMCs_PVs_V = jnp.concatenate([RAW_RMC_rhs, ev.RAW_PVs, ev.RAW_V[None]])
        RAW_u = jnp.concatenate(
            [
                ev.RAW_controlled_Inflows_rates,
                ev.RAW_controlled_Outflows_rates,
                ev.RAW_controlled_PVs,
            ]
        )
        RAW_d_dt = self.rhs_ode(
            RAW_RMCs_PVs_V,
            ev.RAW_modeled_ReactionOde_rates,
            RAW_u,
            ev.RAW_modeled_Inflows_rates,
            ev.RAW_modeled_Outflows_rates,
            self.controls.min_V,
        )
        RAW_d_phys_dt = jnp.concatenate(
            [RAW_d_dt, ev.RAW_modeled_Inflows_rates, ev.RAW_modeled_Outflows_rates]
        )
        RAW_d_latent_dt = self.reaction_module.SCALE_latent.unscale_derivative(
            jnp.asarray(ev.outputs.SCL_latent_derivative, dtype=dtype)
        )
        return jnp.concatenate([RAW_d_phys_dt, RAW_d_latent_dt])

    def initial_physical_state_from_raw(
        self, t0: float | jax.Array, RAW_state: jax.Array
    ) -> jax.Array:
        """Append the module's RAW initial latent state to the physical state.

        ``RAW_state`` is the physical initial state *before* any event at
        ``t0``; ``solve_physical_states`` applies a sample or bolus scheduled
        there afterwards. The module's ``initial_latent`` sees the solve's own
        ``t0``, controls evaluated at it, and an empty ``SCL_latent``.

        A stateless module (``n_latent == 0``) returns the physical block
        unchanged, without building any inputs.
        """
        module = self.reaction_module
        RAW_phys = RAW_state[: self._n_phys]
        if module.n_latent == 0:
            return RAW_phys
        dtype = RAW_phys.dtype
        t_arr = jnp.asarray(t0, dtype=dtype)
        inputs, _ = self._reaction_inputs(
            RAW_phys, t_arr, SCL_latent=jnp.zeros(0, dtype=dtype)
        )
        RAW_latent = jnp.asarray(module.initial_latent(t_arr, inputs), dtype=dtype)
        if RAW_latent.shape != (module.n_latent,):
            raise ValueError(
                f"initial_latent returned shape {tuple(RAW_latent.shape)}, "
                f"expected {(module.n_latent,)}"
            )
        return jnp.concatenate([RAW_phys, RAW_latent])

    def physical_save_outputs(
        self, t: float | jax.Array, y_phys: jax.Array
    ) -> SaveOutputs:
        """``SaveOutputs`` computed from the physical state (for loss/exports)."""
        module = self.reaction_module
        t_arr = jnp.asarray(t, dtype=y_phys.dtype)
        ev = self._evaluate_reaction(t_arr, y_phys, t_arr)
        auxiliary = _normalize_auxiliary_outputs(getattr(ev.outputs, "auxiliary", None))
        if module.n_latent > 0 and module.latent_observables:
            missing = [
                name
                for name in module.latent_observables
                if auxiliary is None or name not in auxiliary
            ]
            if missing:
                raise ValueError(
                    "Latent observables must be emitted via "
                    "ReactionOutputs.auxiliary during the solve; missing: "
                    f"{missing}"
                )
        return SaveOutputs(
            SCL_states=module.scale_state(ev.RAW_phys),
            RAW_V_export=ev.RAW_V,
            RAW_V=ev.RAW_V,
            RAW_modeled_ReactionOde_rates=ev.RAW_modeled_ReactionOde_rates,
            RAW_modeled_Inflows_rates=ev.RAW_modeled_Inflows_rates,
            RAW_modeled_Outflows_rates=ev.RAW_modeled_Outflows_rates,
            auxiliary=auxiliary,
        )

    def _evaluate_reaction(
        self, t_arr: jax.Array, y_phys: jax.Array, control_t: jax.Array
    ) -> _ReactionEvaluation:
        """Call the reaction module at one RAW state and unscale its rates.

        Builds the inputs with :meth:`_reaction_inputs`, calls the module with
        ``t_arr``, validates its output shapes and unscales its rates, so
        ``physical_rhs`` and ``physical_save_outputs`` cannot drift apart.
        """
        module = self.reaction_module
        dtype = y_phys.dtype
        inputs, slices = self._reaction_inputs(
            y_phys,
            control_t,
            SCL_latent=module.scale_latent(y_phys[self._n_phys :]),
        )
        outputs = _validate_reaction_output_shapes(
            module, with_static_indexing(module)(t_arr, inputs)
        )
        return _ReactionEvaluation(
            **slices._asdict(),
            RAW_modeled_ReactionOde_rates=module.unscale_modeled_ReactionOde_rates(
                jnp.asarray(outputs.SCL_modeled_ReactionOde_rates, dtype=dtype)
            ),
            RAW_modeled_Inflows_rates=module.unscale_modeled_Inflows_rates(
                jnp.asarray(outputs.SCL_modeled_Inflows_rates, dtype=dtype)
            ),
            RAW_modeled_Outflows_rates=module.unscale_modeled_Outflows_rates(
                jnp.asarray(outputs.SCL_modeled_Outflows_rates, dtype=dtype)
            ),
            outputs=outputs,
        )

    def _reaction_inputs(
        self, y_phys: jax.Array, control_t: jax.Array, *, SCL_latent: jax.Array
    ) -> tuple[ReactionInputs, _PhysicalSlices]:
        """Assemble the ``ReactionInputs`` for one RAW state.

        Single place that slices ``y_phys``, evaluates the controls at
        ``control_t`` and scales every axis, shared by ``_evaluate_reaction``
        and the latent initialization in
        :meth:`initial_physical_state_from_raw` (which passes an empty
        ``SCL_latent``: there is no latent state yet). The module sees the
        unclipped RMCs. ``y_phys`` may be the physical block alone; only its
        leading physical entries are read.
        """
        module = self.reaction_module
        n_RMCs = len(self.modeled_RMC_names)
        n_PVs = len(self.modeled_PV_names)
        n_Inflows = len(self.modeled_Inflow_names)
        n_phys = self._n_phys

        RAW_phys = y_phys[:n_phys]
        RAW_RMCs = RAW_phys[:n_RMCs]
        RAW_PVs = RAW_phys[n_RMCs : n_RMCs + n_PVs]
        RAW_V = RAW_phys[n_RMCs + n_PVs]
        cumulative_start = n_RMCs + n_PVs + 1
        RAW_modeled_Inflows_cumulative = RAW_phys[
            cumulative_start : cumulative_start + n_Inflows
        ]
        RAW_modeled_Outflows_cumulative = RAW_phys[
            cumulative_start + n_Inflows : n_phys
        ]

        control_values, control_rates = self.controls.evaluate(control_t, y_phys)
        n_in = self.n_controlled_Inflows
        n_flow = n_in + self.n_controlled_Outflows
        RAW_controlled_Inflows_cumulative = control_values[:n_in]
        RAW_controlled_Inflows_rates = control_rates[:n_in]
        RAW_controlled_Outflows_cumulative = control_values[n_in:n_flow]
        RAW_controlled_Outflows_rates = control_rates[n_in:n_flow]
        RAW_controlled_PVs = control_values[n_flow:]

        inputs = ReactionInputs(
            _names=self._input_names,
            _raw=(RAW_RMCs, RAW_PVs, RAW_controlled_PVs),
            SCL_modeled_RMCs=module.scale_modeled_RMCs(RAW_RMCs),
            SCL_modeled_PVs=module.scale_modeled_PVs(RAW_PVs),
            SCL_modeled_V=module.scale_modeled_V(RAW_V),
            SCL_modeled_Inflows_cumulative=module.scale_modeled_Inflows_cumulative(
                RAW_modeled_Inflows_cumulative
            ),
            SCL_modeled_Outflows_cumulative=module.scale_modeled_Outflows_cumulative(
                RAW_modeled_Outflows_cumulative
            ),
            SCL_controlled_Inflows_cumulative=module.scale_controlled_Inflows_cumulative(
                RAW_controlled_Inflows_cumulative
            ),
            SCL_controlled_Inflows_rates=module.scale_controlled_Inflows_rates(
                RAW_controlled_Inflows_rates
            ),
            SCL_controlled_Inflows_Cin=module.scale_controlled_Inflows_Cin(
                self.rhs_ode.Cin_controlled_Inflows
            ),
            SCL_controlled_Outflows_cumulative=(
                module.scale_controlled_Outflows_cumulative(
                    RAW_controlled_Outflows_cumulative
                )
            ),
            SCL_controlled_Outflows_rates=module.scale_controlled_Outflows_rates(
                RAW_controlled_Outflows_rates
            ),
            SCL_controlled_PVs=module.scale_controlled_PVs(RAW_controlled_PVs),
            SCL_modeled_Inflows_Cin=module.scale_modeled_Inflows_Cin(
                self.rhs_ode.Cin_modeled_Inflows
            ),
            RAW_controlled_Outflows_retention=(
                self.rhs_ode.retention_controlled_Outflows
            ),
            RAW_modeled_Outflows_retention=self.rhs_ode.retention_modeled_Outflows,
            SCL_latent=SCL_latent,
        )
        return inputs, _PhysicalSlices(
            RAW_phys=RAW_phys,
            RAW_RMCs=RAW_RMCs,
            RAW_PVs=RAW_PVs,
            RAW_V=RAW_V,
            RAW_controlled_Inflows_rates=RAW_controlled_Inflows_rates,
            RAW_controlled_Outflows_rates=RAW_controlled_Outflows_rates,
            RAW_controlled_PVs=RAW_controlled_PVs,
        )


def validate_rhs_ode_compatibility(
    reference_name: str,
    reference_rhs_ode: RhsOde,
    candidate_name: str,
    candidate_rhs_ode: RhsOde,
) -> None:
    """Validate that two RhsOde instances have compatible runtime axes.

    Args:
        reference_name: Label for ``reference_rhs_ode`` in any error message.
        reference_rhs_ode: The RhsOde every name-field axis is compared against.
        candidate_name: Label for ``candidate_rhs_ode`` in any error message.
        candidate_rhs_ode: The RhsOde being checked for compatibility.

    Raises:
        ValueError: If the two RhsOdes' name-tuple fields differ, or their Cin
            or retention array shapes differ.
    """
    name_fields = (
        "name_modeled_RMCs",
        "name_modeled_PVs",
        "name_modeled_Inflows",
        "name_modeled_Outflows",
        "name_controlled_PVs",
        "name_controlled_Inflows",
        "name_controlled_Outflows",
        "name_modeled_rates",
        "name_modeled_algebraic",
    )
    for field_name in name_fields:
        reference_value = getattr(reference_rhs_ode, field_name)
        candidate_value = getattr(candidate_rhs_ode, field_name)
        if reference_value != candidate_value:
            raise ValueError(
                f"RhsOde {field_name} differ between {reference_name!r} and "
                f"{candidate_name!r}: {reference_value} vs {candidate_value}"
            )
    for field_name in (
        "Cin_controlled_Inflows",
        "Cin_modeled_Inflows",
        "retention_controlled_Outflows",
        "retention_modeled_Outflows",
    ):
        reference_shape = getattr(reference_rhs_ode, field_name).shape
        candidate_shape = getattr(candidate_rhs_ode, field_name).shape
        if reference_shape != candidate_shape:
            raise ValueError(
                f"RhsOde {field_name} shapes differ between {reference_name!r} and "
                f"{candidate_name!r}: {reference_shape} vs {candidate_shape}"
            )
