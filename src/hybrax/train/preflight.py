"""Check prescribed continuous-flow integration in training's scaled space."""

from __future__ import annotations

import math
from dataclasses import replace

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp

from .constants import (
    DEFAULT_FLOW_INTEGRAL_RELATIVE_TOLERANCE,
    DEFAULT_FLOW_INTEGRAL_VOLUME_FRACTION,
    INITIAL_STEP_FRACTION,
)
from .controls_store import BATCH_ROW_FIELDS, BatchControls
from .model_api import Scaler
from .trainer import clamp_padded_time_rows
from .training_data import TrainingDataStore


@eqx.filter_jit
def _gather_preflight_inputs(
    controls: BatchControls,
    index: jax.Array,
    measured_times: jax.Array,
    measured_lengths: jax.Array,
    initial_states: jax.Array,
    volume_index: int,
    jump_times: jax.Array | None,
):
    row_controls = replace(
        controls,
        **{name: getattr(controls, name)[index][None] for name in BATCH_ROW_FIELDS},
    )
    last_index = measured_lengths[index] - 1
    times = clamp_padded_time_rows(
        measured_times[index][None], measured_lengths[index][None]
    )[0]
    # Padded slots hold +inf, which the controller never steps to.
    jump_ts = None if jump_times is None else jump_times[index]
    return (
        row_controls,
        times,
        last_index,
        initial_states[index, volume_index],
        jump_ts,
        times[0],
        times[last_index],
    )


# It would be intuitive to also run this check during prepare, but prepared data
# can be reused with different solver settings and process selections. Run it here
# with the actual training controls and settings; passing during prepare would not
# establish that the eventual training run integrates the flows correctly.
@eqx.filter_jit
def _integrate_controls(
    controls,
    n_flows,
    times,
    last_index,
    initial_volume,
    jump_ts,
    *,
    volume_scaler: Scaler,
    controlled_pv_scaler: Scaler,
    max_steps,
    rtol,
    atol,
):
    """Integrate all controls in one solve, in the form the training RHS uses them.

    The first `n_flows` columns are cumulative flows; the RHS uses their rates, so
    their derivatives are integrated, scaled like the volume they feed (offset-free
    derivative scaling). The remaining process-variable columns enter the RHS as
    values, so their scaled values are integrated. Either way, a control that
    changes often forces shorter steps for all columns. In training, controls are
    inputs rather than states, so only those the reaction module or mechanistic
    equations use shape the steps; an unused, fast-changing process variable makes
    this solve finer than training's. Uses the training evaluators without biology
    or state-jump callbacks. Pass measurement times with the padded tail parked at
    the final measurement time. Returns raw flow integrals, expected increments,
    volume scale and solver result.
    """

    def rhs(t, y, args):
        rates = controls._eval_derivatives(0, t)[:n_flows]
        pv_values = controls._eval_values(0, t)[n_flows:]
        return jnp.concatenate(
            [
                volume_scaler.scale_derivative(rates),
                controlled_pv_scaler.scale_value(pv_values),
            ]
        )

    t0, t1 = times[0], times[last_index]
    values = controls._eval_values(0, times)
    cumulative = values[:, :n_flows]
    expected = cumulative[last_index] - cumulative[0]
    # Outflow cumulatives already carry a negative sign.
    net = jnp.sum(cumulative, axis=1)
    volume_scale = initial_volume + jnp.max(net - net[0])
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(rhs),
        diffrax.Tsit5(),
        t0=t0,
        t1=t1,
        dt0=(t1 - t0) * INITIAL_STEP_FRACTION,
        y0=jnp.zeros_like(values[0]),
        stepsize_controller=diffrax.PIDController(
            rtol=rtol, atol=atol, jump_ts=jump_ts
        ),
        max_steps=max_steps,
        saveat=diffrax.SaveAt(t1=True),
        throw=False,
    )
    integrals = volume_scaler.unscale_derivative(solution.ys[0, :n_flows])
    return integrals, expected, volume_scale, solution.result


def check_continuous_flow_integration(
    store: TrainingDataStore,
    process_names: tuple[str, ...],
    *,
    volume_scaler: Scaler,
    controlled_pv_scaler: Scaler,
    max_steps: int,
    rtol: float,
    atol: float,
    use_jump_ts: bool,
    flow_integral_relative_tolerance: float = DEFAULT_FLOW_INTEGRAL_RELATIVE_TOLERANCE,
    flow_integral_volume_fraction: float = DEFAULT_FLOW_INTEGRAL_VOLUME_FRACTION,
) -> None:
    """Reject prescribed continuous flows whose integral misses its increment.

    All controls of a process are integrated together in one Tsit5 solve over its
    training measurement span with the configured PID settings. Use the reaction
    module's volume and controlled process-variable scalers to run the solve in
    the same scaled space as training. Compare each flow integral in raw units
    against its known increment. The allowance is the larger of the relative
    tolerance times the increment's magnitude and an absolute floor, independent
    of solver tolerances.
    The floor applies even to zero increments. Multiply the volume fraction by
    the volume scale to get the floor. The volume scale adds the peak net
    controlled-flow change since the first measurement to the initial volume.
    It uses measurement times and ignores boluses, samples, modeled flows and
    peaks between measurements. Flows and initial volume must use consistent units.
    Process variables only shape the steps; their integrals are not checked. The
    solve stops at the process's `jump_ts` (the controls' jumps and kinks and
    `other_discrete_events`; see :func:`hybrax.format.mechanistic.solver_stops`)
    when `use_jump_ts` is set, and at no other control knots.

    A fully missed pulse at or below the floor can pass. For trace or concentrated
    feeds, lower `flow_integral_volume_fraction` and declare the pulse boundaries
    as `kink_times` of the cumulative feed, with `solver.jump_ts` enabled.

    Passing is a preflight diagnostic, not proof of full-model integration accuracy;
    the coupled model also adapts its steps to the state dynamics. Boluses,
    samples and modeled flows are not prescribed continuous flows.
    """
    controls_store = store.controls_store
    flow_names = (
        controls_store.name_controlled_Inflows + controls_store.name_controlled_Outflows
    )
    if not flow_names:
        return
    rhs = store.rhs_ode
    volume_index = len(rhs.name_modeled_RMCs) + len(rhs.name_modeled_PVs)
    process_indices = {name: i for i, name in enumerate(store.process_order)}
    all_controls = controls_store._gather_batch_rows(slice(None))
    include_jumps = use_jump_ts and controls_store.jump_ts.shape[1] > 0
    for process_name in process_names:
        index = process_indices[process_name]
        # A one-row batch avoids recompiling for per-process static names/metadata.
        controls, times, last_index, initial_volume, jump_ts, t0, t1 = (
            _gather_preflight_inputs(
                all_controls,
                jnp.asarray(index, dtype=jnp.int32),
                store.t_measured,
                store.n_measured,
                store.y0_measured,
                volume_index,
                controls_store.jump_ts if include_jumps else None,
            )
        )
        t0, t1 = jax.device_get((t0, t1))
        if t0 == t1:
            continue
        n_stops = int(controls_store.jump_ts_lengths[index]) if use_jump_ts else 0
        integrals, increments, volume_scale, result = _integrate_controls(
            controls,
            len(flow_names),
            times,
            last_index,
            initial_volume,
            jump_ts,
            volume_scaler=volume_scaler,
            controlled_pv_scaler=controlled_pv_scaler,
            max_steps=max_steps,
            rtol=rtol,
            atol=atol,
        )
        volume_scale = float(volume_scale)
        floor = flow_integral_volume_fraction * volume_scale
        # Flow columns come first, in `flow_names` order.
        for flow_index, flow_name in enumerate(flow_names):
            integrated = float(integrals[flow_index])
            expected = float(increments[flow_index])
            relative_allowance = flow_integral_relative_tolerance * abs(expected)
            tolerance = max(relative_allowance, floor)
            if result != diffrax.RESULTS.successful or not (
                math.isfinite(integrated)
                and math.isfinite(expected)
                and math.isfinite(floor)
                and abs(integrated - expected) <= tolerance
            ):
                status = (
                    "successful" if result == diffrax.RESULTS.successful else result
                )
                summary = (
                    "The solver failed. Check the solver result above; if it "
                    "exhausted its step budget, consider increasing solver.max_steps."
                    if result != diffrax.RESULTS.successful
                    else "The integrated flow disagrees with its cumulative increment "
                    "or contains nonfinite values. The solver may have missed short "
                    "feed intervals or abrupt rate changes. Declare them as kinks of "
                    "the cumulative flow (kink_times), with solver.jump_ts enabled, "
                    "or smooth "
                    "noisy cumulative data using a monotone spline that preserves the "
                    "intended feed total and timing."
                )
                raise ValueError(
                    f"Continuous-flow preflight failed for process {process_name!r}, "
                    f"flow {flow_name!r} over [{float(t0):g}, {float(t1):g}]: "
                    f"integrated={integrated:.9g}, expected={expected:.9g}, "
                    f"tolerance={tolerance:.9g}, "
                    f"relative_allowance={relative_allowance:.9g}, floor={floor:.9g}, "
                    f"V_scale={volume_scale:.9g}, solver_result={status}, "
                    f"process_jump_ts={n_stops}.\n\n"
                    "Training stopped because this flow could not be integrated "
                    f"reliably. {summary}\n\n"
                    "More details:\n"
                    "Before training, Hybrax integrates all runtime controls of the "
                    "process together and compares each prescribed continuous flow's "
                    "integral with the cumulative increment represented by that "
                    "runtime control over the interval above. The allowed absolute "
                    "error is the larger of the relative allowance and the floor. "
                    "The floor is train.flow_integral_volume_fraction times V_scale. "
                    "Failed solves and nonfinite values also reject.\n\n"
                    "For raw cumulative data, linear interpolation produces a "
                    "constant rate between consecutive timestamps. An adaptive "
                    "solver can step across short feed intervals or abrupt rate "
                    "changes and report success despite integrating the wrong total. "
                    "This does not necessarily mean the cumulative data is invalid. "
                    "Possible remedies:\n\n"
                    "1. Make the solver stop at the rate changes: enable "
                    "solver.jump_ts and give the times as kinks of the cumulative "
                    "flow (kink_times), whether it is fitted or stored as raw "
                    "samples. Include both ends of short feed "
                    "intervals. process_jump_ts above counts the process-level "
                    "stops passed to the controller, including any outside this "
                    "interval; hybrax.format.print_process_events(process) lists "
                    "them with their sources.\n\n"
                    "2. If jagged rates reflect measurement noise or scale "
                    "quantization, smooth the cumulative data or fit a monotone "
                    "spline consistent with the flow direction. Check the "
                    "derivative's sign and preserve the intended total and timing. "
                    "Smoothing alone does not guarantee short pulses are resolved; "
                    "explicit breakpoints may still be needed.\n\n"
                    "3. Try tighter solver.rtol and solver.atol. If integration "
                    "exhausted the step budget, increase solver.max_steps as "
                    "appropriate. Tighter tolerances alone may still miss a pulse "
                    "if no solver evaluations encounter it.\n\n"
                    "4. If the discrepancy is physically acceptable, adjust "
                    "train.flow_integral_relative_tolerance (default 1%) or "
                    "train.flow_integral_volume_fraction (default 1e-5). Lower "
                    "the volume fraction for trace or concentrated feeds and "
                    "supply pulse boundaries as described in remedy 1. These "
                    "settings change the acceptance threshold only; increasing "
                    "them does not improve integration. Do not use them to "
                    "conceal substantial missed flow.\n\n"
                    "The expected increment comes from the control used by "
                    "training. After changing or fitting that control, compare it "
                    "with the original cumulative measurements too: this check "
                    "cannot detect a fit that changes the intended total, and "
                    "passing does not certify coupled-model integration accuracy."
                )
