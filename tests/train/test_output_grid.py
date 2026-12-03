"""Tier-B output grid: values are read with ``SaveAt(ts=...)`` inside a segment.

Output times (measurements, and any dense/prediction grid spliced in by
``dense.build_union_time_grid``) are NOT segment boundaries — only bolus and sample
events are, because only they jump the state. These tests pin the guarantees that makes
possible, and the per-segment output WINDOW that keeps it fast:

  1. the window changes no value — windowed and whole-grid readouts are bitwise equal;
  2. the window bound derived at prepare time really does cover every inter-event gap;
  3. an undersized window is a loud ``output_overflow``, never a silently dropped row;
  4. a healthy solve returns no non-finite output row;
  5. asking for a finer output grid does not change the answer at the measurement times
     (it used to: every extra point was another segment boundary);
  6. a process with zero bolus AND zero sample events solves (the tier-A preset array is
     then empty, which used to be a hard ``argmin`` error);
  7. an output time at a ``jump_ts`` that is also a segment end still gets its row, and
     a non-finite active row of a healthy solve raises instead of being masked.
"""

from __future__ import annotations

import math
from itertools import pairwise

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from stateful_helpers import build_stateful_wrapper, default_stateful_scale_kwargs

import hybrax.train.controls_store as controls_store_module
import hybrax.train.physical_solve as physical_solve_module
from hybrax.format.dataclasses import (
    BioProcess,
    BioProcessCollection,
    BioProcessMetadata,
    FeedMedium,
    FeedMediumComponent,
    Inflow,
    Outflow,
    ProcessVariable,
    ReactorMedium,
    ReactorMediumComponent,
    StaticVariable,
    TimeAxis,
    TimeSeries,
    Volume,
)
from hybrax.train.controls_store import ControlsStore, _output_window_bounds
from hybrax.train.dense import build_union_time_grid
from hybrax.train.diffrax_callbacks import (
    CallbackSet,
    ContinuousCallback,
    PresetTimeCallback,
    diffeqsolve_with_callbacks,
)
from hybrax.train.physical_solve import _output_window, solve_physical_states
from hybrax.train.training_data import TrainingDataStore

T_END = 240.0


def _process(
    name: str,
    *,
    n_sample: int = 0,
    n_bolus: int = 0,
    n_extra_meas: int = 0,
    sample_ts: np.ndarray | None = None,
    t_end: float = T_END,
    feed_kink: float | None = None,
):
    """Fed-batch process with a controllable number of sample/bolus events.

    ``sample_ts`` places the samples explicitly instead of spreading ``n_sample`` of
    them; every sample time is also a measurement time. ``feed_kink`` adds a
    controlled continuous feed whose rate jumps there, a real vector-field jump that
    becomes a ``jump_ts`` of the controls; ``inf`` adds the same feed without a jump.
    """
    if sample_ts is None:
        sample_ts = np.linspace(8.0, t_end - 8.0, n_sample) if n_sample else np.empty(0)
    n_sample = len(sample_ts)
    bolus_ts = (
        np.linspace(12.0, t_end - 12.0, n_bolus) + 0.37 if n_bolus else np.empty(0)
    )
    volume_changes = {}
    if n_sample:
        volume_changes["sampling"] = Outflow(
            name="sampling",
            unit="L",
            is_controlled=False,
            is_continuous=False,
            values=TimeSeries(
                times=jnp.asarray(sample_ts),
                values=jnp.asarray(-0.002 * np.ones(n_sample)),
            ),
        )
    if n_bolus:
        volume_changes["bolus"] = Inflow(
            name="bolus",
            unit="L",
            is_controlled=True,
            is_continuous=False,
            values=TimeSeries(
                times=jnp.asarray(bolus_ts),
                values=jnp.asarray(0.004 * np.ones(n_bolus)),
            ),
            feed_medium=FeedMedium(
                name="feed",
                density=1.0,
                density_unit="kg/L",
                components={
                    "biomass": FeedMediumComponent(
                        name="biomass",
                        unit="g/L",
                        concentration=StaticVariable(0.0),
                    )
                },
            ),
        )
    if feed_kink is not None:
        volume_changes["feed"] = _feed(feed_kink, t_end)
    extra = np.linspace(1.0, t_end - 1.0, n_extra_meas) if n_extra_meas else np.empty(0)
    meas_ts = np.unique(np.concatenate([[0.0], sample_ts, extra, [t_end]]))
    return BioProcess(
        metadata=BioProcessMetadata(name=name, process_type="fed_batch"),
        time_axis=TimeAxis(unit="h", start=0.0, end=t_end, time_reference="start"),
        volume=Volume(initial_volume=1.0, unit="L", volume_changes=volume_changes),
        reactor_medium=ReactorMedium(
            name="rm",
            density=1.0,
            density_unit="kg/L",
            components={
                "biomass": ReactorMediumComponent(
                    name="biomass",
                    unit="g/L",
                    concentration=TimeSeries(
                        times=jnp.asarray(meas_ts),
                        values=jnp.asarray(0.5 * np.exp(0.004 * meas_ts)),
                    ),
                )
            },
        ),
        process_variables={},
    ), jnp.asarray(meas_ts, dtype=jnp.float64)


def _feed(kink: float, t_end: float) -> Inflow:
    """Controlled feed of cumulative volume, rate 0.01 L/h up to ``kink`` and 1 L/h
    after it (``kink = inf``: no jump)."""
    if np.isinf(kink):
        values = TimeSeries(
            breaks=[0.0, t_end + 1.0],
            coeffs=[[0.0, 0.01, 0.0, 0.0]],
            segment_start_piece_idx=[0],
        )
    else:
        values = TimeSeries(
            breaks=[0.0, kink, t_end + 1.0],
            coeffs=[[0.0, 0.01, 0.0, 0.0], [0.01 * kink, 1.0, 0.0, 0.0]],
            segment_start_piece_idx=[0],
            kink_times=[kink],
        )
    return Inflow(
        name="feed",
        unit="L",
        is_controlled=True,
        is_continuous=True,
        values=values,
        feed_medium=FeedMedium(name="feed", density=1.0, density_unit="kg/L"),
    )


def _wrapper(process):
    from hybrax.train.defaults import DefaultStatefulReactionModule

    module = DefaultStatefulReactionModule(
        key=jax.random.key(0),
        n_latent=1,
        **default_stateful_scale_kwargs(
            n_controlled_inflows=int("feed" in process.volume.volume_changes)
        ),
    )
    return build_stateful_wrapper(process, module)


def _solve(wrapper, t_eval, n_linspace=0, *, n_measured=None, jump_ts=None):
    return solve_physical_states(
        wrapper,
        t_eval=t_eval,
        n_measured=t_eval.shape[0] if n_measured is None else n_measured,
        RAW_y0=jnp.asarray([0.5, 1.0], dtype=jnp.float64),
        max_steps=100_000,
        rtol=1e-8,
        atol=1e-10,
        jump_ts=None if jump_ts is None else jnp.asarray(jump_ts, dtype=jnp.float64),
        n_linspace=n_linspace,
    )[0]


# --------------------------------------------------------------------------------
# 1 + 3. The window changes no value, and an undersized one is loud.
# --------------------------------------------------------------------------------


def _windowed_readout(window, *, n_out=61):
    """Bare solver: identity affects at 3 events, one decaying state."""
    grid = jnp.linspace(0.0, 10.0, n_out, dtype=jnp.float64)
    return diffeqsolve_with_callbacks(
        diffrax.ODETerm(lambda t, y, args: -0.3 * y),
        diffrax.Tsit5(),
        t0=0.0,
        t1=10.0,
        dt0=1e-2,
        y0=jnp.ones(2, dtype=jnp.float64),
        callbacks=PresetTimeCallback(
            times=jnp.asarray([2.0, 4.0, 6.0], dtype=jnp.float64),
            affect_fn=lambda y, t, args, i: y * 0.5,
        ),
        max_events=4,
        output_times=grid,
        output_window=window,
        stepsize_controller=diffrax.PIDController(rtol=1e-10, atol=1e-12),
        max_steps=100_000,
    )


def _widest_gap_points(n_out=61):
    """True maximum number of grid points in any inter-event gap, by brute force."""
    grid = np.linspace(0.0, 10.0, n_out)
    boundaries = np.asarray([0.0, 2.0, 4.0, 6.0, 10.0])
    return max(
        int(((grid > lo) & (grid <= hi)).sum()) for lo, hi in pairwise(boundaries)
    )


def test_windowed_matches_unwindowed():
    """The strongest statement: the window is a pure work reduction. Whatever it is set
    to, as long as it is big enough, the readout is BITWISE the whole-grid readout."""
    reference = _windowed_readout(None)
    assert not bool(reference.output_overflow)
    needed = _widest_gap_points()
    for window in (needed, needed + 8, 61):
        sol = _windowed_readout(window)
        assert not bool(sol.output_overflow), f"window={window} should be sufficient"
        assert bool(jnp.array_equal(sol.output_states, reference.output_states)), (
            f"window={window} changed the readout"
        )


def test_output_overflow_fires_when_the_window_is_one_too_small():
    """An undersized window would silently leave the excess rows at ``inf``; the flag is
    what turns that into a hard error instead."""
    needed = _widest_gap_points()
    assert not bool(_windowed_readout(needed).output_overflow)
    sol = _windowed_readout(needed - 1)
    assert bool(sol.output_overflow), "an undersized window must be reported"
    assert bool(jnp.any(~jnp.isfinite(sol.output_states))), (
        "and the dropped rows are exactly what the flag is protecting against"
    )


def test_solve_raises_when_the_grid_violates_the_window_precondition():
    """``solve_physical_states`` promotes the flag to a raise, so an undersized window
    can never reach a prediction file.

    The window is sized from a RELATIVE inter-event gap fraction measured over the
    process's measurement window (``_output_window_bounds``). A caller that hand-rolls a
    strictly narrower ``t_eval`` shrinks the denominator, inflating the true fraction
    past the bound. No tight bound survives an arbitrary sub-window, so this is a
    documented precondition — and this test pins that violating it is LOUD rather
    than silently dropping output rows."""
    # 8 evenly spaced samples over [0, 240] -> widest gap is 1/7.5 of the horizon,
    # so the bound is sized for a small fraction. Solving over [0, 45] leaves one 32 h
    # gap spanning ~70% of that window, far past the bound.
    process, _ = _process("p", n_sample=8, n_bolus=0)
    wrapper = _wrapper(process)
    narrow = jnp.linspace(0.0, 45.0, 400, dtype=jnp.float64)
    with pytest.raises(Exception, match="output window too small"):
        jax.block_until_ready(_solve(wrapper, narrow, n_linspace=400))


# --------------------------------------------------------------------------------
# 2. The prepare-time bound really covers every gap.
# --------------------------------------------------------------------------------


def test_controls_store_builds_process_controls_once(monkeypatch):
    processes = {
        "a": _process("a", n_sample=2, n_bolus=1)[0],
        "b": _process("b", n_sample=3, n_bolus=2, n_extra_meas=4)[0],
    }
    collection = BioProcessCollection(processes=processes, metadata={})
    expected_bounds = _output_window_bounds(collection, list(processes))
    calls = {}

    def count(name):
        original = getattr(controls_store_module, name)

        def counted(*args, **kwargs):
            calls[name] = calls.get(name, 0) + 1
            return original(*args, **kwargs)

        monkeypatch.setattr(controls_store_module, name, counted)

    names = (
        "get_process_ordering",
        "collect_discrete_event_metadata",
        "build_linear_payload",
        "build_spline_payload",
        "solver_stops",
    )
    for name in names:
        count(name)
    store = ControlsStore.from_collection(collection)

    assert calls == dict.fromkeys(names, len(processes))
    assert (
        store.max_event_gap_fraction,
        store.max_measurements_per_event_gap,
    ) == expected_bounds


def test_training_selection_reuses_rhs_names_for_output_bounds(monkeypatch):
    processes = {
        "a": _process("a", n_sample=2, n_bolus=1)[0],
        "b": _process("b", n_sample=3, n_bolus=2, n_extra_meas=4)[0],
    }
    collection = BioProcessCollection(processes=processes, metadata={})
    store = TrainingDataStore.from_collection(
        collection, target_source="reactor_components"
    )
    selected_collection = BioProcessCollection(
        processes={"b": processes["b"]}, metadata={}
    )
    expected_bounds = _output_window_bounds(selected_collection, ["b"])
    build_calls = []
    original_ordering = controls_store_module.get_process_ordering

    def counted_ordering(process):
        build_calls.append(process.metadata.name)
        return original_ordering(process)

    monkeypatch.setattr(controls_store_module, "get_process_ordering", counted_ordering)

    standalone = store.controls_store.select_processes(("b",), selected_collection)
    assert build_calls == ["b"]
    assert (
        standalone.max_event_gap_fraction,
        standalone.max_measurements_per_event_gap,
    ) == expected_bounds

    build_calls.clear()
    selected = store.select_processes(("b",), selected_collection)
    assert build_calls == []
    assert (
        selected.controls_store.max_event_gap_fraction,
        selected.controls_store.max_measurements_per_event_gap,
    ) == expected_bounds


@pytest.mark.parametrize("n_sample", [0, 1, 2, 5, 25])
@pytest.mark.parametrize("n_bolus", [0, 3])
@pytest.mark.parametrize(
    "n_dense,n_prediction", [(0, 30), (0, 200), (30, 0), (30, 200)]
)
def test_output_window_bound_covers_every_gap(n_sample, n_bolus, n_dense, n_prediction):
    """Brute-force the true per-gap point count and check the derived window covers it.

    This is the property the whole windowing rests on: get it wrong and output rows are
    silently dropped. Heterogeneous measurement counts are included so the padded slots
    (parked at ``t1`` by ``clamp_padded_time_rows``) land in the final gap.
    """
    processes = {
        "a": _process("a", n_sample=n_sample, n_bolus=n_bolus)[0],
        "b": _process("b", n_sample=n_sample, n_bolus=n_bolus, n_extra_meas=7)[0],
    }
    collection = BioProcessCollection(processes=processes, metadata={})
    fraction, per_gap = _output_window_bounds(collection, list(processes))

    padded_width = 0
    layouts = []
    for name in processes:
        _, meas = _process(
            name,
            n_sample=n_sample,
            n_bolus=n_bolus,
            n_extra_meas=7 if name == "b" else 0,
        )
        layouts.append(np.asarray(meas))
        padded_width = max(padded_width, meas.shape[0])

    store = ControlsStore.from_collection(collection)
    collection_true_max = 0
    for name, meas in zip(processes, layouts, strict=True):
        controls = store.get_controls(name)
        t0, t1 = float(meas[0]), float(meas[-1])
        padded = np.concatenate([meas, np.full(padded_width - meas.size, t1)])
        blocks = [padded]
        if n_dense:
            blocks.append(np.linspace(t0, t1, n_dense))
        if n_prediction:
            blocks.append(np.linspace(t0, t1, n_prediction))
        grid = np.sort(np.concatenate(blocks))

        events = np.concatenate(
            [
                np.asarray(controls.sample_event_times)[
                    np.asarray(controls.sample_event_mask)
                ],
                np.asarray(controls.bolus_event_times)[
                    np.asarray(controls.bolus_event_mask)
                ],
            ]
        )
        events = np.unique(events[(events > t0) & (events <= t1)])
        boundaries = np.unique(np.concatenate([[t0], events, [t1]]))
        true_max = max(
            int(((grid > lo) & (grid <= hi)).sum()) for lo, hi in pairwise(boundaries)
        )
        collection_true_max = max(collection_true_max, true_max)
        window = _output_window(controls, n_dense + n_prediction)
        assert window >= true_max, (
            f"{name}: window {window} < true max points per gap {true_max} "
            f"(fraction={fraction}, per_gap={per_gap})"
        )
        assert window == math.ceil(fraction * (n_dense + n_prediction)) + per_gap + 2, (
            "window must be exactly the documented formula"
        )

    # ...and TIGHT. Some slack is unavoidable: ``f`` and ``G`` are collection-wide
    # maxima and need not be attained in the same gap, or even the same process. What
    # must never come back is gross looseness — counting online control signals as
    # measurements put G at 451 instead of 6, which pushed the window past the grid so
    # it clamped and did
    # nothing. Per-segment save cost scales with the window, so this is a real guard.
    assert window <= 2 * collection_true_max + 8, (
        f"window {window} is loose against the collection's true max "
        f"{collection_true_max}"
    )


def _with_process_variable(process, name, n_points, *, is_controlled):
    """Attach a process variable sampled at ``n_points`` over the horizon."""
    ts = np.linspace(0.0, T_END, n_points)
    process.process_variables[name] = ProcessVariable(
        name=name,
        unit="-",
        is_controlled=is_controlled,
        values=TimeSeries(times=jnp.asarray(ts), values=jnp.asarray(np.ones(n_points))),
    )
    return process


def test_controlled_process_variables_do_not_inflate_the_window():
    """A CONTROLLED process variable is a model input (pH, temperature, gas flow),
    logged online at thousands of points. It can never be a measurement target, so its
    timestamps must not enter the window bound.

    Counting them was a real bug: G came out at 288/317/451 instead of 1/15/6 on the
    shipped examples, so the window clamped to the whole grid and did nothing at all.
    """
    process, meas = _process("p", n_sample=4, n_bolus=0)
    dense_pv = _with_process_variable(process, "pH", 1441, is_controlled=True)
    collection = BioProcessCollection(processes={"p": dense_pv}, metadata={})
    controls = ControlsStore.from_collection(collection).get_controls("p")

    n_prediction = 200
    grid, *_ = build_union_time_grid(meas, meas.shape[0], n_prediction=n_prediction)
    window = _output_window(controls, n_prediction)
    assert window < grid.shape[0], (
        f"window {window} must stay well under the grid ({grid.shape[0]}); "
        "a controlled "
        "PV's 1441 online samples are not measurements"
    )
    # Same collection without the controlled PV must give the identical window.
    bare, _ = _process("p", n_sample=4, n_bolus=0)
    bare_controls = ControlsStore.from_collection(
        BioProcessCollection(processes={"p": bare}, metadata={})
    ).get_controls("p")
    assert window == _output_window(bare_controls, n_prediction), (
        "a controlled process variable must not change the window at all"
    )


def test_measured_process_variables_do_count_toward_the_window():
    """The mirror: an ``is_controlled=False`` process variable IS selectable as a target
    (``target_source='process_variables'`` / ``'combined'``), so its timestamps must be
    in the bound. Otherwise a combined-target run would overflow."""
    n_pv_points = 61
    process, _ = _process("p", n_sample=4, n_bolus=0)
    measured_pv = _with_process_variable(
        process, "product_ratio", n_pv_points, is_controlled=False
    )
    collection = BioProcessCollection(processes={"p": measured_pv}, metadata={})
    fraction, per_gap = _output_window_bounds(collection, ["p"])

    # The PV grid is far denser than the 6-point offline grid, so it must dominate G.
    boundaries = np.unique(
        np.concatenate([[0.0], np.linspace(8.0, T_END - 8.0, 4), [T_END]])
    )
    pv_ts = np.linspace(0.0, T_END, n_pv_points)
    true_per_gap = max(
        int(((pv_ts > lo) & (pv_ts <= hi)).sum()) for lo, hi in pairwise(boundaries)
    )
    assert per_gap >= true_per_gap, (
        f"a MEASURED process variable must be counted: per_gap={per_gap} < "
        f"{true_per_gap}"
    )
    assert fraction > 0.0


# --------------------------------------------------------------------------------
# 4 + 5 + 6. End-to-end guarantees through ``solve_physical_states``.
# --------------------------------------------------------------------------------


@pytest.mark.parametrize("n_sample,n_bolus", [(0, 0), (3, 0), (0, 3), (6, 4)])
def test_healthy_solve_has_no_nonfinite_output_row(n_sample, n_bolus):
    """The observable symptom of an undersized window or a mis-assigned output time is a
    row nothing ever wrote, which comes back ``inf``."""
    process, meas = _process("p", n_sample=n_sample, n_bolus=n_bolus)
    grid, *_ = build_union_time_grid(meas, meas.shape[0], n_prediction=200)
    states = _solve(_wrapper(process), grid.astype(jnp.float64), n_linspace=200)
    assert bool(jnp.all(jnp.isfinite(states))), "healthy solve must be all-finite"


def test_zero_event_process_solves():
    """Tier A leaves the preset array EMPTY when a process has no bolus and no sample
    slots (both padded widths are collection-wide maxima and legitimately 0). That used
    to be a hard ``jnp.argmin`` error inside ``_find_next_preset_time``."""
    process, meas = _process("p", n_sample=0, n_bolus=0, n_extra_meas=5)
    wrapper = _wrapper(process)
    assert int(wrapper.controls.sample_event_mask.shape[0]) == 0
    assert int(wrapper.controls.bolus_event_mask.shape[0]) == 0
    states = _solve(wrapper, meas)
    assert bool(jnp.all(jnp.isfinite(states)))


@pytest.mark.parametrize("n_sample,n_bolus", [(0, 0), (4, 3)])
def test_answer_is_independent_of_the_output_grid_size(n_sample, n_bolus):
    """THE point of the change. Extra output points are interpolation, not extra segment
    boundaries, so they must not move the values at the measurement times. Before, every
    output point was a boundary and a denser grid changed the discretisation."""
    process, meas = _process("p", n_sample=n_sample, n_bolus=n_bolus, n_extra_meas=4)
    wrapper = _wrapper(process)
    reference = _solve(wrapper, meas)

    for n_prediction in (30, 200, 400):
        grid, sample_idx, *_ = build_union_time_grid(
            meas, meas.shape[0], n_prediction=n_prediction
        )
        states = _solve(wrapper, grid.astype(jnp.float64), n_linspace=n_prediction)
        assert jnp.allclose(states[sample_idx], reference, rtol=1e-6, atol=1e-9), (
            f"n_prediction={n_prediction} moved the measurement-time values"
        )


# --------------------------------------------------------------------------------
# 7. Output rows at ``jump_ts`` segment ends, and the non-finite-row guard.
# --------------------------------------------------------------------------------

# The fill for skipped end slots works around diffrax issue #791 (fix in PR #800).
# These tests are its regression tests: once a released diffrax passes them without
# the fill, remove it.


@pytest.mark.parametrize(
    "sample_ts,t_end,jump_t",
    [
        pytest.param([1.0], 1.00001, 1.00001, id="terminal"),
        pytest.param([10.0, 10.00001], 20.0, 10.00001, id="interior"),
        pytest.param(
            [10.0, 10.00001], 20.0, np.nextafter(10.00001, 0.0), id="ulp-before-end"
        ),
    ],
)
def test_output_row_at_a_jump_at_a_segment_end_is_written(sample_ts, t_end, jump_t):
    """A short segment whose first step reaches for its end stops just before a
    ``jump_ts`` at (or one ULP before) that end; the jump then moves diffrax's clock
    to the end and it never saves the output time there. The row used to stay ``inf``
    and was then silently replaced by ``y0``. ``jump_ts`` changes nothing in this
    RHS, so the solve without it is the reference. The jump is also an output time,
    so the ULP case puts a measurement there too."""
    process, meas = _process("p", sample_ts=np.asarray(sample_ts), t_end=t_end)
    wrapper = _wrapper(process)
    grid = jnp.unique(jnp.concatenate([meas, jnp.asarray([jump_t])]))
    reference = _solve(wrapper, grid, n_linspace=grid.shape[0])
    states = _solve(wrapper, grid, n_linspace=grid.shape[0], jump_ts=[jump_t])
    assert jnp.allclose(states, reference, rtol=1e-6, atol=1e-9)


def test_output_rows_at_a_terminal_control_jump_are_written():
    """The same at a real vector-field jump: the feed rate jumps at ``t_end``, so the
    controls themselves put ``t_end`` into ``jump_ts``, and the union grid holds
    ``t_end`` twice. The rows at ``t_end`` must equal the solve of the same feed
    without the jump, which only differs after ``t_end``."""
    t_end = 1.00001
    process, meas = _process(
        "p", sample_ts=np.asarray([1.0]), t_end=t_end, feed_kink=t_end
    )
    wrapper = _wrapper(process)
    jump_ts = wrapper.controls.active_jump_ts
    assert jump_ts.tolist() == [t_end]
    grid, *_ = build_union_time_grid(meas, meas.shape[0], n_prediction=5)
    grid = grid.astype(jnp.float64)
    assert int(jnp.sum(grid == t_end)) == 2
    smooth, _ = _process(
        "p", sample_ts=np.asarray([1.0]), t_end=t_end, feed_kink=np.inf
    )
    reference = _solve(_wrapper(smooth), grid, n_linspace=5)
    states = _solve(wrapper, grid, n_linspace=5, jump_ts=jump_ts)
    assert jnp.allclose(states, reference, rtol=1e-6, atol=1e-9)


def _vmapped_solve(callbacks_for_root, output_times, jump_ts):
    """``diffeqsolve_with_callbacks`` with ``dy/dt = 1``, batched over two lanes whose
    continuous-callback roots are 2 (never fires) and 0.3 (fires)."""

    def solve(root):
        return diffeqsolve_with_callbacks(
            diffrax.ODETerm(lambda t, y, args: jnp.ones_like(y)),
            diffrax.Tsit5(),
            t0=0.0,
            t1=1.0,
            dt0=1.0,
            y0=jnp.zeros(1, dtype=jnp.float64),
            callbacks=callbacks_for_root(root),
            max_events=4,
            output_times=jnp.asarray(output_times, dtype=jnp.float64),
            stepsize_controller=diffrax.PIDController(
                rtol=1e-8, atol=1e-10, jump_ts=jnp.asarray(jump_ts, dtype=jnp.float64)
            ),
            max_steps=64,
        ).output_states[..., 0]

    return jax.vmap(solve)(jnp.asarray([2.0, 0.3], dtype=jnp.float64))


def _root_callback(root):
    return ContinuousCallback(
        condition_fn=lambda y, t, args: t - root,
        affect_fn=lambda y, t, args: y + 1000.0,
    )


def test_batched_lane_owns_and_fills_the_rows_at_its_end():
    """Under ``vmap``, the event in the other lane makes diffrax report the first
    lane's end one ULP early. The first lane still reached ``t1`` and must own (and
    fill) both rows there."""
    states = _vmapped_solve(_root_callback, [0.0, 0.4, 1.0, 1.0], [1.0])
    np.testing.assert_allclose(states[0], [0.0, 0.4, 1.0, 1.0], atol=1e-9)
    np.testing.assert_allclose(states[1], [0.0, 1000.4, 1001.0, 1001.0], atol=1e-6)


def test_batched_lane_keeps_the_pre_affect_row_at_a_preset():
    """The same early stop at a preset: the next segment must start at the preset,
    not one ULP before it. Otherwise it also owns the output time at the preset and
    overwrites its pre-affect row with the post-affect state."""

    def callbacks(root):
        return CallbackSet(
            PresetTimeCallback(
                times=jnp.asarray([0.5], dtype=jnp.float64),
                affect_fn=lambda y, t, args, i: y + 100.0,
            ),
            _root_callback(root),
        )

    states = _vmapped_solve(callbacks, [0.0, 0.5, 0.5, 1.0], [0.5])
    np.testing.assert_allclose(states[0], [0.0, 0.5, 0.5, 101.0], atol=1e-9)
    np.testing.assert_allclose(states[1], [0.0, 1000.5, 1000.5, 1101.0], atol=1e-6)


@pytest.mark.parametrize(
    "hole,jump_ts",
    [
        pytest.param(0.5, [1.0], id="away-from-the-end"),
        pytest.param(1.0, None, id="at-the-end-without-a-jump"),
    ],
)
def test_other_unwritten_slots_stay_inf(monkeypatch, hole, jump_ts):
    """The fill is only for the diffrax skip it works around. Any other owned slot
    diffrax leaves unwritten stays ``inf``, so ``solve_physical_states`` raises on
    it: one away from the segment end (the last step did jump), or one at the end
    when the last step made no jump."""
    original = diffrax.diffeqsolve

    def drop_save(*args, **kwargs):
        sol = original(*args, **kwargs)
        (ts, t_stop), (ys, y_stop) = sol.ts, sol.ys
        dropped = ts == hole
        ts = jnp.where(dropped, jnp.inf, ts)
        ys = jnp.where(dropped[:, None], jnp.inf, ys)
        return eqx.tree_at(lambda s: (s.ts, s.ys), sol, ((ts, t_stop), (ys, y_stop)))

    monkeypatch.setattr(diffrax, "diffeqsolve", drop_save)
    states = diffeqsolve_with_callbacks(
        diffrax.ODETerm(lambda t, y, args: -y),
        diffrax.Tsit5(),
        t0=0.0,
        t1=2.0,
        dt0=1e-2,
        y0=jnp.ones(1, dtype=jnp.float64),
        callbacks=PresetTimeCallback(
            times=jnp.asarray([1.0], dtype=jnp.float64),
            affect_fn=lambda y, t, args, i: y * 0.5,
        ),
        max_events=2,
        output_times=jnp.asarray([0.0, 0.5, 1.0, 2.0], dtype=jnp.float64),
        stepsize_controller=diffrax.PIDController(
            rtol=1e-8,
            atol=1e-10,
            jump_ts=None if jump_ts is None else jnp.asarray(jump_ts, jnp.float64),
        ),
        max_steps=10_000,
    ).output_states[:, 0]
    is_hole = np.asarray([0.0, 0.5, 1.0, 2.0]) == hole
    assert bool(jnp.all(jnp.isinf(states[is_hole])))
    assert bool(jnp.all(jnp.isfinite(states[~is_hole])))


def test_the_fill_never_overwrites_a_written_slot(monkeypatch):
    """The fill writes only slots diffrax left unwritten. Here the end slot of a
    short last segment would be skipped (a ``jump_ts`` at the end); the patched
    solve marks it as written with a sentinel value, which must survive."""
    original = diffrax.diffeqsolve
    t_end = 1.00001

    def write_end(*args, **kwargs):
        sol = original(*args, **kwargs)
        (ts, t_stop), (ys, y_stop) = sol.ts, sol.ys
        at_end = kwargs["saveat"].subs[0].ts == t_end
        ts = jnp.where(at_end, t_end, ts)
        ys = jnp.where(at_end[:, None], 123.0, ys)
        return eqx.tree_at(lambda s: (s.ts, s.ys), sol, ((ts, t_stop), (ys, y_stop)))

    monkeypatch.setattr(diffrax, "diffeqsolve", write_end)
    states = diffeqsolve_with_callbacks(
        diffrax.ODETerm(lambda t, y, args: -0.3 * y),
        diffrax.Tsit5(),
        t0=0.0,
        t1=t_end,
        dt0=1e-2,
        y0=jnp.ones(1, dtype=jnp.float64),
        callbacks=PresetTimeCallback(
            times=jnp.asarray([1.0], dtype=jnp.float64),
            affect_fn=lambda y, t, args, i: y * 0.5,
        ),
        max_events=2,
        output_times=jnp.asarray([0.0, 1.0, t_end], dtype=jnp.float64),
        stepsize_controller=diffrax.PIDController(
            rtol=1e-8, atol=1e-10, jump_ts=jnp.asarray([t_end], dtype=jnp.float64)
        ),
        max_steps=10_000,
    ).output_states[:, 0]
    assert float(states[-1]) == 123.0


def _inject_output_row(monkeypatch, row, *, fail_time=None):
    """Make the callbacks solve report output row ``row`` as unwritten (``inf``), and
    optionally a failure at ``fail_time``."""
    original = physical_solve_module.diffeqsolve_with_callbacks

    def injected(*args, **kwargs):
        sol = original(*args, **kwargs)
        sol = eqx.tree_at(
            lambda s: s.output_states, sol, sol.output_states.at[row].set(jnp.inf)
        )
        if fail_time is not None:
            sol = eqx.tree_at(
                lambda s: s.fail_time, sol, jnp.asarray(fail_time, sol.fail_time.dtype)
            )
        return sol

    monkeypatch.setattr(physical_solve_module, "diffeqsolve_with_callbacks", injected)


def test_nonfinite_active_row_of_a_healthy_solve_raises(monkeypatch):
    process, meas = _process("p", n_sample=3)
    _inject_output_row(monkeypatch, 2)
    with pytest.raises(Exception, match="non-finite output row"):
        jax.block_until_ready(_solve(_wrapper(process), meas))


def test_nonfinite_row_of_a_failed_solve_gets_the_fallback(monkeypatch):
    """A failed solve leaves unreached rows ``inf``, including one inside the
    ``fail_time`` boundary tolerance that the time mask still calls valid. That row is
    the solve's own failure, so it gets the finite ``y0`` placeholder, not an error."""
    process, meas = _process("p", n_sample=3)
    _inject_output_row(monkeypatch, 2, fail_time=meas[2])
    states = _solve(_wrapper(process), meas)
    assert bool(jnp.all(jnp.isfinite(states)))
    # No sample at t0, so the reported t0 row is ``y0`` itself.
    assert jnp.allclose(states[2], states[0], rtol=1e-12)


def test_nonfinite_padded_row_gets_the_placeholder(monkeypatch):
    """Padding is never a prediction, so it does not raise, but it must still be
    finite: the trainer evaluates every row and the default loss squares residuals
    before masking."""
    process, meas = _process("p", n_sample=3)
    padded = jnp.concatenate([meas, meas[-1:]])
    _inject_output_row(monkeypatch, meas.shape[0])
    states = _solve(_wrapper(process), padded, n_measured=meas.shape[0])
    assert bool(jnp.all(jnp.isfinite(states)))
