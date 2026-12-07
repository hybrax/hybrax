"""``jump_ts`` wiring: solver stops derived from the controls.

``jump_ts`` are the vector-field discontinuity times wired to
``diffrax.PIDController(jump_ts=...)``: the declared ``jump_times`` and
``kink_times`` of the controls plus ``BioProcess.other_discrete_events``
(``hybrax.format.mechanistic.solver_stops``). They are NOT the bolus/sample
STATE-jump events (those are handled by the callbacks solve). Padded slots hold
``+inf``, which the controller never steps to. With no stops anywhere the whole path
resolves to empty / ``None`` so the solve is a plain ``PIDController(rtol, atol)``.
"""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np

from hybrax.format.dataclasses import (
    BioProcess,
    BioProcessCollection,
    BioProcessMetadata,
    FeedMedium,
    Inflow,
    OtherDiscreteEvent,
    Outflow,
    ProcessVariable,
    ReactorMedium,
    ReactorMediumComponent,
    StaticVariable,
    TimeAxis,
    TimeSeries,
    Volume,
    VolumeChange,
)
from hybrax.format.inspect import (
    _format_process_events,
    print_process_events,
    print_process_structure,
)
from hybrax.format.mechanistic import solver_stops
from hybrax.format.validate import validate_breaks
from hybrax.train.controls_store import ControlsStore
from hybrax.train.dense import (
    dense_point_mask_away_from_jumps,
    dense_triple_mask_away_from_jumps,
)


def _linear_spline(breaks, values, slopes, **kwargs) -> TimeSeries:
    """Piecewise-linear spline from each piece's start value and slope."""
    return TimeSeries(
        breaks=breaks,
        coeffs=[[value, slope, 0.0, 0.0] for value, slope in zip(values, slopes)],
        segment_start_piece_idx=kwargs.pop("segment_start_piece_idx", [0]),
        **kwargs,
    )


def _process(other_discrete_events: list[OtherDiscreteEvent]) -> BioProcess:
    """A process with every kind of trace that could, or must not, add stops.

    Controlled: an Inflow with kinks at 0.3, 0.6, 1.0 (the time axis end) and
    1.1 (outside it), an Outflow with a kink at 0.6, a pH spline with a jump at
    0.45 and a kink at 0.8, and a temperature stored as raw samples with a
    declared kink at 0.5. Not stops: a modeled (not controlled) feed with a kink
    at 0.65, a modeled DO spline with a kink at 0.7, and a discrete sample at 0.4
    whose series declares a jump there.
    """
    feed = _linear_spline(
        [0.0, 0.3, 0.6, 1.0, 1.1, 1.2],
        [0.0, 0.3, 0.9, 1.1, 1.15],
        [1.0, 2.0, 0.5, 0.5, 1.0],
        kink_times=[0.3, 0.6, 1.0, 1.1],
    )
    modeled_feed = _linear_spline(
        [0.0, 0.65, 1.0], [0.0, 0.065], [0.1, 0.2], kink_times=[0.65]
    )
    harvest = _linear_spline(
        [0.0, 0.6, 1.0], [0.0, -0.06], [-0.1, -0.2], kink_times=[0.6]
    )
    pH = _linear_spline(
        [0.0, 0.45, 0.8, 1.0],
        [7.0, 6.8, 6.8],
        [0.0, 0.0, 1.0],
        segment_start_piece_idx=[0, 1],
        jump_times=[0.45],
        kink_times=[0.8],
    )
    DO = _linear_spline([0.0, 0.7, 1.0], [50.0, 50.0], [0.0, -10.0], kink_times=[0.7])

    def pv(name, values, is_controlled=True):
        return ProcessVariable(
            name=name, unit="-", is_controlled=is_controlled, values=values
        )

    return BioProcess(
        metadata=BioProcessMetadata(name="p1", process_type="fed_batch"),
        time_axis=TimeAxis(unit="h", start=0.0, end=1.0, time_reference="start"),
        volume=Volume(
            initial_volume=1.0,
            unit="L",
            volume_changes={
                "feed": Inflow(
                    name="feed",
                    unit="L",
                    is_controlled=True,
                    is_continuous=True,
                    values=feed,
                    feed_medium=FeedMedium(
                        name="feed", density=1.0, density_unit="kg/L"
                    ),
                ),
                "harvest": Outflow(
                    name="harvest",
                    unit="L",
                    is_controlled=True,
                    is_continuous=True,
                    values=harvest,
                ),
                "sample": Outflow(
                    name="sample",
                    unit="L",
                    is_controlled=True,
                    is_continuous=False,
                    values=TimeSeries(times=[0.4], values=[-0.01], jump_times=[0.4]),
                ),
                "modeled_feed": Inflow(
                    name="modeled_feed",
                    unit="L",
                    is_controlled=False,
                    is_continuous=True,
                    values=modeled_feed,
                    feed_medium=FeedMedium(
                        name="modeled_feed", density=1.0, density_unit="kg/L"
                    ),
                ),
            },
        ),
        reactor_medium=ReactorMedium(
            name="rm",
            density=1.0,
            density_unit="kg/L",
            components={
                "biomass": ReactorMediumComponent(
                    name="biomass", unit="g/L", concentration=StaticVariable(0.1)
                )
            },
        ),
        process_variables={
            "pH": pv("pH", pH),
            "T": pv(
                "T",
                TimeSeries(
                    times=[0.0, 0.2, 0.5, 1.0],
                    values=[30.0, 31.0, 32.0, 30.0],
                    kink_times=[0.5],
                ),
            ),
            "DO": pv("DO", DO, is_controlled=False),
        },
        other_discrete_events=other_discrete_events,
    )


_EVENTS = [OtherDiscreteEvent(t) for t in (0.0, 0.15, 0.3)]


def test_solver_stops_unite_control_jumps_kinks_and_other_events():
    process = _process(_EVENTS)
    assert validate_breaks(process)[0]

    times = solver_stops(process)

    # Duplicates (0.3 from feed and the events, 0.6 from feed and harvest) merge.
    # The closed time axis keeps 0.0 and 1.0. Not included: the feed kink at 1.1
    # outside the time axis, T's samples, the modeled feed's kink at 0.65, the
    # modeled DO's kink at 0.7 and the discrete sample's jump at 0.4.
    assert times.dtype == np.float64
    np.testing.assert_array_equal(times, [0.0, 0.15, 0.3, 0.45, 0.5, 0.6, 0.8, 1.0])


def test_solver_stops_ignore_jump_times_of_continuous_flows():
    # Validation rejects them (the solve cannot step a continuous flow's value),
    # and inspecting such an invalid process must not show them as stops.
    process = _process(_EVENTS)
    harvest = process.volume.volume_changes["harvest"]
    process.volume.volume_changes["harvest"] = dataclasses.replace(
        harvest,
        values=TimeSeries(times=[0.0, 1.0], values=[0.0, -0.1], jump_times=[0.35]),
    )
    ok, message = validate_breaks(process)
    assert not ok and "continuous Outflow 'harvest' has jump_times" in message
    np.testing.assert_array_equal(
        solver_stops(process), [0.0, 0.15, 0.3, 0.45, 0.5, 0.6, 0.8, 1.0]
    )


def test_solver_stops_ignore_volume_changes_that_are_not_flows():
    # `get_process_ordering` makes no control of a base `VolumeChange`, so its
    # kinks must not become stops either.
    process = _process(_EVENTS)
    process.volume.volume_changes["other"] = VolumeChange(
        name="other",
        unit="L",
        is_controlled=True,
        is_continuous=True,
        values=_linear_spline(
            [0.0, 0.55, 1.0], [0.0, 0.055], [0.1, 0.2], kink_times=[0.55]
        ),
    )
    np.testing.assert_array_equal(
        solver_stops(process), [0.0, 0.15, 0.3, 0.45, 0.5, 0.6, 0.8, 1.0]
    )


def test_controls_store_pads_derived_jump_ts_across_processes():
    without_events = _process([])
    without_events.metadata.name = "p2"
    store = ControlsStore.from_collection(
        BioProcessCollection(
            metadata={}, processes={"p1": _process(_EVENTS), "p2": without_events}
        )
    )

    assert store.shape_metadata["max_jump_ts_length"] == 8
    np.testing.assert_array_equal(np.asarray(store.jump_ts_lengths), [8, 6])
    np.testing.assert_array_equal(
        np.asarray(store.get_controls("p1").active_jump_ts),
        [0.0, 0.15, 0.3, 0.45, 0.5, 0.6, 0.8, 1.0],
    )
    np.testing.assert_array_equal(
        np.asarray(store.get_controls("p2").active_jump_ts),
        [0.3, 0.45, 0.5, 0.6, 0.8, 1.0],
    )
    np.testing.assert_array_equal(
        np.asarray(store.jump_ts)[1], [0.3, 0.45, 0.5, 0.6, 0.8, 1.0, np.inf, np.inf]
    )


def test_process_without_stops_gets_no_finite_stop_and_keeps_dense_points():
    with_stop = _process_without_stops()
    with_stop.other_discrete_events = [OtherDiscreteEvent(0.5)]
    store = ControlsStore.from_collection(
        BioProcessCollection(
            metadata={}, processes={"p1": with_stop, "p2": _process_without_stops()}
        )
    )

    row = store.jump_ts[1]
    assert not np.any(np.isfinite(np.asarray(row)))
    # The loss's dense masks keep every point, including those near t=0.
    dense_t = jnp.linspace(0.0, 1.0, 11)
    assert bool(jnp.all(dense_point_mask_away_from_jumps(dense_t, row, 0.05)))
    assert bool(jnp.all(dense_triple_mask_away_from_jumps(dense_t, row, 0.05)))


def test_format_process_events_groups_by_source_and_kind():
    # Groups appear in the order of their earliest time; the discrete sample is
    # an event but not a solver stop.
    assert _format_process_events(_process(_EVENTS)).splitlines() == [
        "Discrete events: 11 (solver stops: 8)",
        "  other_discrete_events (other): 3 at t=[0.0, 0.15, 0.3]",
        "  feed (kink): 3 at t=[0.3, 0.6, 1.0]",
        "  sample (sample): 1 at t=[0.4]",
        "  pH (jump): 1 at t=[0.45]",
        "  T (kink): 1 at t=[0.5]",
        "  harvest (kink): 1 at t=[0.6]",
        "  pH (kink): 1 at t=[0.8]",
    ]


def test_format_process_events_without_events():
    assert _format_process_events(_process_without_stops()) == (
        "Discrete events: 0 (solver stops: 0)"
    )


def test_process_events_are_printed(capsys):
    process = _process(_EVENTS)
    text = _format_process_events(process)

    print_process_events(process)
    assert capsys.readouterr().out == text + "\n"

    print_process_structure(process, verbosity=3)
    assert text in capsys.readouterr().out


def _process_without_stops() -> BioProcess:
    return BioProcess(
        metadata=BioProcessMetadata(name="p1", process_type="fed_batch"),
        time_axis=TimeAxis(unit="h", start=0.0, end=1.0, time_reference="start"),
        volume=Volume(initial_volume=1.0, unit="L", volume_changes={}),
        reactor_medium=ReactorMedium(
            name="rm",
            density=1.0,
            density_unit="kg/L",
            components={
                "biomass": ReactorMediumComponent(
                    name="biomass", unit="g/L", concentration=StaticVariable(0.1)
                )
            },
        ),
        process_variables={
            "CF": ProcessVariable(
                name="CF",
                unit="g/L",
                is_controlled=True,
                values=TimeSeries(times=[0.0, 1.0], values=[1.0, 1.1]),
            )
        },
    )


def test_controls_store_empty_jump_ts_without_stops():
    store = ControlsStore.from_collection(
        BioProcessCollection(metadata={}, processes={"p1": _process_without_stops()})
    )
    assert store.shape_metadata["max_jump_ts_length"] == 0
    # width-0 jump_ts ⇒ the solver receives ``jump_ts=None`` (plain solve).
    assert store.jump_ts.shape[1] == 0
