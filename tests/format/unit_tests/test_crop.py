"""Tests for `hybrax.format.crop_process`.

The fixture is a fed-batch run on `[0, 12]` h cropped to `[6, 9.5]`. Its
continuous feed steps from 0.05 to 0.1 L/h a few ULP after the window start,
its temperature jumps inside the window, and it has samples and boluses before,
at and after the window start, plus a sample and a bolus at the window end. A
modeled base inflow runs at a rate proportional to biomass.
"""

import itertools

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybrax.format import (
    BioProcess,
    BioProcessMetadata,
    FeedMedium,
    FeedMediumComponent,
    Inflow,
    OtherDiscreteEvent,
    Outflow,
    ProcessVariable,
    ReactionOde,
    ReactorMedium,
    ReactorMediumComponent,
    Simulation,
    SimulationEvent,
    StaticVariable,
    TimeAxis,
    TimeSeries,
    Volume,
    crop_process,
    validate_process,
)
from hybrax.format.mechanistic import (
    build_rhs_ode,
    extract_volume_events,
    get_control_splines,
    get_process_ordering,
    solver_stops,
)
from hybrax.format.splines import fit_smoothing_spline
from hybrax.format.time_series.spline_ops import rebase_to_breaks

T_END = 12.0
WINDOW = (6.0, 9.5)
# The feed rate steps a few ULP after the window start, so the crop must drop
# that break and continue with the piece after it.
FEED_STEP = 6.0 + 4 * np.spacing(6.0)
FEED_RATES = (0.05, 0.1)  # L/h on [4, FEED_STEP) and [FEED_STEP, 12]
BLEED_RATE = -0.02  # L/h continuous controlled outflow on [0, 12]
TEMPERATURE_JUMPS = (5.0, 7.5)
TEMPERATURES = (30.0, 32.0, 31.0)
SAMPLE_TIMES = (2.0, 6.0, 8.0, 9.5, 11.0)
SAMPLE_VOLUME = -0.02
BOLUS_TIMES = (3.0, 6.0, 9.5)
BOLUS_VOLUME = 0.05
OTHER_EVENT_TIMES = (1.0, 6.0, 9.5, 11.0)
INITIAL_VOLUME = 1.0
INITIAL_STATE = {"biomass": 0.5, "glucose": 10.0}
BASE_RATE_PER_BIOMASS = 0.01  # L/h per g/L biomass
GRID = np.linspace(0.0, T_END, 49)
TOTAL_VOLUME = (1.0, 1.2, 1.5)
SOLVER_RTOL = 1e-11
SOLVER_ATOL = 1e-12
SOLVER_MAX_STEPS = 100_000
MATCH_RTOL = 1e-8
MATCH_ATOL = 1e-10


def _feed_series() -> TimeSeries:
    rate_low, rate_high = FEED_RATES
    breaks = np.asarray([0.0, 4.0, FEED_STEP, T_END])
    coeffs = np.asarray(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, rate_low, 0.0, 0.0],
            [rate_low * (FEED_STEP - 4.0), rate_high, 0.0, 0.0],
        ]
    )
    series = TimeSeries(
        breaks=breaks,
        coeffs=coeffs,
        segment_start_piece_idx=[0],
        kink_times=[4.0, FEED_STEP],
    )
    return TimeSeries(
        times=GRID,
        values=np.asarray(series.evaluate_many(GRID)),
        breaks=breaks,
        coeffs=coeffs,
        segment_start_piece_idx=[0],
        kink_times=[4.0, FEED_STEP],
    )


def _bleed_series() -> TimeSeries:
    breaks = np.asarray([0.0, T_END])
    coeffs = np.asarray([[0.0, BLEED_RATE, 0.0, 0.0]])
    return TimeSeries(
        times=GRID,
        values=BLEED_RATE * GRID,
        breaks=breaks,
        coeffs=coeffs,
        segment_start_piece_idx=[0],
    )


def _temperature_series() -> TimeSeries:
    breaks = np.asarray([0.0, *TEMPERATURE_JUMPS, T_END])
    coeffs = np.zeros((3, 4))
    coeffs[:, 0] = TEMPERATURES
    values = np.select(
        [GRID < TEMPERATURE_JUMPS[0], GRID < TEMPERATURE_JUMPS[1]],
        TEMPERATURES[:2],
        TEMPERATURES[2],
    )
    return TimeSeries(
        times=GRID,
        values=values,
        breaks=breaks,
        coeffs=coeffs,
        segment_start_piece_idx=[0, 1, 2],
        jump_times=list(TEMPERATURE_JUMPS),
    )


def _process() -> BioProcess:
    """Build the fixture; its state and base-flow data are simulated."""
    process = BioProcess(
        metadata=BioProcessMetadata(name="fed", process_type="fed_batch"),
        time_axis=TimeAxis(unit="h", start=0.0, end=T_END, time_reference="start"),
        volume=Volume(
            initial_volume=INITIAL_VOLUME,
            unit="L",
            volume_changes={
                "feed": Inflow(
                    name="feed",
                    unit="L",
                    is_controlled=True,
                    is_continuous=True,
                    values=_feed_series(),
                    feed_medium=FeedMedium(
                        name="feed",
                        components={
                            "glucose": FeedMediumComponent(
                                "glucose", "g/L", StaticVariable(200.0)
                            )
                        },
                    ),
                ),
                "bolus": Inflow(
                    name="bolus",
                    unit="L",
                    is_controlled=True,
                    is_continuous=False,
                    values=TimeSeries(
                        times=BOLUS_TIMES,
                        values=[BOLUS_VOLUME] * len(BOLUS_TIMES),
                    ),
                    feed_medium=FeedMedium(
                        name="bolus",
                        components={
                            "glucose": FeedMediumComponent(
                                "glucose", "g/L", StaticVariable(100.0)
                            )
                        },
                    ),
                ),
                "base": Inflow(
                    name="base",
                    unit="L",
                    is_controlled=False,
                    is_continuous=True,
                    values=TimeSeries(times=GRID, values=np.zeros_like(GRID)),
                    feed_medium=FeedMedium(name="base"),
                ),
                "sampling": Outflow(
                    name="sampling",
                    unit="L",
                    is_controlled=True,
                    is_continuous=False,
                    values=TimeSeries(
                        times=SAMPLE_TIMES,
                        values=[SAMPLE_VOLUME] * len(SAMPLE_TIMES),
                    ),
                ),
                "bleed": Outflow(
                    name="bleed",
                    unit="L",
                    is_controlled=True,
                    is_continuous=True,
                    values=_bleed_series(),
                ),
            },
            total_volume=TimeSeries(times=[0.0, 5.0, T_END], values=list(TOTAL_VOLUME)),
        ),
        reactor_medium=ReactorMedium(
            name="broth",
            components={
                name: ReactorMediumComponent(
                    name,
                    "g/L",
                    TimeSeries(times=GRID, values=np.full_like(GRID, value)),
                )
                for name, value in INITIAL_STATE.items()
            },
        ),
        process_variables={
            "temperature": ProcessVariable(
                name="temperature",
                unit="degC",
                is_controlled=True,
                values=_temperature_series(),
            ),
            "stirrer": ProcessVariable(
                name="stirrer",
                unit="rpm",
                is_controlled=True,
                values=StaticVariable(400.0),
            ),
        },
        other_discrete_events=[OtherDiscreteEvent(t) for t in OTHER_EVENT_TIMES],
        reaction_ode=ReactionOde(
            algebraic={
                "mu": "0.3 * glucose / (0.5 + glucose) "
                "* (1 + 0.05 * (temperature - 30))"
            },
            derivatives={"biomass": "mu * biomass", "glucose": "-2 * mu * biomass"},
        ),
    )
    _, states = _simulate(process, list(INITIAL_STATE.values()), GRID)
    for index, name in enumerate(INITIAL_STATE):
        process.reactor_medium.components[name].concentration = TimeSeries(
            times=GRID, values=states[:, index]
        )
    process.volume.volume_changes["base"].values = TimeSeries(
        times=GRID, values=states[:, -1]
    )
    return process


def _simulate(
    process: BioProcess, initial_states: list[float], eval_times: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Solve `process` mechanistically from its own start and initial volume.

    The state is `[biomass, glucose, V, cumulative base]`, with the base flow
    `BASE_RATE_PER_BIOMASS * biomass`. Discrete volume changes are applied
    with `Simulation.apply_events`, and each requested time records the state
    before the events there. Returns the requested times and states.
    """
    ordering = get_process_ordering(process)
    rhs_ode = build_rhs_ode(process, ordering)
    controls = get_control_splines(process, ordering)
    rmc_names = ordering.name_modeled_RMCs
    assert rmc_names == tuple(INITIAL_STATE)
    events: dict[float, list[SimulationEvent]] = {}
    for event in extract_volume_events(process, ordering):
        concentrations = {}
        if event["Cin"] is not None:
            concentrations = dict(zip(rmc_names, np.asarray(event["Cin"])))
        events.setdefault(event["t"], []).append(
            SimulationEvent(
                "fed", event["t"], event["kind"], event["dV"], None, concentrations
            )
        )

    def rhs(t, y, args):
        del args
        base_rate = BASE_RATE_PER_BIOMASS * y[0]
        dc = rhs_ode(y[:-1], jnp.zeros(0), controls(t), base_rate[None], jnp.zeros(0))
        return jnp.concatenate([dc, base_rate[None]])

    @jax.jit
    def solve(y0, t0, t1):
        return diffrax.diffeqsolve(
            diffrax.ODETerm(rhs),
            diffrax.Tsit5(),
            t0=t0,
            t1=t1,
            dt0=None,
            y0=y0,
            saveat=diffrax.SaveAt(t1=True, dense=True),
            stepsize_controller=diffrax.PIDController(
                rtol=SOLVER_RTOL, atol=SOLVER_ATOL
            ),
            max_steps=SOLVER_MAX_STEPS,
        )

    start = float(process.time_axis.start)
    end = float(process.time_axis.end)
    eval_times = eval_times[(eval_times >= start) & (eval_times <= end)]
    boundaries = np.unique([start, end, *events, *solver_stops(process), *eval_times])
    boundaries = boundaries[(boundaries >= start) & (boundaries <= end)]
    y = np.asarray([*initial_states, process.volume.initial_volume, 0.0])
    recorded = {}
    for left, right in itertools.pairwise(boundaries):
        recorded[left] = y
        reactor = Simulation().apply_events(
            y[:-1],
            events.get(float(left), []),
            state_names=(*rmc_names, "volume"),
            reactor_state_names=rmc_names,
        )
        solution = solve(jnp.asarray([*reactor, y[-1]]), left, right)
        y = np.asarray(solution.ys[-1])
    recorded[boundaries[-1]] = y
    return eval_times, np.stack([recorded[t] for t in eval_times])


def _window_times() -> np.ndarray:
    start, end = WINDOW
    return np.unique([*GRID[(GRID >= start) & (GRID <= end)], 7.3, 8.0, 9.5])


def test_cropped_solve_matches_parent_on_window():
    """The cropped process, seeded with the parent's state at the window start,
    reproduces the parent's trajectory, volume and modeled flow on the window."""
    parent = _process()
    child = crop_process(parent, *WINDOW)
    times = _window_times()
    _, parent_states = _simulate(parent, list(INITIAL_STATE.values()), times)

    _, child_states = _simulate(child, list(parent_states[0, :2]), times)

    expected = parent_states.copy()
    expected[:, -1] -= parent_states[0, -1]
    np.testing.assert_allclose(child_states, expected, rtol=MATCH_RTOL, atol=MATCH_ATOL)
    base = child.volume.volume_changes["base"].values
    np.testing.assert_allclose(
        base.values,
        _simulate(child, list(parent_states[0, :2]), np.asarray(base.times))[1][:, -1],
        rtol=MATCH_RTOL,
        atol=MATCH_ATOL,
    )


def test_crop_keeps_forcing_on_window():
    parent = _process()
    child = crop_process(parent, *WINDOW)
    # Stay clear of the feed step, which is a few ULP after the window start.
    times = np.linspace(WINDOW[0] + 1e-3, WINDOW[1], 50)

    np.testing.assert_allclose(
        get_control_splines(child)(jnp.asarray(times)),
        get_control_splines(parent)(jnp.asarray(times)),
        rtol=1e-12,
        atol=1e-12,
    )
    feed = child.volume.volume_changes["feed"].values
    # The feed's first piece is the one after its rate step, at 0.1 L/h.
    assert float(feed.evaluate(WINDOW[0], side="right")) == 0.0
    assert float(feed.coeffs[0, 1]) == FEED_RATES[1]
    np.testing.assert_array_equal(feed.breaks, WINDOW)
    np.testing.assert_array_equal(feed.kink_times, [])
    temperature = child.process_variables["temperature"].values
    np.testing.assert_array_equal(temperature.breaks, [6.0, 7.5, 9.5])
    np.testing.assert_array_equal(temperature.segment_start_piece_idx, [0, 1])
    np.testing.assert_array_equal(temperature.jump_times, [7.5])
    assert child.process_variables["stirrer"].values == StaticVariable(400.0)
    # Constants are copied whole: a window of the run keeps the run's values.
    assert child.constants == {"stirrer": _process().process_variables["stirrer"]}


def test_crop_rebases_cumulative_flows_to_exact_zero():
    child = crop_process(_process(), *WINDOW)

    for name in ("feed", "base", "bleed"):
        series = child.volume.volume_changes[name].values
        assert series.times[0] == WINDOW[0]
        assert series.times[-1] == WINDOW[1]
        assert series.values[0] == 0.0
        if name == "bleed":
            assert np.all(np.asarray(series.values) <= 0.0)
        else:
            assert np.all(np.asarray(series.values) >= 0.0)
    feed = child.volume.volume_changes["feed"].values
    assert feed.coeffs[0, 0] == 0.0
    dense = np.linspace(*WINDOW, 200)
    assert np.all(np.asarray(feed.evaluate_many(dense)) >= 0.0)
    np.testing.assert_allclose(
        feed.evaluate(WINDOW[1]), FEED_RATES[1] * (WINDOW[1] - WINDOW[0]), rtol=1e-12
    )
    bleed = child.volume.volume_changes["bleed"].values
    assert bleed.coeffs[0, 0] == 0.0
    assert np.all(np.asarray(bleed.evaluate_many(dense)) <= 0.0)
    np.testing.assert_allclose(
        bleed.evaluate(WINDOW[1]), BLEED_RATE * (WINDOW[1] - WINDOW[0]), rtol=1e-12
    )


def test_crop_selects_events_and_pre_event_initial_volume():
    parent = _process()
    child = crop_process(parent, *WINDOW)
    base = parent.volume.volume_changes["base"].values
    base_before = float(np.interp(WINDOW[0], base.times, base.values))
    # By hand: feed ran at 0.05 L/h on [4, 6), bleed ran at BLEED_RATE on
    # [0, 6); before 6 there was one bolus (t=3) and one sample (t=2).
    expected = (
        INITIAL_VOLUME
        + 0.05 * 2.0
        + BLEED_RATE * WINDOW[0]
        + BOLUS_VOLUME
        + SAMPLE_VOLUME
        + base_before
    )

    assert child.volume.initial_volume == pytest.approx(expected, rel=1e-12)
    np.testing.assert_array_equal(
        child.volume.volume_changes["sampling"].values.times, [6.0, 8.0, 9.5]
    )
    np.testing.assert_array_equal(
        child.volume.volume_changes["bolus"].values.times, [6.0]
    )
    assert [event.time for event in child.other_discrete_events] == [6.0, 9.5]
    assert child.time_axis.start == WINDOW[0]
    assert child.time_axis.end == WINDOW[1]


def test_crop_copies_static_parts_and_drops_pseudobatch():
    parent = _process()
    parent.reactor_medium.components[
        "glucose"
    ].pseudobatch_concentration = StaticVariable(1.0)
    child = crop_process(parent, *WINDOW)

    total = child.volume.total_volume
    np.testing.assert_array_equal(total.times, [6.0, 9.5])
    np.testing.assert_allclose(
        total.values, np.interp([6.0, 9.5], [0.0, 5.0, T_END], TOTAL_VOLUME)
    )
    assert child.reactor_medium.components["glucose"].pseudobatch_concentration is None
    assert child.pseudobatch_transform is None
    assert child.reaction_ode == parent.reaction_ode
    assert child.metadata == parent.metadata
    assert child.metadata is not parent.metadata
    # The parent is not modified.
    assert parent.time_axis.end == T_END
    assert len(parent.volume.volume_changes["bolus"].values.times) == 3


def test_cropped_process_passes_strict_validation():
    ok, results = validate_process(crop_process(_process(), *WINDOW))

    assert ok, [message for passed, message in results if not passed]


def test_crop_a_few_ulp_before_a_jump_starts_after_it():
    """A window starting just before a jump continues the piece after it, so
    the cut does not extrapolate the piece before the jump."""
    start = 7.5 - 3 * np.spacing(7.5)
    child = crop_process(_process(), start, WINDOW[1])

    temperature = child.process_variables["temperature"].values
    np.testing.assert_array_equal(temperature.breaks, [start, WINDOW[1]])
    np.testing.assert_array_equal(temperature.coeffs[:, 0], [TEMPERATURES[2]])
    # The boundary sample at the start comes from the same side.
    assert temperature.times[0] == start
    assert temperature.values[0] == TEMPERATURES[2]
    ok, results = validate_process(child)
    assert ok, [message for passed, message in results if not passed]


@pytest.mark.parametrize(
    ("start", "end"),
    [(-1.0, 5.0), (5.0, 13.0), (5.0, 5.0), (6.0, 5.0)],
)
def test_crop_rejects_windows_outside_the_time_axis(start, end):
    with pytest.raises(ValueError, match="crop window"):
        crop_process(_process(), start, end)


def test_crop_clips_noisy_spline_feed_samples_and_bounded_endpoints():
    """Smoothed continuous feeds with noisy raw samples stay valid on rebase,
    and spline boundary samples respect declared bounds."""
    parent = _process()
    # Add small measurement noise below the smoothed feed spline just after t=6.
    feed = parent.volume.volume_changes["feed"].values
    noisy_values = np.array(feed.values, dtype=np.float64)
    idx_after_6 = int(np.searchsorted(feed.times, 6.25))
    noisy_values[idx_after_6] = float(feed.evaluate(6.1)) - 1e-3
    parent.volume.volume_changes["feed"].values = TimeSeries(
        times=feed.times,
        values=noisy_values,
        breaks=feed.breaks,
        coeffs=feed.coeffs,
        segment_start_piece_idx=feed.segment_start_piece_idx,
        kink_times=feed.kink_times,
    )
    # Same for the continuous outflow, with noise slightly above the spline.
    bleed = parent.volume.volume_changes["bleed"].values
    noisy_bleed = np.array(bleed.values, dtype=np.float64)
    noisy_bleed[idx_after_6] = float(bleed.evaluate(6.1)) + 1e-3
    parent.volume.volume_changes["bleed"].values = TimeSeries(
        times=bleed.times,
        values=noisy_bleed,
        breaks=bleed.breaks,
        coeffs=bleed.coeffs,
        segment_start_piece_idx=bleed.segment_start_piece_idx,
    )
    # Give glucose a spline that dips below its (0, None) bound at t=6.1.
    glucose = parent.reactor_medium.components["glucose"].concentration
    parent.reactor_medium.components["glucose"].concentration = TimeSeries(
        times=glucose.times,
        values=glucose.values,
        breaks=[0.0, T_END],
        coeffs=[[-0.5, 0.0, 0.0, 0.0]],
        segment_start_piece_idx=[0],
    )

    child = crop_process(parent, 6.1, WINDOW[1])

    rebased_feed = child.volume.volume_changes["feed"].values
    assert rebased_feed.values[0] == 0.0
    assert np.all(np.asarray(rebased_feed.values) >= 0.0)
    rebased_bleed = child.volume.volume_changes["bleed"].values
    assert rebased_bleed.values[0] == 0.0
    assert np.all(np.asarray(rebased_bleed.values) <= 0.0)
    assert child.reactor_medium.components["glucose"].concentration.values[0] == 0.0
    ok, results = validate_process(child)
    assert ok, [message for passed, message in results if not passed]


def test_crop_rejects_window_extending_past_control_support():
    parent = _process()
    parent.time_axis.end = T_END + 2.0

    with pytest.raises(ValueError, match="extends outside.*support"):
        crop_process(parent, 6.0, T_END + 1.0)


def test_crop_accepts_endpoints_within_timestamp_bounds_tolerance():
    parent = _process()
    parent.time_axis.end = 0.3
    for comp in parent.reactor_medium.components.values():
        comp.concentration = TimeSeries(times=np.arange(4) * 0.1, values=np.ones(4))
    parent.volume.volume_changes["base"].values = TimeSeries(
        times=np.arange(4) * 0.1, values=np.zeros(4)
    )
    parent.volume.total_volume = None

    child = crop_process(parent, 0.0, float(3 * 0.1))

    assert child.time_axis.start == 0.0
    assert child.time_axis.end == 0.3


def test_crop_synthesizes_pre_event_state_at_bolus_start():
    """A state missing a measurement at a bolus start gets the pre-bolus
    (left-limit) value so the retained bolus is applied once, not twice."""
    parent = _process()
    bolus_t = 6.0
    # Give glucose a jump at bolus_t (1.0 pre-bolus -> 4.0 post-bolus) and
    # remove its raw measurement at bolus_t so crop_process synthesizes it.
    pre_val, post_val = 1.0, 4.0
    times_without_bolus = GRID[GRID != bolus_t]
    values = np.where(times_without_bolus < bolus_t, pre_val, post_val)
    parent.reactor_medium.components["glucose"].concentration = TimeSeries(
        times=times_without_bolus,
        values=values,
        breaks=np.asarray([0.0, bolus_t, T_END]),
        coeffs=np.asarray([[pre_val, 0.0, 0.0, 0.0], [post_val, 0.0, 0.0, 0.0]]),
        segment_start_piece_idx=[0, 1],
        jump_times=[bolus_t],
    )

    child = crop_process(parent, bolus_t, WINDOW[1])

    glucose = child.reactor_medium.components["glucose"].concentration
    assert glucose.times[0] == bolus_t
    assert glucose.values[0] == pre_val
    ok, results = validate_process(child)
    assert ok, [message for passed, message in results if not passed]


def test_rebase_to_breaks_one_ulp_interval_does_not_shift_jump_early():
    """A 1-ULP piece [0.3, 0.1 + 0.2] keeps the pre-jump piece on the left."""
    t_left = 0.3
    t_right = 0.1 + 0.2
    assert t_right == np.nextafter(t_left, np.inf)
    src_breaks = np.asarray([0.0, t_right, 1.0])
    src_coeffs = np.asarray([[30.0, 0.0, 0.0, 0.0], [40.0, 0.0, 0.0, 0.0]])
    target_breaks = np.asarray([0.0, t_left, t_right, 1.0])

    rebased = rebase_to_breaks(src_breaks, src_coeffs, target_breaks)

    # Piece 1 spans [t_left, t_right) and must still have value 30, not 40.
    assert rebased[1, 0] == 30.0
    assert rebased[2, 0] == 40.0


def test_crop_modeled_flow_with_spline_matches_raw_target_interpolation():
    """Modeled continuous flow boundary values use raw linear interpolation,
    matching TrainingDataStore targets and volume accounting."""
    parent = _process()
    raw_t = np.asarray([0.0, 2.0, 4.0, T_END])
    raw_v = np.asarray([0.0, 0.1, 0.4, 2.0])
    # Quadratic spline 0.025 * t^2 disagrees with linear interp at t=1 (0.025 vs 0.05)
    # and t=3 (0.225 vs 0.25).
    parent.volume.volume_changes["base"].values = TimeSeries(
        times=raw_t,
        values=raw_v,
        breaks=np.asarray([0.0, T_END]),
        coeffs=np.asarray([[0.0, 0.0, 0.025, 0.0]]),
        segment_start_piece_idx=[0],
    )

    child = crop_process(parent, 1.0, 3.0)

    base = child.volume.volume_changes["base"].values
    np.testing.assert_allclose(base.times, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(base.values, [0.0, 0.05, 0.2], atol=1e-12)


def test_crop_allows_modeled_flow_shorter_than_window():
    """Only controlled flows must cover the crop window; modeled flows clamp."""
    parent = _process()
    parent.volume.volume_changes["base"].values = TimeSeries(
        times=np.asarray([0.0, 2.0, 4.0]), values=np.asarray([0.0, 0.1, 0.2])
    )

    child = crop_process(parent, 3.0, 8.0)

    base = child.volume.volume_changes["base"].values
    assert base.times[0] == 3.0
    assert base.times[-1] == 8.0
    assert base.values[0] == 0.0
    assert base.values[-1] == pytest.approx(0.05)


def test_crop_flat_stretch_of_monotone_feed_passes_break_validation():
    """Cropping inside a flat zero-rate stretch of a smoothing spline collapses
    roundoff cleanly instead of tripping break continuity checks."""
    parent = _process()
    t = np.linspace(0.0, T_END, 9)
    vals = 0.01 * (np.minimum(t, 3.0) + np.maximum(t - 9.0, 0.0))
    parent.volume.volume_changes["feed"].values = fit_smoothing_spline(
        TimeSeries(times=t, values=vals, kink_times=[3.0, 9.0]),
        s=0.0,
        monotone="increasing",
    )

    child = crop_process(parent, 3.75, 6.75)

    ok, results = validate_process(child)
    assert ok, [message for passed, message in results if not passed]
    feed = child.volume.volume_changes["feed"].values
    assert feed.evaluate(6.75) == 0.0


def test_crop_flat_spline_preserves_nonzero_modeled_flow_raw_targets():
    """Collapsing a flat spline plateau does not erase genuine raw target deltas."""
    parent = _process()
    parent.volume.volume_changes["base"].values = TimeSeries(
        times=np.asarray([0.0, 1.0, 2.0, 3.0, T_END]),
        values=np.asarray([0.0, 0.10, 0.11, 0.12, 0.20]),
        breaks=np.asarray([0.0, 1.0, 3.0, T_END]),
        coeffs=np.asarray(
            [
                [0.0, 0.10, 0.0, 0.0],
                [0.10, 0.0, 0.0, 0.0],
                [0.10, 0.10 / (T_END - 3.0), 0.0, 0.0],
            ]
        ),
        segment_start_piece_idx=[0],
        kink_times=[1.0, 3.0],
    )

    child = crop_process(parent, 1.0, 3.0)

    base = child.volume.volume_changes["base"].values
    np.testing.assert_allclose(base.values, [0.0, 0.01, 0.02], atol=1e-12)
    ok, results = validate_process(child)
    assert ok, [message for passed, message in results if not passed]


def test_crop_short_spline_backed_modeled_flow_holds_constant_past_support():
    """Extending a short spline-backed modeled flow past its breaks holds
    constant instead of extrapolating a curved piece into negative rates."""
    parent = _process()
    short_ts = TimeSeries(
        times=np.asarray([0.0, 1.0, 2.0]), values=np.asarray([0.0, 0.15, 0.20])
    )
    parent.volume.volume_changes["base"].values = fit_smoothing_spline(
        short_ts, degree=2, s=1e-6, monotone="increasing", pin_endpoints=True
    )

    child = crop_process(parent, 1.0, 3.0)

    base = child.volume.volume_changes["base"].values
    assert base.times[-1] == 3.0
    assert base.values[0] == 0.0
    assert base.values[-1] == pytest.approx(0.05)
    assert float(base.evaluate(3.0)) == pytest.approx(float(base.evaluate(2.0)))
    ok, results = validate_process(child)
    assert ok, [message for passed, message in results if not passed]


def test_crop_start_within_tolerance_of_axis_start_keeps_start_bolus():
    """A bolus at 0.3 with time_axis.start = 0.1 + 0.2 is snapped to the child's
    start so the solver actually applies it instead of skipping it."""
    parent = _process()
    axis_start = 0.1 + 0.2
    parent.time_axis.start = axis_start
    parent.volume.volume_changes["bolus"].values = TimeSeries(
        times=[0.3, 6.0], values=[0.2, 0.05]
    )
    parent.volume.volume_changes["sampling"].values = TimeSeries(
        times=[2.0, 6.0], values=[-0.02, -0.02]
    )

    child = crop_process(parent, 0.3, T_END)

    assert child.volume.initial_volume == pytest.approx(INITIAL_VOLUME)
    np.testing.assert_array_equal(
        child.volume.volume_changes["bolus"].values.times, [axis_start, 6.0]
    )
    # Solve through the start bolus and verify all states match a reference
    # process whose bolus sits at axis_start (not skipped).
    ref = crop_process(parent, axis_start, T_END)
    ref.volume.volume_changes["bolus"].values = TimeSeries(
        times=[axis_start, 6.0], values=[0.2, 0.05]
    )
    eval_t = np.asarray([axis_start, 1.0])
    _, ref_states = _simulate(ref, list(INITIAL_STATE.values()), eval_t)
    _, child_states = _simulate(child, list(INITIAL_STATE.values()), eval_t)
    np.testing.assert_allclose(
        child_states, ref_states, rtol=MATCH_RTOL, atol=MATCH_ATOL
    )
    assert child_states[-1, 2] > INITIAL_VOLUME + 0.15


def test_crop_drops_bolus_at_parent_axis_end():
    """Cropping to the parent's time_axis.end drops a bolus sitting at end."""
    parent = _process()
    parent.volume.volume_changes["bolus"].values = TimeSeries(
        times=[3.0, T_END], values=[0.05, 0.05]
    )

    child = crop_process(parent, 2.0, T_END)

    np.testing.assert_array_equal(
        child.volume.volume_changes["bolus"].values.times, [3.0]
    )


def test_crop_short_spline_modeled_flow_extending_left_passes_validation():
    """Extending a modeled flow spline leftward does not mark original break 0
    as both a segment start and a kink."""
    parent = _process()
    parent.volume.volume_changes["base"].values = TimeSeries(
        times=np.asarray([1.0, 3.0]),
        values=np.asarray([0.0, 0.2]),
        breaks=np.asarray([1.0, 3.0]),
        coeffs=np.asarray([[0.0, 0.1, 0.0, 0.0]]),
        segment_start_piece_idx=[0],
    )

    child = crop_process(parent, 0.5, 2.5)

    base = child.volume.volume_changes["base"].values
    np.testing.assert_array_equal(base.segment_start_piece_idx, [0])
    np.testing.assert_array_equal(base.kink_times, [1.0])
    ok, results = validate_process(child)
    assert ok, [message for passed, message in results if not passed]


def test_crop_controlled_flow_with_float32_start_break_clamps_without_extrapolation():
    """A controlled inflow whose first break sits within axis_tol inside start
    holds constant on the tiny gap instead of extrapolating a curved piece."""
    parent = _process()
    axis_start = 0.3
    b0 = float(np.float32(axis_start))  # 0.30000001192092896 > 0.3
    parent.time_axis.start = axis_start
    feed_t = np.linspace(b0, T_END, 25)
    parent.volume.volume_changes["feed"].values = TimeSeries(
        times=feed_t,
        values=(feed_t - b0) ** 2,
        breaks=np.asarray([b0, T_END]),
        coeffs=np.asarray([[0.0, 0.0, 1.0, 0.0]]),
        segment_start_piece_idx=[0],
    )
    parent.volume.volume_changes["sampling"].values = TimeSeries(
        times=[2.0, 6.0], values=[-0.02, -0.02]
    )
    parent.volume.volume_changes["bolus"].values = TimeSeries(
        times=[3.0, 6.0], values=[0.05, 0.05]
    )

    child = crop_process(parent, axis_start, 6.0)

    ok, results = validate_process(child)
    assert ok, [message for passed, message in results if not passed]
