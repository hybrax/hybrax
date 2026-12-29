"""Continuous-flow preflight against analytic increments and missed feed pulses."""

from __future__ import annotations

from dataclasses import replace

import diffrax
import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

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
    TimeAxis,
    TimeSeries,
    Volume,
)
from hybrax.train import harness, preflight
from hybrax.train.defaults import default_build_reaction_module
from hybrax.train.harness import TrainHarnessConfig, train_collection
from hybrax.train.model_api import AffineScaler, LinearScaler
from hybrax.train.training_data import TrainingDataStore

SETTINGS = {"max_steps": 2048, "rtol": 1e-6, "atol": 1e-8, "use_jump_ts": True}


def _flow(name, series, flow_type=Inflow):
    extra = {"feed_medium": FeedMedium(name="medium")} if flow_type is Inflow else {}
    return flow_type(
        name=name,
        unit="L",
        is_controlled=True,
        is_continuous=True,
        values=series,
        **extra,
    )


def _process(name, flows, *, measured=(0.0, 2.0), jumps=(), initial_volume=1.0):
    return BioProcess(
        metadata=BioProcessMetadata(name=name, process_type="fed_batch"),
        time_axis=TimeAxis(unit="h", start=0.0, end=2.0, time_reference="start"),
        volume=Volume(initial_volume=initial_volume, unit="L", volume_changes=flows),
        reactor_medium=ReactorMedium(
            name="medium",
            components={
                "biomass": ReactorMediumComponent(
                    name="biomass",
                    unit="g/L",
                    concentration=TimeSeries(
                        times=measured, values=np.ones(len(measured))
                    ),
                )
            },
        ),
        process_variables={},
        other_discrete_events=[OtherDiscreteEvent(t) for t in jumps],
    )


def _store(*processes):
    return TrainingDataStore.from_collection(
        BioProcessCollection(
            metadata={}, processes={p.metadata.name: p for p in processes}
        ),
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )


def _pulse(sign=1.0, *, amount=0.01):
    return TimeSeries(
        times=[0.0, 0.4, 0.402, 2.0],
        values=sign * np.asarray([0.0, 0.0, amount, amount]),
    )


def _check(store, process_names, **settings):
    scales = {
        "volume_scaler": LinearScaler(jnp.asarray(1.0)),
        "controlled_pv_scaler": LinearScaler(
            jnp.ones(len(store.controls_store.name_controlled_PVs))
        ),
    }
    preflight.check_continuous_flow_integration(
        store, process_names, **(scales | settings)
    )


def test_volume_scaling_matches_raw_solve_with_equivalent_atol():
    series = TimeSeries(times=[0.0, 0.55, 1.43, 2.0], values=[0.0, 0.1, 0.9, 1.0])
    store = _store(_process("variable", {"feed": _flow("feed", series)}))
    controls = store.controls_store.gather_batch(jnp.asarray([0]))

    def integrate(scale, offset, atol):
        integrated, expected, _, result = preflight._integrate_controls(
            controls,
            1,
            store.t_measured[0],
            store.n_measured[0] - 1,
            store.y0_measured[0, 1],
            None,
            volume_scaler=AffineScaler(jnp.asarray(scale), jnp.asarray(offset)),
            controlled_pv_scaler=LinearScaler(jnp.ones(0)),
            max_steps=2048,
            rtol=1e-6,
            atol=atol,
        )
        assert result == diffrax.RESULTS.successful
        np.testing.assert_allclose(expected, [1.0])
        return float(integrated[0])

    raw = integrate(1.0, 0.0, 0.03)
    scaled = integrate(128.0, 10.0, 0.03 / 128.0)
    tight_raw = integrate(1.0, 0.0, 0.03 / 128.0)
    assert tight_raw == pytest.approx(1.0, abs=5e-3)
    assert abs(raw - tight_raw) > 1e-3
    assert scaled == pytest.approx(raw, abs=1e-10)


@pytest.mark.parametrize("flow_type,sign", [(Inflow, 1.0), (Outflow, -1.0)])
def test_missed_pulse_is_rejected(flow_type, sign):
    store = _store(_process("pulse", {"flow": _flow("flow", _pulse(sign), flow_type)}))
    with pytest.raises(ValueError, match="process 'pulse'.*expected=.*0.01"):
        _check(store, ("pulse",), **SETTINGS)


def test_tiny_missed_pulse_passes_with_default_floor():
    store = _store(_process("pulse", {"feed": _flow("feed", _pulse(amount=5e-6))}))
    with pytest.raises(ValueError, match="flow 'feed'.*integrated=0"):
        _check(store, ("pulse",), **SETTINGS, flow_integral_volume_fraction=1e-12)
    _check(store, ("pulse",), **SETTINGS)


def test_floor_uses_each_process_initial_volume_and_peak_net_feed():
    # Net flow peaks at +1 at the interior measurement t=1 and is zero again at
    # the end, so neither V0 nor the endpoint volume gives the volume scale.
    flows = {
        "feed": _flow("feed", TimeSeries(times=[0.0, 1.0, 2.0], values=[0, 1, 1])),
        "bleed": _flow(
            "bleed", TimeSeries(times=[0.0, 1.0, 2.0], values=[0, 0, -1]), Outflow
        ),
        "pulse": _flow("pulse", _pulse(amount=1.5e-5)),
    }
    measured = (0.0, 1.0, 2.0)
    store = _store(
        _process("small", flows, measured=measured, initial_volume=0.25),
        _process("large", flows, measured=measured, initial_volume=1.0),
    )
    # A 15 µL miss exceeds the small process's 12.5 µL floor but fits the
    # large process's 20 µL floor. Initial volume alone gives at most 10 µL.
    _check(store, ("large",), **SETTINGS)
    with pytest.raises(ValueError, match="process 'small'.*flow 'pulse'.*integrated=0"):
        _check(store, ("small",), **SETTINGS)


def test_opposite_missed_pulses_cannot_cancel():
    store = _store(
        _process(
            "pulse",
            {
                "feed": _flow("feed", _pulse()),
                "bleed": _flow("bleed", _pulse(-1), Outflow),
            },
        )
    )
    with pytest.raises(ValueError, match="process 'pulse'.*expected=.*0.01"):
        _check(store, ("pulse",), **SETTINGS)


def test_explicit_jump_times_are_used_only_when_enabled():
    store = _store(
        _process("pulse", {"feed": _flow("feed", _pulse())}, jumps=(0.4, 0.402))
    )
    _check(store, ("pulse",), **SETTINGS)
    with pytest.raises(ValueError, match="flow 'feed'.*integrated=0"):
        _check(store, ("pulse",), **{**SETTINGS, "use_jump_ts": False})


def test_solver_uses_configured_tolerances(monkeypatch):
    store = _store(
        _process(
            "linear",
            {"feed": _flow("feed", TimeSeries(times=[0.0, 2.0], values=[0.0, 0.1]))},
        )
    )
    observed = []
    original = diffrax.PIDController

    def record_controller(*args, **kwargs):
        observed.append((kwargs["rtol"], kwargs["atol"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(diffrax, "PIDController", record_controller)
    monkeypatch.setattr(
        preflight,
        "_integrate_controls",
        eqx.filter_jit(preflight._integrate_controls.__wrapped__),
    )
    configured = [(2e-5, 3e-7), (4e-8, 5e-10)]
    for rtol, atol in configured:
        _check(store, ("linear",), **{**SETTINGS, "rtol": rtol, "atol": atol})
    assert observed == configured


def test_selected_process_uses_its_own_jump_row():
    first = _process("first", {"feed": _flow("feed", _pulse())})
    second = _process("second", {"feed": _flow("feed", _pulse())}, jumps=(0.4, 0.402))
    store = _store(first, second)
    _check(store, ("second",), **SETTINGS)
    with pytest.raises(ValueError, match="process 'first'.*integrated=0"):
        _check(store, ("first",), **SETTINGS)
    with pytest.raises(ValueError, match="process 'first'.*integrated=0"):
        _check(store, ("second", "first"), **SETTINGS)


def test_preflight_input_gather_reuses_compilation_for_selected_rows(monkeypatch):
    processes = [
        _process(
            name,
            {"feed": _flow("feed", TimeSeries(times=[0.0, 2.0], values=[0.0, amount]))},
        )
        for name, amount in (("first", 0.1), ("second", 0.2))
    ]
    store = _store(*processes)
    traces = []
    original = preflight._gather_preflight_inputs.__wrapped__

    def record_trace(*args, **kwargs):
        traces.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(
        preflight, "_gather_preflight_inputs", eqx.filter_jit(record_trace)
    )
    _check(store, ("second", "first", "second"), **SETTINGS)
    assert len(traces) == 1


def test_preflight_gathers_padded_inputs_from_selected_processes(monkeypatch):
    flows = {"feed": _flow("feed", TimeSeries(times=[0.0, 2.0], values=[0.0, 0.1]))}
    store = _store(
        _process("long", flows, measured=(0.0, 1.0, 2.0), jumps=(0.4, 0.8)),
        _process(
            "short",
            flows,
            measured=(0.5, 1.5),
            jumps=(0.6,),
            initial_volume=3.0,
        ),
    )
    observed = []

    def record(controls, n_flows, times, last_index, initial_volume, jump_ts, **kwargs):
        observed.append(
            (
                np.asarray(times),
                int(last_index),
                float(initial_volume),
                np.asarray(jump_ts),
            )
        )
        return jnp.zeros(1), jnp.zeros(1), initial_volume, diffrax.RESULTS.successful

    monkeypatch.setattr(preflight, "_integrate_controls", record)
    _check(store, ("short", "long"), **SETTINGS)

    np.testing.assert_array_equal(observed[0][0], [0.5, 1.5, 1.5])
    assert observed[0][1:3] == (1, 3.0)
    np.testing.assert_array_equal(observed[0][3], [0.6, np.inf])  # padded with +inf
    np.testing.assert_array_equal(observed[1][0], [0.0, 1.0, 2.0])
    assert observed[1][1:3] == (2, 1.0)
    np.testing.assert_array_equal(observed[1][3], [0.4, 0.8])


def test_different_jump_counts_reuse_solver_compilation(monkeypatch):
    processes = [
        _process(
            f"linear_{count}",
            {"feed": _flow("feed", TimeSeries(times=[0.0, 2.0], values=[0.0, 0.1]))},
            jumps=(0.4, 0.8, 1.2)[:count],
        )
        for count in range(4)
    ]
    store = _store(*processes)
    traces = []
    original = diffrax.diffeqsolve

    def record_trace(*args, **kwargs):
        traces.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(diffrax, "diffeqsolve", record_trace)
    # A fresh JIT wrapper makes the compilation counter independent of other tests.
    monkeypatch.setattr(
        preflight,
        "_integrate_controls",
        eqx.filter_jit(preflight._integrate_controls.__wrapped__),
    )
    _check(store, tuple(p.metadata.name for p in processes), **SETTINGS)
    assert len(traces) == 1


def test_smooth_spline_pulse_is_also_checked():
    # Cubic smoothstep: continuous feed rate, zero outside the narrow interval.
    width = 1 / 512
    amount = 1 / 64
    times = [0.0, 0.5, 0.5 + width, 2.0]
    series = TimeSeries(
        times=times,
        values=[0.0, 0.0, amount, amount],
        breaks=times,
        coeffs=[
            [0, 0, 0, 0],
            [0, 0, 3 * amount / width**2, -2 * amount / width**3],
            [amount, 0, 0, 0],
        ],
        segment_start_piece_idx=[0],
    )
    store = _store(_process("spline", {"feed": _flow("feed", series)}))
    with pytest.raises(ValueError, match="process 'spline'.*expected=0.015625"):
        _check(store, ("spline",), **SETTINGS)


def test_mixed_controls_offsets_subspan_and_padded_process(monkeypatch):
    # Inflow F=3+t^3; signed outflow O=-5-4t. Over [.5,1.5], increments are
    # +3.25 and -4. Net flow decreases on these measurement times, so V_scale
    # stays at V0. Evaluating the padded time 0 would create a false peak.
    inflow = TimeSeries(
        times=[0.0, 2.0],
        values=[3.0, 11.0],
        breaks=[0.0, 2.0],
        coeffs=[[3.0, 0.0, 0.0, 1.0]],
        segment_start_piece_idx=[0],
    )
    outflow = TimeSeries(times=[0.0, 2.0], values=[-5.0, -13.0])
    short = _process(
        "short",
        {"feed": _flow("feed", inflow), "bleed": _flow("bleed", outflow, Outflow)},
        measured=(0.5, 1.5),
    )
    long = _process(
        "long",
        {
            "feed": _flow("feed", inflow),
            "bleed": _flow(
                "bleed",
                TimeSeries(times=[0.0, 1.0, 2.0], values=[-5.0, -9.0, -13.0]),
                Outflow,
            ),
        },
        measured=(0.0, 1.0, 2.0),
    )
    for process in (short, long):
        process.process_variables["temperature"] = ProcessVariable(
            name="temperature",
            unit="C",
            is_controlled=True,
            values=TimeSeries(times=[0.0, 2.0], values=[30.0, 32.0]),
        )
    store = _store(short, long)
    observed = []
    original = preflight._integrate_controls

    def record(*args, **kwargs):
        integrated, expected, volume_scale, result = original(*args, **kwargs)
        observed.append((integrated, expected, volume_scale))
        return integrated, expected, volume_scale, result

    monkeypatch.setattr(preflight, "_integrate_controls", record)
    _check(store, ("short",), **SETTINGS)
    # One joint solve (temperature included); only the feed and bleed are returned.
    [(integrated, expected, volume_scale)] = observed
    np.testing.assert_allclose(integrated, [3.25, -4.0], atol=1e-10)
    np.testing.assert_allclose(expected, [3.25, -4.0], atol=1e-10)
    assert volume_scale == 1.0


def test_step_budget_failure_rejected_even_when_endpoint_matches():
    store = _store(
        _process(
            "zero",
            {"feed": _flow("feed", TimeSeries(times=[0.0, 2.0], values=[4.0, 4.0]))},
        )
    )
    with pytest.raises(
        ValueError, match="process 'zero'.*integrated=0, expected=0.*maximum"
    ):
        _check(store, ("zero",), **{**SETTINGS, "max_steps": 1})


def test_constant_cumulative_flow_passes():
    store = _store(
        _process(
            "zero",
            {"feed": _flow("feed", TimeSeries(times=[0.0, 2.0], values=[4.0, 4.0]))},
        )
    )
    _check(store, ("zero",), **SETTINGS)


@pytest.mark.parametrize("expected", [1.0, -1.0, 2**-30])
def test_relative_allowance_is_configurable_and_independent_of_solver(
    monkeypatch, expected
):
    store = _store(_process("flow", {"feed": _flow("feed", _pulse())}))
    monkeypatch.setattr(
        preflight,
        "_integrate_controls",
        lambda *args, **kwargs: (
            jnp.asarray([expected * 1.0005]),
            jnp.asarray([expected]),
            1.0,
            diffrax.RESULTS.successful,
        ),
    )
    # 0.05% error: inside default 1%, outside custom 0.01%.
    for solver_rtol, solver_atol in [(1e-2, 1.0), (1e-10, 1e-12)]:
        settings = {
            **SETTINGS,
            "rtol": solver_rtol,
            "atol": solver_atol,
            "flow_integral_volume_fraction": 1e-15,
        }
        _check(store, ("flow",), **settings)
        with pytest.raises(ValueError, match="Continuous-flow preflight failed"):
            _check(
                store,
                ("flow",),
                **settings,
                flow_integral_relative_tolerance=1e-4,
            )


@pytest.mark.parametrize("integrated", [5e-6, 2e-5])
def test_zero_expected_increment_uses_absolute_floor(monkeypatch, integrated):
    store = _store(_process("zero", {"feed": _flow("feed", _pulse())}))
    monkeypatch.setattr(
        preflight,
        "_integrate_controls",
        lambda *args, **kwargs: (
            jnp.asarray([integrated]),
            jnp.asarray([0.0]),
            1.0,
            diffrax.RESULTS.successful,
        ),
    )
    if integrated == 5e-6:
        _check(store, ("zero",), **SETTINGS)
    else:
        with pytest.raises(ValueError, match="floor=1e-05"):
            _check(store, ("zero",), **SETTINGS)


def test_only_selected_processes_are_checked():
    good = _process(
        "good", {"feed": _flow("feed", TimeSeries(times=[0.0, 2.0], values=[0.0, 0.1]))}
    )
    bad = _process("bad", {"feed": _flow("feed", _pulse())})
    store = _store(good, bad)
    _check(store, ("good",), **SETTINGS)
    with pytest.raises(ValueError, match="process 'bad'"):
        _check(store, ("bad",), **SETTINGS)


def test_single_measurement_has_no_flow_interval(monkeypatch):
    store = _store(
        _process("single", {"feed": _flow("feed", _pulse())}, measured=(1.0,))
    )

    def unexpected_solve(*args, **kwargs):
        raise AssertionError("A zero-span interval must not run the solver")

    monkeypatch.setattr(preflight, "_integrate_controls", unexpected_solve)
    _check(store, ("single",), **SETTINGS)


def test_training_gate_precedes_warmup_and_uses_configured_jump_flag(monkeypatch):
    process = _process("pulse", {"feed": _flow("feed", _pulse())}, jumps=(0.4, 0.402))
    process.process_variables["temperature"] = ProcessVariable(
        name="temperature",
        unit="C",
        is_controlled=True,
        values=TimeSeries(times=[0.0, 2.0], values=[30.0, 30.0]),
    )
    store = _store(process)
    module = default_build_reaction_module(
        target_names=["biomass"],
        process_names=["pulse"],
        seed=0,
        config=TrainHarnessConfig(),
        training_parent_collection=BioProcessCollection(
            metadata={}, processes={"pulse": process}
        ),
    )
    volume_scaler = AffineScaler(jnp.asarray(2.0), jnp.asarray(1.0))
    controlled_pv_scaler = AffineScaler(jnp.asarray([4.0]), jnp.asarray([30.0]))
    module = eqx.tree_at(
        lambda m: (m.SCALE_V_in_cumulative, m.SCALE_controlled_PVs),
        module,
        (volume_scaler, controlled_pv_scaler),
    )

    def check_scalers(*args, **kwargs):
        assert kwargs["volume_scaler"] is module.SCALE_V_in_cumulative
        assert kwargs["controlled_pv_scaler"] is module.SCALE_controlled_PVs
        preflight.check_continuous_flow_integration(*args, **kwargs)

    monkeypatch.setattr(harness, "check_continuous_flow_integration", check_scalers)

    def warmup_sentinel(*args, **kwargs):
        raise AssertionError("Reached training warmup")

    # The train step gathers its first batch while it is traced for warmup.
    monkeypatch.setattr(TrainingDataStore, "_gather_batch_rows", warmup_sentinel)
    config = TrainHarnessConfig(
        process_names=("pulse",),
        epochs=1,
        batch_size=1,
        solver_rtol=SETTINGS["rtol"],
        solver_atol=SETTINGS["atol"],
        solver_use_jump_ts=False,
    )
    with pytest.raises(ValueError, match="Continuous-flow preflight failed"):
        train_collection(store, reaction_module=module, config=config)
    with pytest.raises(ValueError, match="solver_result=.*maximum"):
        train_collection(
            store,
            reaction_module=module,
            config=replace(config, solver_use_jump_ts=True, solver_max_steps=1),
        )
    with pytest.raises(AssertionError, match="Reached training warmup"):
        train_collection(
            store,
            reaction_module=module,
            config=replace(config, solver_use_jump_ts=True),
        )
    monkeypatch.setattr(
        preflight,
        "_integrate_controls",
        lambda *args, **kwargs: (
            jnp.asarray([1.02]),
            jnp.asarray([1.0]),
            1.0,
            diffrax.RESULTS.successful,
        ),
    )
    with pytest.raises(ValueError, match="Continuous-flow preflight failed"):
        train_collection(store, reaction_module=module, config=config)
    with pytest.raises(AssertionError, match="Reached training warmup"):
        train_collection(
            store,
            reaction_module=module,
            config=replace(config, flow_integral_relative_tolerance=5e-2),
        )
    # A 2% miss of a unit increment fits a floor of 5% of a unit volume scale.
    with pytest.raises(AssertionError, match="Reached training warmup"):
        train_collection(
            store,
            reaction_module=module,
            config=replace(config, flow_integral_volume_fraction=5e-2),
        )
    for field in ("flow_integral_relative_tolerance", "flow_integral_volume_fraction"):
        for invalid in (0.0, -1.0, np.nan, np.inf):
            with pytest.raises(ValueError, match=field):
                train_collection(
                    store,
                    reaction_module=module,
                    config=replace(config, **{field: invalid}),
                )


@pytest.mark.parametrize(
    "integrated,expected,volume_scale",
    [
        (np.nan, 0.1, 1.0),
        (np.inf, 0.1, 1.0),
        (-np.inf, 0.1, 1.0),
        (0.1, np.nan, 1.0),
        (np.inf, np.inf, 1.0),
        (0.1, np.inf, 1.0),
        # A nonfinite volume scale must not widen or drop the allowance.
        (0.1, 0.1, np.nan),
        (0.2, 0.1, np.inf),
    ],
)
def test_nonfinite_values_cannot_pass(monkeypatch, integrated, expected, volume_scale):
    store = _store(
        _process(
            "finite",
            {"feed": _flow("feed", TimeSeries(times=[0.0, 2.0], values=[0.0, 0.1]))},
        )
    )
    monkeypatch.setattr(
        preflight,
        "_integrate_controls",
        lambda *args, **kwargs: (
            jnp.asarray([integrated]),
            jnp.asarray([expected]),
            volume_scale,
            diffrax.RESULTS.successful,
        ),
    )
    with pytest.raises(ValueError, match="process 'finite'"):
        _check(store, ("finite",), **SETTINGS)


def _zigzag_temperature(knots):
    # Linear interpolation: the value has a kink at every knot.
    times = np.linspace(0.0, 2.0, knots)
    return ProcessVariable(
        name="temperature",
        unit="C",
        is_controlled=True,
        values=TimeSeries(times=times, values=30.0 + np.arange(knots) % 2),
    )


def _pulse_with_temperature(knots):
    process = _process("pulse", {"feed": _flow("feed", _pulse())})
    process.process_variables["temperature"] = _zigzag_temperature(knots)
    return _store(process)


def test_other_controls_shape_the_shared_solver_steps():
    # A feed-only solve steps over the pulse. A temperature with many kinks forces
    # short steps for the whole joint solve, so the pulse is resolved.
    alone = _store(_process("pulse", {"feed": _flow("feed", _pulse())}))
    with pytest.raises(ValueError, match="flow 'feed'.*integrated=0, "):
        _check(alone, ("pulse",), **SETTINGS)
    store = _pulse_with_temperature(201)
    _check(store, ("pulse",), **SETTINGS)
    # The same kinks on a large baseline give smaller relative step errors.
    with pytest.raises(ValueError, match="flow 'feed'.*integrated=0, "):
        _check(
            store,
            ("pulse",),
            **SETTINGS,
            controlled_pv_scaler=AffineScaler(jnp.ones(1), jnp.asarray([-1e6])),
        )


def test_process_variables_enter_as_values_not_rates():
    # The training RHS sees temperature values, whose kinks are mild. Integrating
    # their step-shaped derivative instead would resolve this pulse too, so a pass
    # here would mean the check refines steps more than training does.
    with pytest.raises(ValueError, match="flow 'feed'.*integrated=0, "):
        _check(_pulse_with_temperature(41), ("pulse",), **SETTINGS)


def test_scale_shapes_are_validated_before_preflight():
    process = _process("pulse", {"feed": _flow("feed", _pulse())})
    for name in ("temperature", "pH"):
        process.process_variables[name] = ProcessVariable(
            name=name,
            unit="-",
            is_controlled=True,
            values=TimeSeries(times=[0.0, 2.0], values=[1.0, 1.0]),
        )
    module = default_build_reaction_module(
        target_names=["biomass"],
        process_names=["pulse"],
        seed=0,
        config=TrainHarnessConfig(),
        training_parent_collection=BioProcessCollection(
            metadata={}, processes={"pulse": process}
        ),
    )
    module = eqx.tree_at(
        lambda m: m.SCALE_controlled_PVs, module, LinearScaler(jnp.ones(0))
    )
    config = TrainHarnessConfig(process_names=("pulse",), epochs=1, batch_size=1)
    with pytest.raises(ValueError, match="SCALE_controlled_PVs has shape"):
        train_collection(_store(process), reaction_module=module, config=config)


def test_process_variables_are_scaled_in_controlled_order(monkeypatch):
    process = _process("pvs", {"feed": _flow("feed", _pulse())})
    raw = {"temperature": 30.0, "pH": 7.0}
    for name, value in raw.items():
        process.process_variables[name] = ProcessVariable(
            name=name,
            unit="-",
            is_controlled=True,
            values=TimeSeries(times=[0.0, 2.0], values=[value, value]),
        )
    store = _store(process)
    controls = store.controls_store.gather_batch(jnp.asarray([0]))
    terms = []
    original = diffrax.ODETerm

    def record_term(rhs):
        terms.append(rhs)
        return original(rhs)

    monkeypatch.setattr(diffrax, "ODETerm", record_term)
    pv_scaler = AffineScaler(jnp.asarray([2.0, 5.0]), jnp.asarray([1.0, 3.0]))
    preflight._integrate_controls.__wrapped__(
        controls,
        1,
        store.t_measured[0],
        store.n_measured[0] - 1,
        store.y0_measured[0, 1],
        None,
        volume_scaler=LinearScaler(jnp.asarray(1.0)),
        controlled_pv_scaler=pv_scaler,
        max_steps=2048,
        rtol=1e-6,
        atol=1e-8,
    )
    in_order = [raw[name] for name in store.controls_store.name_controlled_PVs]
    np.testing.assert_allclose(
        terms[0](1.0, None, None)[1:],
        pv_scaler.scale_value(jnp.asarray(in_order)),
    )


def test_every_flow_of_a_joint_solve_is_checked(monkeypatch):
    process = _process(
        "two",
        {"feed": _flow("feed", _pulse()), "bleed": _flow("bleed", _pulse(-1), Outflow)},
    )
    monkeypatch.setattr(
        preflight,
        "_integrate_controls",
        lambda *args, **kwargs: (
            jnp.asarray([0.01, -0.02]),
            jnp.asarray([0.01, -0.01]),
            1.0,
            diffrax.RESULTS.successful,
        ),
    )
    with pytest.raises(ValueError, match="flow 'bleed'"):
        _check(_store(process), ("two",), **SETTINGS)
