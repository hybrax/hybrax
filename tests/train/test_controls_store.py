from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from textwrap import dedent

import jax
import jax.numpy as jnp
import numpy as np
import pytest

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
from hybrax.format.serialization import save_process_collection
from hybrax.format.splines import fit_smoothing_spline
from hybrax.format.time_series.spline_ops import break_tolerances
from hybrax.train.controls import select_control_sources
from hybrax.train.controls_store import (
    BATCH_ROW_FIELDS,
    BatchControls,
    ControlsStore,
    _eval_linear_columns,
)
from hybrax.train.prepare import prepare_artifact
from hybrax.train.run_config import load_prepare_config
from hybrax.train.trainer import _BatchIndexedControls


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_multi_knot_right_linear_controls_match_interp_and_gradients(dtype):
    # Duplicate knot and a padded tail (repeated last knot) as in prepared stores.
    grid = jnp.asarray([0.0, 1.0, 1.0, 2.5, 4.0, 4.0, 4.0], dtype=dtype)
    values = jnp.asarray(
        [
            [1.0, -2.0],
            [3.0, 4.0],
            [5.0, 0.0],
            [2.0, 2.0],
            [-1.0, 6.0],
            [-1.0, 6.0],
            [-1.0, 6.0],
        ],
        dtype=dtype,
    )
    slopes = jnp.arange(12, dtype=dtype).reshape(6, 2)
    ts = jnp.asarray([-1.0, 0.0, 0.5, 1.0, 1.7, 2.5, 3.9, 4.0, 5.0], dtype=dtype)

    def reference(t, x, y):
        return jax.vmap(
            lambda column: jnp.interp(t, x, column, left=column[0], right=column[-1]),
            in_axes=1,
            out_axes=1,
        )(y)

    def actual(t, x, y):
        return _eval_linear_columns(t, x, y, slopes, "right")[0]

    np.testing.assert_array_equal(
        jax.jit(actual)(ts, grid, values), jax.jit(reference)(ts, grid, values)
    )
    # Not compared with jnp.interp, which returns NaN here since JAX 0.12.1.
    nan_time = jnp.asarray([jnp.nan], dtype=dtype)
    np.testing.assert_array_equal(jax.jit(actual)(nan_time, grid, values), values[-1:])
    for arg in (0, 2):
        actual_grad = jax.jit(jax.grad(lambda *args: jnp.sum(actual(*args)), arg))(
            ts, grid, values
        )
        expected_grad = jax.jit(jax.grad(lambda *args: jnp.sum(reference(*args)), arg))(
            ts, grid, values
        )
        if arg == 2:
            # JAX versions differ in which copy of the padded last knot gets the
            # gradient; only the sum over the copies matters.
            actual_grad, expected_grad = (
                jnp.concatenate([g[:4], g[4:].sum(axis=0, keepdims=True)])
                for g in (actual_grad, expected_grad)
            )
        np.testing.assert_array_equal(actual_grad, expected_grad)
    # The same tables held as tuples of columns, as in a one-process solve.
    columns = tuple(values.T), tuple(slopes.T)
    for dense, split in zip(
        jax.jit(lambda: _eval_linear_columns(ts, grid, values, slopes, "right"))(),
        jax.jit(lambda: _eval_linear_columns(ts, grid, *columns, "right"))(),
        strict=True,
    ):
        np.testing.assert_array_equal(split, dense)
    _, rates = _eval_linear_columns(ts, grid, values, slopes, "right")
    expected_rates = slopes[
        jnp.clip(jnp.searchsorted(grid, ts, side="right") - 1, 0, 5)
    ]
    np.testing.assert_array_equal(rates, expected_rates)


def _prepare_from_collection(
    collection: BioProcessCollection,
    tmp_path: Path,
    output_dir: Path,
    *,
    custom_py: Path | None = None,
) -> None:
    raw_json = tmp_path / f"{output_dir.name}-raw.json"
    config_json = tmp_path / f"{output_dir.name}-config.json"
    save_process_collection(collection, raw_json)
    config: dict[str, object] = {"prepare": {"raw_input": str(raw_json)}}
    if custom_py is not None:
        config["custom_py"] = str(custom_py)
    config_json.write_text(json.dumps(config), encoding="utf-8")
    prepare_artifact(load_prepare_config(config_json), output_dir)


def _column_index(controls, name: str) -> int:
    """Return the canonical column index of a named control."""
    canonical = (
        controls.name_controlled_Inflows
        + controls.name_controlled_Outflows
        + controls.name_controlled_PVs
    )
    return canonical.index(name)


def _make_two_process_collection() -> BioProcessCollection:
    processes = {}
    for name in ["p1", "p2"]:
        processes[name] = BioProcess(
            metadata=BioProcessMetadata(name=name, process_type="fed_batch"),
            time_axis=TimeAxis(unit="h", start=0.0, end=1.0, time_reference="start"),
            volume=Volume(
                initial_volume=1.0,
                unit="L",
                volume_changes={
                    "sample_1": Outflow(
                        name="sample_1",
                        unit="L",
                        is_controlled=False,
                        is_continuous=False,
                        values=TimeSeries(
                            times=jnp.asarray([0.5]),
                            values=jnp.asarray([-0.1]),
                        ),
                    )
                },
            ),
            reactor_medium=ReactorMedium(
                name="rm",
                density=1.0,
                density_unit="kg/L",
                components={
                    "biomass": ReactorMediumComponent(
                        name="biomass",
                        unit="g/L",
                        concentration=StaticVariable(0.1),
                    )
                },
            ),
            process_variables={
                "CF": ProcessVariable(
                    name="CF",
                    unit="g/L",
                    is_controlled=True,
                    values=TimeSeries(
                        times=jnp.asarray([0.0, 1.0]),
                        values=jnp.asarray([1.0, 1.1]),
                    ),
                ),
                "T": ProcessVariable(
                    name="T",
                    unit="C",
                    is_controlled=True,
                    values=TimeSeries(
                        times=jnp.asarray([0.0, 1.0]),
                        values=jnp.asarray([30.0, 31.0]),
                    ),
                ),
            },
        )
    return BioProcessCollection(
        metadata={"case_study": {"case_id": "two-process"}}, processes=processes
    )


def _spline_control_values() -> TimeSeries:
    return TimeSeries(
        times=jnp.asarray([0.0, 1.0]),
        values=jnp.asarray([0.0, 1.0]),
        breaks=jnp.asarray([0.0, 1.0]),
        coeffs=jnp.asarray([[0.0, 1.0, 0.0, 0.0]]),
        segment_start_piece_idx=jnp.asarray([0], dtype=jnp.int32),
    )


def test_select_control_sources_consumes_spline_process_variable_control():
    # A spline-backed control is now USED directly (PPoly), not rejected.
    collection = _make_two_process_collection()
    process = collection.processes["p1"]
    process.process_variables["CF"].is_controlled = True
    process.process_variables["CF"].values = _spline_control_values()

    src = select_control_sources(process).sources_by_name["CF"]
    assert src.metadata.get("source") == "spline"
    # linear spline p(dt)=dt over [0, 1] -> value 0.5 at t=0.5
    assert float(src.evaluator(np.asarray([0.5]))[0]) == pytest.approx(0.5, abs=1e-4)


def test_select_control_sources_consumes_spline_feed_control():
    collection = _make_two_process_collection()
    process = collection.processes["p1"]
    process.volume.volume_changes["feed_A"] = Inflow(
        name="feed_A",
        unit="L",
        is_controlled=True,
        is_continuous=True,
        values=_spline_control_values(),
        feed_medium=FeedMedium(name="feed", density=1.0, density_unit="kg/L"),
    )

    src = select_control_sources(process).sources_by_name["feed_A"]
    assert src.metadata.get("source") == "spline"
    assert float(src.evaluator(np.asarray([0.5]))[0]) == pytest.approx(0.5, abs=1e-4)


def _continuous_flow(
    flow_type: type[Inflow | Outflow],
    name: str,
    values: TimeSeries,
) -> Inflow | Outflow:
    common = {
        "name": name,
        "unit": "L",
        "is_controlled": True,
        "is_continuous": True,
        "values": values,
    }
    if flow_type is Inflow:
        return Inflow(
            **common,
            feed_medium=FeedMedium(name="feed", density=1.0, density_unit="kg/L"),
        )
    return Outflow(**common, retention={"biomass": 0.25})


def test_select_control_sources_orders_and_preserves_signed_flow_controls():
    process = _make_two_process_collection().processes["p1"]
    process.volume.volume_changes["z_feed"] = _continuous_flow(
        Inflow,
        "z_feed",
        TimeSeries(times=[0.0, 1.0], values=[0.0, 0.3]),
    )
    process.volume.volume_changes["a_harvest"] = _continuous_flow(
        Outflow,
        "a_harvest",
        TimeSeries(
            times=[0.0, 1.0],
            values=[0.0, -0.2],
            breaks=[0.0, 1.0],
            coeffs=[[0.0, -0.2, 0.0, 0.0]],
            segment_start_piece_idx=[0],
        ),
    )

    bundle = select_control_sources(process)

    assert bundle.all_names == ("z_feed", "a_harvest", "CF", "T")
    outflow = bundle.sources_by_name["a_harvest"]
    np.testing.assert_allclose(outflow.evaluator(1.0), [-0.2])
    np.testing.assert_allclose(outflow.derivative(0.5), [-0.2])
    assert outflow.metadata["retention"] == {"biomass": 0.25}
    assert bundle.sources_by_name["z_feed"].metadata["signal_family"] == "inflow"

    controls = ControlsStore.from_collection(
        BioProcessCollection(processes={"p1": process})
    ).get_controls("p1")
    assert controls.eval_controlled_Inflows_cumulative(1.0, None) == pytest.approx(
        [0.3]
    )
    assert controls.eval_controlled_Inflows_rates(0.5, None) == pytest.approx([0.3])
    assert controls.eval_controlled_Outflows_cumulative(1.0, None) == pytest.approx(
        [-0.2]
    )
    assert controls.eval_controlled_Outflows_rates(0.5, None) == pytest.approx([-0.2])


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("scalar", [False, True])
def test_combined_controls_preserve_values_rates_and_padded_batch_rows(side, scalar):
    collection = _make_two_process_collection()
    for index, process in enumerate(collection.processes.values(), start=1):
        process.volume.volume_changes["feed"] = _continuous_flow(
            Inflow,
            "feed",
            TimeSeries(
                times=[0.0, 1.0],
                values=[0.0, 0.3 * index],
                breaks=[0.0, 1.0],
                coeffs=[[0.0, 0.2 * index, 0.1 * index, 0.0]],
                segment_start_piece_idx=[0],
                continuity_side=side,
            ),
        )
        process.volume.volume_changes["harvest"] = _continuous_flow(
            Outflow,
            "harvest",
            TimeSeries(
                times=[0.0, 0.5, 1.0],
                values=[0.0, -0.1 * index, -0.3 * index],
                continuity_side=side,
            ),
        )
        grid = [0.0, 1.0] if index == 1 else [0.0, 0.25, 1.0]
        process.process_variables = {
            "CF": ProcessVariable(
                "CF",
                "g/L",
                True,
                TimeSeries(
                    times=grid,
                    values=[index + 2.0 * t for t in grid],
                    continuity_side=side,
                ),
            ),
            "T": ProcessVariable("T", "C", True, StaticVariable(30.0 + index)),
        }

    store = ControlsStore.from_collection(collection)
    assert int(store.grid_lengths[0]) < int(store.grid_lengths[1])
    ts = np.asarray(0.5 if scalar else [-0.2, 0.0, 0.5, 1.0, 1.2])
    clipped = np.clip(ts, 0.0, 1.0)
    rate = np.where(ts <= 0.5 if side == "left" else ts < 0.5, -0.2, -0.4)
    base_values = np.stack(
        [
            0.2 * ts + 0.1 * ts**2,
            np.where(clipped <= 0.5, -0.2 * clipped, 0.1 - 0.4 * clipped),
            1.0 + 2.0 * clipped,
            np.full_like(ts, 31.0),
        ],
        axis=-1,
    )
    base_rates = np.stack(
        [0.2 + 0.2 * ts, rate, np.full_like(ts, 2.0), np.zeros_like(ts)],
        axis=-1,
    )
    expected_values = np.stack([base_values.copy() for _ in range(3)])
    expected_rates = np.stack([base_rates.copy() for _ in range(3)])
    for row, index in enumerate((2, 1, 2)):
        expected_values[row, ..., :2] *= index
        expected_values[row, ..., 2:] += index - 1
        expected_rates[row, ..., :2] *= index
        values, rates = store.get_controls(index - 1).evaluate(ts)
        np.testing.assert_allclose(values, expected_values[row])
        np.testing.assert_allclose(rates, expected_rates[row])

    batch = store.gather_batch(jnp.asarray([1, 0, 1]))
    rows = jnp.arange(3)
    values, rates = jax.jit(jax.vmap(lambda row: batch.evaluate(row, ts)))(rows)
    np.testing.assert_allclose(values, expected_values)
    np.testing.assert_allclose(rates, expected_rates)

    def evaluate_selected(row):
        controls = _BatchIndexedControls(batch, row)
        assert controls.batch_controls.linear_grid.shape[0] == 1
        return controls.evaluate(ts)

    values, rates = jax.jit(jax.vmap(evaluate_selected))(rows)
    np.testing.assert_allclose(values, expected_values)
    np.testing.assert_allclose(rates, expected_rates)


def test_batch_row_fields_name_every_array_field():
    """Guard: every array field of `BatchControls` is in `BATCH_ROW_FIELDS`.

    The trainer's per-sample adapter selects the sample's row of exactly the
    listed fields and then reads row 0. An unlisted per-sample field would pass
    through unsliced, and every sample would silently use the first sample's
    row. Training raises nothing in that case; only this test fails. A new
    collection-wide array also fails here, on purpose: decide how the adapter
    and the batch padding should treat it before changing this test.
    """
    array_fields = [
        field.name
        for field in dataclasses.fields(BatchControls)
        if not field.metadata.get("static", False)
    ]
    assert sorted(array_fields) == sorted(BATCH_ROW_FIELDS)


def test_batch_row_fields_have_one_row_per_process():
    """Guard: every field in `BATCH_ROW_FIELDS` has one row per process.

    Gathering a batch and the trainer's per-sample adapter both index the
    leading axis of each listed field as if it counted processes. A field
    listed by mistake, such as a collection-wide array, would be indexed
    along an unrelated axis. When the shapes happen to fit, training raises
    nothing and silently uses the wrong values; only this test fails. Two
    collection sizes make it unlikely that such an axis matches by chance.
    """
    collection = _make_two_process_collection()
    third = copy.deepcopy(collection.processes["p1"])
    third.metadata.name = "p3"
    collection.processes["p3"] = third

    for n_processes in (2, 3):
        names = list(collection.processes)[:n_processes]
        store = ControlsStore.from_collection(
            dataclasses.replace(
                collection,
                processes={name: collection.processes[name] for name in names},
            )
        )
        for name in BATCH_ROW_FIELDS:
            assert getattr(store, name).shape[0] == n_processes, name


@pytest.mark.parametrize("batch_size", [1, 3])
def test_selected_controls_hold_only_their_own_row(batch_size):
    """Guard: the per-sample adapter keeps the sample's row of every field.

    The solve reads the adapter's controls at a fixed row 0, so a field left
    unselected would silently give every sample the first sample's row.
    """
    rng = np.random.default_rng(0)
    # Inner axes as long as the batch, so a shape check could not tell them apart.
    rows = {
        name: jnp.asarray(rng.normal(size=(batch_size, batch_size, 2)))
        for name in BATCH_ROW_FIELDS
    }
    batch = BatchControls(
        **rows,
        spline_indices=(0,),
        linear_indices=(),
        continuity_side="left",
        name_controlled_Inflows=("feed",),
        name_controlled_Outflows=(),
        name_controlled_PVs=(),
        max_event_gap_fraction=0.5,
        max_measurements_per_event_gap=7,
    )

    def select(row):
        return _BatchIndexedControls(batch, row).batch_controls

    selected = jax.jit(jax.vmap(select))(jnp.arange(batch_size))

    for name in BATCH_ROW_FIELDS:
        np.testing.assert_array_equal(
            getattr(selected, name), rows[name][:, None], err_msg=name
        )
    for name in (
        "spline_indices",
        "linear_indices",
        "continuity_side",
        "name_controlled_Inflows",
        "max_event_gap_fraction",
        "max_measurements_per_event_gap",
    ):
        assert getattr(selected, name) == getattr(batch, name), name


@pytest.mark.parametrize(
    ("flow_type", "times", "values", "is_controlled"),
    [
        (Inflow, [0.0, 1.0], [0.0, -0.1], True),
        (Outflow, [0.0, 1.0], [0.0, 0.1], False),
        # A steep first step must not excuse the later loss of half the volume.
        (Inflow, [0.0, 1e-10, 1.0], [0.0, 1.0, 0.5], True),
    ],
)
def test_select_control_sources_rejects_wrong_linear_flow_direction(
    flow_type, times, values, is_controlled
):
    process = _make_two_process_collection().processes["p1"]
    process.volume.volume_changes["flow"] = _continuous_flow(
        flow_type,
        "flow",
        TimeSeries(times=times, values=values),
    )
    process.volume.volume_changes["flow"].is_controlled = is_controlled

    with pytest.raises(ValueError, match="cumulative derivatives"):
        select_control_sources(process)


@pytest.mark.parametrize("flow_type, direction", [(Inflow, 1.0), (Outflow, -1.0)])
def test_select_control_sources_rejects_spline_with_interior_rate_reversal(
    flow_type, direction
):
    process = _make_two_process_collection().processes["p1"]
    # Knot values have the correct cumulative direction, but the rate is
    # negative only within 0.001 of t=0.5. A 200-point scale grid misses it.
    epsilon = 1e-6
    values = TimeSeries(
        times=jnp.asarray([0.0, 1.0]),
        values=jnp.asarray([0.0, direction * (1.0 / 12.0 - epsilon)]),
        breaks=jnp.asarray([0.0, 1.0]),
        coeffs=jnp.asarray(
            [
                [
                    0.0,
                    direction * (0.25 - epsilon),
                    direction * -0.5,
                    direction / 3.0,
                ]
            ]
        ),
        segment_start_piece_idx=jnp.asarray([0], dtype=jnp.int32),
    )
    process.volume.volume_changes["flow"] = _continuous_flow(flow_type, "flow", values)

    with pytest.raises(ValueError, match="cumulative derivatives"):
        select_control_sources(process)


@pytest.mark.parametrize("flow_type, direction", [(Inflow, 1.0), (Outflow, -1.0)])
@pytest.mark.parametrize(("tail_rate", "accepted"), [(-0.5, True), (-2.0, False)])
def test_select_control_sources_allows_roundoff_wrong_sign_rate(
    flow_type, direction, tail_rate, accepted
):
    # Rate 1 to t=0.5, then `tail_rate` slope tolerances of the wrong sign. The
    # values span 0.5 over 1 h, so the slope tolerance is 5e-10.
    slope_tol = 5e-10
    rate = tail_rate * slope_tol
    values = TimeSeries(
        times=[0.0, 0.5, 1.0],
        values=direction * np.array([0.0, 0.5, 0.5 + 0.5 * rate]),
        breaks=[0.0, 0.5, 1.0],
        coeffs=direction * np.array([[0.0, 1.0, 0.0, 0.0], [0.5, rate, 0.0, 0.0]]),
        segment_start_piece_idx=[0],
        kink_times=[0.5],
    )
    _, actual_tol = break_tolerances(values.breaks, values.coeffs, values.values)
    assert actual_tol == pytest.approx(slope_tol)
    process = _make_two_process_collection().processes["p1"]
    process.volume.volume_changes["flow"] = _continuous_flow(flow_type, "flow", values)

    if accepted:
        select_control_sources(process)
    else:
        with pytest.raises(ValueError, match="cumulative derivatives"):
            select_control_sources(process)


@pytest.mark.parametrize("flow_type, direction", [(Inflow, 1.0), (Outflow, -1.0)])
def test_monotone_spline_fit_is_accepted_as_cumulative_flow(flow_type, direction):
    # Pump-like data with flat stretches, a narrow ramp and steps. Flat stretches
    # leave roundoff-level wrong-sign rates in the power-basis pieces.
    times = np.linspace(0.0, 1.0, 201)
    raw = direction * (np.clip((times - 0.3) / 0.01, 0.0, 1.0) + np.floor(times * 4))
    fitted = fit_smoothing_spline(
        TimeSeries(times=jnp.asarray(times), values=jnp.asarray(raw)),
        s=len(times) * 5e-3**2,
        monotone="increasing" if direction > 0 else "decreasing",
        pin_endpoints=True,
        max_knots=len(times),
    )
    collection = _make_two_process_collection()
    process = collection.processes["p1"]
    process.volume.volume_changes["flow"] = _continuous_flow(flow_type, "flow", fitted)

    source = select_control_sources(process).sources_by_name["flow"]
    assert source.metadata["source"] == "spline"
    cumulative = np.array([source.evaluator(t)[0] for t in times])
    assert np.sqrt(np.mean((cumulative - raw) ** 2)) <= 5e-3
    rates = np.array([source.derivative(t)[0] for t in np.linspace(0.0, 1.0, 2001)])
    _, slope_tol = break_tolerances(fitted.breaks, fitted.coeffs, fitted.values)
    assert np.all(direction * rates >= -slope_tol)
    ControlsStore.from_collection(BioProcessCollection(processes={"p1": process}))


def _write_control_custom_py(path: Path) -> None:
    path.write_text(
        dedent("""\
            def transform_process_collection(collection, config):
                for process in collection.processes.values():
                    process.process_variables["CF"].is_controlled = True
                    process.process_variables["T"].is_controlled = True
                return collection
        """),
        encoding="utf-8",
    )


def _prepare_two_process(tmp_path: Path) -> Path:
    custom_py = tmp_path / "custom.py"
    _write_control_custom_py(custom_py)
    raw = tmp_path / "raw.json"
    save_process_collection(_make_two_process_collection(), raw)
    config_path = tmp_path / "prepare-config.json"
    config_path.write_text(
        json.dumps({"custom_py": str(custom_py), "prepare": {"raw_input": str(raw)}}),
        encoding="utf-8",
    )
    output_dir = tmp_path / "prepared"
    prepare_artifact(load_prepare_config(config_path), output_dir)
    return output_dir / "prepared.json"


def _prepare_two_process_inconsistent_controls(tmp_path: Path) -> Path:
    custom_py = tmp_path / "custom-inconsistent.py"
    custom_py.write_text(
        dedent("""\
            def transform_process_collection(collection, config):
                p1 = collection.processes["p1"]
                p2 = collection.processes["p2"]
                p1.process_variables["T"].is_controlled = False
                p2.process_variables["CF"].is_controlled = False
                return collection
        """),
        encoding="utf-8",
    )
    raw = tmp_path / "raw-inconsistent.json"
    save_process_collection(_make_two_process_collection(), raw)
    config_path = tmp_path / "prepare-inconsistent-config.json"
    config_path.write_text(
        json.dumps(
            {
                "custom_py": str(custom_py),
                "prepare": {
                    "raw_input": str(raw),
                    "require_consistent_controls": False,
                },
            }
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "prepared-inconsistent"
    prepare_artifact(load_prepare_config(config_path), output_dir)
    return output_dir / "prepared.json"


def test_controls_store_loads_by_process_name_and_index(tmp_path):
    prepared_json = _prepare_two_process(tmp_path)

    store = ControlsStore.from_json(prepared_json)
    by_name = store.get_controls("p1")
    by_index = store.get_controls(0)

    assert store.process_order == ["p1", "p2"]
    assert by_name.process_name == "p1"
    assert by_index.process_name == "p1"
    assert by_name.name_controlled_Inflows == ()
    assert by_name.name_controlled_Outflows == ()
    assert by_name.name_controlled_PVs == ("CF", "T")
    assert np.array_equal(
        np.asarray(by_name.linear_grid), np.asarray(by_index.linear_grid)
    )
    assert _column_index(by_name, "CF") == 0
    assert _column_index(by_name, "T") == 1
    assert tuple(store.control_values.shape) == (
        2,
        store.shape_metadata["max_grid_length"],
        store.shape_metadata["max_controls"],
    )
    assert tuple(by_name.control_values.shape) == (
        store.shape_metadata["max_grid_length"],
        store.shape_metadata["max_controls"],
    )


def test_controls_store_eval_matches_prepared_linear_payload(tmp_path):
    prepared_json = _prepare_two_process(tmp_path)

    store = ControlsStore.from_json(prepared_json)
    controls = store.get_controls("p1")

    # CF and T are the two controlled PVs (this fixture has no controlled flows).
    pvs0 = controls.eval_controlled_PVs(0.25, None)
    assert pvs0.shape == (2,)
    assert pvs0[0] == pytest.approx(1.025)  # CF
    assert pvs0[1] == pytest.approx(30.25)  # T

    ts = np.asarray([0.25, 0.5, 1.0], dtype=float)
    pvs = controls.eval_controlled_PVs(ts, None)

    assert pvs.shape == (3, 2)
    assert pvs[:, 0] == pytest.approx([1.025, 1.05, 1.1])  # CF
    assert pvs[:, 1] == pytest.approx([30.25, 30.5, 31.0])  # T
    # No controlled flows in this fixture, so all flow accessors are empty.
    assert controls.eval_controlled_Inflows_rates(ts, None).shape == (3, 0)
    assert controls.eval_controlled_Outflows_rates(ts, None).shape == (3, 0)


def _partial_split_store() -> ControlsStore:
    """A store with a real split: spline at column 0, linear controls at columns 1-2."""
    collection = _make_two_process_collection()
    for process in collection.processes.values():
        process.process_variables["CF"].values = _spline_control_values()
        process.process_variables["Z"] = ProcessVariable(
            name="Z",
            unit="C",
            is_controlled=True,
            values=TimeSeries(
                times=jnp.asarray([0.0, 1.0]),
                values=jnp.asarray([100.0, 200.0]),
            ),
        )
    return ControlsStore.from_collection(collection)


def test_controls_store_preserves_partial_spline_linear_column_order():
    store = _partial_split_store()
    controls = store.get_controls("p1")

    assert controls.name_controlled_PVs == ("CF", "T", "Z")
    assert controls.spline_indices == (0,)
    assert controls.linear_indices == (1, 2)
    np.testing.assert_allclose(
        np.asarray(controls.active_control_values)[[0, -1]],
        [[30.0, 100.0], [31.0, 200.0]],
    )
    assert controls.eval_controlled_PVs(0.5, None) == pytest.approx([0.5, 30.5, 150.0])


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        # The canonical reproduction: move the spline to another column. Every
        # array shape is unchanged, so shape validation cannot see it.
        ({"spline_indices": (1,)}, "partition"),
        # A float or bool index compares equal to an int and would otherwise
        # fail far away, at JAX indexing time.
        ({"spline_indices": (0.0,)}, "exact ints"),
        ({"linear_indices": (True, 2)}, "exact ints"),
        # A permutation keeps the partition intact but decouples the indices
        # from the column order their arrays were built in.
        ({"linear_indices": (2, 1)}, "ascending"),
        ({"continuity_side": "middle"}, "continuity_side"),
        ({"linear_indices": (1,)}, "partition"),
        # A list is mutable, so it could be edited after construction; it also
        # changes the treedef, and mixing list with tuple fails obscurely later.
        ({"spline_indices": [0]}, "must be a tuple"),
        ({"linear_indices": [1, 2]}, "must be a tuple"),
    ],
)
def test_controls_store_rejects_corrupt_dispatch_split(overrides, match):
    store = _partial_split_store()
    with pytest.raises((TypeError, ValueError), match=match):
        dataclasses.replace(store, **overrides)


@pytest.mark.parametrize(
    "field_name",
    ["control_values", "control_derivatives", "spline_coeffs"],
)
def test_controls_store_rejects_payload_width_disagreeing_with_indices(field_name):
    # Every dispatch payload must stay as wide as the index tuple addressing it;
    # a static-metadata/array desync is what a non-deriving construction path
    # (a future deserializer) would plausibly get wrong.
    store = _partial_split_store()
    # Slice the addressed axis to width 0: the fixture has 1 spline and 2 linear
    # columns, so a narrower-but-nonzero slice would not move the spline width.
    array = getattr(store, field_name)
    narrowed = array[..., :0, :] if field_name == "spline_coeffs" else array[..., :0]
    with pytest.raises(ValueError, match="columns wide but its index tuple names"):
        dataclasses.replace(store, **{field_name: narrowed})


def test_controls_store_dispatch_validation_accepts_a_valid_store():
    # Guards against the validator being so strict that a legitimate rebuild of
    # an unmodified store fails.
    store = _partial_split_store()
    rebuilt = dataclasses.replace(store)
    assert rebuilt.spline_indices == store.spline_indices
    assert rebuilt.linear_indices == store.linear_indices
    assert rebuilt.continuity_side == store.continuity_side


def test_controls_store_exposes_discrete_event_metadata():
    feed_medium = FeedMedium(
        name="feed",
        density=1.0,
        density_unit="kg/L",
        components={
            "biomass": FeedMediumComponent(
                name="biomass",
                unit="g/L",
                concentration=StaticVariable(5.0),
            )
        },
    )
    process = BioProcess(
        metadata=BioProcessMetadata(name="p1", process_type="fed_batch"),
        time_axis=TimeAxis(unit="h", start=0.0, end=5.0, time_reference="start"),
        volume=Volume(
            initial_volume=1.0,
            unit="L",
            volume_changes={
                "sample_a": Outflow(
                    name="sample_a",
                    unit="L",
                    is_controlled=False,
                    is_continuous=False,
                    values=TimeSeries(
                        times=jnp.asarray([2.0]),
                        values=jnp.asarray([-0.1]),
                    ),
                ),
                "sample_b": Outflow(
                    name="sample_b",
                    unit="L",
                    is_controlled=True,
                    is_continuous=False,
                    values=TimeSeries(
                        times=jnp.asarray([2.5]),
                        values=jnp.asarray([-0.2]),
                    ),
                ),
                "sample_after_end": Outflow(
                    name="sample_after_end",
                    unit="L",
                    is_controlled=False,
                    is_continuous=False,
                    values=TimeSeries(
                        times=jnp.asarray([6.0]),
                        values=jnp.asarray([-0.1]),
                    ),
                ),
                "bolus_feed": Inflow(
                    name="bolus_feed",
                    unit="L",
                    is_controlled=False,
                    is_continuous=False,
                    values=TimeSeries(
                        times=jnp.asarray([3.0]),
                        values=jnp.asarray([0.4]),
                    ),
                    feed_medium=feed_medium,
                ),
            },
        ),
        reactor_medium=ReactorMedium(
            name="rm",
            density=1.0,
            density_unit="kg/L",
            components={
                "biomass": ReactorMediumComponent(
                    name="biomass",
                    unit="g/L",
                    concentration=StaticVariable(1.0),
                )
            },
        ),
        process_variables={},
    )
    store = ControlsStore.from_collection(
        BioProcessCollection(processes={"p1": process})
    )
    controls = store.get_controls("p1")

    assert float(controls.min_V) == pytest.approx(0.001)
    assert np.asarray(controls.sample_event_mask).tolist() == [True, True]
    assert np.asarray(controls.sample_event_times).tolist() == pytest.approx([2.0, 2.5])
    assert np.asarray(controls.sample_event_volumes).tolist() == pytest.approx(
        [0.1, 0.2]
    )
    assert np.asarray(controls.bolus_event_mask).tolist() == [True]
    assert np.asarray(controls.bolus_event_times).tolist() == pytest.approx([3.0])
    assert np.asarray(controls.bolus_event_volumes).tolist() == pytest.approx([0.4])
    assert np.asarray(controls.bolus_event_Cin).shape == (1, 1)
    assert float(controls.bolus_event_Cin[0, 0]) == pytest.approx(5.0)
    # jump_ts holds genuine vector-field discontinuity times from
    # ``other_discrete_events`` (empty for this process) — NOT the bolus/sample
    # STATE-jump events, which live in the ``*_event_*`` arrays above and are
    # applied by the callbacks solve. With no other_discrete_events, jump_ts is empty.
    assert np.asarray(controls.active_jump_ts, dtype=float).tolist() == []
    gathered_controls = store.gather_batch(jnp.asarray([0, 0], dtype=jnp.int32))
    assert gathered_controls.control_values.shape == (
        2,
        store.shape_metadata["max_grid_length"],
        0,
    )
    assert gathered_controls.bolus_event_Cin.shape == (2, 1, 1)
    empty_pvs = gathered_controls.eval_controlled_PVs(0, jnp.asarray([0.0, 5.0]), None)
    assert empty_pvs.shape == (2, 0)


def test_controls_store_rejects_unknown_process(tmp_path):
    prepared_json = _prepare_two_process(tmp_path)
    store = ControlsStore.from_json(prepared_json)

    with pytest.raises(KeyError, match="unknown process name"):
        store.get_controls("missing")

    with pytest.raises(IndexError, match="out of range"):
        store.get_controls(10)


def test_controls_store_rejects_different_control_order(tmp_path):
    prepared_json = _prepare_two_process(tmp_path)
    payload = json.loads(prepared_json.read_text(encoding="utf-8"))
    process_md = payload["metadata"]["hybrax.train"]["processes"]["p2"]
    process_md["name_controlled_PVs"] = ["T", "CF"]
    prepared_json.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="prepared metadata name_controlled_PVs",
    ):
        ControlsStore.from_json(prepared_json)


def test_controls_store_eval_clamps_outside_linear_grid(tmp_path):
    prepared_json = _prepare_two_process(tmp_path)
    store = ControlsStore.from_json(prepared_json)
    controls = store.get_controls("p1")

    ts = np.asarray([-1.0, 2.0], dtype=float)
    pvs = controls.eval_controlled_PVs(ts, None)

    assert pvs[:, 0] == pytest.approx([1.0, 1.1])  # CF clamped to grid ends
    assert pvs[:, 1] == pytest.approx([30.0, 31.0])  # T clamped to grid ends


def test_dense_control_grid_excludes_source_times_outside_process():
    collection = _make_two_process_collection()
    for process in collection.processes.values():
        process.process_variables["CF"].values = TimeSeries(
            times=jnp.asarray([-1.0, 0.0, 1.0, 2.0]),
            values=jnp.asarray([-1.0, 0.0, 1.0, 2.0]),
        )

    store = ControlsStore.from_collection(collection)

    for process_name in collection.processes:
        grid = np.asarray(store.get_controls(process_name).active_linear_grid)
        assert grid[[0, -1]] == pytest.approx([0.0, 1.0])


def test_controls_store_rejects_not_consistent_controls_at_init():
    """ControlsStore must reject collections whose processes disagree on
    categorised control layouts."""
    p1 = _make_two_process_collection().processes["p1"]
    p2_collection = _make_two_process_collection()
    p2 = p2_collection.processes["p2"]
    # Add a controlled Inflow to p1 only, making the partitions disagree.
    p1.volume.volume_changes["feed_A"] = Inflow(
        name="feed_A",
        unit="L",
        is_controlled=True,
        is_continuous=True,
        values=TimeSeries(
            times=jnp.asarray([0.0, 1.0]),
            values=jnp.asarray([0.0, 0.1]),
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
                ),
            },
        ),
    )
    collection = BioProcessCollection(processes={"p1": p1, "p2": p2})

    with pytest.raises(
        ValueError,
        match="identical categorised control layouts across processes",
    ):
        ControlsStore.from_collection(collection)


def test_per_process_controls_roundtrip_across_processes(tmp_path):
    """Cross-process eqx serialise/deserialise must round-trip.

    LOO-CV saves the trained wrapper after training on N-1 processes (its
    ``controls`` field carries the first *training* process's metadata),
    then evaluates the holdout fold by deserialising into a template
    built from the full collection (whose first process — and therefore
    the template's controls — is typically the held-out process). If
    ``PerProcessControls`` exposes per-process metadata as dynamic pytree
    leaves, the leaf order shifts with each process and
    ``eqx.tree_deserialise_leaves`` reads the wrong bytes into the wrong
    slots — the failure surfaces as a ``TreePathError``.
    """
    import equinox as eqx

    prepared_json = _prepare_two_process(tmp_path)
    store = ControlsStore.from_json(prepared_json)
    saved = store.get_controls("p1")
    template = store.get_controls("p2")

    saved_path = tmp_path / "controls.eqx"
    eqx.tree_serialise_leaves(saved_path, saved)
    loaded = eqx.tree_deserialise_leaves(saved_path, like=template)

    # Static metadata follows the template (controls are swapped per-process
    # at evaluation time via eqx.tree_at, so the loaded wrapper's stored
    # static fields are placeholders).
    assert loaded.process_name == template.process_name
    assert loaded.process_index == template.process_index
    # Dynamic arrays carry the saved process's values.
    assert np.array_equal(np.asarray(loaded.linear_grid), np.asarray(saved.linear_grid))
    assert np.array_equal(
        np.asarray(loaded.control_values), np.asarray(saved.control_values)
    )


def test_controls_store_gather_batch_preserves_order_duplicates_and_events():
    collection = _make_two_process_collection()
    p2 = collection.processes["p2"]
    p2.process_variables["CF"].values = TimeSeries(
        times=jnp.asarray([0.0, 1.0]),
        values=jnp.asarray([2.0, 2.2]),
    )
    p2.volume.volume_changes["sample_1"].values = TimeSeries(
        times=jnp.asarray([0.75]),
        values=jnp.asarray([-0.2]),
    )
    for index, process in enumerate(collection.processes.values(), start=1):
        process.volume.volume_changes["bolus"] = Inflow(
            name="bolus",
            unit="L",
            is_controlled=True,
            is_continuous=False,
            values=TimeSeries(
                times=jnp.asarray([0.2 * index]),
                values=jnp.asarray([0.1 * index]),
            ),
            feed_medium=FeedMedium(
                name="feed",
                density=1.0,
                density_unit="kg/L",
                components={
                    "biomass": FeedMediumComponent(
                        name="biomass",
                        unit="g/L",
                        concentration=StaticVariable(3.0 * index),
                    )
                },
            ),
        )

    store = ControlsStore.from_collection(collection)
    indices = jnp.asarray([1, 0, 1], dtype=jnp.int32)
    gathered = store.gather_batch(indices)

    for field in (
        "spline_breaks",
        "spline_coeffs",
        "linear_grid",
        "control_values",
        "control_derivatives",
        "sample_event_times",
        "sample_event_volumes",
        "sample_event_mask",
        "bolus_event_times",
        "bolus_event_volumes",
        "bolus_event_Cin",
        "bolus_event_mask",
    ):
        np.testing.assert_array_equal(
            np.asarray(getattr(gathered, field)),
            np.asarray(getattr(store, field))[[1, 0, 1]],
        )

    ts = jnp.asarray([0.25, 1.0])
    np.testing.assert_allclose(
        gathered.eval_controlled_PVs(0, ts, None),
        store.get_controls(1).eval_controlled_PVs(ts, None),
    )


def test_controls_store_batch_controls_eval_by_index():
    collection = _make_two_process_collection()
    collection.processes["p2"].process_variables["CF"].values = TimeSeries(
        times=jnp.asarray([0.0, 0.3, 1.0]),
        values=jnp.asarray([1.0, 1.03, 1.1]),
    )
    store = ControlsStore.from_collection(collection)
    batch_controls = store.gather_batch(jnp.asarray([0, 1], dtype=jnp.int32))

    assert store.grid_lengths.tolist() == [2, 3]

    ts = jnp.asarray([0.25, 1.5])
    pvs = batch_controls.eval_controlled_PVs(0, ts, None)
    per_process_pvs = store.get_controls("p1").eval_controlled_PVs(ts, None)
    assert pvs == pytest.approx(per_process_pvs)
    assert pvs[:, 0] == pytest.approx([1.025, 1.1])
    assert pvs[:, 1] == pytest.approx([30.25, 31.0])


def test_controls_store_batch_controls_rejects_out_of_range_row(tmp_path):
    prepared_json = _prepare_two_process(tmp_path)
    store = ControlsStore.from_json(prepared_json)
    batch_controls = store.gather_batch(jnp.asarray([0, 1], dtype=jnp.int32))

    with pytest.raises(IndexError, match="out of range"):
        batch_controls.eval_controlled_Inflows_cumulative(2, jnp.asarray(0.25), None)
    with pytest.raises(IndexError, match="out of range"):
        batch_controls.eval_controlled_Inflows_cumulative(999, jnp.asarray(0.25), None)


@pytest.mark.parametrize("side", ["left", "right"])
def test_spline_control_derivative_preserves_cubic_pieces(side):
    collection = _make_two_process_collection()
    process = collection.processes["p1"]
    series = TimeSeries(
        breaks=np.array([0.0, 1.0, 2.0]),
        coeffs=np.array([[1.0, 2.0, 3.0, 4.0], [8.0, -3.0, 5.0, -2.0]]),
        segment_start_piece_idx=np.array([0, 1]),
        continuity_side=side,
    )
    process.process_variables["CF"].is_controlled = True
    process.process_variables["CF"].values = series
    source = select_control_sources(process).sources_by_name["CF"]
    times = np.array([-0.5, 0.0, 0.25, 1.0, 1.5, 2.0, 2.5])
    expected = np.array(
        [2.0, 2.0, 4.25, 20.0 if side == "left" else -3.0, 0.5, 1.0, -1.5]
    )
    np.testing.assert_array_equal(source.derivative(times), expected)


def test_selected_store_metadata_is_independent_of_the_full_store():
    """Hooks get a selection; writing into its metadata must not reach the store."""
    collection = _make_two_process_collection()
    store = ControlsStore.from_collection(collection)
    selected = store.select_processes(
        ("p1",),
        dataclasses.replace(collection, processes={"p1": collection.processes["p1"]}),
    )
    name = next(iter(store.get_controls("p1").control_metadata))

    selected.get_controls("p1").control_metadata[name]["source"] = "tampered"

    assert store.get_controls("p1").control_metadata[name]["source"] != "tampered"
