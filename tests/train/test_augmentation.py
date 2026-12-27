from __future__ import annotations

import json
import warnings
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pydantic import ValidationError

import hybrax.train.augmentation as augmentation_module
import hybrax.train.augmentation_plot as augmentation_plot_module
import hybrax.train.prepare as prepare_module
from hybrax.format import validate_measurement_sampling_alignment, validate_process
from hybrax.format.dataclasses import (
    AugmentedBioProcess,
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
from hybrax.format.serialization import load_process_collection, save_process_collection
from hybrax.format.splines import fit_timeseries_spline
from hybrax.train.augmentation import augment_process_collection
from hybrax.train.loo import _build_fold_groups
from hybrax.train.prepare import prepare_artifact
from hybrax.train.run_config import (
    AugmentationConfig,
    PrepareConfig,
    RunConfig,
    load_prepare_config,
)
from hybrax.train.training_data import TrainingDataStore

_ROWS = np.linspace(0.0, 4.0, 7)
_BIOMASS_VALUES = [0.4, 0.7, 0.8, 1.4, 1.3, 2.0, 2.2]
_RATIO_VALUES = [0.8, 0.9, 0.85, 1.1, 1.0, 1.2, 1.3]
_G0_HOOK = (
    "from hybrax.format.dataclasses import (",
    "    AugmentedBioProcess, ProcessVariable, StaticVariable,",
    ")",
    "",
    "def transform_augmented_process_collection(collection, config):",
    "    for process in collection.processes.values():",
    "        assert not hasattr(process.metadata, '_pre_transform_key')",
    "        g0 = 0.0",
    "        if isinstance(process, AugmentedBioProcess):",
    "            parent = collection.processes[process.parent_process]",
    "            g0 = process.time_axis.start - parent.time_axis.start",
    "        process.process_variables['g0'] = ProcessVariable(",
    "            name='g0', unit='-', is_controlled=True, values=StaticVariable(g0)",
    "        )",
    "    return collection",
)


def _spline(values: list[float], *, smoothing_s: float = 0.08) -> TimeSeries:
    return fit_timeseries_spline(
        TimeSeries(
            times=np.linspace(0.0, 4.0, len(values)),
            values=np.asarray(values),
        ),
        smoothing_s=smoothing_s,
    )


def _dipping_spline() -> TimeSeries:
    return fit_timeseries_spline(
        TimeSeries(
            times=np.arange(5.0),
            values=np.asarray([0.1, 0.11, 1.0, 0.11, 0.1]),
        ),
        smoothing_s=0.0,
    )


def _late_spline(values: list[float]) -> TimeSeries:
    return fit_timeseries_spline(
        TimeSeries(
            times=np.linspace(1.0, 4.0, len(values)),
            values=np.asarray(values),
        ),
        smoothing_s=0.08,
    )


def _collection(*, zero_trace: bool = False) -> BioProcessCollection:
    biomass_values = [0.0] * 7 if zero_trace else _BIOMASS_VALUES
    process = BioProcess(
        metadata=BioProcessMetadata(name="p1", process_type="batch"),
        time_axis=TimeAxis(unit="h", start=0.0, end=4.0, time_reference="start"),
        volume=Volume(initial_volume=1.0, unit="L", volume_changes={}),
        reactor_medium=ReactorMedium(
            name="rm",
            density=1.0,
            density_unit="kg/L",
            components={
                "biomass": ReactorMediumComponent(
                    name="biomass",
                    unit="g/L",
                    concentration=_spline(biomass_values),
                ),
                "product": ReactorMediumComponent(
                    name="product",
                    unit="g/L",
                    concentration=TimeSeries(
                        times=np.asarray([0.0, 2.0, 4.0]),
                        values=np.asarray([0.1, 0.3, 0.8]),
                    ),
                ),
            },
        ),
        process_variables={
            "ratio": ProcessVariable(
                name="ratio",
                unit="-",
                is_controlled=False,
                values=_spline(_RATIO_VALUES),
            ),
            "temperature": ProcessVariable(
                name="temperature",
                unit="degC",
                is_controlled=True,
                values=_spline([30.0, 30.2, 30.1, 30.3, 30.2, 30.4, 30.5]),
            ),
        },
    )
    return BioProcessCollection(processes={"p1": process}, metadata={})


def _additive(levels: dict[str, float]) -> dict:
    """``noise_std`` with these additive levels and no noise on other states."""
    return {"additive": levels, "multiplicative": 0}


def _config(
    *,
    noise_std: dict[str, float] | None = None,
    n_children: int = 1,
    n_time_points: int = 6,
    min_spacing_fraction: float = 0.1,
    add_noise_to_initial_state: bool | dict[str, bool] = True,
) -> RunConfig:
    augmentation = AugmentationConfig(
        seed=12,
        children=[{"n": n_children}],
        n_time_points=n_time_points,
        min_spacing_fraction=min_spacing_fraction,
        noise_std=_additive(noise_std or {"biomass": 0.7}),
        add_noise_to_initial_state=add_noise_to_initial_state,
    )
    return RunConfig(
        prepare=PrepareConfig(raw_input=Path("unused.json"), augmentation=augmentation)
    )


def _state_series(process, name: str) -> TimeSeries:
    if name in process.reactor_medium.components:
        return process.reactor_medium.components[name].concentration
    return process.process_variables[name].values


def _prepare_collection(
    tmp_path: Path,
    output_name: str,
    *,
    collection: BioProcessCollection | None = None,
    augmentation: dict | None = None,
    process_rename_map: dict[str, str] | None = None,
    custom_py: Path | None = None,
) -> BioProcessCollection:
    raw_path = tmp_path / f"{output_name}-raw.json"
    config_path = tmp_path / f"{output_name}-config.json"
    save_process_collection(collection or _collection(), raw_path)
    prepare = {
        "raw_input": str(raw_path),
        "diagnostics": False,
    }
    if augmentation is not None:
        prepare["augmentation"] = augmentation
    if process_rename_map is not None:
        prepare["process_rename_map"] = process_rename_map
    raw_config = {"prepare": prepare}
    if custom_py is not None:
        raw_config["custom_py"] = str(custom_py)
    config_path.write_text(json.dumps(raw_config), encoding="utf-8")
    return prepare_artifact(
        load_prepare_config(config_path),
        tmp_path / output_name,
    )


def _write_custom_module(tmp_path: Path, name: str, *lines: str) -> Path:
    path = tmp_path / f"custom-{name}.py"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _augmentation_dict(**updates) -> dict:
    config = {
        "seed": 12,
        "children": [{"n": 2}],
        "n_time_points": 6,
        "noise_std": _additive({"biomass": 0.7}),
    }
    config.update(updates)
    return config


def test_no_config_leaves_collection_unchanged():
    collection = _collection()
    config = RunConfig(prepare=PrepareConfig(raw_input=Path("unused.json")))

    assert augment_process_collection(collection, config) is collection
    assert list(collection.processes) == ["p1"]


def test_prepare_augmentation_does_not_claim_parent_rename(tmp_path):
    prepared = _prepare_collection(
        tmp_path,
        "prepared-rename-augmented",
        augmentation=_augmentation_dict(children=[{"n": 1}]),
        process_rename_map={"p1": "renamed_p1"},
    )

    provenance = prepared.metadata["hybrax.train"]["semantics_provenance"]["processes"]
    assert list(prepared.processes) == ["renamed_p1", "renamed_p1__aug_000"]
    assert provenance["renamed_p1"]["changed_by_hooks"] == [
        "transform_process_collection"
    ]
    assert provenance["renamed_p1__aug_000"]["changed_by_hooks"] == ["augmentation"]


def test_prepare_with_augmentation_writes_plot(tmp_path, monkeypatch):
    rendered_process_names = []
    requested_state_names = []
    rendered_ylabels = []
    rendered_band_bounds = []
    rendered_initial_band_bounds = []
    render_augmentation_plot = prepare_module.render_augmentation_plot
    state_series = augmentation_plot_module._state_series
    fill_between = Axes.fill_between
    save_figure = Figure.savefig

    def track_render(collection, augmentation, output_path):
        rendered_process_names.append(tuple(collection.processes))
        render_augmentation_plot(collection, augmentation, output_path)

    def track_state_series(process, state_name):
        requested_state_names.append(state_name)
        return state_series(process, state_name)

    def track_save_figure(figure, *args, **kwargs):
        rendered_ylabels.append(tuple(axis.get_ylabel() for axis in figure.axes))
        return save_figure(figure, *args, **kwargs)

    def track_fill_between(axis, x, y1, y2, *args, **kwargs):
        rendered_band_bounds.append((np.asarray(y1), np.asarray(y2)))
        rendered_initial_band_bounds.append((y1[0], y2[0]))
        return fill_between(axis, x, y1, y2, *args, **kwargs)

    monkeypatch.setattr(prepare_module, "render_augmentation_plot", track_render)
    monkeypatch.setattr(augmentation_plot_module, "_state_series", track_state_series)
    monkeypatch.setattr(Axes, "fill_between", track_fill_between)
    monkeypatch.setattr(Figure, "savefig", track_save_figure)
    _prepare_collection(
        tmp_path,
        "with-augmentation-plot",
        augmentation=_augmentation_dict(
            children=[{"n": 1}],
            noise_std={
                "additive": {"biomass": 0.7},
                "multiplicative": {"ratio": 0.4, "*": 0},
            },
            add_noise_to_initial_state={"biomass": False, "ratio": True},
        ),
    )

    output_dir = tmp_path / "with-augmentation-plot"
    plot_path = output_dir / "augmented-data.png"
    assert plot_path.is_file()
    assert plot_path.stat().st_size > 0
    assert (output_dir / "prepared.json").is_file()
    assert (output_dir / "prepare_config.json").is_file()
    assert rendered_process_names == [("p1", "p1__aug_000")]
    assert set(requested_state_names) == {"biomass", "product", "ratio"}
    assert rendered_ylabels == [("p1\n[g/L]", "[g/L]", "[-]")]
    biomass_start = float(_spline(_BIOMASS_VALUES).evaluate(0.0))
    np.testing.assert_allclose(
        rendered_initial_band_bounds[0], (biomass_start, biomass_start)
    )
    biomass_lower, biomass_upper = rendered_band_bounds[0]
    ratio_lower, ratio_upper = rendered_band_bounds[1]
    assert np.all(biomass_lower >= 0.0)
    assert np.all(biomass_upper >= 0.0)
    ratio_spline = _spline(_RATIO_VALUES).evaluate_many(
        np.linspace(0.0, 4.0, len(ratio_lower))
    )
    half_width = augmentation_plot_module._NORMAL_95_INTERVAL_Z * 0.4 * ratio_spline
    np.testing.assert_allclose(ratio_upper - ratio_lower, 2.0 * half_width)


def test_augmentation_plot_shares_y_axis_by_state_column(tmp_path, monkeypatch):
    collection = _collection()
    second = deepcopy(collection.processes["p1"])
    second.metadata.name = "p2"
    collection.processes["p2"] = second
    config = _config(noise_std={"biomass": 0.7, "ratio": 0.4})
    augment_process_collection(collection, config)
    augmentation = config.prepare.augmentation
    shared = {}

    def inspect_axes(figure, *_args, **_kwargs):
        axes = figure.axes
        siblings = axes[0].get_shared_y_axes()
        shared["column"] = siblings.joined(axes[0], axes[3])
        shared["row"] = siblings.joined(axes[0], axes[1])

    monkeypatch.setattr(Figure, "savefig", inspect_axes)
    augmentation_plot_module.render_augmentation_plot(
        collection,
        augmentation,
        tmp_path / "unused.png",
    )

    assert shared == {"column": True, "row": False}


@pytest.mark.parametrize("window_fraction", [1.0, 0.5])
def test_plot_band_covers_the_run_start_only_with_window_children(
    window_fraction, tmp_path, monkeypatch
):
    """The band has zero width at the parent's start only if every child starts
    there without noise."""
    collection = _window_collection()
    config = _window_config(
        children=[{"n": 1, "window_fraction": window_fraction}],
        add_noise_to_initial_state=False,
    )
    augment_process_collection(collection, config)
    band_widths = []

    def track_fill_between(axis, x, lower, upper, **kwargs):
        band_widths.append(upper - lower)

    monkeypatch.setattr(Axes, "fill_between", track_fill_between)
    augmentation_plot_module.render_augmentation_plot(
        collection, config.prepare.augmentation, tmp_path / "plot.png"
    )

    (widths,) = band_widths
    assert (widths[0] == 0.0) == (window_fraction == 1.0)
    assert np.all(widths[1:] > 0.0)


def test_plot_shows_a_state_without_spline_as_data_only(tmp_path, monkeypatch):
    collection = _window_collection()
    _without_spline(collection, "biomass")
    config = _window_config(
        points="measurements",
        n_time_points=None,
        children=[{"n": 1}],
        noise_std={"multiplicative": {"*": 0.05, "ratio": 0}},
    )
    augment_process_collection(collection, config)
    labels = {}
    legends = []

    def inspect_figure(figure, *_args, **_kwargs):
        for name, axis in zip(
            ("biomass", "product", "ratio"), figure.axes, strict=True
        ):
            labels[name] = set(axis.get_legend_handles_labels()[1])
        legends.extend(text.get_text() for text in figure.legends[0].get_texts())

    monkeypatch.setattr(Figure, "savefig", inspect_figure)
    augmentation_plot_module.render_augmentation_plot(
        collection, config.prepare.augmentation, tmp_path / "unused.png"
    )

    data = {"Augmented observations", "Original data"}
    band = "Spline fit 95% noise interval"
    assert labels == {
        "biomass": data,
        "product": data | {"Spline fit", band},
        "ratio": data | {"Spline fit"},
    }
    assert sorted(legends) == sorted(data | {"Spline fit", band})


def test_prepare_plot_failure_does_not_write_json(tmp_path, monkeypatch):
    output_dir = tmp_path / "failed-augmentation-plot"

    def fail_plot(*_):
        raise RuntimeError("failed to render augmentation plot")

    monkeypatch.setattr(prepare_module, "render_augmentation_plot", fail_plot)

    with pytest.raises(RuntimeError, match="failed to render augmentation plot"):
        _prepare_collection(
            tmp_path,
            output_dir.name,
            augmentation=_augmentation_dict(),
        )

    assert not (output_dir / "prepared.json").exists()
    assert not (output_dir / "prepare_config.json").exists()


def test_prepare_without_augmentation_removes_stale_plot(tmp_path):
    output_name = "removed-augmentation-plot"
    plot_path = tmp_path / output_name / "augmented-data.png"
    plot_path.parent.mkdir()
    plot_path.write_bytes(b"stale plot")

    _prepare_collection(tmp_path, output_name)

    assert not plot_path.exists()


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"children": [{"n": 1}]},
        {
            "children": [{"n": 0}],
            "n_time_points": 2,
            "noise_std": _additive({"biomass": 0.1}),
        },
        {
            "children": [{"n": 1}],
            "n_time_points": 1,
            "noise_std": _additive({"biomass": 0.1}),
        },
        {
            "children": [{"n": 1}],
            "n_time_points": 2,
            "noise_std": {},
        },
        {
            "children": [{"n": 1}],
            "n_time_points": 2,
            "noise_std": _additive({"biomass": 0.1}),
            "noise_model": "add",
        },
        {
            "children": [{"n": 1}],
            "n_time_points": 2,
            "min_spacing_fraction": 0.0,
            "noise_std": _additive({"biomass": 0.1}),
        },
        {
            "children": [{"n": 1}],
            "n_time_points": 2,
            "min_spacing_fraction": True,
            "noise_std": _additive({"biomass": 0.1}),
        },
        {
            "children": [{"n": 1}],
            "n_time_points": 2,
            "min_spacing_fraction": 1.1,
            "noise_std": _additive({"biomass": 0.1}),
        },
        {
            "children": [{"n": 1}],
            "n_time_points": 2,
            "noise_std": _additive({"biomass": -0.1}),
        },
        {
            "children": [{"n": 1}],
            "n_time_points": 2,
            "noise_std": _additive({"biomass": float("nan")}),
        },
        {
            "children": [{"n": 1}],
            "n_time_points": 2,
            "noise_std": _additive({"biomass": 0.1}),
            "add_noise_to_initial_state": "measured",
        },
        *(
            {"children": [{"n": 1}], "n_time_points": 2, "noise_std": noise_std}
            for noise_std in (
                0.05,
                {"biomass": 0.05},
                {"multiplicative": {}, "additive": {}},
                {"multiplicative": True},
                {"multiplicative": {"*": -0.1}},
                {"additive": float("inf")},
            )
        ),
    ],
)
def test_invalid_config_fails_fast(config):
    with pytest.raises(ValidationError):
        AugmentationConfig.model_validate(config)


def test_augmentation_defaults_allow_zero_noise():
    config = AugmentationConfig.model_validate(
        {
            "children": [{"n": 1}],
            "n_time_points": 2,
            "noise_std": _additive({"biomass": 0.0}),
        }
    )

    assert config.add_noise_to_initial_state is True
    assert config.min_spacing_fraction == 0.1
    assert not config.noise_std.is_noised("biomass")


def test_degenerate_parent_time_range_fails_fast():
    collection = _collection()
    collection.processes["p1"].time_axis.end = 0.0

    with pytest.raises(ValueError, match="p1: cannot augment a degenerate time range"):
        augment_process_collection(collection, _config())


@pytest.mark.parametrize("points", ["spline", "measurements"])
@pytest.mark.parametrize("window_fraction", [1.0, 0.5])
def test_initial_state_noise_is_added_to_the_points_trajectory(points, window_fraction):
    """``False`` leaves the start on the spline or the measurement, ``True`` noises
    it like the other points, and a mapping sets it per state."""
    noise_std = 0.01
    collection = _window_collection()
    parent = collection.processes["p1"]
    # Smoothed, so that the spline does not pass through the measurements.
    parent.process_variables["ratio"].values = _spline(_RATIO_VALUES)
    parent.reactor_medium.components["biomass"].concentration = _spline(_BIOMASS_VALUES)
    parent_series = {name: _state_series(parent, name) for name in ("biomass", "ratio")}
    config = _window_config(
        points=points,
        n_time_points=5 if points == "spline" else None,
        children=[{"n": 4, "window_fraction": window_fraction}],
        noise_std=_additive({"biomass": noise_std, "ratio": noise_std}),
        add_noise_to_initial_state={"biomass": False, "ratio": True},
    )

    augment_process_collection(collection, config)

    for index, child in enumerate(_children(collection)):
        for name, start_is_noised in (("biomass", False), ("ratio", True)):
            series = _state_series(child, name)
            if points == "spline":
                base = np.asarray(parent_series[name].evaluate_many(series.times))
            else:
                base = np.asarray(parent_series[name].values)[
                    np.isin(parent_series[name].times, series.times)
                ]
            noise = noise_std * augmentation_module._rng(
                config.prepare.augmentation.seed, "p1", index, name, "values"
            ).standard_normal(base.shape)
            if not start_is_noised:
                noise[0] = 0.0
            np.testing.assert_allclose(series.values, base + noise, rtol=1e-12)


@pytest.mark.parametrize("add_noise_to_initial_state", [False, True])
def test_single_initial_state_noise_setting_applies_to_every_state(
    add_noise_to_initial_state,
):
    collection = _collection()
    parent = collection.processes["p1"]

    child = augment_process_collection(
        collection,
        _config(
            noise_std={"biomass": 0.01, "ratio": 0.01},
            add_noise_to_initial_state=add_noise_to_initial_state,
        ),
    ).processes["p1__aug_000"]

    for name in ("biomass", "ratio"):
        spline_start = float(_state_series(parent, name).evaluate(0.0))
        start = _state_series(child, name).values[0]
        assert (start != spline_start) == add_noise_to_initial_state


@pytest.mark.parametrize("add_noise_to_initial_state", [False, True])
def test_late_listed_trace_warns_about_extrapolated_start(add_noise_to_initial_state):
    collection = _collection()
    collection.processes["p1"].process_variables["ratio"].values = _late_spline(
        _RATIO_VALUES
    )

    with pytest.warns(
        UserWarning,
        match="spline for 'ratio' is extrapolated before its first observation",
    ) as caught:
        augment_process_collection(
            collection,
            _config(
                noise_std={"ratio": 0.7},
                add_noise_to_initial_state=add_noise_to_initial_state,
                n_children=3,
            ),
        )

    assert (
        sum("spline for 'ratio' is extrapolated" in str(w.message) for w in caught) == 1
    )


def test_measurement_children_do_not_warn_about_an_unused_extrapolated_start():
    collection = _window_collection()
    late = _late_spline(_RATIO_VALUES)
    parent = collection.processes["p1"]
    parent.process_variables["ratio"].values = late
    # Not noised, and first measured where the children start.
    parent.reactor_medium.components["product"].concentration = late
    config = _window_config(
        points="measurements",
        n_time_points=None,
        noise_std=_additive({"ratio": 0.1}),
        add_noise_to_initial_state=False,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        augment_process_collection(collection, config)

    for child in _children(collection):
        assert child.time_axis.start == late.times[0]
        assert _state_series(child, "ratio").values[0] == late.values[0]


@pytest.mark.parametrize("points", ["spline", "measurements"])
def test_late_unlisted_spline_trace_warns_about_implicit_extrapolation(points):
    collection = _window_collection()
    collection.processes["p1"].process_variables["ratio"].values = _late_spline(
        _RATIO_VALUES
    )
    config = _window_config(
        points=points, n_time_points=5 if points == "spline" else None
    )

    with pytest.warns(
        UserWarning,
        match="spline for 'ratio' is extrapolated before its first observation",
    ) as caught:
        augment_process_collection(collection, config)

    assert (
        sum("spline for 'ratio' is extrapolated" in str(w.message) for w in caught) == 1
    )


def test_augmentation_accepts_missing_process_metadata():
    collection = _collection()
    collection.processes["p1"].metadata = None

    augmented = augment_process_collection(collection, _config())

    assert augmented.processes["p1__aug_000"].metadata is None


def test_children_have_independent_deterministic_common_endpoint_grids():
    first = augment_process_collection(
        _collection(), _config(n_children=2, n_time_points=7)
    )
    second = augment_process_collection(
        _collection(), _config(n_children=2, n_time_points=7)
    )

    grids = []
    for child_index in range(2):
        name = f"p1__aug_{child_index:03d}"
        child = first.processes[name]
        other = second.processes[name]
        biomass = _state_series(child, "biomass")
        ratio = _state_series(child, "ratio")
        grids.append(np.asarray(biomass.times))

        assert isinstance(child, AugmentedBioProcess)
        assert child.parent_process == "p1"
        assert child.metadata.name == name
        assert len(biomass.times) == 7
        assert biomass.times[0] == 0.0
        assert biomass.times[-1] == 4.0
        assert np.all(np.diff(biomass.times) >= 0.1 * 4.0 / 6.0)
        np.testing.assert_array_equal(biomass.times, ratio.times)
        np.testing.assert_array_equal(
            biomass.times, _state_series(other, "biomass").times
        )
        np.testing.assert_array_equal(
            biomass.values, _state_series(other, "biomass").values
        )

    assert not np.array_equal(grids[0], grids[1])


@pytest.mark.parametrize(
    ("n_time_points", "t_end"),
    [(2, 4.0), (7, 0.007), (100, 4.0)],
)
def test_full_min_spacing_fraction_makes_child_grid_evenly_spaced(n_time_points, t_end):
    collection = _collection()
    collection.processes["p1"].time_axis.end = t_end
    child = augment_process_collection(
        collection,
        _config(n_time_points=n_time_points, min_spacing_fraction=1.0),
    ).processes["p1__aug_000"]

    np.testing.assert_array_equal(
        _state_series(child, "biomass").times,
        np.linspace(0.0, t_end, n_time_points),
    )


def test_child_grid_retries_sampling_event_near_misses():
    augmentation = _config(n_time_points=20).prepare.augmentation
    assert augmentation is not None
    first = augmentation_module._child_grid(augmentation, "p1", 0, 1.0, 0.0, 4.0)
    sampling_time = first[10] - 2e-4

    retried = augmentation_module._child_grid(
        augmentation,
        "p1",
        0,
        1.0,
        0.0,
        4.0,
        (sampling_time,),
    )

    assert not np.array_equal(retried, first)
    np.testing.assert_array_equal(
        retried,
        augmentation_module._child_grid(
            augmentation,
            "p1",
            0,
            1.0,
            0.0,
            4.0,
            (sampling_time,),
        ),
    )
    assert np.all(np.diff(retried) >= 0.1 * 4.0 / 19.0)
    deltas = retried - sampling_time
    assert not np.any((deltas > 0.0) & (deltas <= 4e-4))

    for allowed_sampling_time in (first[10], first[10] + 2e-4):
        np.testing.assert_array_equal(
            augmentation_module._child_grid(
                augmentation,
                "p1",
                0,
                1.0,
                0.0,
                4.0,
                (allowed_sampling_time,),
            ),
            first,
        )


def test_child_grid_sampling_event_retries_are_bounded(monkeypatch):
    augmentation = _config(n_time_points=20).prepare.augmentation
    assert augmentation is not None
    first = augmentation_module._child_grid(augmentation, "p1", 0, 1.0, 0.0, 4.0)
    monkeypatch.setattr(augmentation_module, "_MAX_GRID_ATTEMPTS", 1)

    with pytest.raises(ValueError, match="away from sampling-event near-misses"):
        augmentation_module._child_grid(
            augmentation,
            "p1",
            0,
            1.0,
            0.0,
            4.0,
            (first[10] - 2e-4,),
        )


def test_augmentation_passes_sampling_times_to_child_grid_retry():
    collection = _collection()
    augmentation = _config(n_time_points=20).prepare.augmentation
    assert augmentation is not None
    first = augmentation_module._child_grid(augmentation, "p1", 0, 1.0, 0.0, 4.0)
    sampling_time = first[10] - 2e-4
    collection.processes["p1"].volume.volume_changes["sample"] = Outflow(
        name="sample",
        unit="L",
        is_controlled=False,
        is_continuous=False,
        values=TimeSeries(times=[sampling_time], values=[-0.01]),
    )

    child = augment_process_collection(collection, _config(n_time_points=20)).processes[
        "p1__aug_000"
    ]
    deltas = np.asarray(_state_series(child, "biomass").times) - sampling_time

    assert not np.any((deltas > 0.0) & (deltas <= 4e-4))
    valid, message = validate_measurement_sampling_alignment(child)
    assert valid, message


def test_even_grid_allows_relative_rounding_at_nonzero_origin():
    augmentation = _config(
        n_time_points=20, min_spacing_fraction=1.0
    ).prepare.augmentation
    assert augmentation is not None

    grid = augmentation_module._child_grid(
        augmentation,
        parent_name="p1",
        child_index=0,
        window_fraction=1.0,
        t0=24.0,
        t_end=192.0,
    )

    np.testing.assert_array_equal(grid, np.linspace(24.0, 192.0, 20))


@pytest.mark.parametrize(
    ("n_time_points", "min_spacing_fraction", "t0", "t_end"),
    [
        # Points collapse onto identical timestamps (non-strict grid).
        (20, 0.1, 1e16, 1e16 + 16.0),
        (3, 0.1, 0.0, np.nextafter(0.0, 1.0)),
        # Points stay strictly increasing (11 distinct floats) yet the smallest
        # gap (2.0) falls below the requested minimum spacing (30/10 = 3.0): a
        # large origin cannot represent the even grid, so this must still fail.
        (11, 1.0, 1e16, 1e16 + 30.0),
        # Gaps are ~= the requested minimum (2.000001), but that minimum sits at
        # the timestamp resolution floor (~1 ULP at this origin), so the request
        # is not representable and must fail rather than emit ~1-ULP spacing.
        (11, 0.666667, 1e16, 1e16 + 30.0),
    ],
)
def test_unrepresentable_minimum_child_grid_spacing_fails_fast(
    n_time_points, min_spacing_fraction, t0, t_end
):
    augmentation = _config(
        n_time_points=n_time_points, min_spacing_fraction=min_spacing_fraction
    ).prepare.augmentation
    assert augmentation is not None

    with pytest.raises(
        ValueError,
        match="p1__aug_000: cannot represent the requested minimum child-grid spacing",
    ):
        augmentation_module._child_grid(
            augmentation,
            parent_name="p1",
            child_index=0,
            window_fraction=1.0,
            t0=t0,
            t_end=t_end,
        )


def test_child_grid_failure_leaves_collection_unchanged(monkeypatch):
    collection = _collection()

    def build_grid(augmentation, parent_name, child_index, window_fraction, *times):
        del parent_name, window_fraction
        t0, t_end, _ = times
        if child_index == 2:
            raise ValueError(
                "cannot represent the requested minimum child-grid spacing"
            )
        return np.linspace(t0, t_end, augmentation.n_time_points)

    monkeypatch.setattr(augmentation_module, "_child_grid", build_grid)

    with pytest.raises(ValueError, match="cannot represent the requested"):
        augment_process_collection(collection, _config(n_children=5))

    assert list(collection.processes) == ["p1"]


def test_late_child_failure_leaves_collection_unchanged(monkeypatch):
    collection = _collection()
    set_state_series = augmentation_module._set_state_series

    def fail_second_child(process, state_name, series):
        if process.metadata.name == "p1__aug_001":
            raise ValueError("failed to augment child")
        set_state_series(process, state_name, series)

    monkeypatch.setattr(augmentation_module, "_set_state_series", fail_second_child)

    with pytest.raises(ValueError, match="failed to augment child"):
        augment_process_collection(collection, _config(n_children=2))

    assert list(collection.processes) == ["p1"]


def test_children_preserve_physical_structure_without_sharing_objects():
    collection = _collection()
    parent = collection.processes["p1"]
    parent.volume.volume_changes["sample"] = Outflow(
        name="sample",
        unit="L",
        is_controlled=False,
        is_continuous=False,
        values=TimeSeries(times=[2.0], values=[-0.1]),
    )
    parent.volume.volume_changes["harvest"] = Outflow(
        name="harvest",
        unit="L",
        is_controlled=True,
        is_continuous=True,
        values=TimeSeries(times=[0.0, 4.0], values=[0.0, -0.1]),
        retention={"biomass": 0.25},
    )
    parent.volume.volume_changes["feed"] = Inflow(
        name="feed",
        unit="L",
        is_controlled=True,
        is_continuous=True,
        values=TimeSeries(times=[0.0, 4.0], values=[0.0, 0.2]),
        feed_medium=FeedMedium(name="feed", density=1.0, density_unit="kg/L"),
    )
    parent_biomass = np.asarray(_state_series(parent, "biomass").values).copy()

    augmented = augment_process_collection(collection, _config(n_children=2))
    first = augmented.processes["p1__aug_000"]
    second = augmented.processes["p1__aug_001"]

    for child in (first, second):
        assert child.volume is not parent.volume
        assert child.volume.initial_volume == parent.volume.initial_volume
        np.testing.assert_array_equal(
            child.volume.volume_changes["sample"].values.values,
            parent.volume.volume_changes["sample"].values.values,
        )
        assert child.volume.volume_changes["harvest"].retention == {"biomass": 0.25}
        assert child.volume.volume_changes["feed"].feed_medium.name == "feed"
        assert (
            child.process_variables["temperature"]
            is not (parent.process_variables["temperature"])
        )
        np.testing.assert_array_equal(
            child.process_variables["temperature"].values.values,
            parent.process_variables["temperature"].values.values,
        )

    assert _state_series(first, "biomass") is not _state_series(second, "biomass")
    np.testing.assert_array_equal(
        _state_series(parent, "biomass").values,
        parent_biomass,
    )


def test_listed_noise_includes_t0_and_unlisted_states_follow_three_way_rule():
    collection = _collection()
    parent = collection.processes["p1"]
    parent_product = deepcopy(_state_series(parent, "product"))
    child = augment_process_collection(
        collection,
        _config(),
    ).processes["p1__aug_000"]
    child_grid = np.asarray(_state_series(child, "biomass").times)

    biomass_base = np.asarray(
        _state_series(parent, "biomass").evaluate_many(child_grid)
    )
    child_biomass = np.asarray(_state_series(child, "biomass").values)
    assert child_biomass[0] != pytest.approx(biomass_base[0])

    ratio = _state_series(child, "ratio")
    np.testing.assert_array_equal(ratio.times, child_grid)
    np.testing.assert_allclose(
        ratio.values,
        _state_series(parent, "ratio").evaluate_many(child_grid),
    )
    np.testing.assert_array_equal(
        _state_series(child, "product").times, parent_product.times
    )
    np.testing.assert_array_equal(
        _state_series(child, "product").values,
        parent_product.values,
    )


def test_mixed_grid_child_round_trips_and_is_accepted_by_training_data_store(tmp_path):
    collection = augment_process_collection(_collection(), _config(n_time_points=6))
    prepared_json = tmp_path / "prepared.json"
    save_process_collection(collection, prepared_json)

    loaded = load_process_collection(prepared_json)
    child = loaded.processes["p1__aug_000"]
    assert isinstance(child, AugmentedBioProcess)
    assert child.parent_process == "p1"

    store = TrainingDataStore.from_json(
        prepared_json,
        target_source="combined",
    )

    child_index = store.process_order.index("p1__aug_000")
    assert int(store.n_measured[child_index]) > 6
    assert np.all(np.asarray(store.mask_measured[child_index, 0, :3]))


def test_resampled_modeled_states_drop_splines_but_controls_keep_them():
    collection = augment_process_collection(_collection(), _config())

    child = collection.processes["p1__aug_000"]
    assert len(_state_series(child, "biomass").times) == 6
    assert len(_state_series(child, "ratio").times) == 6
    assert _state_series(child, "biomass").poly is None
    assert _state_series(child, "ratio").poly is None
    assert _state_series(child, "temperature").poly is not None
    assert _state_series(collection.processes["p1"], "biomass").poly is not None


@pytest.mark.parametrize("state_name", ["temperature", "unknown"])
@pytest.mark.parametrize(
    "setting",
    ["noise_std.multiplicative", "noise_std.additive", "add_noise_to_initial_state"],
)
def test_settings_for_a_state_that_is_not_modeled_fail(setting, state_name):
    updates = {
        "noise_std.multiplicative": {
            "noise_std": {"multiplicative": {"*": 0.1, state_name: 0.1}}
        },
        "noise_std.additive": {
            "noise_std": {"multiplicative": 0.1, "additive": {state_name: 0.1}}
        },
        "add_noise_to_initial_state": {
            "add_noise_to_initial_state": {"*": True, state_name: False}
        },
    }[setting]

    with pytest.raises(
        ValueError, match=rf"{setting} names \['{state_name}'\].*not modeled states"
    ):
        augment_process_collection(_window_collection(), _window_config(**updates))


@pytest.mark.parametrize(
    ("noise_std", "uncovered"),
    [
        ({"multiplicative": {"biomass": 0.1}}, r"\['product', 'ratio'\]"),
        (
            {"multiplicative": {"biomass": 0.1}, "additive": {"ratio": 0.1}},
            r"\['product'\]",
        ),
    ],
)
def test_noise_std_must_cover_every_modeled_state(noise_std, uncovered):
    with pytest.raises(
        ValueError, match=rf"noise_std does not cover the modeled states {uncovered}"
    ):
        augment_process_collection(
            _window_collection(), _window_config(noise_std=noise_std)
        )


def test_initial_state_noise_must_cover_every_noised_state():
    noise_std = {"multiplicative": {"biomass": 0.1, "ratio": 0.1, "product": 0}}

    def augment(setting):
        return augment_process_collection(
            _window_collection(),
            _window_config(noise_std=noise_std, add_noise_to_initial_state=setting),
        )

    with pytest.raises(
        ValueError, match=r"does not cover the noised states \['ratio'\]"
    ):
        augment({"biomass": True})

    # `product` is not noised, so it needs no entry.
    collection = augment({"biomass": False, "*": True})
    parent = collection.processes["p1"]
    for child in _children(collection):
        for name, start_is_noised in (("biomass", False), ("ratio", True)):
            spline_start = float(_state_series(parent, name).evaluate(0.0))
            start = _state_series(child, name).values[0]
            assert (start != spline_start) == start_is_noised


def test_additive_noise_for_all_states_requires_one_unit():
    # `ratio` is dimensionless, the reactor components are in g/L.
    with pytest.raises(ValueError, match="different units.*'ratio': '-'"):
        augment_process_collection(
            _window_collection(), _window_config(noise_std={"additive": 0.1})
        )

    for additive in ({"*": 0.1, "ratio": 0.2}, {"*": 0, "biomass": 0.1}):
        augment_process_collection(
            _window_collection(), _window_config(noise_std={"additive": additive})
        )


@pytest.mark.parametrize("points", ["spline", "measurements"])
def test_noise_combines_multiplicative_and_additive_levels(points):
    """The standard deviation is ``sqrt((multiplicative * value)**2 + additive**2)``,
    and a named state replaces ``"*"``."""
    collection = _window_collection()
    config = _window_config(
        points=points,
        n_time_points=5 if points == "spline" else None,
        noise_std={
            "multiplicative": {"*": 0.03, "product": 0.0},
            "additive": {"biomass": 0.04, "product": 0.02},
        },
    )
    levels = {"biomass": (0.03, 0.04), "product": (0.0, 0.02), "ratio": (0.03, 0.0)}

    augment_process_collection(collection, config)

    for index, child in enumerate(_children(collection)):
        for name, (multiplicative, additive) in levels.items():
            series = _state_series(child, name)
            # Every state of this parent is 0.5 + 0.4 t.
            base = 0.5 + 0.4 * np.asarray(series.times)
            standard_normal = augmentation_module._rng(
                config.prepare.augmentation.seed, "p1", index, name, "values"
            ).standard_normal(base.shape)
            np.testing.assert_allclose(
                (np.asarray(series.values) - base) ** 2,
                ((multiplicative * base) ** 2 + additive**2) * standard_normal**2,
                rtol=1e-6,
                atol=1e-15,
            )


def test_multiplicative_noise_leaves_zeros_unchanged():
    child = augment_process_collection(
        _collection(zero_trace=True),
        _window_config(noise_std={"multiplicative": {"biomass": 0.5, "*": 0}}),
    ).processes["p1__aug_000"]

    np.testing.assert_array_equal(_state_series(child, "biomass").values, 0.0)


def _without_spline(collection: BioProcessCollection, name: str, times=_ROWS) -> None:
    """Replace a state of ``p1`` with raw measurements at ``times``."""
    parent = collection.processes["p1"]
    series = TimeSeries(times=times, values=0.5 + 0.4 * np.asarray(times))
    augmentation_module._set_state_series(parent, name, series)


def test_noised_state_needs_a_spline_only_with_spline_points():
    noise_std = {"multiplicative": 0.05}
    collection = _window_collection()
    _without_spline(collection, "product")

    with pytest.raises(ValueError, match="'product' requires a spline to be noised"):
        augment_process_collection(collection, _window_config(noise_std=noise_std))

    config = _window_config(
        points="measurements",
        n_time_points=None,
        children=_windows(0.5, n=8),
        noise_std=noise_std,
    )
    augment_process_collection(collection, config)
    for child in _children(collection):
        product = _state_series(child, "product")
        assert np.all(np.isin(product.times, _ROWS))
        assert np.all(np.asarray(product.values) != 0.5 + 0.4 * product.times)
        ok, results = validate_process(child)
        assert ok, [message for passed, message in results if not passed]


def test_state_without_spline_must_be_measured_where_children_can_start():
    def augment(children):
        collection = _window_collection()
        # Measured at 0, but not at the next time where the noised states are.
        _without_spline(collection, "product", _ROWS[[0, 2, 3, 6]])
        config = _window_config(
            points="measurements",
            n_time_points=None,
            children=children,
        )
        return augment_process_collection(collection, config)

    # The shortest window any group can draw decides how late a child can start.
    for children in (
        _windows(0.5),
        [{"n": 1}, *_windows(0.5)],
        _windows({"min": 0.5, "max": 1.0}),
    ):
        with pytest.raises(
            ValueError,
            match=r"'product' has no spline and no measurement at t=0\.666667",
        ):
            augment(children)

    # Full-length children only start at 0.
    for child in _children(augment([{"n": 4}])):
        np.testing.assert_array_equal(
            _state_series(child, "product").times, _ROWS[[0, 2, 3, 6]]
        )


def test_measurement_times_of_states_without_spline_are_rows():
    collection = _window_collection(_ROWS[::2], _ROWS[::2])
    _without_spline(collection, "product", _ROWS)
    config = _window_config(
        points="measurements", n_time_points=None, children=_windows(1 / 6, n=8)
    )
    augment_process_collection(collection, config)

    # The first row after each start is one that only `product` has.
    for child in _children(collection):
        span = child.time_axis.end - child.time_axis.start
        assert span == pytest.approx(_ROWS[1])


def test_state_without_noise_does_not_limit_measurement_starts():
    def starts(product_level):
        collection = _window_collection(product_times=_ROWS[::3])
        config = _window_config(
            points="measurements",
            n_time_points=None,
            children=_windows(0.5, n=40),
            noise_std={"multiplicative": {"*": 0.05, "product": product_level}},
        )
        augment_process_collection(collection, config)
        return {child.time_axis.start for child in _children(collection)}

    assert starts(0.05) == set(_ROWS[[0, 3]])
    assert starts(0) == set(_ROWS[:4])


def test_hook_runs_for_every_state_augmentation_sets():
    seen = set()

    def hook(*, state_name, augmented_values, **_):
        seen.add(state_name)
        return augmented_values + 1.0

    collection = _collection()
    product = _state_series(collection.processes["p1"], "product")
    augment_process_collection(collection, _config(), hook)

    # `ratio` is not noised; `product` has no spline and is copied.
    assert seen == {"biomass", "ratio"}
    child = collection.processes["p1__aug_000"]
    np.testing.assert_array_equal(
        _state_series(child, "product").values, product.values
    )


def test_zero_noise_std_only_resamples_time():
    collection = _collection()
    parent_series = _state_series(collection.processes["p1"], "biomass")
    child = augment_process_collection(
        collection,
        _config(
            noise_std={"biomass": 0.0},
        ),
    ).processes["p1__aug_000"]
    child_series = _state_series(child, "biomass")

    np.testing.assert_allclose(
        child_series.values,
        parent_series.evaluate_many(child_series.times),
    )


def test_identically_zero_parent_trace_receives_noise():
    child = augment_process_collection(
        _collection(zero_trace=True),
        _config(
            noise_std={"biomass": 10.0},
            add_noise_to_initial_state=True,
        ),
    ).processes["p1__aug_000"]

    assert np.any(np.asarray(_state_series(child, "biomass").values) > 0.0)


def test_spline_only_identically_zero_parent_trace_receives_noise():
    collection = _collection(zero_trace=True)
    component = collection.processes["p1"].reactor_medium.components["biomass"]
    component.concentration = replace(
        component.concentration,
        times=None,
        values=None,
    )

    child = augment_process_collection(
        collection,
        _config(
            noise_std={"biomass": 10.0},
            add_noise_to_initial_state=True,
        ),
    ).processes["p1__aug_000"]

    assert np.any(np.asarray(_state_series(child, "biomass").values) > 0.0)


def test_custom_hook_can_preserve_zero_trace_after_builtin_clipping(tmp_path):
    custom_py = _write_custom_module(
        tmp_path,
        "preserve-zero-trace",
        "import numpy as np",
        "",
        "def augment_state_values(*, base_values, augmented_values, **_):",
        "    assert np.all(augmented_values >= 0.0)",
        "    if np.all(base_values == 0.0):",
        "        return base_values",
        "    return augmented_values",
    )
    prepared = _prepare_collection(
        tmp_path,
        "preserved-zero-trace",
        collection=_collection(zero_trace=True),
        augmentation=_augmentation_dict(children=[{"n": 1}]),
        custom_py=custom_py,
    )

    child = prepared.processes["p1__aug_000"]
    np.testing.assert_array_equal(_state_series(child, "biomass").values, 0.0)
    assert (
        prepared.metadata["hybrax.train"]["transform_hooks"]["augment_state_values"]
        == "augment_state_values"
    )


def test_custom_hook_receives_unmodified_spline_base_values():
    collection = _collection()
    parent_series = _state_series(collection.processes["p1"], "biomass")
    captured = {}

    def capture_values(*, state_name, base_values, augmented_values, **_):
        if state_name == "biomass":
            captured["base"] = base_values
            captured["augmented"] = augmented_values
        return augmented_values

    child = augment_process_collection(
        collection,
        _config(noise_std={"biomass": 0.01}, add_noise_to_initial_state=False),
        capture_values,
    ).processes["p1__aug_000"]
    child_times = _state_series(child, "biomass").times

    np.testing.assert_array_equal(
        captured["base"],
        parent_series.evaluate_many(child_times),
    )
    assert captured["augmented"][0] == captured["base"][0]
    assert np.all(captured["augmented"][1:] != captured["base"][1:])


def test_custom_hook_shape_failure_does_not_add_children():
    collection = _collection()

    def wrong_shape(**_):
        return np.zeros(1)

    with pytest.raises(ValueError, match="returned shape.*expected"):
        augment_process_collection(collection, _config(), wrong_shape)

    assert list(collection.processes) == ["p1"]


@pytest.mark.parametrize("nonfinite", [np.nan, np.inf])
def test_custom_hook_nonfinite_failure_does_not_add_children(nonfinite):
    collection = _collection()

    def return_nonfinite(*, augmented_values, **_):
        return np.full_like(augmented_values, nonfinite)

    with pytest.raises(ValueError, match="returned non-finite values"):
        augment_process_collection(collection, _config(), return_nonfinite)

    assert list(collection.processes) == ["p1"]


def test_additive_noise_preserves_signed_process_variables():
    collection = _collection()
    collection.processes["p1"].process_variables["ratio"].values = _spline(
        [-1.5, -1.2, -0.9, -0.6, -0.3, -0.1, -0.05]
    )
    child = augment_process_collection(
        collection,
        _config(
            noise_std={"ratio": 0.2},
            add_noise_to_initial_state=True,
        ),
    ).processes["p1__aug_000"]

    assert np.any(np.asarray(_state_series(child, "ratio").values) < 0.0)


def test_additive_noise_clips_at_zero():
    collection = _collection()
    child = augment_process_collection(
        collection,
        _config(noise_std={"biomass": 1_000.0}),
    ).processes["p1__aug_000"]

    assert np.any(np.asarray(_state_series(child, "biomass").values) == 0.0)


def test_reactor_medium_spline_warns_and_augmented_values_are_clipped():
    collection = _collection()
    collection.processes["p1"].reactor_medium.components[
        "biomass"
    ].concentration = _dipping_spline()

    with pytest.warns(
        UserWarning,
        match="spline for reactor-medium component 'biomass' evaluated below zero",
    ):
        child = augment_process_collection(
            collection,
            _config(noise_std={"ratio": 0.7}, n_time_points=2),
        ).processes["p1__aug_000"]

    values = np.asarray(_state_series(child, "biomass").values)
    assert np.all(values >= 0.0)


def test_mostly_nonnegative_process_variable_spline_dip_warns():
    collection = _collection()
    collection.processes["p1"].process_variables["ratio"].values = _dipping_spline()

    with pytest.warns(
        UserWarning,
        match="spline for process variable 'ratio' evaluated below zero",
    ):
        augment_process_collection(collection, _config())


def test_process_variable_with_half_nonnegative_observations_does_not_warn():
    collection = _collection()
    collection.processes["p1"].process_variables["ratio"].values = _spline(
        [-1.0, -1.0, 1.0, 1.0],
        smoothing_s=0.0,
    )

    with warnings.catch_warnings(record=True) as caught:
        augment_process_collection(collection, _config())

    assert not caught


def test_generated_child_name_collision_fails_fast():
    collection = _collection()
    collection.processes["p1__aug_000"] = deepcopy(collection.processes["p1"])

    with pytest.raises(ValueError, match="generated augmented process already exists"):
        augment_process_collection(collection, _config())


def test_prepared_children_round_trip_with_stable_values_and_content_hash(tmp_path):
    first = _prepare_collection(
        tmp_path,
        "prepared-first",
        augmentation=_augmentation_dict(),
    )
    second = _prepare_collection(
        tmp_path,
        "prepared-second",
        augmentation=_augmentation_dict(),
    )
    reloaded = load_process_collection(tmp_path / "prepared-first" / "prepared.json")

    child = reloaded.processes["p1__aug_000"]
    assert isinstance(child, AugmentedBioProcess)
    assert child.parent_process == "p1"
    np.testing.assert_array_equal(
        _state_series(first.processes["p1__aug_001"], "biomass").values,
        _state_series(second.processes["p1__aug_001"], "biomass").values,
    )
    assert (
        first.metadata["hybrax.train"]["provenance"]["content_hash"]
        == second.metadata["hybrax.train"]["provenance"]["content_hash"]
    )


def test_prepare_records_augmented_provenance(tmp_path):
    prepared = _prepare_collection(
        tmp_path,
        "prepared-provenance",
        augmentation=_augmentation_dict(children=[{"n": 1}]),
    )
    metadata = prepared.metadata["hybrax.train"]
    child_provenance = metadata["semantics_provenance"]["processes"]["p1__aug_000"]

    assert child_provenance["raw"] is None
    assert child_provenance["changed_by_hooks"] == ["augmentation"]
    assert set(metadata["transform_hooks"]) == {"transform_process_collection"}
    assert _build_fold_groups(prepared) == (("p1", ("p1", "p1__aug_000")),)


def test_prepare_handles_transform_added_process_provenance(tmp_path):
    custom_py = _write_custom_module(
        tmp_path,
        "add-process",
        "from copy import deepcopy",
        "",
        "def transform_process_collection(collection, config):",
        "    added = deepcopy(collection.processes['p1'])",
        "    added.metadata.name = 'added'",
        "    collection.processes = {",
        "        'added': added, **collection.processes",
        "    }",
        "    return collection",
    )
    prepared = _prepare_collection(
        tmp_path,
        "prepared-added-process",
        custom_py=custom_py,
    )
    provenance = prepared.metadata["hybrax.train"]["semantics_provenance"]["processes"][
        "added"
    ]

    assert provenance["raw"] is None
    assert provenance["changed_by_hooks"] == ["transform_process_collection"]


def test_transform_created_augmented_process_is_attributed_to_transform(tmp_path):
    custom_py = _write_custom_module(
        tmp_path,
        "add-augmented-process",
        "from copy import deepcopy",
        "from hybrax.format.dataclasses import AugmentedBioProcess",
        "",
        "def transform_process_collection(collection, config):",
        "    parent = collection.processes['p1']",
        "    copied = deepcopy(parent)",
        "    copied.metadata.name = 'transform_child'",
        "    collection.processes['transform_child'] = AugmentedBioProcess(",
        "        **vars(copied), parent_process='p1'",
        "    )",
        "    return collection",
    )
    prepared = _prepare_collection(
        tmp_path,
        "prepared-transform-augmented-process",
        custom_py=custom_py,
    )
    provenance = prepared.metadata["hybrax.train"]["semantics_provenance"]["processes"][
        "transform_child"
    ]

    assert provenance["raw"] is None
    assert provenance["changed_by_hooks"] == ["transform_process_collection"]


def test_prepare_rejects_ambiguous_copied_rename_tags(tmp_path):
    custom_py = _write_custom_module(
        tmp_path,
        "ambiguous-tags",
        "from copy import deepcopy",
        "",
        "def transform_process_collection(collection, config):",
        "    process = collection.processes.pop('p1')",
        "    first = deepcopy(process)",
        "    first.metadata.name = 'first'",
        "    process.metadata.name = 'second'",
        "    collection.processes = {'first': first, 'second': process}",
        "    return collection",
    )

    with pytest.raises(ValueError, match="ambiguous pre-transform provenance tag"):
        _prepare_collection(
            tmp_path,
            "prepared-ambiguous-tags",
            custom_py=custom_py,
        )


def test_prepare_rejects_invalid_augmented_parent_reference(tmp_path):
    custom_py = _write_custom_module(
        tmp_path,
        "invalid-parent",
        "from hybrax.format.dataclasses import AugmentedBioProcess",
        "",
        "def transform_process_collection(collection, config):",
        "    process = collection.processes.pop('p1')",
        "    process.metadata.name = 'child'",
        "    collection.processes['child'] = AugmentedBioProcess(",
        "        **vars(process), parent_process='missing'",
        "    )",
        "    return collection",
    )

    with pytest.raises(ValueError, match="augmented parent validation failed"):
        _prepare_collection(
            tmp_path,
            "prepared-invalid-parent",
            custom_py=custom_py,
        )


# --- Window children -------------------------------------------------------


def _window_collection(
    biomass_times: np.ndarray = _ROWS, product_times: np.ndarray = _ROWS
) -> BioProcessCollection:
    """A fed-batch parent on [0, 4] whose modeled states all have splines."""
    collection = _collection()
    parent = collection.processes["p1"]

    def spline_at(times):
        return fit_timeseries_spline(
            TimeSeries(times=times, values=0.5 + 0.4 * times), smoothing_s=0.0
        )

    parent.reactor_medium.components["biomass"].concentration = spline_at(biomass_times)
    parent.reactor_medium.components["product"].concentration = spline_at(product_times)
    parent.process_variables["ratio"].values = spline_at(biomass_times)
    feed_times = np.linspace(0.0, 4.0, 9)
    parent.volume.volume_changes["feed"] = Inflow(
        name="feed",
        unit="L",
        is_controlled=True,
        is_continuous=True,
        values=fit_timeseries_spline(
            TimeSeries(times=feed_times, values=0.02 * feed_times), smoothing_s=0.0
        ),
        feed_medium=FeedMedium(
            name="feed",
            components={
                "product": FeedMediumComponent("product", "g/L", StaticVariable(1.0))
            },
        ),
    )
    parent.volume.volume_changes["sample"] = Outflow(
        name="sample",
        unit="L",
        is_controlled=False,
        is_continuous=False,
        values=TimeSeries(times=[1.0, 2.0, 3.0], values=[-0.01] * 3),
    )
    return collection


def _window_config(**updates) -> RunConfig:
    fields = {
        "seed": 3,
        "children": [{"n": 12}],
        "n_time_points": 5,
        "noise_std": _additive({"biomass": 0.05}),
    } | updates
    return RunConfig(
        prepare=PrepareConfig(
            raw_input=Path("unused.json"),
            augmentation=AugmentationConfig.model_validate(fields),
        )
    )


def _windows(window_fraction, n: int = 2) -> list[dict]:
    return [{"n": n, "window_fraction": window_fraction}]


def _children(collection: BioProcessCollection) -> list[AugmentedBioProcess]:
    return [
        process
        for process in collection.processes.values()
        if isinstance(process, AugmentedBioProcess)
    ]


def test_full_run_children_match_golden_values():
    """Golden values: a full-run child's grid and noise do not depend on windows."""
    collection = augment_process_collection(
        _collection(),
        _config(n_children=2, n_time_points=4, add_noise_to_initial_state=False),
    )
    expected = {
        "p1__aug_000": (
            [0.0, 0.8796399761537561, 3.582259030852644, 4.0],
            [0.4075355686625388, 0.0, 1.6912750456077346, 2.5167613601634455],
            [0.8047619047619047, 0.888433213021847, 1.2183331500356347],
        ),
        "p1__aug_001": (
            [0.0, 0.6399851923642588, 2.829319084836695, 4.0],
            [
                0.4075355686625388,
                0.22930480721156032,
                1.1284264760479725,
                2.054210413811627,
            ],
            [0.8047619047619047, 0.8665988678827143, 1.0959124153676614],
        ),
    }

    for name, (times, biomass, ratio) in expected.items():
        child = collection.processes[name]
        np.testing.assert_array_equal(_state_series(child, "biomass").times, times)
        np.testing.assert_array_equal(_state_series(child, "biomass").values, biomass)
        np.testing.assert_array_equal(_state_series(child, "ratio").values[:3], ratio)
        assert child.time_axis.start == 0.0
        assert child.time_axis.end == 4.0


@pytest.mark.parametrize(
    "window_fraction",
    [0.4, {"min": 0.2, "max": 0.6}],
)
def test_spline_windows_span_the_drawn_fraction(window_fraction):
    config = _window_config(children=[{"n": 12, "window_fraction": window_fraction}])
    collection = augment_process_collection(_window_collection(), config)
    again = augment_process_collection(_window_collection(), config)

    spans = []
    for child in _children(collection):
        times = np.asarray(_state_series(child, "biomass").times)
        span = times[-1] - times[0]
        spans.append(span)
        assert times.size == 5
        assert (child.time_axis.start, child.time_axis.end) == (times[0], times[-1])
        assert 0.0 <= times[0] and times[-1] <= 4.0
        np.testing.assert_array_equal(_state_series(child, "ratio").times, times)
        np.testing.assert_array_equal(
            times, _state_series(again.processes[child.metadata.name], "biomass").times
        )
    if isinstance(window_fraction, float):
        np.testing.assert_allclose(spans, window_fraction * 4.0, rtol=1e-12)
    else:
        assert 0.2 * 4.0 <= min(spans) and max(spans) <= 0.6 * 4.0
        assert np.ptp(spans) > 0.1
    starts = [child.time_axis.start for child in _children(collection)]
    assert len(set(starts)) == len(starts)


def test_mixed_child_groups_keep_full_run_children_unchanged():
    groups = [
        {"n": 1, "window_fraction": 0.3},
        {"n": 1, "window_fraction": {"min": 0.5, "max": 0.7}},
        {"n": 1},
    ]
    windowed = augment_process_collection(
        _window_collection(),
        _window_config(
            children=groups,
        ),
    )
    full = augment_process_collection(
        _window_collection(), _window_config(children=[{"n": 3}])
    )

    spans = [
        child.time_axis.end - child.time_axis.start for child in _children(windowed)
    ]
    assert spans[0] == pytest.approx(0.3 * 4.0, rel=1e-12)
    assert 0.5 * 4.0 <= spans[1] <= 0.7 * 4.0
    for name in ("biomass", "ratio"):
        np.testing.assert_array_equal(
            _state_series(windowed.processes["p1__aug_002"], name).values,
            _state_series(full.processes["p1__aug_002"], name).values,
        )


def test_spline_window_child_is_a_crop_of_its_parent():
    collection = augment_process_collection(
        _window_collection(),
        _window_config(children=[{"n": 12, "window_fraction": 0.5}]),
    )
    parent = collection.processes["p1"]

    for child in _children(collection):
        start = child.time_axis.start
        feed = child.volume.volume_changes["feed"].values
        assert feed.values[0] == 0.0
        assert child.volume.initial_volume == pytest.approx(
            1.0
            + float(parent.volume.volume_changes["feed"].values.evaluate(start))
            - 0.01 * np.sum(np.asarray([1.0, 2.0, 3.0]) < start),
            rel=1e-12,
        )


def test_spline_window_shifts_past_sampling_near_misses_with_even_grid():
    config = _window_config(
        children=[{"n": 12, "window_fraction": 0.5}], min_spacing_fraction=1.0
    )
    augmentation = config.prepare.augmentation
    first = augmentation_module._child_grid(augmentation, "p1", 0, 0.5, 0.0, 4.0)
    sampling_time = first[2] - 1e-5

    grid = augmentation_module._child_grid(
        augmentation, "p1", 0, 0.5, 0.0, 4.0, (sampling_time,)
    )

    assert grid[0] != first[0]
    np.testing.assert_allclose(grid, np.linspace(grid[0], grid[0] + 2.0, 5))
    deltas = grid - sampling_time
    threshold = augmentation_module._SAMPLING_NEAR_MISS_REL_THRESHOLD * 2.0
    assert not np.any((deltas > 0.0) & (deltas <= threshold))


def test_deterministic_full_run_grid_fails_on_first_near_miss(monkeypatch):
    augmentation = _window_config(min_spacing_fraction=1.0).prepare.augmentation
    grid = augmentation_module._child_grid(augmentation, "p1", 0, 1.0, 0.0, 4.0)
    attempts = []
    grid_on_window = augmentation_module._grid_on_window

    def count_attempts(*args):
        attempts.append(args)
        return grid_on_window(*args)

    monkeypatch.setattr(augmentation_module, "_grid_on_window", count_attempts)

    with pytest.raises(ValueError, match="min_spacing_fraction < 1.0"):
        augmentation_module._child_grid(
            augmentation, "p1", 0, 1.0, 0.0, 4.0, (grid[1] - 1e-5,)
        )
    assert len(attempts) == 1


def test_measurement_windows_keep_parent_rows_up_to_first_full_reach():
    config = _window_config(
        points="measurements",
        n_time_points=None,
        children=[{"n": 40, "window_fraction": 0.5}],
    )
    collection = augment_process_collection(_window_collection(), config)

    starts = set()
    for child in _children(collection):
        start = child.time_axis.start
        times = np.asarray(_state_series(child, "biomass").times)
        starts.add(start)
        assert np.all(np.isin(times, _ROWS))
        # The window [start, start + 2] keeps every row in it.
        np.testing.assert_array_equal(
            times, _ROWS[(_ROWS >= start) & (_ROWS <= start + 2.0 + 1e-12)]
        )
        assert child.time_axis.end == times[-1]
    # Starts up to 2.0, the first row whose window reaches 4.0; never later.
    assert starts == set(_ROWS[:4])


def test_full_measurement_windows_start_at_the_first_row():
    config = _window_config(points="measurements", n_time_points=None)
    collection = augment_process_collection(_window_collection(), config)

    for child in _children(collection):
        assert (child.time_axis.start, child.time_axis.end) == (0.0, 4.0)
        np.testing.assert_array_equal(_state_series(child, "biomass").times, _ROWS)


def test_measurement_window_reaches_the_next_row_across_a_gap():
    rows = np.asarray([0.0, 0.5, 3.5, 4.0])
    config = _window_config(
        points="measurements",
        n_time_points=None,
        children=[{"n": 30, "window_fraction": 0.1}],
    )
    collection = augment_process_collection(_window_collection(rows, rows), config)

    ends = {
        child.time_axis.start: child.time_axis.end for child in _children(collection)
    }
    # Window length 0.4: no window reaches 4.0, so starts run up to the last
    # row before it. No start has a row within 0.4 after it, so each window
    # reaches the next row.
    assert ends == {0.0: 0.5, 0.5: 3.5, 3.5: 4.0}


def test_measured_start_value_is_unnoised_and_missing_start_uses_spline():
    product_times = _ROWS[::2]
    collection = _window_collection(product_times=product_times)
    parent_biomass = _state_series(collection.processes["p1"], "biomass")
    parent_product = _state_series(collection.processes["p1"], "product")
    config = _window_config(
        points="measurements",
        n_time_points=None,
        children=[{"n": 12, "window_fraction": 0.5}],
        noise_std=_additive({"biomass": 0.5}),
        add_noise_to_initial_state=False,
    )
    augment_process_collection(collection, config)

    product_spline_starts = 0
    for child in _children(collection):
        start = child.time_axis.start
        biomass = _state_series(child, "biomass")
        measured = np.asarray(parent_biomass.values)[np.isin(_ROWS, biomass.times)]
        assert biomass.values[0] == measured[0]
        assert np.all(np.asarray(biomass.values)[1:] != measured[1:])
        product = _state_series(child, "product")
        assert product.times[0] == start
        if start not in product_times:
            product_spline_starts += 1
            assert product.values[0] == float(parent_product.evaluate(start))
    assert product_spline_starts > 0


def test_window_children_pass_prepare_validation(tmp_path):
    for name, augmentation in {
        "spline": _augmentation_dict(
            children=[{"n": 2, "window_fraction": {"min": 0.2, "max": 0.8}}],
        ),
        "measurements": _augmentation_dict(
            points="measurements",
            n_time_points=None,
            children=[{"n": 2, "window_fraction": 0.5}],
        ),
    }.items():
        collection = _prepare_collection(
            tmp_path,
            name,
            collection=_window_collection(),
            augmentation={k: v for k, v in augmentation.items() if v is not None},
        )
        assert any(process.time_axis.start > 0.0 for process in _children(collection))


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"children": _windows(0.0)}, "greater than 0"),
        ({"children": _windows(1.5)}, "less than or equal to 1"),
        ({"children": _windows(True)}, "valid number"),
        ({"children": _windows({"min": 0.0, "max": 0.5})}, "greater than 0"),
        ({"children": _windows({"min": 0.6, "max": 0.5})}, "must not exceed max"),
        (
            {"children": _windows({"min": 0.2, "max": 1.2})},
            "less than or equal to 1",
        ),
        (
            {"children": _windows({"min": 0.2, "max": 0.5, "mode": "x"})},
            "Extra inputs",
        ),
        ({"children": []}, "at least 1 item"),
        ({"children": {}}, "at least 1 item"),
        ({"children": {"p1": [{"n": 0}]}}, "greater than 0"),
        ({"children": {"p1": [{"window_fraction": 0.5}]}}, "Field required"),
        ({"points": "measurements"}, "leave n_time_points unset"),
        ({"n_time_points": None}, "requires n_time_points"),
        ({"points": "grid", "n_time_points": None}, "'spline' or 'measurements'"),
    ],
)
def test_invalid_window_config_fails_fast(updates, message):
    config = {
        "children": [{"n": 2}],
        "n_time_points": 3,
        "noise_std": _additive({"biomass": 0.1}),
    } | updates
    with pytest.raises(ValidationError, match=message):
        AugmentationConfig.model_validate(config)


@pytest.mark.parametrize(
    "updates",
    [
        {"children": _windows(0.5)},
        {"children": {"*": [{"n": 2}], "p1": []}},
        {"children": _windows(1.0), "min_spacing_fraction": 1.0},
        {
            "points": "measurements",
            "n_time_points": None,
            "children": [*_windows(0.5), *_windows({"min": 0.1, "max": 0.3})],
        },
    ],
)
def test_valid_window_config_is_accepted(updates):
    config = {
        "children": [{"n": 2}],
        "n_time_points": 3,
        "noise_std": _additive({"biomass": 0.1}),
    } | updates
    AugmentationConfig.model_validate(config)


def _two_parent_collection() -> BioProcessCollection:
    """Parents ``p1`` and ``p2``, on [0, 4], with splines for every state."""
    collection = _window_collection()
    collection.processes["p2"] = _window_collection().processes["p1"]
    collection.processes["p2"].metadata.name = "p2"
    return collection


def _spans_by_parent(collection: BioProcessCollection) -> dict[str, list[float]]:
    spans: dict[str, list[float]] = {}
    for child in _children(collection):
        span = float(child.time_axis.end - child.time_axis.start)
        spans.setdefault(child.parent_process, []).append(round(span, 9))
    return spans


@pytest.mark.parametrize(
    ("children", "expected"),
    [
        (
            [{"n": 2, "window_fraction": 0.25}, {"n": 1}],
            {"p1": [1.0, 1.0, 4.0], "p2": [1.0, 1.0, 4.0]},
        ),
        (
            {"*": [{"n": 2, "window_fraction": 0.25}, {"n": 1}]},
            {"p1": [1.0, 1.0, 4.0], "p2": [1.0, 1.0, 4.0]},
        ),
        (
            {"*": [{"n": 2, "window_fraction": 0.25}], "p2": [{"n": 1}]},
            {"p1": [1.0, 1.0], "p2": [4.0]},
        ),
        ({"*": [{"n": 1}], "p1": []}, {"p2": [4.0]}),
        ({"p1": [{"n": 1, "window_fraction": 0.5}]}, {"p1": [2.0]}),
    ],
    ids=["list", "star", "named-replaces-star", "empty-list", "no-star"],
)
def test_children_config_selects_each_parents_groups(children, expected):
    collection = augment_process_collection(
        _two_parent_collection(), _window_config(children=children)
    )

    assert _spans_by_parent(collection) == expected


def test_children_for_an_unknown_parent_fail():
    config = _window_config(children={"*": [{"n": 1}], "p3": [{"n": 1}]})

    with pytest.raises(ValueError, match=r"not parents in the collection: \['p3'\]"):
        augment_process_collection(_two_parent_collection(), config)


def test_children_config_uses_renamed_parent_names(tmp_path):
    prepared = _prepare_collection(
        tmp_path,
        "renamed-children",
        augmentation=_augmentation_dict(children={"renamed_p1": [{"n": 1}]}),
        process_rename_map={"p1": "renamed_p1"},
    )

    assert list(prepared.processes) == ["renamed_p1", "renamed_p1__aug_000"]


def test_spline_requirements_follow_each_parents_own_children():
    """A parent without window children may lack a spline for an unnoised state,
    and one without any children may lack splines altogether."""
    windows = [{"n": 1, "window_fraction": 0.5}]

    def collection(without_spline: str) -> BioProcessCollection:
        result = _two_parent_collection()
        components = result.processes["p2"].reactor_medium.components
        components[without_spline].concentration = TimeSeries(times=_ROWS, values=_ROWS)
        return result

    full_run = _window_config(children={"*": windows, "p2": [{"n": 1}]})
    augmented = augment_process_collection(collection("product"), full_run)
    assert _spans_by_parent(augmented) == {"p1": [2.0], "p2": [4.0]}

    no_children = _window_config(children={"*": windows, "p2": []})
    augmented = augment_process_collection(collection("biomass"), no_children)
    assert _spans_by_parent(augmented) == {"p1": [2.0]}

    with pytest.raises(ValueError, match="p2: modeled state 'product' has no spline"):
        augment_process_collection(
            collection("product"), _window_config(children=windows)
        )


def test_windows_require_a_spline_for_every_modeled_state():
    config = _window_config(children=[{"n": 12, "window_fraction": 0.5}])

    with pytest.raises(ValueError, match="p1: modeled state 'product' has no spline"):
        augment_process_collection(_collection(), config)


@pytest.mark.parametrize("points", ["spline", "measurements"])
def test_constant_modeled_state_is_copied_and_cannot_be_noised(points):
    def augment(product_level):
        collection = _window_collection()
        components = collection.processes["p1"].reactor_medium.components
        components["product"].concentration = StaticVariable(0.3)
        config = _window_config(
            points=points,
            n_time_points=5 if points == "spline" else None,
            children=_windows(0.5, n=4),
            noise_std={"multiplicative": {"*": 0.05, "product": product_level}},
        )
        return augment_process_collection(collection, config)

    with pytest.raises(ValueError, match="'product' is constant and cannot be noised"):
        augment(0.05)

    for child in _children(augment(0)):
        assert _state_series(child, "product").value == 0.3
        ok, results = validate_process(child)
        assert ok, [message for passed, message in results if not passed]


def test_measurement_window_missing_start_clips_bounded_pv_spline():
    collection = _window_collection()
    parent = collection.processes["p1"]
    pv_times = np.asarray([0.0, 1.0, 2.0, 3.0, 4.0])
    pv_values = np.asarray([0.1, 0.11, 1.0, 0.11, 0.1])
    parent.process_variables["ratio"] = ProcessVariable(
        name="ratio",
        unit="-",
        is_controlled=False,
        bounds=(0.0, 1.0),
        values=fit_timeseries_spline(
            TimeSeries(times=pv_times, values=pv_values), smoothing_s=0.0
        ),
    )
    config = _window_config(
        points="measurements",
        n_time_points=None,
        children=[{"n": 12, "window_fraction": 0.5}],
        noise_std=_additive({"biomass": 0.0}),
    )

    augment_process_collection(collection, config)

    for child in _children(collection):
        ok, results = validate_process(child)
        assert ok, [message for passed, message in results if not passed]
        ratio_vals = np.asarray(_state_series(child, "ratio").values)
        assert np.all((ratio_vals >= 0.0) & (ratio_vals <= 1.0))


def test_full_range_window_on_nonzero_start_preserves_endpoints():
    augmentation = _window_config(
        children=[{"n": 4, "window_fraction": {"min": 1.0, "max": 1.0}}],
    ).prepare.augmentation
    for t0 in (0.1, 0.3):
        grid = augmentation_module._child_grid(
            augmentation, "p1", 0, augmentation.children[0].window_fraction, t0, 4.0
        )
        assert grid[0] == t0
        assert grid[-1] == 4.0


def test_measurement_windows_handle_float_roundoff_at_time_axis_end():
    rows = np.arange(4) * 0.1  # final row is 0.30000000000000004 > 0.3
    collection = _window_collection(rows, rows)
    parent = collection.processes["p1"]
    parent.time_axis.end = 0.3
    parent.volume.volume_changes["feed"].values = fit_timeseries_spline(
        TimeSeries(times=rows, values=0.02 * rows), smoothing_s=0.0
    )
    parent.volume.volume_changes["sample"].values = TimeSeries(
        times=[0.1, 0.2, float(rows[-1])], values=[-0.01, -0.01, -0.01]
    )
    parent.process_variables["temperature"].values = TimeSeries(
        times=rows, values=np.full_like(rows, 30.0)
    )
    config = _window_config(
        points="measurements",
        n_time_points=None,
        children=[{"n": 12, "window_fraction": 1.0}],
        noise_std=_additive({"biomass": 0.0}),
    )

    augment_process_collection(collection, config)

    for child in _children(collection):
        assert child.time_axis.end == 0.3
        ok, results = validate_process(child)
        assert ok, [message for passed, message in results if not passed]


def test_spline_windows_clip_bounded_pv_values():
    collection = _window_collection()
    parent = collection.processes["p1"]
    pv_times = np.asarray([0.0, 1.0, 2.0, 3.0, 4.0])
    pv_values = np.asarray([0.1, 0.11, 1.0, 0.11, 0.1])
    parent.process_variables["ratio"] = ProcessVariable(
        name="ratio",
        unit="-",
        is_controlled=False,
        bounds=(0.0, 1.0),
        values=fit_timeseries_spline(
            TimeSeries(times=pv_times, values=pv_values), smoothing_s=0.0
        ),
    )
    config = _window_config(
        points="spline",
        n_time_points=2,
        children=[{"n": 12, "window_fraction": 0.5}],
        noise_std=_additive({"biomass": 0.0}),
    )

    augment_process_collection(collection, config)

    for child in _children(collection):
        ok, results = validate_process(child)
        assert ok, [message for passed, message in results if not passed]
        ratio_vals = np.asarray(_state_series(child, "ratio").values)
        assert np.all((ratio_vals >= 0.0) & (ratio_vals <= 1.0))


def test_measurement_window_bolus_start_uses_pre_event_spline_value():
    """A start without a measurement at a bolus jump must use the parent's
    left-limit (pre-bolus) spline value."""
    collection = _window_collection()
    parent = collection.processes["p1"]
    bolus_t = 2.0
    rows_b = np.asarray([0.0, bolus_t, 4.0])
    rows_p = np.asarray([0.0, 4.0])
    parent.reactor_medium.components["biomass"].concentration = TimeSeries(
        times=rows_b,
        values=np.asarray([1.0, 1.5, 2.0]),
        breaks=np.asarray([0.0, bolus_t, 4.0]),
        coeffs=np.asarray([[1.0, 0.25, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]]),
        segment_start_piece_idx=[0, 1],
        jump_times=[bolus_t],
    )
    parent.reactor_medium.components["product"].concentration = TimeSeries(
        times=rows_p,
        values=np.asarray([1.0, 4.0]),
        breaks=np.asarray([0.0, bolus_t, 4.0]),
        coeffs=np.asarray([[1.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0]]),
        segment_start_piece_idx=[0, 1],
        jump_times=[bolus_t],
    )
    config = _window_config(
        points="measurements",
        n_time_points=None,
        children=[{"n": 20, "window_fraction": 0.5}],
        noise_std=_additive({"biomass": 0.0}),
    )

    augment_process_collection(collection, config)

    bolus_children = [c for c in _children(collection) if c.time_axis.start == bolus_t]
    assert bolus_children
    for child in bolus_children:
        assert _state_series(child, "biomass").values[0] == pytest.approx(1.5)
        assert _state_series(child, "product").values[0] == pytest.approx(1.0)


@pytest.mark.parametrize("points", ["spline", "measurements"])
def test_window_children_clip_noisy_rmc_values_to_declared_upper_bound(points):
    collection = _window_collection()
    collection.processes["p1"].reactor_medium.components["biomass"].bounds = (0.0, 2.1)
    extra = {"n_time_points": 5} if points == "spline" else {"n_time_points": None}
    config = _window_config(
        points=points,
        children=[{"n": 12, "window_fraction": 0.5}],
        noise_std=_additive({"biomass": 0.2}),
        add_noise_to_initial_state=True,
        **extra,
    )

    augment_process_collection(collection, config)

    for child in _children(collection):
        vals = np.asarray(_state_series(child, "biomass").values)
        assert np.all((vals >= 0.0) & (vals <= 2.1))
        ok, results = validate_process(child)
        assert ok, [message for passed, message in results if not passed]


def test_spline_window_hook_receives_unclipped_base_values_and_noise_before_clip():
    collection = _window_collection()
    collection.processes["p1"].reactor_medium.components[
        "biomass"
    ].concentration = _dipping_spline()
    seen_min_base = []
    # Noise is small enough that a deep negative dip stays <= 0 after adding
    # noise, whereas clipping before noise would lift it above 0 whenever noise > 0.
    neg_augmented = []

    def hook(*, base_values, augmented_values, **_kw):
        seen_min_base.append(float(np.min(base_values)))
        deep_neg = base_values < -0.2
        if np.any(deep_neg):
            neg_augmented.extend(augmented_values[deep_neg].tolist())
        return augmented_values

    config = _window_config(
        points="spline",
        n_time_points=5,
        children=[{"n": 12, "window_fraction": 0.5}],
        noise_std=_additive({"biomass": 0.02}),
        add_noise_to_initial_state=True,
    )

    augment_process_collection(collection, config, augment_state_values=hook)

    assert min(seen_min_base) < -0.2
    assert neg_augmented and all(v == 0.0 for v in neg_augmented)


def test_prepare_measurements_window_plot_tolerates_float32_start_offset(tmp_path):
    """Mandatory prepare plotting must not require an exact axis-start sample
    in measurement window mode (e.g. float32-widened start timestamp)."""
    collection = _window_collection()
    parent = collection.processes["p1"]
    axis_start = 0.3
    rows = np.asarray([float(np.float32(0.3)), 1.0, 2.0, 3.0, 4.0])
    parent.time_axis.start = axis_start
    for name in ("biomass", "product"):
        parent.reactor_medium.components[name].concentration = fit_timeseries_spline(
            TimeSeries(times=rows, values=0.5 + 0.4 * rows), smoothing_s=0.0
        )
    parent.process_variables["ratio"].values = fit_timeseries_spline(
        TimeSeries(times=rows, values=0.5 + 0.4 * rows), smoothing_s=0.0
    )
    parent.process_variables["temperature"].values = TimeSeries(
        times=rows, values=np.full_like(rows, 30.0)
    )
    parent.volume.volume_changes["feed"].values = fit_timeseries_spline(
        TimeSeries(times=rows, values=0.02 * (rows - rows[0])), smoothing_s=0.0
    )

    prepared = _prepare_collection(
        tmp_path,
        "float32-start-measurements",
        collection=collection,
        augmentation={
            "seed": 0,
            "children": [{"n": 4, "window_fraction": 0.5}],
            "points": "measurements",
            "noise_std": _additive({"biomass": 0.05}),
        },
    )
    assert len(_children(prepared)) == 4


def test_measurement_windows_handle_mixed_endpoint_roundoff_without_collision():
    """Mixed timestamps within roundoff (e.g. np.arange*0.1 vs np.linspace at
    0.1, 0.2, 0.3) normalize endpoints and never produce 1-ULP windows."""
    rows_b = np.arange(4) * 0.1  # ends at 0.30000000000000004
    rows_p = np.linspace(0.0, 0.3, 4)  # 0.0, 0.09999999999999999, ..., 0.3
    for noised_state in ("product", "biomass"):
        collection = _window_collection(rows_b, rows_p)
        parent = collection.processes["p1"]
        parent.time_axis.end = 0.3
        parent.process_variables["ratio"].values = fit_timeseries_spline(
            TimeSeries(times=rows_p, values=0.5 + 0.4 * rows_p), smoothing_s=0.0
        )
        parent.volume.volume_changes["feed"].values = fit_timeseries_spline(
            TimeSeries(times=rows_p, values=0.02 * rows_p), smoothing_s=0.0
        )
        parent.volume.volume_changes["sample"].values = TimeSeries(
            times=[0.1, 0.2, 0.3], values=[-0.01, -0.01, -0.01]
        )
        parent.process_variables["temperature"].values = TimeSeries(
            times=rows_p, values=np.full_like(rows_p, 30.0)
        )
        config = _window_config(
            points="measurements",
            n_time_points=None,
            children=[{"n": 12, "window_fraction": 0.2}],
            noise_std=_additive({noised_state: 0.01}),
        )

        augment_process_collection(collection, config)

        for child in _children(collection):
            assert child.time_axis.end <= 0.3
            assert child.time_axis.end - child.time_axis.start >= 0.099
            ok, results = validate_process(child)
            assert ok, [message for passed, message in results if not passed]
        store = TrainingDataStore.from_collection(
            collection,
            target_variable_order=[noised_state],
            target_source="reactor_components",
        )
        assert np.all(np.asarray(store.n_measured) >= 2)


def test_measurement_windows_need_a_jointly_measured_start():
    collection = _window_collection()
    parent = collection.processes["p1"]
    parent.process_variables["ratio"].values = fit_timeseries_spline(
        TimeSeries(times=_ROWS[1::2], values=_ROWS[1::2]), smoothing_s=0.0
    )
    config = _window_config(
        points="measurements",
        n_time_points=None,
        noise_std=_additive({"biomass": 0.1, "ratio": 0.1}),
    )
    parent.reactor_medium.components["biomass"].concentration = fit_timeseries_spline(
        TimeSeries(times=_ROWS[::2], values=_ROWS[::2]), smoothing_s=0.0
    )

    with pytest.raises(ValueError, match="p1: no measurement time before the last"):
        augment_process_collection(collection, config)


# --- transform_augmented_child hook -------------------------------------------------


def _collection_with_constant(collection: BioProcessCollection) -> BioProcessCollection:
    for process in collection.processes.values():
        process.process_variables["g0"] = ProcessVariable.constant("g0", 0.0, "-")
    return collection


@pytest.mark.parametrize(
    "config",
    [
        _window_config(
            children=[{"n": 3, "window_fraction": 1.0}],
        ),
        _window_config(
            children=[{"n": 3, "window_fraction": 0.5}],
        ),
        _window_config(
            children=[{"n": 3, "window_fraction": 0.5}],
            points="measurements",
            n_time_points=None,
        ),
    ],
    ids=["full-length-spline", "window-spline", "measurements"],
)
def test_transform_augmented_child_runs_for_every_finished_child(config):
    collection = _collection_with_constant(_window_collection())
    parent = collection.processes["p1"]
    seen = []

    def hook(*, child, parent, config):
        del config
        # Every state value is final by the time the hook runs.
        seen.append(
            (
                child.metadata.name,
                child.parent_process,
                float(child.time_axis.start),
                np.asarray(_state_series(child, "biomass").values).copy(),
            )
        )
        child.process_variables["g0"].values.value = (
            child.time_axis.start - parent.time_axis.start
        )
        return child

    augment_process_collection(collection, config, None, hook)

    children = _children(collection)
    assert len(children) == 3
    assert [entry[0] for entry in seen] == [child.metadata.name for child in children]
    for (_, parent_name, start, biomass), child in zip(seen, children, strict=True):
        assert parent_name == "p1"
        np.testing.assert_array_equal(
            biomass, np.asarray(_state_series(child, "biomass").values)
        )
        assert child.constants["g0"].values.value == start - parent.time_axis.start
    # The parent itself is untouched by the hook.
    assert parent.constants["g0"].values.value == 0.0


def test_transform_augmented_child_result_replaces_the_child():
    """A hook returning a new object, not the one it was given, is honoured."""
    collection = _collection_with_constant(_window_collection())
    returned = {}

    def hook(*, child, parent, config):
        del parent, config
        replacement = replace(child, metadata=deepcopy(child.metadata))
        returned[child.metadata.name] = replacement
        return replacement

    augment_process_collection(
        collection,
        _window_config(
            children=[{"n": 2, "window_fraction": 0.5}],
        ),
        None,
        hook,
    )

    children = _children(collection)
    assert len(children) == 2
    for child in children:
        assert child is returned[child.metadata.name]
        assert child.parent_process == "p1"


def test_transform_augmented_child_sees_augment_state_values_results():
    """The per-child hook runs after the per-state hook, on its values."""
    collection = _collection_with_constant(_window_collection())
    seen = {}

    def augment_state_values(*, augmented_values, state_name, child_name, **_kwargs):
        del state_name
        return np.full_like(augmented_values, 7.0 + len(child_name))

    def hook(*, child, parent, config):
        del parent, config
        seen[child.metadata.name] = np.asarray(
            _state_series(child, "biomass").values
        ).copy()
        return child

    augment_process_collection(
        collection,
        _window_config(
            children=[{"n": 2, "window_fraction": 0.5}],
        ),
        augment_state_values,
        hook,
    )

    for child in _children(collection):
        expected = 7.0 + len(child.metadata.name)
        np.testing.assert_array_equal(seen[child.metadata.name], expected)


def test_transform_augmented_child_runs_before_the_collection_hook(tmp_path):
    custom_py = _write_custom_module(
        tmp_path,
        "child-then-collection",
        "from hybrax.format.dataclasses import ProcessVariable",
        "",
        "def transform_augmented_child(*, child, parent, config):",
        "    del config",
        "    child.process_variables['g0'] = ProcessVariable.constant(",
        "        'g0', child.time_axis.start - parent.time_axis.start, '-'",
        "    )",
        "    return child",
        "",
        "def transform_augmented_process_collection(collection, config):",
        "    del config",
        "    for name, process in collection.processes.items():",
        "        if name.endswith('__aug_000') or name.endswith('__aug_001'):",
        "            # Already set by the per-child hook, which runs first.",
        "            assert 'g0' in process.constants, name",
        "        else:",
        "            process.process_variables['g0'] = ProcessVariable.constant(",
        "                'g0', 0.0, '-'",
        "            )",
        "    return collection",
    )

    prepared = _prepare_collection(
        tmp_path,
        "augmented-child-hook",
        collection=_window_collection(),
        augmentation=_augmentation_dict(
            points="measurements",
            n_time_points=None,
            children=[{"n": 2, "window_fraction": 0.5}],
            noise_std=_additive({"biomass": 0.05}),
        ),
        custom_py=custom_py,
    )

    children = _children(prepared)
    assert len(children) == 2
    assert any(child.time_axis.start > 0.0 for child in children)
    for child in children:
        assert child.constants["g0"].values.value == child.time_axis.start
    assert prepared.processes["p1"].constants["g0"].values.value == 0.0
    hooks = prepared.metadata["hybrax.train"]["transform_hooks"]
    assert hooks["transform_augmented_child"] == "transform_augmented_child"


@pytest.mark.parametrize(
    ("hook_lines", "error", "message"),
    [
        (
            (
                "def transform_augmented_child(*, child, parent, config):",
                "    return None",
            ),
            TypeError,
            "transform_augmented_child must return an AugmentedBioProcess",
        ),
        (
            (
                "def transform_augmented_child(*, child, parent, config):",
                "    child.parent_process = 'somewhere_else'",
                "    return child",
            ),
            ValueError,
            r"p1__aug_000: transform_augmented_child changed parent_process",
        ),
        (
            (
                "def transform_augmented_child(*, child, parent, config):",
                "    child.metadata.name = 'something_else'",
                "    return child",
            ),
            ValueError,
            r"p1__aug_000: transform_augmented_child renamed the child",
        ),
    ],
    ids=["returns-none", "reparents-child", "renames-child"],
)
def test_invalid_child_hook_result_fails_prepare(tmp_path, hook_lines, error, message):
    with pytest.raises(error, match=message):
        _prepare_collection(
            tmp_path,
            "invalid-child-hook",
            augmentation=_augmentation_dict(children=[{"n": 1}]),
            custom_py=_write_custom_module(tmp_path, "invalid-child", *hook_lines),
        )

    assert not (tmp_path / "invalid-child-hook" / "prepared.json").exists()


@pytest.mark.parametrize(
    ("window_fraction", "with_hook", "with_constant", "expect_log"),
    [
        (0.5, False, True, True),
        (0.5, True, True, False),
        (1.0, False, True, False),
        (0.5, False, False, False),
    ],
    ids=[
        "mid-run-no-hook",
        "mid-run-with-hook",
        "full-run-no-hook",
        "mid-run-no-constants",
    ],
)
def test_mid_run_children_without_a_hook_log_their_inherited_constants(
    caplog, window_fraction, with_hook, with_constant, expect_log
):
    collection = _window_collection()
    if with_constant:
        collection = _collection_with_constant(collection)
    config = _window_config(
        children=[{"n": 4, "window_fraction": window_fraction}],
    )
    hook = (lambda *, child, parent, config: child) if with_hook else None

    with caplog.at_level("INFO", logger=augmentation_module.__name__):
        augment_process_collection(collection, config, None, hook)

    records = [
        record
        for record in caplog.records
        if "inherit its constants unchanged" in record.getMessage()
    ]
    assert len(records) == (1 if expect_log else 0)
    if expect_log:
        message = records[0].getMessage()
        assert "g0" in message
        assert "transform_augmented_child" in message


# --- transform_augmented_process_collection hook ------------------------------------


def _g0(process) -> float:
    pv = process.process_variables["g0"]
    assert pv.is_controlled
    assert isinstance(pv.values, StaticVariable)
    return pv.values.value


def test_transform_augmented_hook_tags_measurement_window_children(tmp_path):
    prepared = _prepare_collection(
        tmp_path,
        "augmented-transform-windows",
        collection=_window_collection(),
        augmentation={
            "seed": 0,
            "children": [{"n": 6, "window_fraction": 0.5}],
            "points": "measurements",
            "noise_std": _additive({"biomass": 0.05}),
        },
        custom_py=_write_custom_module(tmp_path, "g0", *_G0_HOOK),
    )

    children = _children(prepared)
    assert len(children) == 6
    assert any(child.time_axis.start > 0.0 for child in children)
    assert _g0(prepared.processes["p1"]) == 0.0
    for child in children:
        assert _g0(child) == child.time_axis.start
    metadata = prepared.metadata["hybrax.train"]
    assert metadata["transform_hooks"]["transform_augmented_process_collection"] == (
        "transform_augmented_process_collection"
    )
    for name in prepared.processes:
        assert "g0" in metadata["processes"][name]["name_controlled_PVs"]
    provenance = metadata["semantics_provenance"]["processes"]
    assert provenance["p1"]["changed_by_hooks"] == []
    assert provenance[children[0].metadata.name]["changed_by_hooks"] == ["augmentation"]
    assert (tmp_path / "augmented-transform-windows" / "augmented-data.png").is_file()
    reloaded = load_process_collection(
        tmp_path / "augmented-transform-windows" / "prepared.json"
    )
    for name, process in prepared.processes.items():
        assert _g0(reloaded.processes[name]) == _g0(process)


def test_transform_augmented_hook_runs_without_augmentation(tmp_path):
    prepared = _prepare_collection(
        tmp_path,
        "augmented-transform-plain",
        custom_py=_write_custom_module(tmp_path, "g0", *_G0_HOOK),
    )

    assert list(prepared.processes) == ["p1"]
    assert _g0(prepared.processes["p1"]) == 0.0
    metadata = prepared.metadata["hybrax.train"]
    assert "transform_augmented_process_collection" in metadata["transform_hooks"]
    assert metadata["processes"]["p1"]["name_controlled_PVs"] == ["g0", "temperature"]


def test_transform_augmented_hook_changes_are_attributed_to_it(tmp_path):
    collection = _collection()
    second = deepcopy(collection.processes["p1"])
    second.metadata.name = "p2"
    collection.processes["p2"] = second
    custom_py = _write_custom_module(
        tmp_path,
        "attributed",
        "from copy import deepcopy",
        "from dataclasses import replace",
        "",
        "def transform_augmented_process_collection(collection, config):",
        "    collection = deepcopy(collection)",
        "    extra = deepcopy(collection.processes['renamed_p1'])",
        "    extra.metadata.name = 'extra'",
        "    # Without a fitted spline, as the augmentation plot cannot draw it.",
        "    biomass = extra.reactor_medium.components['biomass']",
        "    biomass.concentration = replace(",
        "        biomass.concentration, breaks=None, coeffs=None,",
        "        segment_start_piece_idx=None,",
        "    )",
        "    collection.processes['extra'] = extra",
        "    for name in ('renamed_p1', 'p2', 'renamed_p1__aug_000'):",
        "        process = collection.processes[name]",
        "        product = process.reactor_medium.components['product']",
        "        product.concentration = replace(",
        "            product.concentration,",
        "            values=product.concentration.values + 0.01,",
        "        )",
        "    return collection",
    )
    prepared = _prepare_collection(
        tmp_path,
        "augmented-transform-attributed",
        collection=collection,
        augmentation=_augmentation_dict(),
        process_rename_map={"p1": "renamed_p1"},
        custom_py=custom_py,
    )

    provenance = prepared.metadata["hybrax.train"]["semantics_provenance"]["processes"]
    assert {name: entry["changed_by_hooks"] for name, entry in provenance.items()} == {
        "renamed_p1": [
            "transform_process_collection",
            "transform_augmented_process_collection",
        ],
        "renamed_p1__aug_000": [
            "augmentation",
            "transform_augmented_process_collection",
        ],
        "renamed_p1__aug_001": ["augmentation"],
        "p2": ["transform_augmented_process_collection"],
        "p2__aug_000": ["augmentation"],
        "p2__aug_001": ["augmentation"],
        "extra": ["transform_augmented_process_collection"],
    }
    assert provenance["renamed_p1"]["reactor_components_modified"] == ["product"]
    assert provenance["extra"]["raw"] is None


@pytest.mark.parametrize(
    ("hook_lines", "error", "message"),
    [
        (
            (
                "def transform_augmented_process_collection(collection, config):",
                "    collection.processes.clear()",
            ),
            TypeError,
            "transform_augmented_process_collection must return a BioProcessCollection",
        ),
        (
            ("def transform_process_collection(collection, config):", "    pass"),
            TypeError,
            "transform_process_collection must return a BioProcessCollection",
        ),
        (
            (
                "def transform_augmented_process_collection(collection, config):",
                "    del collection.processes['p1']",
                "    return collection",
            ),
            ValueError,
            "augmented parent validation failed",
        ),
        (
            (
                *_G0_HOOK[:-1],
                "    collection.processes['p1'].process_variables.pop('g0')",
                "    return collection",
            ),
            ValueError,
            "process variables differ from 'p1'",
        ),
    ],
    ids=["returns-none", "transform-returns-none", "drops-parent", "untagged-parent"],
)
def test_invalid_collection_hook_result_fails_prepare(
    tmp_path, hook_lines, error, message
):
    with pytest.raises(error, match=message):
        _prepare_collection(
            tmp_path,
            "invalid-hook",
            augmentation=_augmentation_dict(children=[{"n": 1}]),
            custom_py=_write_custom_module(tmp_path, "invalid", *hook_lines),
        )

    assert not (tmp_path / "invalid-hook" / "prepared.json").exists()


def test_transform_augmented_hook_removing_all_children_skips_plot(tmp_path):
    plot_path = tmp_path / "augmented-transform-no-children" / "augmented-data.png"
    plot_path.parent.mkdir()
    plot_path.write_bytes(b"stale plot")
    custom_py = _write_custom_module(
        tmp_path,
        "no-children",
        "def transform_augmented_process_collection(collection, config):",
        "    collection.processes = {'p1': collection.processes['p1']}",
        "    return collection",
    )

    prepared = _prepare_collection(
        tmp_path,
        "augmented-transform-no-children",
        augmentation=_augmentation_dict(),
        custom_py=custom_py,
    )

    assert list(prepared.processes) == ["p1"]
    assert not plot_path.exists()
