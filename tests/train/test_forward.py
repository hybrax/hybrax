"""Tests for the `hybrax forward` CLI path and forward harness plumbing.

These tests exercise the pieces that do not require a real trained model:

* the loss-table formatter,
* the metadata sidecar helpers,
* the CLI dispatch for `forward` (via monkeypatching ``forward_from_collection``),
* the sidecar write performed by ``_handle_train``,
* selective dense prediction export.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

import hybrax.train.harness as harness_module
from hybrax.format.dataclasses import (
    BioProcess,
    BioProcessCollection,
    BioProcessMetadata,
    FeedMedium,
    Inflow,
    Outflow,
    ReactorMedium,
    ReactorMediumComponent,
    TimeAxis,
    TimeSeries,
    Volume,
)
from hybrax.train import cli, forward_plotting, postprocessing
from hybrax.train import serialization as train_serialization
from hybrax.train.controls_store import ControlsStore
from hybrax.train.defaults import DefaultLossModule
from hybrax.train.forward_plotting import plot_forward_predictions
from hybrax.train.harness import (
    ForwardConfig,
    ForwardResult,
    compute_dense_exports,
    evaluate_trained_wrapper,
)
from hybrax.train.model_api import AffineScaler, RateModule, ReactionOutputs
from hybrax.train.training_data import TrainingDataStore
from hybrax.train.wrapper import HybridOdeWrapper, SaveOutputs


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("none", ()),
        ("parents", ("parent-2", "parent-1")),
        ("all", ("parent-2", "child", "parent-1")),
    ],
)
def test_select_prediction_processes_preserves_evaluation_order(mode, expected):
    evaluated = ("parent-2", "child", "parent-1")
    parents = ("parent-1", "parent-2")

    assert cli._select_prediction_processes(mode, evaluated, parents) == expected


def _stateless_wrapper() -> SimpleNamespace:
    """Stand-in trained wrapper; the mid-run latent guard reads n_latent."""
    return SimpleNamespace(reaction_module=SimpleNamespace(n_latent=0))


def test_select_prediction_processes_rejects_unknown_scope():
    with pytest.raises(ValueError, match="unknown prediction scope"):
        cli._select_prediction_processes("typo", ("p1",), ("p1",))


def test_evaluate_trained_wrapper_preserves_requested_order_and_labels(monkeypatch):
    store = SimpleNamespace(
        process_order=("train", "holdout"),
        augmentation_parents=(None, None),
        name_modeled_Inflows=("F",),
        name_modeled_Outflows=("S",),
    )
    wrapper = _stateless_wrapper()

    def fake_dense(trained_wrapper, received_store, process_names, **kwargs):
        assert trained_wrapper is wrapper
        assert received_store is store
        assert process_names == ("holdout", "train")
        assert kwargs["solver_use_jump_ts"] is False
        return (
            np.asarray([2.0, 1.0]),
            np.asarray([[20.0, 21.0], [10.0, 11.0]]),
            {"holdout": object(), "train": object()},
        )

    monkeypatch.setattr("hybrax.train.harness.compute_dense_exports", fake_dense)
    result = evaluate_trained_wrapper(
        wrapper,
        store,
        config=ForwardConfig(
            process_names=("holdout", "train"), solver_use_jump_ts=False
        ),
        target_names=("loss-b", "loss-a"),
        training_process_names=("train",),
    )

    assert result.process_names == ("holdout", "train")
    assert result.target_names == ("loss-b", "loss-a")
    assert result.training_process_names == ("train",)
    assert list(result.per_process_total_loss) == ["holdout", "train"]
    assert result.per_process_per_target_loss == {
        "holdout": (20.0, 21.0),
        "train": (10.0, 11.0),
    }
    assert list(result.dense_exports) == ["holdout", "train"]


def test_evaluate_trained_wrapper_skips_dense_solve_for_no_predictions(monkeypatch):
    store = SimpleNamespace(
        process_order=("p1",),
        name_modeled_Inflows=(),
        name_modeled_Outflows=(),
        Cin_controlled_Inflows=jnp.zeros((1, 0, 1)),
        Cin_modeled_Inflows=jnp.zeros((1, 0, 1)),
        retention_controlled_Outflows=jnp.zeros((1, 0, 1)),
        retention_modeled_Outflows=jnp.zeros((1, 0, 1)),
        gather_batch=lambda indices: SimpleNamespace(process_indices=indices),
    )
    monkeypatch.setattr(
        harness_module,
        "compute_dense_exports",
        lambda *_args, **_kwargs: pytest.fail("dense solve should be skipped"),
    )
    monkeypatch.setattr(
        harness_module,
        "_iter_batched_loss_outputs",
        lambda *_args, **_kwargs: iter(
            [
                (
                    ("p1",),
                    (
                        None,
                        np.asarray([[2.0]]),
                        np.asarray([2.0]),
                        None,
                        None,
                        None,
                    ),
                )
            ]
        ),
    )

    result = evaluate_trained_wrapper(
        _stateless_wrapper(),
        store,
        config=ForwardConfig(process_names=("p1",)),
        target_names=("loss",),
        prediction_process_names=(),
    )

    assert result.per_process_total_loss == {"p1": 2.0}
    assert result.dense_exports == {}


def test_evaluate_trained_wrapper_loss_only_batches_exclude_padding(monkeypatch):
    process_names = tuple(f"p{i}" for i in range(35))

    class _Store:
        process_order = process_names
        augmentation_parents = (None,) * 35
        name_modeled_Inflows = ()
        name_modeled_Outflows = ()
        Cin_controlled_Inflows = jnp.zeros((35, 0, 1))
        Cin_modeled_Inflows = jnp.zeros((35, 0, 1))
        retention_controlled_Outflows = jnp.zeros((35, 0, 1))
        retention_modeled_Outflows = jnp.zeros((35, 0, 1))

        @staticmethod
        def validate_control_support(process_names):
            del process_names

        @staticmethod
        def _gather_batch_rows(indices):
            return SimpleNamespace(process_indices=indices)

    seen_indices = []

    def fake_batched_loss(wrapper, batch, *args, **kwargs):
        del wrapper, args, kwargs
        indices = jnp.asarray(batch.process_indices)
        seen_indices.append(np.asarray(indices))
        return (
            jnp.mean(indices),
            indices[:, None],
            indices,
            None,
            None,
            None,
        )

    monkeypatch.setattr(harness_module, "_BATCHED_LOSS_FN_JIT", fake_batched_loss)
    monkeypatch.setattr(
        harness_module,
        "compute_dense_exports",
        lambda *_args, **_kwargs: pytest.fail("dense solve should be skipped"),
    )

    result = evaluate_trained_wrapper(
        _stateless_wrapper(),
        _Store(),
        config=ForwardConfig(process_names=process_names, solver_use_jump_ts=False),
        target_names=("loss",),
        prediction_process_names=(),
    )

    assert [len(indices) for indices in seen_indices] == [32, 32]
    np.testing.assert_array_equal(seen_indices[1][:3], [32, 33, 34])
    np.testing.assert_array_equal(seen_indices[1][3:], np.full(29, 34))
    assert list(result.per_process_total_loss) == list(process_names)
    assert list(result.per_process_total_loss.values()) == list(range(35))


# ---------------------------------------------------------------------------
# metadata sidecar helpers
# ---------------------------------------------------------------------------


def test_save_and_load_model_metadata_roundtrip(tmp_path: Path):
    meta = {
        "prepared_input": "/abs/path/prepared.json",
        "solver": {"rtol": 1e-5, "atol": 1e-7, "max_steps": 2048},
        "training_processes": ["p1", "p2"],
    }
    path = tmp_path / "trained_wrapper.meta.json"
    postprocessing.save_model_metadata(path, meta)
    strict_output = path.read_text(encoding="utf-8")
    assert json.loads(strict_output) == meta
    path.write_text("// model metadata\n" + strict_output, encoding="utf-8")

    loaded = postprocessing.load_model_metadata(path)
    assert loaded == meta


def test_save_model_metadata_normalizes_nonfinite_loss(tmp_path: Path):
    path = tmp_path / "trained_wrapper.meta.json"
    postprocessing.save_model_metadata(
        path, {"training": {"final_mean_loss": float("inf")}}
    )

    text = path.read_text(encoding="utf-8")
    assert "Infinity" not in text
    assert json.loads(text)["training"]["final_mean_loss"] is None


def test_load_model_metadata_missing_returns_empty(tmp_path: Path):
    assert postprocessing.load_model_metadata(tmp_path / "nope.json") == {}


# ---------------------------------------------------------------------------
# loss table formatter
# ---------------------------------------------------------------------------


def _make_forward_result(
    *,
    process_names=("p1", "p2"),
    target_names=("X", "S"),
    training_process_names=("p1",),
    per_process_total=None,
    per_process_per_target=None,
) -> ForwardResult:
    per_process_total = per_process_total or {"p1": 0.25, "p2": 0.75}
    per_process_per_target = per_process_per_target or {
        "p1": (0.1, 0.4),
        "p2": (0.3, 1.2),
    }
    return ForwardResult(
        trained_wrapper=None,
        store=None,
        process_names=tuple(process_names),
        target_names=tuple(target_names),
        name_modeled_Inflows=(),
        name_modeled_Outflows=(),
        training_process_names=tuple(training_process_names),
        per_process_total_loss=per_process_total,
        per_process_per_target_loss=per_process_per_target,
    )


def test_format_loss_table_has_expected_rows_columns():
    result = _make_forward_result()
    table_str, csv_rows = cli._format_loss_table(result)

    assert "LOSSES (forward evaluation)" in table_str
    assert "p1" in table_str
    assert "p2" in table_str
    assert "train" in table_str
    assert "holdout" in table_str
    # header + 2 data rows + total/train/holdout mean rows
    assert len(csv_rows) == 1 + 2 + 3
    header = csv_rows[0]
    assert header == ["process", "total", "X", "S", "split"]
    # mean row: total=(0.25+0.75)/2 = 0.5
    mean_row = next(row for row in csv_rows[1:] if row[0] == "total (mean)")
    assert mean_row[0] == "total (mean)"
    assert float(mean_row[1]) == pytest.approx(0.5)
    assert float(mean_row[2]) == pytest.approx(0.2)
    assert float(mean_row[3]) == pytest.approx(0.8)
    # train/holdout classification
    data_rows = {row[0]: row for row in csv_rows[1:] if "(mean)" not in row[0]}
    assert data_rows["p1"][-1] == "train"
    assert data_rows["p2"][-1] == "holdout"


def test_format_loss_table_all_holdout_when_training_empty():
    result = _make_forward_result(training_process_names=())
    _, csv_rows = cli._format_loss_table(result)
    for row in csv_rows[1:]:
        if "(mean)" in row[0]:
            continue
        assert row[-1] == "holdout"


def test_write_train_results_consumes_forward_result_without_reconstruction(
    monkeypatch, tmp_path
):
    result = _make_forward_result()
    exported = {}
    monkeypatch.setattr(
        cli,
        "forward_from_collection",
        lambda *_a, **_k: pytest.fail("redundant forward reconstruction called"),
    )
    monkeypatch.setattr(
        cli,
        "export_predictions_csv",
        lambda wrapper, dense, path, *, process_names: exported.update(
            wrapper=wrapper,
            dense=dense,
            path=path,
            process_names=process_names,
        ),
    )

    cli._write_train_results(
        output_dir=tmp_path,
        forward_result=result,
        prediction_processes=("p1", "p2"),
    )

    assert pd.read_csv(tmp_path / "losses.csv")["process"].iloc[:2].tolist() == [
        "p1",
        "p2",
    ]
    assert exported["process_names"] == ("p1", "p2")


def test_write_train_results_removes_stale_predictions_for_empty_scope(tmp_path):
    predictions_path = tmp_path / "predictions.csv"
    predictions_path.write_text("stale", encoding="utf-8")

    cli._write_train_results(
        output_dir=tmp_path,
        forward_result=_make_forward_result(),
        prediction_processes=(),
    )

    assert not predictions_path.exists()
    assert (tmp_path / "losses.csv").is_file()


# ---------------------------------------------------------------------------
# CLI: _handle_train writes a sidecar next to trained_wrapper.eqx
# ---------------------------------------------------------------------------


# NOTE: the old `trained_wrapper.meta.json` sidecar is replaced by the run-dir
# `config.json` (status + provenance). End-to-end coverage of that FAIR layout
# — config.json, content_hash, custom.py file_hash, resume, re-run guard — lives
# in tests/test_cli_run_dir.py.


# ---------------------------------------------------------------------------
# CLI: _handle_forward dispatch
# ---------------------------------------------------------------------------


class _DummyStore:
    process_order = ("p1", "p2", "p3")


def _make_fake_collection():
    return SimpleNamespace(
        processes={
            "p1": SimpleNamespace(),
            "p2": SimpleNamespace(),
            "p3": SimpleNamespace(),
        }
    )


def _stub_forward_result(**kwargs) -> ForwardResult:
    defaults = {
        "trained_wrapper": object(),
        "store": _DummyStore(),
        "process_names": ("p1", "p2"),
        "target_names": ("X", "S"),
        "name_modeled_Inflows": (),
        "name_modeled_Outflows": (),
        "training_process_names": ("p1", "p2"),
        "per_process_total_loss": {"p1": 0.1, "p2": 0.2},
        "per_process_per_target_loss": {"p1": (0.05, 0.15), "p2": (0.1, 0.3)},
    }
    defaults.update(kwargs)
    return ForwardResult(**defaults)


def _make_forward_run_dir(
    tmp_path: Path,
    *,
    processes=("p1", "p2"),
    targets=("X", "S"),
    target_source="reactor_components",
    solver=None,
) -> Path:
    """Build a minimal FAIR run dir (config.json + model/params.eqx) for the
    run-dir forward path. The collection load + forward sim are monkeypatched."""
    from hybrax.train.run_config import RunConfig
    from hybrax.train.serialization import run_config_to_jsonable

    solver = solver or {"max_steps": 2048, "rtol": 1e-5, "atol": 1e-7, "jump_ts": True}
    run_dir = tmp_path / "run"
    (run_dir / "model").mkdir(parents=True)
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "model" / "params.eqx").write_bytes(b"")
    (run_dir / "prepared.json").write_text("{}", encoding="utf-8")
    data: dict = {
        "prepared": str(run_dir / "prepared.json"),
        "target_source": target_source,
    }
    if processes is not None:
        data["processes"] = list(processes)
    if targets is not None:
        data["targets"] = list(targets)
    cfg = RunConfig.model_validate({"data": data, "solver": solver})
    (run_dir / "config.json").write_text(
        json.dumps({"status": "complete", "config": run_config_to_jsonable(cfg)}),
        encoding="utf-8",
    )
    return run_dir


_FORWARD_DEFAULT_SCALES: dict[str, jnp.ndarray] = {
    "SCALE_modeled_RMCs": jnp.ones(1),
    "SCALE_V_in_cumulative": jnp.asarray(1.0),
    "SCALE_modeled_Inflows_cumulative": jnp.ones(0),
    "SCALE_modeled_Outflows_cumulative": jnp.ones(0),
    "SCALE_controlled_Inflows_cumulative": jnp.ones(0),
    "SCALE_controlled_Inflows_rates": jnp.ones(0),
    "SCALE_controlled_Outflows_cumulative": jnp.ones(0),
    "SCALE_controlled_Outflows_rates": jnp.ones(0),
    "SCALE_controlled_Inflows_Cin": jnp.ones((0, 1)),
    "SCALE_controlled_PVs": jnp.ones(0),
    "SCALE_modeled_Inflows_Cin": jnp.ones((0, 1)),
    "SCALE_modeled_ReactionOde_rates": jnp.ones(1),
    "SCALE_modeled_Inflows_rates": jnp.ones(0),
    "SCALE_modeled_Outflows_rates": jnp.ones(0),
}


class _ConstantReactionModule(RateModule):
    SCL_specific_rates: jnp.ndarray
    SCL_Inflow_rates: jnp.ndarray
    aux: dict[str, jnp.ndarray] | None

    def __init__(
        self,
        specific_rates: jnp.ndarray,
        modeled_Inflows_rates: jnp.ndarray,
        auxiliary: dict[str, jnp.ndarray] | None = None,
        **scale_kwargs,
    ):
        super().__init__(**{**_FORWARD_DEFAULT_SCALES, **scale_kwargs})
        self.SCL_specific_rates = specific_rates
        self.SCL_Inflow_rates = modeled_Inflows_rates
        self.aux = auxiliary

    def __call__(self, t, inputs):
        del t, inputs
        return ReactionOutputs(
            SCL_modeled_ReactionOde_rates=self.SCL_specific_rates,
            SCL_modeled_Inflows_rates=self.SCL_Inflow_rates,
            SCL_modeled_Outflows_rates=jnp.zeros(0),
            auxiliary=self.aux,
        )


def _make_one_species_process(
    *,
    initial_volume: float = 1.0,
    sample_delta: float = -0.1,
    biomass_times: jnp.ndarray | None = None,
) -> BioProcess:
    biomass_times = (
        jnp.asarray([0.0, 2.0]) if biomass_times is None else jnp.asarray(biomass_times)
    )
    return BioProcess(
        metadata=BioProcessMetadata(name="p1", process_type="fed_batch"),
        time_axis=TimeAxis(unit="h", start=0.0, end=2.0, time_reference="start"),
        volume=Volume(
            initial_volume=initial_volume,
            unit="L",
            volume_changes={
                "sample_1": Outflow(
                    name="sample_1",
                    unit="L",
                    is_controlled=False,
                    is_continuous=False,
                    values=TimeSeries(
                        times=jnp.asarray([1.0]),
                        values=jnp.asarray([sample_delta]),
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
                    concentration=TimeSeries(
                        times=biomass_times,
                        values=jnp.ones_like(biomass_times),
                    ),
                ),
            },
        ),
        process_variables={},
    )


def _build_single_process_runtime(
    *,
    initial_volume: float = 1.0,
    sample_delta: float = -0.1,
    q_scaled: float = 0.0,
    q_scale: float = 1.0,
    auxiliary: dict[str, jnp.ndarray] | None = None,
    biomass_times: jnp.ndarray | None = None,
    modeled_rmc_scaler=None,
):
    process = _make_one_species_process(
        initial_volume=initial_volume,
        sample_delta=sample_delta,
        biomass_times=biomass_times,
    )
    collection = BioProcessCollection(processes={"p1": process}, metadata={})
    controls = ControlsStore.from_collection(collection).get_controls("p1")
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    scale_kwargs = {"SCALE_modeled_ReactionOde_rates": jnp.asarray([q_scale])}
    if modeled_rmc_scaler is not None:
        scale_kwargs["SCALE_modeled_RMCs"] = modeled_rmc_scaler
    wrapper = HybridOdeWrapper.from_process(
        reaction_module=_ConstantReactionModule(
            specific_rates=jnp.asarray([q_scaled]),
            modeled_Inflows_rates=jnp.zeros((0,)),
            auxiliary=auxiliary,
            **scale_kwargs,
        ),
        process=process,
        controls=controls,
        loss_module=DefaultLossModule(target_names=tuple(store.name_measured)),
    )
    return collection, store, wrapper


def _write_forward_config(
    tmp_path: Path,
    model_dirs,
    *,
    processes=None,
    output_dir=None,
    prepared=None,
    predictions="parents",
    plots=False,
    name="forward-config.json",
) -> Path:
    """Write a forward_config.json for the `--config`-only forward CLI."""
    cfg: dict = {"models": [str(m) for m in model_dirs]}
    data: dict = {}
    if prepared is not None:
        data["prepared"] = str(prepared)
    if processes is not None:
        data["processes"] = list(processes)
    if data:
        cfg["data"] = data
    output: dict = {"predictions": predictions, "plots": plots}
    if output_dir is not None:
        output["dir"] = str(output_dir)
    cfg["output"] = output
    path = tmp_path / name
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def test_forward_cli_rejects_unknown_process_before_evaluation(monkeypatch, tmp_path):
    run_dir = _make_forward_run_dir(tmp_path, processes=("p1", "p2"))
    monkeypatch.setattr(
        train_serialization,
        "load_process_collection",
        lambda _p: _make_fake_collection(),
    )
    monkeypatch.setattr(
        cli,
        "forward_from_collection",
        lambda *_args, **_kwargs: pytest.fail("unknown process reached evaluation"),
    )
    config = _write_forward_config(tmp_path, [run_dir], processes=("missing",))

    assert cli.main(["forward", "--config", str(config)]) == 1


def test_forward_cli_dispatches_and_writes_losses_csv(monkeypatch, tmp_path: Path):
    captured: dict[str, object] = {}
    run_dir = _make_forward_run_dir(
        tmp_path, processes=("p1", "p2"), targets=("X", "S")
    )

    fake_collection = _make_fake_collection()
    monkeypatch.setattr(
        train_serialization, "load_process_collection", lambda p: fake_collection
    )

    def fake_forward(collection, **kwargs):
        captured["collection"] = collection
        captured["model_path"] = Path(kwargs["model_path"])
        captured["config"] = kwargs["config"]
        captured["custom_py"] = kwargs["custom_py"]
        captured["training_process_names"] = kwargs["training_process_names"]
        captured["prediction_process_names"] = kwargs["prediction_process_names"]
        return _stub_forward_result()

    monkeypatch.setattr(cli, "forward_from_collection", fake_forward)
    # the stub ForwardResult has no real wrapper/dense_exports; skip the writers
    monkeypatch.setattr(cli, "export_predictions_csv", lambda *a, **k: None)

    output_dir = tmp_path / "fwd"
    output_dir.mkdir()
    unrelated = output_dir / "unrelated.txt"
    unrelated.write_text("keep", encoding="utf-8")
    fwd_config = _write_forward_config(tmp_path, [run_dir], processes=("p1", "p2"))
    exit_code = cli.main(
        ["forward", "--config", str(fwd_config), "--output-dir", str(output_dir)]
    )
    assert exit_code == 0

    # Config received by the harness matches the model's recorded config.json.
    cfg = captured["config"]
    assert isinstance(cfg, ForwardConfig)
    assert cfg.solver_rtol == 1e-5
    assert cfg.solver_atol == 1e-7
    assert cfg.solver_max_steps == 2048
    assert cfg.process_names == ("p1", "p2")
    assert cfg.target_variable_order == ("X", "S")
    assert cfg.target_source == "reactor_components"
    assert captured["training_process_names"] == ("p1", "p2")
    assert captured["prediction_process_names"] == ("p1", "p2")
    assert captured["model_path"] == run_dir / "model" / "params.eqx"
    # No --overwrite and no prior losses.csv: an unrelated file already sitting
    # in --output-dir is left alone.
    assert unrelated.read_text(encoding="utf-8") == "keep"

    losses_csv = output_dir / "losses.csv"
    assert losses_csv.exists()
    rows = pd.read_csv(losses_csv)
    assert rows.columns.tolist() == ["process", "total", "X", "S", "split"]
    assert ((rows["process"] == "p1") & (rows["split"] == "train")).any()


def test_forward_overwrite_does_not_preserve_prior_results_on_write_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """--overwrite wipes --output-dir up front, like train/loo: a write failure
    after that point does not get a fallback to the prior (now-deleted) results.
    This is the accepted cost of matching train/loo's simpler, non-atomic
    behavior instead of forward's old stage-then-swap safety."""
    run_dir = _make_forward_run_dir(tmp_path)
    output_dir = tmp_path / "forward"
    output_dir.mkdir(parents=True)
    prior = output_dir / "losses.csv"
    prior.write_text("prior", encoding="utf-8")
    unrelated = output_dir / "unrelated.txt"
    unrelated.write_text("keep", encoding="utf-8")
    config = _write_forward_config(tmp_path, [run_dir], output_dir=output_dir)

    monkeypatch.setattr(
        train_serialization,
        "load_process_collection",
        lambda _path: _make_fake_collection(),
    )
    monkeypatch.setattr(
        cli, "forward_from_collection", lambda *_args, **_kwargs: _stub_forward_result()
    )

    def fail_writing(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(cli, "_write_forward_results", fail_writing)

    with pytest.raises(OSError, match="disk full"):
        cli.main(["forward", "--config", str(config), "--overwrite"])

    assert not prior.exists()
    assert not unrelated.exists()


def test_forward_cli_plots_selected_predictions(monkeypatch, tmp_path: Path):
    run_dir = _make_forward_run_dir(tmp_path)
    collection = _make_fake_collection()
    dense_exports = {"p1": object(), "p2": object()}
    result = _stub_forward_result(dense_exports=dense_exports)
    monkeypatch.setattr(
        train_serialization, "load_process_collection", lambda _path: collection
    )
    monkeypatch.setattr(
        cli, "forward_from_collection", lambda *_args, **_kwargs: result
    )
    monkeypatch.setattr(cli, "export_predictions_csv", lambda *_args, **_kwargs: None)

    calls = []
    monkeypatch.setattr(
        cli,
        "plot_forward_predictions",
        lambda *args: calls.append(args),
    )
    output_dir = tmp_path / "forward"
    config = _write_forward_config(
        tmp_path,
        [run_dir],
        output_dir=output_dir,
        plots=True,
    )

    assert cli.main(["forward", "--config", str(config)]) == 0
    assert len(calls) == 1
    assert calls[0][:-1] == (
        collection,
        result.trained_wrapper,
        dense_exports,
        None,
        {
            "p1": (0.1, {"X": 0.05, "S": 0.15}),
            "p2": (0.2, {"X": 0.1, "S": 0.3}),
        },
    )
    assert Path(calls[0][-1]) == output_dir


def test_forward_model_names_are_unique_across_explicit_suffixes():
    refs = (
        SimpleNamespace(name="foo", path="first"),
        SimpleNamespace(name="foo#2", path="second"),
        SimpleNamespace(name="foo", path="third"),
    )

    assert cli._resolve_model_names(refs) == ["foo", "foo#2", "foo#3"]


@pytest.mark.parametrize("unsafe_name", ["../..", "bad\0name"])
def test_forward_rejects_unsafe_model_name_before_writing(
    monkeypatch, tmp_path, unsafe_name
):
    run_dir = _make_forward_run_dir(tmp_path / "model")
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True)
    unrelated = output_dir / "losses.csv"
    unrelated.write_text("keep", encoding="utf-8")
    config = _write_forward_config(
        tmp_path,
        [run_dir],
        output_dir=output_dir,
        name="unsafe-name-config.json",
    )
    document = json.loads(config.read_text(encoding="utf-8"))
    document["models"] = [{"name": unsafe_name, "path": str(run_dir)}]
    config.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "forward_from_collection",
        lambda *_args, **_kwargs: pytest.fail("unsafe model reached evaluation"),
    )

    # The unsafe name is rejected before output_dir/--overwrite is ever touched.
    assert cli.main(["forward", "--config", str(config), "--overwrite"]) == 1
    assert unrelated.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("input_kind", ["prepared", "custom_py"])
def test_forward_overwrite_rejects_model_config_input_inside_output_dir(
    tmp_path, input_kind
):
    run_dir = _make_forward_run_dir(tmp_path / "model")
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True)
    nested_input = output_dir / f"input-{input_kind}"
    nested_input.write_text("{}", encoding="utf-8")
    run_config = run_dir / "config.json"
    document = json.loads(run_config.read_text(encoding="utf-8"))
    if input_kind == "prepared":
        (run_dir / "prepared.json").unlink()
        document["config"]["data"]["prepared"] = str(nested_input)
    else:
        document["config"]["custom_py"] = str(nested_input)
    run_config.write_text(json.dumps(document), encoding="utf-8")
    config = _write_forward_config(
        tmp_path,
        [run_dir],
        output_dir=output_dir,
        name=f"nested-{input_kind}-config.json",
    )

    with pytest.raises(ValueError, match="contains input file"):
        cli.main(["forward", "--config", str(config), "--overwrite"])
    assert nested_input.is_file()


def test_forward_overwrite_rejects_prepared_resolved_from_directory_inside_output_dir(
    tmp_path,
):
    run_dir = _make_forward_run_dir(tmp_path / "model")
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True)
    nested_prepared = output_dir / "prepared-target.json"
    nested_prepared.write_text("{}", encoding="utf-8")
    external_prepared_dir = tmp_path / "external-prepared"
    external_prepared_dir.mkdir()
    (external_prepared_dir / "prepared.json").symlink_to(nested_prepared)
    (run_dir / "prepared.json").unlink()
    run_config = run_dir / "config.json"
    document = json.loads(run_config.read_text(encoding="utf-8"))
    document["config"]["data"]["prepared"] = str(external_prepared_dir)
    run_config.write_text(json.dumps(document), encoding="utf-8")
    config = _write_forward_config(
        tmp_path,
        [run_dir],
        output_dir=output_dir,
        name="prepared-directory-config.json",
    )

    with pytest.raises(ValueError, match="contains input file"):
        cli.main(["forward", "--config", str(config), "--overwrite"])
    assert nested_prepared.is_file()


def test_forward_overwrite_rejects_resolved_params_input_inside_output_dir(tmp_path):
    run_dir = _make_forward_run_dir(tmp_path / "model")
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True)
    nested_params = output_dir / "params-input.eqx"
    params = run_dir / "model" / "params.eqx"
    nested_params.write_bytes(params.read_bytes())
    params.unlink()
    params.symlink_to(nested_params)
    config = _write_forward_config(
        tmp_path,
        [run_dir],
        output_dir=output_dir,
        name="nested-params-config.json",
    )

    with pytest.raises(ValueError, match="contains input file"):
        cli.main(["forward", "--config", str(config), "--overwrite"])
    assert nested_params.is_file()
    assert params.is_file()


def test_forward_overwrite_rejects_input_symlink_inside_output_dir(tmp_path):
    run_dir = _make_forward_run_dir(tmp_path / "model")
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True)
    external_prepared = tmp_path / "external-prepared.json"
    external_prepared.write_text("{}", encoding="utf-8")
    nested_link = output_dir / "prepared-link.json"
    nested_link.symlink_to(external_prepared)
    (run_dir / "prepared.json").unlink()
    run_config = run_dir / "config.json"
    document = json.loads(run_config.read_text(encoding="utf-8"))
    document["config"]["data"]["prepared"] = str(nested_link)
    run_config.write_text(json.dumps(document), encoding="utf-8")
    config = _write_forward_config(
        tmp_path,
        [run_dir],
        output_dir=output_dir,
        name="nested-symlink-config.json",
    )

    with pytest.raises(ValueError, match="contains input file"):
        cli.main(["forward", "--config", str(config), "--overwrite"])
    assert nested_link.is_symlink()
    assert external_prepared.is_file()


def test_forward_overwrite_rejects_input_through_output_dir_symlink(tmp_path):
    """When --output-dir itself is a symlink to a dir holding a required input,
    overwrite must not follow it and wipe the symlink's target (mirrors loo's
    `test_loo_cli_overwrite_replaces_symlink_without_touching_target`, but here
    the target legitimately holds a required input, so it's rejected outright)."""
    run_dir = _make_forward_run_dir(tmp_path / "model")
    output_dir = tmp_path / "output"
    external_dir = tmp_path / "existing-forward-output"
    external_dir.mkdir()
    prepared = external_dir / "prepared.json"
    prepared.write_text("{}", encoding="utf-8")
    output_dir.symlink_to(external_dir, target_is_directory=True)
    (run_dir / "prepared.json").unlink()
    run_config = run_dir / "config.json"
    document = json.loads(run_config.read_text(encoding="utf-8"))
    document["config"]["data"]["prepared"] = str(output_dir / "prepared.json")
    run_config.write_text(json.dumps(document), encoding="utf-8")
    config = _write_forward_config(
        tmp_path,
        [run_dir],
        output_dir=output_dir,
        name="output-dir-symlink-config.json",
    )

    with pytest.raises(ValueError, match="contains input file"):
        cli.main(["forward", "--config", str(config), "--overwrite"])
    assert output_dir.is_symlink()
    assert prepared.is_file()


def test_forward_plot_losses_keep_named_total_separate():
    result = _stub_forward_result(
        target_names=("total",),
        per_process_per_target_loss={"p1": (0.05,), "p2": (0.1,)},
    )

    assert cli._aggregate_forward_plot_losses([result]) == {
        "p1": (0.1, {"total": 0.05}),
        "p2": (0.2, {"total": 0.1}),
    }


def test_forward_plot_losses_align_ensemble_members_by_name():
    first = _stub_forward_result(
        process_names=("p1",),
        target_names=("X", "S"),
        per_process_total_loss={"p1": 3.0},
        per_process_per_target_loss={"p1": (1.0, 5.0)},
    )
    second = _stub_forward_result(
        process_names=("p1",),
        target_names=("S", "X"),
        per_process_total_loss={"p1": 3.0},
        per_process_per_target_loss={"p1": (5.0, 1.0)},
    )

    assert cli._aggregate_forward_plot_losses([first, second]) == {
        "p1": (3.0, {"X": 1.0, "S": 5.0})
    }


def test_forward_omits_plots_when_scope_selects_no_process(monkeypatch, tmp_path: Path):
    run_dir = _make_forward_run_dir(tmp_path)
    collection = SimpleNamespace(
        processes={
            "p1": SimpleNamespace(parent_process="parent"),
            "p2": SimpleNamespace(parent_process="parent"),
        }
    )
    monkeypatch.setattr(
        train_serialization, "load_process_collection", lambda _path: collection
    )
    monkeypatch.setattr(
        cli,
        "forward_from_collection",
        lambda *_args, **_kwargs: _stub_forward_result(dense_exports={}),
    )
    monkeypatch.setattr(
        cli,
        "export_predictions_csv",
        lambda *_args, **_kwargs: pytest.fail("empty scope exported predictions"),
    )
    monkeypatch.setattr(
        cli,
        "plot_forward_predictions",
        lambda *_args: pytest.fail("empty scope rendered plots"),
    )
    output_dir = tmp_path / "forward"
    config = _write_forward_config(
        tmp_path,
        [run_dir],
        output_dir=output_dir,
        predictions="parents",
        plots=True,
    )

    assert cli.main(["forward", "--config", str(config)]) == 0
    assert not (output_dir / "plots").exists()


def test_forward_cli_plot_failure_is_nonfatal(monkeypatch, tmp_path: Path):
    run_dir = _make_forward_run_dir(tmp_path)
    monkeypatch.setattr(
        train_serialization,
        "load_process_collection",
        lambda _path: _make_fake_collection(),
    )
    monkeypatch.setattr(
        cli,
        "forward_from_collection",
        lambda *_args, **_kwargs: _stub_forward_result(
            dense_exports={"p1": object(), "p2": object()}
        ),
    )
    monkeypatch.setattr(cli, "export_predictions_csv", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        cli,
        "plot_forward_predictions",
        lambda *_args: (_ for _ in ()).throw(OSError("disk full")),
    )
    output_dir = tmp_path / "forward"
    config = _write_forward_config(
        tmp_path,
        [run_dir],
        output_dir=output_dir,
        plots=True,
    )

    assert cli.main(["forward", "--config", str(config)]) == 0
    assert (output_dir / "losses.csv").is_file()


def test_forward_cli_never_guesses_an_unrecorded_training_selection(
    monkeypatch, tmp_path: Path, capsys
):
    """A run that recorded no data.processes gets no CLI-invented substitute.

    The evaluation selection must not stand in for the training selection (it
    drives the constructor-hook process_names and the loss table's train/holdout
    split), and neither may the evaluation collection's own process order: with a
    shared prepared input that is a different dataset. The CLI passes None, and
    forward resolves the selection from the model's own hash-verified input.
    """
    captured: dict[str, object] = {}
    run_dir = _make_forward_run_dir(tmp_path, processes=None, targets=("X", "S"))
    prepared = tmp_path / "shared.json"
    prepared.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        train_serialization,
        "load_process_collection",
        lambda p: _make_fake_collection(),
    )
    monkeypatch.setattr(cli, "export_predictions_csv", lambda *a, **k: None)

    def fake_forward(collection, **kwargs):
        captured["training_process_names"] = kwargs["training_process_names"]
        captured["config"] = kwargs["config"]
        return _stub_forward_result()

    monkeypatch.setattr(cli, "forward_from_collection", fake_forward)

    output_dir = tmp_path / "fwd"
    output_dir.mkdir()
    fwd_config = _write_forward_config(
        tmp_path, [run_dir], processes=("p1",), prepared=prepared
    )
    assert (
        cli.main(
            [
                "forward",
                "--config",
                str(fwd_config),
                "--output-dir",
                str(output_dir),
            ]
        )
        == 0
    )

    assert captured["config"].process_names == ("p1",)
    assert captured["training_process_names"] is None
    # cli.main's logging.basicConfig(..., force=True) replaces root's handlers
    # (including pytest's caplog one) with its own real stderr handler, so this
    # asserts on captured stderr rather than caplog.text.
    assert "assuming it trained on all" not in capsys.readouterr().err


@pytest.mark.parametrize(
    ("mode", "expected_processes"),
    [
        ("none", ()),
        ("parents", ("p1", "p3")),
        ("all", ("p1", "p2", "p3")),
    ],
)
def test_ensemble_forward_applies_prediction_scope(
    monkeypatch, tmp_path: Path, mode, expected_processes
):
    run_dirs = (
        _make_forward_run_dir(tmp_path / "first", processes=("p1", "p2", "p3")),
        _make_forward_run_dir(tmp_path / "second", processes=("p1", "p2", "p3")),
    )
    collection = SimpleNamespace(
        processes={
            "p1": SimpleNamespace(parent_process=None),
            "p2": SimpleNamespace(parent_process="p1"),
            "p3": SimpleNamespace(parent_process=None),
        }
    )
    monkeypatch.setattr(
        train_serialization, "load_process_collection", lambda _path: collection
    )

    forwarded = []

    def fake_forward(_collection, **kwargs):
        forwarded.append(kwargs["prediction_process_names"])
        return _stub_forward_result(
            process_names=("p1", "p2", "p3"),
            training_process_names=("p1", "p2", "p3"),
            per_process_total_loss={"p1": 0.1, "p2": 0.2, "p3": 0.3},
            per_process_per_target_loss={
                "p1": (0.05, 0.15),
                "p2": (0.1, 0.3),
                "p3": (0.15, 0.45),
            },
            dense_exports={name: object() for name in expected_processes},
        )

    monkeypatch.setattr(cli, "forward_from_collection", fake_forward)
    monkeypatch.setattr(
        cli,
        "aggregate_dense_exports",
        lambda exports: (exports[0], exports[0]),
    )
    exported = []
    monkeypatch.setattr(
        cli,
        "export_predictions_csv",
        lambda _wrapper, _dense, _path, *, process_names: exported.append(
            process_names
        ),
    )
    prepared = tmp_path / "prepared.json"
    prepared.write_text("{}", encoding="utf-8")
    config = _write_forward_config(
        tmp_path,
        run_dirs,
        processes=("p1", "p2", "p3"),
        output_dir=tmp_path / "output",
        prepared=prepared,
        predictions=mode,
    )

    output_dir = tmp_path / "output"
    assert cli.main(["forward", "--config", str(config)]) == 0
    assert forwarded == [expected_processes, expected_processes]
    assert exported == ([expected_processes] * 4 if expected_processes else [])
    assert not (output_dir / "losses.csv").exists()  # no ensemble loss table
    assert len(list((output_dir / "models").glob("*/losses.csv"))) == 2
    # models/ marks existing ensemble results for the re-run guard.
    assert cli.main(["forward", "--config", str(config)]) == 1
    if not expected_processes:
        assert not (output_dir / "predictions.csv").exists()
        assert not (output_dir / "predictions_std.csv").exists()
        assert not list((output_dir / "models").glob("*/predictions.csv"))


def test_forward_cli_overwrite_guard(monkeypatch, tmp_path: Path):
    """--overwrite deletes everything already in --output-dir, not just files
    forward itself produced, matching train/loo (mirrors
    test_train_cli_rerun_guard_and_overwrite)."""
    run_dir = _make_forward_run_dir(tmp_path, processes=("p1", "p2"))
    monkeypatch.setattr(
        train_serialization,
        "load_process_collection",
        lambda p: _make_fake_collection(),
    )
    monkeypatch.setattr(
        cli, "forward_from_collection", lambda collection, **k: _stub_forward_result()
    )
    monkeypatch.setattr(cli, "export_predictions_csv", lambda *a, **k: None)

    output_dir = tmp_path / "fwd"
    fwd_config = _write_forward_config(tmp_path, [run_dir])
    base = ["forward", "--config", str(fwd_config), "--output-dir", str(output_dir)]

    assert cli.main(base) == 0
    assert (output_dir / "losses.csv").is_file()

    # Already has results, and no --overwrite: blocked.
    assert cli.main(base) == 1

    unrelated = output_dir / "keep.txt"
    unrelated.write_text("keep", encoding="utf-8")

    assert cli.main(base + ["--overwrite"]) == 0
    assert not unrelated.exists()
    assert (output_dir / "losses.csv").is_file()


def test_forward_cli_solver_accuracy_is_read_only(monkeypatch, tmp_path: Path):
    """All solver settings (max_steps/rtol/atol/jump_ts) are replayed read-only
    from the model's config.json — there are no CLI override flags."""
    run_dir = _make_forward_run_dir(
        tmp_path,
        solver={"max_steps": 10, "rtol": 1e-5, "atol": 1e-7, "jump_ts": True},
    )
    monkeypatch.setattr(
        train_serialization,
        "load_process_collection",
        lambda p: _make_fake_collection(),
    )
    captured_cfg: dict[str, ForwardConfig] = {}

    def fake_forward(collection, **kwargs):
        captured_cfg["cfg"] = kwargs["config"]
        return _stub_forward_result()

    monkeypatch.setattr(cli, "forward_from_collection", fake_forward)
    monkeypatch.setattr(cli, "export_predictions_csv", lambda *a, **k: None)

    fwd_config = _write_forward_config(tmp_path, [run_dir])
    cli.main(
        ["forward", "--config", str(fwd_config), "--output-dir", str(tmp_path / "fwd")]
    )
    cfg = captured_cfg["cfg"]
    assert cfg.solver_rtol == 1e-5
    assert cfg.solver_atol == 1e-7
    assert cfg.solver_use_jump_ts is True
    assert cfg.solver_max_steps == 10  # straight from the model's config.json


def test_forward_cli_removed_flags_are_rejected(tmp_path: Path):
    """The old per-run flags are gone — everything lives in the forward config now."""
    run_dir = _make_forward_run_dir(tmp_path)
    fwd_config = _write_forward_config(tmp_path, [run_dir])
    base = ["forward", "--config", str(fwd_config)]
    for extra in (
        ["--solver-rtol", "1"],
        ["--solver-atol", "1"],
        ["--solver-max-steps", "1"],
        ["--no-jump-ts"],
        ["--model", str(run_dir)],
        ["--input", str(run_dir)],
        ["--process", "p1"],
        ["--no-plot"],
        ["--loss-csv", str(tmp_path / "l.csv")],
        ["--timeseries-csv", str(tmp_path / "t.csv")],
    ):
        with pytest.raises(SystemExit):
            cli.main(base + extra)


def test_forward_cli_bare_model_without_run_dir_errors(tmp_path: Path):
    # A bare .eqx with no config.json at/above it is not a valid model bundle.
    model_path = tmp_path / "m.eqx"
    model_path.write_bytes(b"")
    fwd_config = _write_forward_config(tmp_path, [model_path])
    with pytest.raises(SystemExit, match="config.json"):
        cli.main(["forward", "--config", str(fwd_config)])


def test_forward_cli_missing_model_errors(tmp_path: Path):
    fwd_config = _write_forward_config(tmp_path, [tmp_path / "nope.eqx"])
    with pytest.raises(SystemExit, match="does not exist"):
        cli.main(["forward", "--config", str(fwd_config)])


def test_forward_cli_no_configured_processes_evaluates_all(monkeypatch, tmp_path: Path):
    """A run with no data.processes evaluates (and labels train) every process."""
    run_dir = _make_forward_run_dir(tmp_path, processes=None)

    monkeypatch.setattr(
        train_serialization,
        "load_process_collection",
        lambda p: _make_fake_collection(),
    )

    captured_eval: dict[str, object] = {}

    def fake_forward(collection, **kwargs):
        captured_eval["tpn"] = kwargs["training_process_names"]
        captured_eval["processes"] = kwargs["config"].process_names
        return _stub_forward_result(training_process_names=())

    monkeypatch.setattr(cli, "forward_from_collection", fake_forward)
    monkeypatch.setattr(cli, "export_predictions_csv", lambda *a, **k: None)

    fwd_config = _write_forward_config(tmp_path, [run_dir])
    cli.main(
        ["forward", "--config", str(fwd_config), "--output-dir", str(tmp_path / "fwd")]
    )
    assert captured_eval["processes"] == ("p1", "p2", "p3")
    # Unrecorded stays unrecorded: forward resolves it from the model's own input.
    assert captured_eval["tpn"] is None


def test_export_predictions_csv_header_only_for_empty_selection(
    tmp_path: Path,
):
    class _RhsOde:
        name_modeled_rates = ("q_X", "q_S")

    class _Wrapper:
        modeled_RMC_names = ("X", "S")
        modeled_PV_names = ()
        modeled_Inflow_names = ("F",)
        modeled_Outflow_names = ()
        rhs_ode = _RhsOde()

    ts_path = tmp_path / "timeseries.csv"
    postprocessing.export_predictions_csv(
        _Wrapper(),
        {},
        ts_path,
        process_names=(),
    )
    rows = pd.read_csv(ts_path)
    assert rows.columns.tolist() == [
        "process",
        "t",
        "prediction_valid",
        "c_X",
        "c_S",
        "V_real",
        "B_F_cum",
        "q_X",
        "q_S",
        "B_F_rate",
    ]
    assert rows.empty


def test_dense_exports_validate_control_support_before_solving(monkeypatch):
    class _Store:
        process_order = ("p0", "p1")
        augmentation_parents = (None, None)

        @staticmethod
        def validate_control_support(process_names):
            assert process_names == ("p1",)
            raise ValueError("support sentinel")

    def fail_solve(*args, **kwargs):
        raise AssertionError("solved before validating control support")

    monkeypatch.setattr(harness_module, "_BATCHED_LOSS_FN_JIT", fail_solve)
    with pytest.raises(ValueError, match="support sentinel"):
        harness_module.compute_dense_exports(
            _stateless_wrapper(),
            _Store(),
            ("p1",),
            solver_max_steps=10,
            solver_rtol=1e-4,
            solver_atol=1e-6,
            solver_use_jump_ts=False,
        )


@pytest.mark.parametrize("process_count", [3, 35])
def test_dense_exports_batch_and_exclude_padded_tail(monkeypatch, process_count):
    process_names = tuple(f"p{i}" for i in range(process_count))

    class _Store:
        process_order = process_names
        augmentation_parents = (None,) * process_count
        Cin_controlled_Inflows = jnp.zeros((process_count, 0, 1))
        Cin_modeled_Inflows = jnp.zeros((process_count, 0, 1))
        retention_controlled_Outflows = jnp.zeros((process_count, 0, 1))
        retention_modeled_Outflows = jnp.zeros((process_count, 0, 1))

        @staticmethod
        def validate_control_support(process_names):
            del process_names

        @staticmethod
        def _gather_batch_rows(indices):
            return SimpleNamespace(process_indices=indices)

    seen_indices = []

    def fake_batched_loss(
        wrapper,
        batch,
        cin,
        cin_modeled,
        jump_ts_rows,
        **kwargs,
    ):
        del wrapper, cin, cin_modeled, jump_ts_rows, kwargs
        indices = jnp.asarray(batch.process_indices)
        seen_indices.append(np.asarray(indices))
        return (
            jnp.mean(indices),
            jnp.stack((indices, indices + 100), axis=1),
            indices,
            indices[:, None],
            indices[:, None],
            jnp.ones(indices.shape, dtype=bool),
        )

    def fake_dense_exports(
        prediction_t,
        save_outputs,
        wrapper,
        names,
        *,
        prediction_valid,
    ):
        del wrapper
        np.testing.assert_array_equal(prediction_t[:, 0], save_outputs[:, 0])
        assert prediction_t.shape[0] == len(names)
        assert prediction_valid.shape[0] == len(names)
        return {name: int(prediction_t[i, 0]) for i, name in enumerate(names)}

    monkeypatch.setattr(harness_module, "_BATCHED_LOSS_FN_JIT", fake_batched_loss)
    monkeypatch.setattr(
        harness_module,
        "dense_exports_from_save_outputs",
        fake_dense_exports,
    )

    totals, per_target, dense = harness_module.compute_dense_exports(
        _stateless_wrapper(),
        _Store(),
        process_names,
        solver_max_steps=10,
        solver_rtol=1e-4,
        solver_atol=1e-6,
        solver_use_jump_ts=False,
    )

    batch_size = min(32, process_count)
    assert [len(indices) for indices in seen_indices] == [batch_size] * (
        (process_count + 31) // 32
    )
    for batch_index, indices in enumerate(seen_indices):
        start = batch_index * batch_size
        valid = min(batch_size, process_count - start)
        np.testing.assert_array_equal(indices[:valid], np.arange(start, start + valid))
        np.testing.assert_array_equal(
            indices[valid:], np.full(batch_size - valid, process_count - 1)
        )
    np.testing.assert_array_equal(totals, np.arange(process_count))
    np.testing.assert_array_equal(per_target[:, 0], np.arange(process_count))
    assert list(dense) == list(process_names)
    assert list(dense.values()) == list(range(process_count))


def test_dense_exports_reject_duplicate_process_names():
    class _Store:
        process_order = ("p1",)

    with pytest.raises(ValueError, match="duplicate process names.*p1"):
        harness_module.compute_dense_exports(
            _stateless_wrapper(),
            _Store(),
            ("p1", "p1"),
            solver_max_steps=10,
            solver_rtol=1e-4,
            solver_atol=1e-6,
            solver_use_jump_ts=False,
        )


def _single_dense_export(store, wrapper, *, prediction_grid_n):
    _, _, dense_exports = compute_dense_exports(
        wrapper,
        store,
        ("p1",),
        solver_max_steps=256,
        solver_rtol=1e-4,
        solver_atol=1e-6,
        solver_use_jump_ts=True,
        prediction_grid_n=prediction_grid_n,
    )
    return dense_exports["p1"]


def test_plot_forward_predictions_writes_process_png(tmp_path: Path):
    collection, store, wrapper = _build_single_process_runtime(q_scaled=0.5)
    export = _single_dense_export(store, wrapper, prediction_grid_n=7)

    plot_forward_predictions(
        collection,
        wrapper,
        {"p1": export},
        None,
        {"p1": (0.1, {"biomass": 0.1})},
        tmp_path,
    )

    path = tmp_path / "plots" / "p1.png"
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_plot_forward_predictions_plots_every_rate(monkeypatch, tmp_path: Path):
    collection, store, wrapper = _build_single_process_runtime(q_scaled=0.5)
    export = _single_dense_export(store, wrapper, prediction_grid_n=7)
    rate_values = np.column_stack(
        [np.full(export.t.shape, value) for value in (1.0, 2.0, 3.0)]
    )
    export = postprocessing.DenseProcessExport(
        t=export.t,
        prediction_valid=export.prediction_valid,
        c_species=export.c_species,
        v_real=export.v_real,
        b_modeled_cum=export.b_modeled_cum,
        q_rates=rate_values,
        modeled_Inflow_rates=export.modeled_Inflow_rates,
        modeled_Outflow_rates=export.modeled_Outflow_rates,
    )
    plot_wrapper = SimpleNamespace(
        modeled_RMC_names=wrapper.modeled_RMC_names,
        modeled_PV_names=wrapper.modeled_PV_names,
        modeled_Inflow_names=wrapper.modeled_Inflow_names,
        modeled_Outflow_names=wrapper.modeled_Outflow_names,
        rhs_ode=SimpleNamespace(name_modeled_rates=("r1", "r2", "r3")),
    )
    plotted = []
    original = forward_plotting._plot_prediction

    def record_prediction(axis, t, mean, std, measured, **kwargs):
        plotted.append(np.asarray(mean))
        return original(axis, t, mean, std, measured, **kwargs)

    monkeypatch.setattr(forward_plotting, "_plot_prediction", record_prediction)

    plot_forward_predictions(
        collection,
        plot_wrapper,
        {"p1": export},
        None,
        {"p1": (float("nan"), {})},
        tmp_path,
    )

    assert len(plotted) == 4  # one modeled state plus three independent rates
    for index, value in enumerate((1.0, 2.0, 3.0), start=1):
        assert np.all(plotted[index] == value)


@pytest.mark.parametrize("measured_y", [np.array([1.0]), np.array([1.0, 1.0])])
def test_fit_title_marks_undefined_r_squared(measured_y):
    axis = SimpleNamespace(
        plot=lambda *_args, **_kwargs: None,
        scatter=lambda *_args, **_kwargs: None,
        legend=lambda *_args, **_kwargs: None,
    )
    measured_t = np.arange(len(measured_y), dtype=float)

    r_squared = forward_plotting._plot_prediction(
        axis,
        np.array([0.0, 1.0]),
        np.array([1.0, 1.0]),
        None,
        (measured_t, measured_y),
    )

    assert np.isnan(r_squared)
    title = forward_plotting._fit_title("biomass", loss=0.1, r_squared=r_squared)
    assert "R²=undefined" in title
    assert "loss[biomass]=0.1" in title


def test_plot_prediction_keeps_measured_points():
    figure = Figure()
    axis = figure.subplots()

    forward_plotting._plot_prediction(
        axis,
        np.array([0.0, 1.0]),
        np.array([1.0, 2.0]),
        None,
        (np.array([0.0, 1.0]), np.array([1.1, 1.9])),
    )

    assert len(axis.collections) == 1


def test_continuous_volume_change_is_relative_to_process_start():
    change = SimpleNamespace(
        is_continuous=True,
        values=SimpleNamespace(
            breaks=None,
            times=np.array([0.0, 10.0]),
            values=np.array([100.0, 102.0]),
        ),
    )

    cumulative = forward_plotting._volume_change_cumulative(
        change, np.array([5.0, 10.0]), process_start=5.0
    )

    np.testing.assert_allclose(cumulative, [0.0, 1.0])


def _bolus_and_sample_process():
    """Boluses at 0, 2 and 4 and samples at 2 and 3, from 1 L at t=0."""
    bolus = Inflow(
        name="bolus",
        unit="L",
        is_controlled=True,
        is_continuous=False,
        values=TimeSeries(times=[0.0, 2.0, 4.0], values=[0.5, 0.25, 0.125]),
        feed_medium=FeedMedium(name="feed"),
    )
    sample = Outflow(
        name="sample",
        unit="L",
        is_controlled=True,
        is_continuous=False,
        values=TimeSeries(times=[2.0, 3.0], values=[-0.01, -0.02]),
    )
    return SimpleNamespace(
        time_axis=SimpleNamespace(start=0.0),
        volume=SimpleNamespace(
            unit="L",
            initial_volume=1.0,
            total_volume=None,
            volume_changes={"bolus": bolus, "sample": sample},
        ),
    )


def test_volume_from_changes_reports_post_sample_pre_bolus_at_event_times():
    # The solve reports the state after any sample and before any bolus at an
    # event time; the reference curve must use the same rule there.
    t = np.array([0.0, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0])

    volume = forward_plotting._volume_from_changes(_bolus_and_sample_process(), t)

    np.testing.assert_allclose(
        volume,
        [1.0, 1.5, 1.49, 1.74, 1.72, 1.72, 1.845],
    )


def test_plot_volume_draws_post_bolus_lines_and_marks_coincident_samples():
    t = np.array([0.0, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0])
    saved = np.array([1.0, 1.5, 1.49, 1.74, 1.72, 1.72, 1.845])
    _, axis = plt.subplots()

    forward_plotting._plot_volume(
        axis, _bolus_and_sample_process(), t, SimpleNamespace(v_real=saved), None
    )

    post_bolus = [1.5, 1.5, 1.74, 1.74, 1.72, 1.845, 1.845]
    reference, predicted = axis.get_lines()
    np.testing.assert_allclose(reference.get_ydata(), post_bolus)
    np.testing.assert_allclose(predicted.get_ydata(), post_bolus)
    (markers,) = axis.collections
    # Only t=2 has a sample with its bolus.
    np.testing.assert_allclose(markers.get_offsets(), [[2, 1.49]])
    assert axis.get_title() == "V_real (R²=1)"
    plt.close(axis.figure)


def test_plot_volume_changes_samples_nonlinear_spline_on_dense_grid():
    t = np.linspace(0.0, 2.0, 5)
    change = SimpleNamespace(
        is_continuous=True,
        # t**3 as a two-piece cubic spline.
        values=TimeSeries(
            breaks=[0.0, 1.0, 2.0],
            coeffs=[[0.0, 0.0, 0.0, 1.0], [1.0, 3.0, 3.0, 1.0]],
            segment_start_piece_idx=[0],
        ),
    )
    process = SimpleNamespace(
        time_axis=SimpleNamespace(start=0.0, end=2.0),
        volume=SimpleNamespace(volume_changes={"feed": change}, unit="L"),
    )
    axis = Figure().subplots()

    forward_plotting._plot_volume_changes(axis, process, t)

    np.testing.assert_array_equal(axis.lines[0].get_xdata(), t)
    np.testing.assert_allclose(axis.lines[0].get_ydata(), t**3)


@pytest.mark.parametrize(("side", "at_jump"), [("right", 5.0), ("left", 0.0)])
def test_continuous_volume_values_follow_spline_continuity_side(side, at_jump):
    change = SimpleNamespace(
        values=TimeSeries(
            breaks=[0.0, 1.0, 2.0],
            coeffs=[[0.0, 0.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0]],
            segment_start_piece_idx=[0, 1],
            continuity_side=side,
        ),
    )

    values = forward_plotting._continuous_volume_values(
        change, np.array([0.5, 1.0, 1.5])
    )

    np.testing.assert_array_equal(values, [0.0, at_jump, 5.0])


def test_plot_volume_changes_empty_series_gets_correct_legend_color():
    """A discrete series with no recorded events must not fall back to
    matplotlib's default legend swatch color (blue) — it should keep the
    color its position in the cycle actually maps to."""
    non_empty = SimpleNamespace(
        is_continuous=False,
        values=SimpleNamespace(
            breaks=None, times=np.array([0.5]), values=np.array([1.0])
        ),
    )
    empty = SimpleNamespace(
        is_continuous=False,
        values=SimpleNamespace(breaks=None, times=np.array([]), values=np.array([])),
    )
    process = SimpleNamespace(
        time_axis=SimpleNamespace(start=0.0, end=2.0),
        volume=SimpleNamespace(
            volume_changes={"feed1": non_empty, "run3_feed1": empty}, unit="L"
        ),
    )
    axis = Figure().subplots()

    forward_plotting._plot_volume_changes(axis, process, np.linspace(0.0, 2.0, 5))

    legend = axis.get_legend()
    colors_by_label = {
        text.get_text(): handle.get_facecolor()
        for handle, text in zip(legend.legend_handles, legend.get_texts())
    }
    cycle_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    expected_empty_color = to_rgba(cycle_colors[1], alpha=0.6)

    assert colors_by_label["sampling: feed1"] != colors_by_label["sampling: run3_feed1"]
    np.testing.assert_allclose(
        colors_by_label["sampling: run3_feed1"], expected_empty_color
    )


def test_plot_forward_predictions_removes_partial_png_on_failure(
    monkeypatch, tmp_path: Path
):
    collection, store, wrapper = _build_single_process_runtime(q_scaled=0.5)
    export = _single_dense_export(store, wrapper, prediction_grid_n=7)
    plot_dir = tmp_path / "plots"
    output_path = plot_dir / "p1.png"

    def fail_savefig(_figure, path, **_kwargs):
        Path(path).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(Figure, "savefig", fail_savefig)

    plot_forward_predictions(
        collection,
        wrapper,
        {"p1": export},
        None,
        {"p1": (0.1, {"biomass": 0.1})},
        tmp_path,
    )

    assert not output_path.exists()
    assert not (plot_dir / ".p1.png.tmp").exists()


def test_plot_forward_predictions_continues_after_process_failure(
    monkeypatch, tmp_path: Path
):
    calls = []

    def fake_plot(process_name, *_args):
        calls.append(process_name)
        if process_name == "p1":
            raise OSError("disk full")

    monkeypatch.setattr(forward_plotting, "_plot_process", fake_plot)
    collection = SimpleNamespace(processes={"p1": object(), "p2": object()})

    plot_forward_predictions(
        collection,
        object(),
        {"p1": object(), "p2": object()},
        None,
        {},
        tmp_path,
    )

    assert calls == ["p1", "p2"]


@pytest.mark.parametrize("unsafe_name", ["../escaped", "/tmp/escaped"])
def test_plot_forward_predictions_rejects_unsafe_process_filename(
    monkeypatch, tmp_path: Path, unsafe_name: str
):
    calls = []

    def fake_plot(process_name, *_args):
        calls.append(process_name)

    monkeypatch.setattr(forward_plotting, "_plot_process", fake_plot)
    collection = SimpleNamespace(processes={unsafe_name: object(), "safe": object()})

    plot_forward_predictions(
        collection,
        object(),
        {unsafe_name: object(), "safe": object()},
        None,
        {},
        tmp_path,
    )

    assert calls == ["safe"]


def test_affine_state_offset_keeps_zero_rhs_stationary_through_forward():
    # Test 2 solver path + end-to-end forward: q=0 means dRAW/dt=0. A wrong
    # value-scale on the derivative would subtract offset/scale and drift the
    # biomass; scale_derivative leaves it stationary while value unscale carries
    # the offset into/out of the solver.
    _, store, wrapper = _build_single_process_runtime(
        q_scaled=0.0,
        modeled_rmc_scaler=AffineScaler(
            jnp.asarray([2.0]),
            jnp.asarray([10.0]),
        ),
    )
    export = _single_dense_export(store, wrapper, prediction_grid_n=7)
    assert export.c_species.shape == (7, 1)
    assert np.allclose(export.c_species[:, 0], 1.0, rtol=0.0, atol=2e-6)


def test_dense_export_returns_physical_q_values():
    _collection, store, wrapper = _build_single_process_runtime(
        q_scaled=1.5,
        q_scale=2.0,
    )
    export = _single_dense_export(store, wrapper, prediction_grid_n=9)

    assert export.q_rates.shape == (9, 1)
    assert np.allclose(export.q_rates[:, 0], 3.0)


def test_dense_export_grid_includes_measurement_times():
    """Measurement times must be exact nodes in the exported grid.

    Holdout scoring (``hybrax.train.loo_metrics`` and external scorers) evaluates
    predictions by ``np.interp(meas_t, pred_t, pred_y)``. If a measurement falls
    between two uniform grid points that straddle a bolus/feed discontinuity, the
    interpolant is a straight ramp across the jump. Splicing the measurement grid
    into the export makes each measurement an exact node, so np.interp returns the
    exact solve value there.
    """
    # 0.7 is interior and lands strictly between linspace(0, 2, 11) nodes, so it can
    # only appear as a node because the measurement grid was spliced in.
    _collection, store, wrapper = _build_single_process_runtime(
        q_scaled=0.5, biomass_times=[0.0, 0.7, 2.0]
    )
    export = _single_dense_export(store, wrapper, prediction_grid_n=11)

    assert np.all(np.diff(export.t) > 0)  # sorted + de-duplicated
    for tm in (0.0, 0.7, 2.0):
        assert np.any(np.isclose(export.t, tm, atol=1e-9)), f"missing node {tm}"
    assert not np.any(np.isclose(np.linspace(0.0, 2.0, 11), 0.7, atol=1e-9))
    # every exported array is aligned with the (grown) grid
    assert export.c_species.shape[0] == export.t.shape[0]
    assert export.v_real.shape == export.t.shape
    assert export.q_rates.shape[0] == export.t.shape[0]


def test_dense_export_keeps_validity_aligned_through_sort_and_dedup():
    wrapper = SimpleNamespace(
        modeled_RMC_names=("biomass",),
        modeled_PV_names=(),
        modeled_Inflow_names=(),
        modeled_Outflow_names=(),
        reaction_module=SimpleNamespace(unscale_state=lambda values: values),
    )
    save_outputs = SaveOutputs(
        SCL_states=jnp.asarray([[[0.0, 1.0], [20.0, 1.0], [10.0, 1.0], [21.0, 1.0]]]),
        RAW_V_export=jnp.ones((1, 4)),
        RAW_V=jnp.ones((1, 4)),
        RAW_modeled_ReactionOde_rates=jnp.asarray([[[0.0], [2.0], [1.0], [2.1]]]),
        RAW_modeled_Inflows_rates=jnp.empty((1, 4, 0)),
        RAW_modeled_Outflows_rates=jnp.empty((1, 4, 0)),
        auxiliary={"regime": jnp.asarray([[0, 2, 1, 2]])},
    )

    export = postprocessing.dense_exports_from_save_outputs(
        jnp.asarray([[0.0, 2.0, 1.0, 2.0]]),
        save_outputs,
        wrapper,
        ("p1",),
        prediction_valid=jnp.asarray([[True, False, True, False]]),
    )["p1"]

    np.testing.assert_array_equal(export.t, [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(export.prediction_valid, [True, True, False])
    np.testing.assert_allclose(export.c_species[:2, 0], [0.0, 10.0])
    assert np.isnan(export.c_species[2, 0])
    np.testing.assert_array_equal(export.auxiliary["regime"], [0, 1, 2])


def test_loo_scored_value_equals_training_framework_solve():
    """The value the LOO scorer reads at a measurement must equal the model's exact
    ODE solution there -- i.e. what the training framework evaluates the loss
    against -- not a straight line interpolated across the coarse prediction grid.

    Coarse prediction grid (nodes at 0, 1, 2) plus an off-grid measurement at 0.7.
    Biomass grows exponentially, so the old linspace-only interpolation lands ~6%
    off the true value; splicing the measurement in as a node makes np.interp exact.
    """
    _collection, store, wrapper = _build_single_process_runtime(
        q_scaled=0.8, biomass_times=[0.0, 0.7, 2.0]
    )
    export = _single_dense_export(store, wrapper, prediction_grid_n=3)
    c = export.c_species[:, 0]

    node_mask = np.isclose(export.t, 0.7, atol=1e-9)
    assert node_mask.sum() == 1
    # training-framework value == the exact solve at the measurement time; the
    # export now carries it as a node (same sample-grid value the loss module uses).
    train_val = float(c[node_mask][0])
    # LOO-metric value == np.interp over the exported grid (what
    # hybrax.train.loo_metrics and external scorers do). Identical, because the
    # measurement is now a node.
    loo_val = float(np.interp(0.7, export.t, c))
    assert loo_val == pytest.approx(train_val, rel=1e-6)
    # the pre-fix behaviour (interpolating the uniform grid only) is materially off.
    lin_t = np.linspace(0.0, 2.0, 3)
    lin_c = np.interp(lin_t, export.t, c)
    ramp_val = float(np.interp(0.7, lin_t, lin_c))
    assert abs(ramp_val - train_val) > 0.01 * abs(train_val)


def test_export_predictions_csv_preserves_modeled_flow_signs(tmp_path: Path):
    wrapper = SimpleNamespace(
        modeled_RMC_names=(),
        modeled_PV_names=(),
        modeled_Inflow_names=("feed",),
        modeled_Outflow_names=("perfusion",),
        rhs_ode=SimpleNamespace(name_modeled_rates=()),
        reaction_module=SimpleNamespace(unscale_state=lambda values: values),
    )

    def exports(cumulative, inflow_rates, outflow_rates):
        save_outputs = SaveOutputs(
            SCL_states=jnp.asarray([[[1.0, 0.0, 0.0], [0.9, *cumulative]]]),
            RAW_V_export=jnp.asarray([[1.0, 0.9]]),
            RAW_V=jnp.asarray([[1.0, 0.9]]),
            RAW_modeled_ReactionOde_rates=jnp.empty((1, 2, 0)),
            RAW_modeled_Inflows_rates=jnp.asarray(inflow_rates)[None, :, None],
            RAW_modeled_Outflows_rates=jnp.asarray(outflow_rates)[None, :, None],
            auxiliary=None,
        )
        return postprocessing.dense_exports_from_save_outputs(
            jnp.asarray([[0.0, 1.0]]),
            save_outputs,
            wrapper,
            ("p1",),
            prediction_valid=jnp.ones((1, 2), dtype=bool),
        )

    mean_exports, std_exports = postprocessing.aggregate_dense_exports(
        [
            exports((0.2, -0.3), (0.1, 0.2), (-0.1, -0.3)),
            exports((0.6, -0.7), (0.5, 0.6), (-0.3, -0.7)),
        ]
    )
    header = [
        "process",
        "t",
        "prediction_valid",
        "V_real",
        "B_feed_cum",
        "B_perfusion_cum",
        "B_feed_rate",
        "B_perfusion_rate",
    ]
    columns = header[4:]
    mean_path = tmp_path / "predictions.csv"
    std_path = tmp_path / "predictions_std.csv"

    postprocessing.export_predictions_csv(wrapper, mean_exports, mean_path, ("p1",))
    postprocessing.export_predictions_csv(wrapper, std_exports, std_path, ("p1",))

    mean_rows = pd.read_csv(mean_path)
    std_rows = pd.read_csv(std_path)
    assert mean_rows.columns.tolist() == header
    assert std_rows.columns.tolist() == header
    assert mean_rows["prediction_valid"].all()
    assert std_rows["prediction_valid"].all()
    np.testing.assert_allclose(
        np.vstack((mean_rows[columns], std_rows[columns])),
        [
            [0.0, 0.0, 0.3, -0.2],
            [0.4, -0.5, 0.4, -0.5],
            [0.0, 0.0, 0.2, 0.1],
            [0.2, 0.2, 0.2, 0.2],
        ],
    )


def test_export_predictions_csv_includes_auxiliary_columns(tmp_path: Path):
    _collection, store, wrapper = _build_single_process_runtime(
        q_scaled=1.5,
        q_scale=2.0,
        auxiliary={
            "mu_raw": jnp.asarray(-0.75),
            "latent_pair": jnp.asarray([4.0, 5.0]),
        },
    )

    _, _, dense_exports = compute_dense_exports(
        wrapper,
        store,
        ("p1",),
        solver_max_steps=256,
        solver_rtol=1e-4,
        solver_atol=1e-6,
        solver_use_jump_ts=True,
        prediction_grid_n=9,
    )
    out_path = tmp_path / "predictions.csv"
    postprocessing.export_predictions_csv(wrapper, dense_exports, out_path, ("p1",))

    rows = pd.read_csv(out_path)
    assert rows.columns.tolist() == [
        "process",
        "t",
        "prediction_valid",
        "c_biomass",
        "V_real",
        "q_biomass",
        "aux_latent_pair_0",
        "aux_latent_pair_1",
        "aux_mu_raw",
    ]
    assert not rows.empty
    assert np.allclose(rows["aux_latent_pair_0"], 4.0)
    assert np.allclose(rows["aux_latent_pair_1"], 5.0)
    assert np.allclose(rows["aux_mu_raw"], -0.75)


def test_export_predictions_csv_blanks_invalid_integer_and_boolean_auxiliary(
    tmp_path: Path,
):
    wrapper = SimpleNamespace(
        modeled_RMC_names=("biomass",),
        modeled_PV_names=(),
        modeled_Inflow_names=(),
        modeled_Outflow_names=(),
        rhs_ode=SimpleNamespace(name_modeled_rates=("q_biomass",)),
    )
    export = postprocessing.DenseProcessExport(
        t=np.asarray([0.0, 1.0]),
        prediction_valid=np.asarray([True, False]),
        c_species=np.asarray([[1.0], [9.0]]),
        v_real=np.asarray([1.0, 9.0]),
        b_modeled_cum=np.zeros((2, 0)),
        q_rates=np.asarray([[0.1], [9.0]]),
        modeled_Inflow_rates=np.zeros((2, 0)),
        modeled_Outflow_rates=np.zeros((2, 0)),
        auxiliary={
            "flag": np.asarray([True, False]),
            "regime": np.asarray([3, 9]),
        },
    )
    path = tmp_path / "predictions.csv"

    postprocessing.export_predictions_csv(wrapper, {"p1": export}, path)

    rows = pd.read_csv(path)
    assert rows["prediction_valid"].tolist() == [True, False]
    assert bool(rows.loc[0, "aux_flag"])
    assert rows.loc[0, "aux_regime"] == 3
    output_columns = rows.columns.difference(["process", "t", "prediction_valid"])
    assert rows.loc[1, output_columns].isna().all()


def test_aggregate_dense_exports_requires_every_model_to_be_valid():
    def export(values, valid):
        values = np.asarray(values, dtype=float)
        return postprocessing.DenseProcessExport(
            t=np.asarray([0.0, 1.0]),
            prediction_valid=np.asarray(valid),
            c_species=values[:, None],
            v_real=values,
            b_modeled_cum=np.zeros((2, 0)),
            q_rates=values[:, None],
            modeled_Inflow_rates=np.zeros((2, 0)),
            modeled_Outflow_rates=np.zeros((2, 0)),
        )

    mean, std = postprocessing.aggregate_dense_exports(
        [
            {"p1": export([1.0, 2.0], [True, True])},
            {"p1": export([3.0, 999.0], [True, False])},
        ]
    )

    np.testing.assert_array_equal(mean["p1"].prediction_valid, [True, False])
    np.testing.assert_array_equal(std["p1"].prediction_valid, [True, False])


def _mismatched_aux_exports() -> dict[str, postprocessing.DenseProcessExport]:
    return {
        "p1": postprocessing.DenseProcessExport(
            t=np.asarray([0.0, 1.0], dtype=float),
            prediction_valid=np.ones(2, dtype=bool),
            c_species=np.asarray([[1.0], [1.0]], dtype=float),
            v_real=np.asarray([1.0, 1.0], dtype=float),
            b_modeled_cum=np.zeros((2, 0), dtype=float),
            q_rates=np.asarray([[0.0], [0.0]], dtype=float),
            modeled_Inflow_rates=np.zeros((2, 0), dtype=float),
            modeled_Outflow_rates=np.zeros((2, 0), dtype=float),
            auxiliary={"mu_raw": np.asarray([-1.0, -1.0], dtype=float)},
        ),
        "p2": postprocessing.DenseProcessExport(
            t=np.asarray([0.0, 1.0], dtype=float),
            prediction_valid=np.ones(2, dtype=bool),
            c_species=np.asarray([[1.0], [1.0]], dtype=float),
            v_real=np.asarray([1.0, 1.0], dtype=float),
            b_modeled_cum=np.zeros((2, 0), dtype=float),
            q_rates=np.asarray([[0.0], [0.0]], dtype=float),
            modeled_Inflow_rates=np.zeros((2, 0), dtype=float),
            modeled_Outflow_rates=np.zeros((2, 0), dtype=float),
            auxiliary={"latent_pair": np.asarray([[1.0, 2.0], [1.0, 2.0]])},
        ),
    }


def test_aggregate_dense_exports_rejects_mismatched_time_grids():
    def export(t):
        rows = len(t)
        return postprocessing.DenseProcessExport(
            t=np.asarray(t, dtype=float),
            prediction_valid=np.ones(rows, dtype=bool),
            c_species=np.zeros((rows, 1)),
            v_real=np.zeros(rows),
            b_modeled_cum=np.zeros((rows, 0)),
            q_rates=np.zeros((rows, 1)),
            modeled_Inflow_rates=np.zeros((rows, 0)),
            modeled_Outflow_rates=np.zeros((rows, 0)),
        )

    with pytest.raises(ValueError, match="different time grids for process 'p1'"):
        postprocessing.aggregate_dense_exports(
            [{"p1": export([0.0, 1.0])}, {"p1": export([0.0, 1.5])}]
        )


def test_export_predictions_csv_rejects_mismatched_auxiliary_columns(tmp_path: Path):
    class _RhsOde:
        name_modeled_rates = ("q_biomass",)

    class _Wrapper:
        modeled_RMC_names = ("biomass",)
        modeled_PV_names = ()
        modeled_Inflow_names = ()
        modeled_Outflow_names = ()
        rhs_ode = _RhsOde()

    with pytest.raises(
        ValueError,
        match="predictions.csv auxiliary columns differ across processes",
    ):
        postprocessing.export_predictions_csv(
            _Wrapper(),
            _mismatched_aux_exports(),
            tmp_path / "predictions.csv",
        )


# ---------------------------------------------------------------------------
# LOO run and seed sweep entries
# ---------------------------------------------------------------------------


def _fake_run(run_dir: Path, *, seed=0, best: str | None = "step_2") -> Path:
    """A run dir with config.json, latest and best checkpoint weights."""
    for step in ("latest", "step_2"):
        (run_dir / "checkpoints" / step).mkdir(parents=True)
        (run_dir / "checkpoints" / step / "params.eqx").write_bytes(b"")
    (run_dir / "config.json").write_text(
        json.dumps({"status": "complete", "config": {"train": {"seed": seed}}})
    )
    if best is not None:
        (run_dir / "checkpoints" / "retention.json").write_text(
            json.dumps({"best": [{"step": 2, "dir": best, "score": 0.1}]})
        )
    return run_dir


def _fake_loo_run(run_dir: Path, slugs, *, seed=0, best="step_2") -> None:
    """Fold runs plus the loo_summary.csv that records them (mean row last)."""
    for slug in slugs:
        _fake_run(run_dir / "folds" / slug, seed=seed, best=best)
    rows = [{"fold_idx": i, "fold_slug": slug} for i, slug in enumerate(slugs)]
    rows.append({"fold_idx": "mean", "fold_slug": "mean"})
    pd.DataFrame(rows).to_csv(run_dir / "loo_summary.csv", index=False)


def _fake_root(root: Path, seed, *, loo: bool, status: str = "complete") -> Path:
    root.mkdir(parents=True)
    (root / "config.json").write_text(
        json.dumps({"status": status, "config": {"train": {"seed": seed}}})
    )
    if loo:
        (root / "loo-config.json").write_text("{}")
    return root


def _params(run_dir: Path, step: str) -> Path:
    return run_dir / "checkpoints" / step / "params.eqx"


def test_expand_loo_run_to_its_recorded_folds(tmp_path):
    root = _fake_root(tmp_path / "loo", 0, loo=True)
    _fake_loo_run(root, ["p2", "p1"])
    (root / "folds" / ".DS_Store").write_text("")  # not a fold

    assert train_serialization.expand_model_dir(root, "best") == (
        ("p2", _params(root / "folds" / "p2", "step_2")),
        ("p1", _params(root / "folds" / "p1", "step_2")),
    )


def test_expand_loo_run_next_to_the_users_loo_config(tmp_path):
    (tmp_path / "loo-config.json").write_text("{}")  # the user's own config
    root = _fake_root(tmp_path / "loo_run", 0, loo=True)
    _fake_loo_run(root, ["p1"])

    assert train_serialization.expand_model_dir(root, "latest") == (
        ("p1", _params(root / "folds" / "p1", "latest")),
    )


def test_expand_loo_seed_sweep_to_seeds_times_folds(tmp_path):
    root = _fake_root(tmp_path / "sweep", [5, 3], loo=True)
    for seed in (5, 3):
        _fake_loo_run(root / f"seed_{seed}", ["p1", "p2"], seed=seed)

    members = train_serialization.expand_model_dir(root, "latest")

    assert [name for name, _path in members] == [
        "seed_5_p1",
        "seed_5_p2",
        "seed_3_p1",
        "seed_3_p2",
    ]
    assert members[2][1] == _params(root / "seed_3" / "folds" / "p1", "latest")
    # One seed of the sweep expands to that seed's folds.
    assert train_serialization.expand_model_dir(root / "seed_3", "latest") == (
        ("p1", _params(root / "seed_3" / "folds" / "p1", "latest")),
        ("p2", _params(root / "seed_3" / "folds" / "p2", "latest")),
    )


def test_expand_train_seed_sweep_to_one_member_per_seed(tmp_path):
    root = _fake_root(tmp_path / "sweep", [1, 2], loo=False)
    for seed in (1, 2):
        _fake_run(root / f"seed_{seed}", seed=seed)

    assert train_serialization.expand_model_dir(root, "best") == (
        ("seed_1", _params(root / "seed_1", "step_2")),
        ("seed_2", _params(root / "seed_2", "step_2")),
    )


def test_expand_passes_plain_entries_through(tmp_path):
    run = _fake_run(tmp_path / "run")

    assert train_serialization.expand_model_dir(run, None) == ((None, run),)
    with pytest.raises(ValueError, match="only to LOO run and seed sweep"):
        train_serialization.expand_model_dir(run, "latest")


def test_expand_requires_a_checkpoint_a_complete_run_and_its_weights(tmp_path):
    root = _fake_root(tmp_path / "loo", 0, loo=True)
    _fake_loo_run(root, ["p1"], best=None)
    with pytest.raises(ValueError, match='set "checkpoint"'):
        train_serialization.expand_model_dir(root, None)
    with pytest.raises(FileNotFoundError, match="no best checkpoint"):
        train_serialization.expand_model_dir(root, "best")
    (_params(root / "folds" / "p1", "latest")).unlink()
    with pytest.raises(FileNotFoundError, match="missing checkpoint weights"):
        train_serialization.expand_model_dir(root, "latest")
    running = _fake_root(tmp_path / "running", [1], loo=False, status="running")
    with pytest.raises(ValueError, match="not complete"):
        train_serialization.expand_model_dir(running, "latest")


def test_forward_names_expanded_members_after_their_entry(tmp_path):
    root = _fake_root(tmp_path / "loo", [3], loo=True)
    _fake_loo_run(root / "seed_3", ["p1"], seed=3)

    models = cli._expand_model_refs(
        (
            cli.ModelRef(path=root, checkpoint="latest"),
            cli.ModelRef(name="cv", path=root, checkpoint="latest"),
        )
    )

    assert [ref.name for ref in models] == ["loo_seed_3_p1", "cv_seed_3_p1"]
