"""Tests for the config-driven Leave-one/some-process-out CV orchestrator."""

from __future__ import annotations

import gzip
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import pandas as pd
import pytest

from hybrax.format.dataclasses import (
    AugmentedBioProcess,
    BioProcess,
    BioProcessCollection,
    BioProcessMetadata,
    Outflow,
    ReactorMedium,
    ReactorMediumComponent,
    TimeAxis,
    TimeSeries,
    Volume,
)
from hybrax.train import cli, serialization
from hybrax.train import loo as loo_mod
from hybrax.train.harness import PreparedTraining, TrainHarnessResult
from hybrax.train.loo import (
    Fold,
    FoldResult,
    LOOResult,
    _build_fold_groups,
    _read_final_train_loss,
    _write_summary_and_aggregate,
    resolve_folds,
    run_loo_cv,
    run_single_fold,
)
from hybrax.train.run_config import (
    DataConfig,
    HoldoutSet,
    LooConfig,
    ParallelConfig,
    RunConfig,
    TrainConfig,
)
from hybrax.train.sweep import compute_parallel_runs

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_process(name: str, biomass_values=(1.0, 0.8, 0.64)) -> BioProcess:
    return BioProcess(
        metadata=BioProcessMetadata(name=name, process_type="fed_batch"),
        time_axis=TimeAxis(unit="h", start=0.0, end=2.0, time_reference="start"),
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
                        times=jnp.asarray([1.0]),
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
                    concentration=TimeSeries(
                        times=jnp.asarray([0.0, 1.0, 2.0]),
                        values=jnp.asarray(biomass_values),
                    ),
                ),
            },
        ),
        process_variables={},
    )


def _make_augmented(name: str, parent: str) -> AugmentedBioProcess:
    base = _make_process(name)
    return AugmentedBioProcess(
        metadata=base.metadata,
        time_axis=base.time_axis,
        volume=base.volume,
        reactor_medium=base.reactor_medium,
        process_variables=base.process_variables,
        parent_process=parent,
    )


def _three_parent_collection() -> BioProcessCollection:
    return BioProcessCollection(
        processes={
            "p1": _make_process("p1"),
            "p2": _make_process("p2", biomass_values=(0.9, 0.72, 0.58)),
            "p3": _make_process("p3", biomass_values=(1.1, 0.88, 0.70)),
        },
        metadata={},
    )


def _augmented_collection() -> BioProcessCollection:
    return BioProcessCollection(
        processes={
            "P0": _make_process("P0"),
            "P0_aug": _make_augmented("P0_aug", "P0"),
            "P1": _make_process("P1", biomass_values=(0.5, 0.4, 0.32)),
        },
        metadata={},
    )


def _run_config(seed: int = 10) -> RunConfig:
    return RunConfig(
        data=DataConfig(prepared=Path("prepared.json")),
        train=TrainConfig(epochs=2, seed=seed),
    )


# ---------------------------------------------------------------------------
# _build_fold_groups (unchanged behaviour, drives the auto-LOO fallback)
# ---------------------------------------------------------------------------


def test_build_fold_groups_returns_one_group_per_parent():
    groups = _build_fold_groups(_three_parent_collection())
    assert groups == (("p1", ("p1",)), ("p2", ("p2",)), ("p3", ("p3",)))


def test_build_fold_groups_attaches_augmented_children_to_parent():
    groups = _build_fold_groups(_augmented_collection())
    assert groups == (("P0", ("P0", "P0_aug")), ("P1", ("P1",)))


def test_build_fold_groups_rejects_orphan_augmented_child():
    collection = BioProcessCollection(
        processes={
            "P0": _make_process("P0"),
            "ghost_aug": _make_augmented("ghost_aug", "ghost"),
        },
        metadata={},
    )
    with pytest.raises(ValueError, match="references parent_process 'ghost'"):
        _build_fold_groups(collection)


# ---------------------------------------------------------------------------
# resolve_folds — auto-LOO fallback
# ---------------------------------------------------------------------------


def test_resolve_folds_auto_one_per_parent():
    folds = resolve_folds(_three_parent_collection(), None)
    assert [f.slug for f in folds] == ["p1", "p2", "p3"]
    assert folds[0].test == ("p1",)
    assert folds[0].train == ("p2", "p3")
    assert all(set(f.test).isdisjoint(f.train) for f in folds)


def test_resolve_folds_auto_slug_replaces_unsafe_characters():
    long_name = "p" * 100  # safe names keep their directory, with no length cap
    collection = BioProcessCollection(
        processes={
            "Run 1": _make_process("Run 1"),
            long_name: _make_process(long_name, biomass_values=(0.9, 0.72, 0.58)),
        },
        metadata={},
    )
    folds = resolve_folds(collection, None)
    assert [f.slug for f in folds] == ["Run_1", long_name]
    assert folds[0].test == ("Run 1",)


def test_resolve_folds_auto_slug_collision_raises():
    collection = BioProcessCollection(
        processes={
            "Run 1": _make_process("Run 1"),
            "Run_1": _make_process("Run_1", biomass_values=(0.9, 0.72, 0.58)),
        },
        metadata={},
    )
    with pytest.raises(ValueError, match="same output directory slug 'Run_1'"):
        resolve_folds(collection, None)


def test_read_fold_losses_keeps_literal_names_and_real_rows(tmp_path):
    # A process may be called like a summary row or like a pandas NA token.
    (tmp_path / "losses.csv").write_text(
        "process,total,biomass,split\n"
        "train (mean),1,1,train\n"
        "#NA,2,2,holdout\n"
        "total (mean),1.5,1.5,\n"
        "train (mean),9,9,train\n"
        "holdout (mean),2,2,holdout\n"
    )

    target_names, losses = loo_mod._read_fold_losses(tmp_path)

    assert target_names == ("biomass",)
    assert losses["train (mean)"] == (1.0, (1.0,))
    assert losses["#NA"] == (2.0, (2.0,))


def test_resolve_folds_auto_groups_augmented_with_parent():
    folds = resolve_folds(_augmented_collection(), None)
    assert [f.slug for f in folds] == ["P0", "P1"]
    # Holding out P0 also holds out its augmented child; train is only P1.
    assert folds[0].test == ("P0", "P0_aug")
    assert folds[0].train == ("P1",)
    # Holding out P1 keeps P0 + its augmented child together in train.
    assert folds[1].test == ("P1",)
    assert set(folds[1].train) == {"P0", "P0_aug"}


def test_resolve_folds_auto_requires_two_parents():
    collection = BioProcessCollection(processes={"only": _make_process("only")})
    with pytest.raises(ValueError, match="requires >= 2 parent processes"):
        resolve_folds(collection, None)


# ---------------------------------------------------------------------------
# resolve_folds — explicit per_fold_holdout_sets
# ---------------------------------------------------------------------------


def test_resolve_folds_explicit_default_train():
    loo_cfg = LooConfig(
        per_fold_holdout_sets=(HoldoutSet(test=("p1",)), HoldoutSet(test=("p2", "p3")))
    )
    folds = resolve_folds(_three_parent_collection(), loo_cfg)
    assert folds[0].test == ("p1",)
    assert folds[0].train == ("p2", "p3")
    assert folds[1].test == ("p2", "p3")
    assert folds[1].train == ("p1",)
    assert folds[1].slug == "p2+p3"


def test_resolve_folds_explicit_pinned_train():
    loo_cfg = LooConfig(
        per_fold_holdout_sets=(HoldoutSet(test=("p2", "p3"), train=("p1",)),)
    )
    folds = resolve_folds(_three_parent_collection(), loo_cfg)
    assert folds[0].train == ("p1",)


def test_resolve_folds_explicit_default_train_excludes_augmented_child():
    # test=[P0]; default train = everything not in test, but P0_aug must drop out
    # because its parent P0 is held out (no leak).
    loo_cfg = LooConfig(per_fold_holdout_sets=(HoldoutSet(test=("P0",)),))
    folds = resolve_folds(_augmented_collection(), loo_cfg)
    assert folds[0].train == ("P1",)


def test_resolve_folds_explicit_train_leak_raises():
    # Pinning P0_aug into train while its parent P0 is held out is a leak.
    loo_cfg = LooConfig(
        per_fold_holdout_sets=(HoldoutSet(test=("P0",), train=("P1", "P0_aug")),)
    )
    with pytest.raises(ValueError, match="leaks augmentation-group"):
        resolve_folds(_augmented_collection(), loo_cfg)


def _two_child_collection() -> BioProcessCollection:
    return BioProcessCollection(
        processes={
            "P0": _make_process("P0"),
            "C1": _make_augmented("C1", "P0"),
            "C2": _make_augmented("C2", "P0"),
            "P1": _make_process("P1", biomass_values=(0.5, 0.4, 0.32)),
        },
        metadata={},
    )


def test_resolve_folds_child_held_out_alone_excludes_whole_group():
    # Holding out only the augmented child must exclude its parent AND siblings
    # from train (the held-out child is a synthetic variant of P0).
    loo_cfg = LooConfig(per_fold_holdout_sets=(HoldoutSet(test=("C1",)),))
    folds = resolve_folds(_two_child_collection(), loo_cfg)
    assert folds[0].train == ("P1",)  # P0 and C2 excluded, not just C1


def test_resolve_folds_explicit_train_parent_of_held_out_child_raises():
    # test=child, train pins the parent -> parent leaks the held-out variant.
    loo_cfg = LooConfig(
        per_fold_holdout_sets=(HoldoutSet(test=("C1",), train=("P0", "P1")),)
    )
    with pytest.raises(ValueError, match="leaks augmentation-group"):
        resolve_folds(_two_child_collection(), loo_cfg)


def test_resolve_folds_named_fold_slug():
    loo_cfg = LooConfig(
        per_fold_holdout_sets=(
            HoldoutSet(name="control, high S", test=("p1", "p2")),
            HoldoutSet(name="1003 47µLS@5h", test=("p3",)),
        )
    )
    folds = resolve_folds(_three_parent_collection(), loo_cfg)
    assert folds[0].slug == "control_high_S"
    assert folds[1].slug == "1003_47µLS_5h"


def test_resolve_folds_duplicate_slug_raises():
    loo_cfg = LooConfig(
        per_fold_holdout_sets=(
            HoldoutSet(name="dup", test=("p1",)),
            HoldoutSet(name="dup", test=("p2",)),
        )
    )
    with pytest.raises(ValueError, match="same output directory slug"):
        resolve_folds(_three_parent_collection(), loo_cfg)


def test_resolve_folds_explicit_unknown_test_raises():
    loo_cfg = LooConfig(per_fold_holdout_sets=(HoldoutSet(test=("ghost",)),))
    with pytest.raises(ValueError, match="unknown process name"):
        resolve_folds(_three_parent_collection(), loo_cfg)


def test_resolve_folds_explicit_overlap_raises():
    loo_cfg = LooConfig(
        per_fold_holdout_sets=(HoldoutSet(test=("p1",), train=("p1", "p2")),)
    )
    with pytest.raises(ValueError, match="both test and train"):
        resolve_folds(_three_parent_collection(), loo_cfg)


# ---------------------------------------------------------------------------
# resolve_folds — data_processes restriction
# ---------------------------------------------------------------------------


def test_resolve_folds_classic_respects_data_processes():
    folds = resolve_folds(_three_parent_collection(), None, data_processes=("p1", "p2"))
    assert [f.slug for f in folds] == ["p1", "p2"]
    assert all("p3" not in (*f.test, *f.train) for f in folds)


def test_resolve_folds_classic_data_processes_default_train_excludes_restricted():
    folds = resolve_folds(_three_parent_collection(), None, data_processes=("p1", "p2"))
    assert folds[0].train == ("p2",)


def test_resolve_folds_data_processes_child_without_parent_raises():
    with pytest.raises(ValueError, match="excludes its parent process 'P0'"):
        resolve_folds(_augmented_collection(), None, data_processes=("P0_aug", "P1"))


def test_resolve_folds_data_processes_parent_without_child_is_allowed():
    folds = resolve_folds(_augmented_collection(), None, data_processes=("P0", "P1"))
    assert [f.slug for f in folds] == ["P0", "P1"]
    assert folds[0].test == ("P0",)
    assert folds[0].train == ("P1",)


def test_resolve_folds_data_processes_unknown_name_raises():
    with pytest.raises(ValueError, match="data.processes.*unknown process name"):
        resolve_folds(_three_parent_collection(), None, data_processes=("p1", "ghost"))


def test_resolve_folds_per_fold_test_outside_data_processes_raises():
    loo_cfg = LooConfig(per_fold_holdout_sets=(HoldoutSet(test=("p3",)),))
    with pytest.raises(ValueError, match="excluded by data.processes"):
        resolve_folds(_three_parent_collection(), loo_cfg, data_processes=("p1", "p2"))


def test_resolve_folds_per_fold_train_outside_data_processes_raises():
    loo_cfg = LooConfig(
        per_fold_holdout_sets=(HoldoutSet(test=("p1",), train=("p3",)),)
    )
    with pytest.raises(ValueError, match="excluded by data.processes"):
        resolve_folds(_three_parent_collection(), loo_cfg, data_processes=("p1", "p2"))


def test_resolve_folds_per_fold_default_train_restricted_by_data_processes():
    loo_cfg = LooConfig(per_fold_holdout_sets=(HoldoutSet(test=("p1",)),))
    folds = resolve_folds(
        _three_parent_collection(), loo_cfg, data_processes=("p1", "p2")
    )
    assert folds[0].train == ("p2",)


def test_resolve_folds_data_processes_none_matches_unrestricted():
    collection = _three_parent_collection()
    assert resolve_folds(collection, None, data_processes=None) == resolve_folds(
        collection, None
    )


# ---------------------------------------------------------------------------
# compute_parallel_runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_folds", "n_cpu", "requested", "workers", "expected"),
    [
        (9, 16, 4, 1, 4),
        (9, 8, 20, 1, 8),  # capped at the CPU count
        (3, 16, 20, 1, 3),  # capped at the fold count
        (9, 16, 9, 4, 4),  # parallel * workers <= n_cpu
        (9, 2, 4, 4, 1),  # never below one fold
    ],
)
def test_parallel_folds_fit_fold_count_and_cpu_budget(
    n_folds, n_cpu, requested, workers, expected
):
    assert compute_parallel_runs(n_folds, n_cpu, requested, workers) == expected


# ---------------------------------------------------------------------------
# _write_summary_and_aggregate (reads fold losses back from disk)
# ---------------------------------------------------------------------------


def _write_stub_fold(output_dir: Path, fold: Fold, *, target: str = "biomass") -> None:
    fold_dir = output_dir / "folds" / fold.slug
    fold_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"process": n, "total": 0.5, target: 0.5, "split": "holdout"} for n in fold.test
    ] + [
        {"process": n, "total": 0.1, target: 0.1, "split": "train"} for n in fold.train
    ]
    pd.DataFrame(rows).to_csv(fold_dir / "losses.csv", index=False)
    (fold_dir / "trained_wrapper.meta.json").write_text(
        json.dumps({"training": {"final_mean_loss": 0.2}})
    )


def test_summary_and_aggregate_from_disk(tmp_path):
    folds = resolve_folds(_three_parent_collection(), None)
    for fold in folds:
        _write_stub_fold(tmp_path, fold)

    aggregate = _write_summary_and_aggregate(
        folds=folds,
        output_dir=tmp_path,
        summary_csv_path=tmp_path / "loo_summary.csv",
        aggregate_json_path=tmp_path / "loo_aggregate.json",
        seed=10,
    )

    df = pd.read_csv(tmp_path / "loo_summary.csv")
    assert len(df) == len(folds) + 1  # one row per fold + mean row
    assert set(df.columns) >= {
        "fold_idx",
        "fold_slug",
        "test",
        "holdout_total",
        "holdout_biomass",
        "train_mean_total",
        "final_train_loss",
    }
    # Each fold's holdout loss is the stub 0.5; train mean is 0.1.
    per_fold = df[df["fold_slug"] != "mean"]
    assert (per_fold["holdout_total"] == 0.5).all()
    assert (per_fold["train_mean_total"] == 0.1).all()
    assert df.iloc[-1]["fold_slug"] == "mean"

    assert aggregate["n_folds"] == 3
    assert aggregate["seed"] == 10
    assert aggregate["holdout_total_mean"] == pytest.approx(0.5)


def test_null_final_train_loss_remains_missing_not_finite(tmp_path):
    fold_dir = tmp_path / "fold"
    fold_dir.mkdir()
    (fold_dir / "trained_wrapper.meta.json").write_text(
        '{"training": {"final_mean_loss": null}}', encoding="utf-8"
    )

    assert math.isnan(_read_final_train_loss(fold_dir))


# ---------------------------------------------------------------------------
# run_single_fold (worker) with mocked training/forward
# ---------------------------------------------------------------------------


def _stub_train_result() -> TrainHarnessResult:
    return TrainHarnessResult(
        trained_wrapper=object(),
        mean_loss_by_step=(1.0, 0.5),
        batch_process_names_by_step=(),
        per_process_loss_by_step=(),
        compile_warmup_seconds=0.0,
        step_time_seconds=(),
    )


def _patch_worker_internals(monkeypatch) -> dict[str, Any]:
    captured: dict[str, Any] = {}
    reloaded_wrapper = object()

    def fake_prepare(coll, *, config, custom_module, run_config):
        captured["process_names"] = config.process_names
        captured["seed"] = config.seed
        captured["holdout"] = config.holdout_processes
        captured["run_config"] = run_config
        return PreparedTraining(
            store=object(),
            reaction_module=object(),
            loss_module=SimpleNamespace(loss_names=("X",)),
            config=config,
            optimizer=object(),
            prediction_parent_process_names=("p1", "p2", "p3"),
        )

    def fake_evaluate(
        wrapper,
        store,
        *,
        config,
        training_process_names,
        prediction_process_names,
        **_kw,
    ):
        captured["evaluation_wrapper"] = wrapper
        captured["training_process_names"] = training_process_names
        captured["eval_process_names"] = config.process_names
        captured["prediction_process_names"] = prediction_process_names
        return SimpleNamespace()

    def fake_write(*, output_dir, **_kw):
        captured["fold_dir"] = Path(output_dir)

    monkeypatch.setattr("hybrax.train.loo.prepare_training", fake_prepare)
    monkeypatch.setattr(
        "hybrax.train.loo.train_collection", lambda *_a, **_k: _stub_train_result()
    )
    monkeypatch.setattr("hybrax.train.loo.evaluate_trained_wrapper", fake_evaluate)
    monkeypatch.setattr("hybrax.train.cli._write_train_results", fake_write)
    monkeypatch.setattr(loo_mod, "save_model", lambda *_a, **_k: None)
    monkeypatch.setattr(
        loo_mod,
        "load_trained_wrapper",
        lambda _path, *, template: (
            captured.update(reload_template=template) or reloaded_wrapper
        ),
    )
    monkeypatch.setattr(loo_mod, "save_model_metadata", lambda *_a, **_k: None)
    captured["reloaded_wrapper"] = reloaded_wrapper
    return captured


def test_run_single_fold_trains_excluding_holdout(monkeypatch, tmp_path):
    collection = _three_parent_collection()
    captured = _patch_worker_internals(monkeypatch)
    cfg = _run_config(seed=10)
    cfg = cfg.model_copy(
        update={"output": cfg.output.model_copy(update={"predictions": "parents"})}
    )
    custom_py = tmp_path / "shared-custom.py"
    custom_py.write_text("VALUE = 1\n")

    result = run_single_fold(
        collection,
        cfg=cfg,
        custom_module=None,
        output_dir=tmp_path,
        fold_idx=1,
        custom_py=custom_py,
    )

    assert isinstance(result, FoldResult)
    assert result.fold.test == ("p2",)
    assert captured["process_names"] == ("p1", "p3")
    assert captured["holdout"] == ("p2",)
    assert captured["prediction_process_names"] == ("p1", "p3", "p2")
    assert captured["evaluation_wrapper"] is captured["reloaded_wrapper"]
    assert result.train_result.trained_wrapper is captured["reloaded_wrapper"]
    assert captured["reload_template"] is not result.train_result.trained_wrapper
    assert result.fold_dir == tmp_path / "folds" / "p2"
    effective = captured["run_config"]
    assert effective.data.processes == ("p1", "p3")
    assert effective.train.seed == 10  # every fold trains with train.seed
    assert effective.output.dir == result.fold_dir.resolve()
    document = json.loads((result.fold_dir / "config.json").read_text())
    assert document["status"] == "complete"
    # Every fold config pins the input its model trained on: the shared
    # reconstruction path refuses to rebuild a model without it.
    assert document["inputs"]["prepared_input"] == {
        "path": str(cfg.data.prepared),
        "content_hash": serialization.content_hash(collection),
        "raw_hash": None,
    }
    assert document["updates_completed"] == 0
    assert document["final_mean_loss"] == 0.5
    bundled = document["config"]
    assert bundled["data"]["processes"] == ["p1", "p3"]
    assert bundled["train"]["seed"] == 10
    assert bundled["custom_py"] == str(result.fold_dir / "custom.py")
    assert (result.fold_dir / "custom.py").read_text() == "VALUE = 1\n"


def test_holdout_is_test_set_only_not_all_nontrain(monkeypatch, tmp_path):
    # 4 processes; explicit fold pins train=[p1], test=[p2]; p3 and p4 are in
    # NEITHER. The holdout must be EXACTLY the test set, and the fold must only
    # evaluate train ∪ test (p3/p4 are excluded, not silently labelled holdout).
    collection = BioProcessCollection(
        processes={
            "p1": _make_process("p1"),
            "p2": _make_process("p2"),
            "p3": _make_process("p3"),
            "p4": _make_process("p4"),
        },
        metadata={},
    )
    captured = _patch_worker_internals(monkeypatch)
    cfg = RunConfig(
        data=DataConfig(prepared=Path("prepared.json")),
        train=TrainConfig(epochs=2, seed=0),
        loo=LooConfig(
            per_fold_holdout_sets=(HoldoutSet(test=("p2",), train=("p1",)),),
        ),
    )

    result = run_single_fold(
        collection, cfg=cfg, custom_module=None, output_dir=tmp_path, fold_idx=0
    )

    assert result.fold.train == ("p1",)
    assert result.fold.test == ("p2",)
    assert captured["training_process_names"] == ("p1",)
    assert captured["holdout"] == ("p2",)  # holdout loss = TEST set only
    assert set(captured["eval_process_names"]) == {"p1", "p2"}  # p3/p4 excluded


def test_run_single_fold_out_of_range(monkeypatch, tmp_path):
    collection = _three_parent_collection()
    _patch_worker_internals(monkeypatch)
    with pytest.raises(ValueError, match="out of range"):
        run_single_fold(
            collection,
            cfg=_run_config(),
            custom_module=None,
            output_dir=tmp_path,
            fold_idx=9,
        )


def test_run_single_fold_respects_data_processes_restriction(monkeypatch, tmp_path):
    collection = _three_parent_collection()
    captured = _patch_worker_internals(monkeypatch)
    cfg = RunConfig(
        data=DataConfig(prepared=Path("prepared.json"), processes=("p1", "p2")),
        train=TrainConfig(epochs=2, seed=10),
    )

    result = run_single_fold(
        collection, cfg=cfg, custom_module=None, output_dir=tmp_path, fold_idx=1
    )

    assert result.fold.test == ("p2",)
    assert captured["process_names"] == ("p1",)
    assert "p3" not in captured["process_names"]

    with pytest.raises(ValueError, match="out of range"):
        run_single_fold(
            collection, cfg=cfg, custom_module=None, output_dir=tmp_path, fold_idx=2
        )


def test_prepare_single_fold_preserves_prediction_parent_names(monkeypatch, tmp_path):
    def fake_prepare(*_args, config, **_kwargs):
        return PreparedTraining(
            store=object(),
            reaction_module=object(),
            loss_module=SimpleNamespace(loss_names=("X",)),
            config=config,
            optimizer=object(),
            prediction_parent_process_names=("p1", "p2", "p3"),
        )

    monkeypatch.setattr(loo_mod, "prepare_training", fake_prepare)
    prepared = loo_mod.prepare_single_fold(
        _three_parent_collection(),
        cfg=_run_config(),
        custom_module=None,
        output_dir=tmp_path,
        fold_idx=1,
    )

    assert prepared.training.prediction_parent_process_names == ("p1", "p2", "p3")


# ---------------------------------------------------------------------------
# Artifact-backed orchestration and internal CLI modes
# ---------------------------------------------------------------------------


def test_produce_runtime_artifact_respects_data_processes(monkeypatch, tmp_path):
    collection = _three_parent_collection()
    store = SimpleNamespace(rhs_ode=object())

    selected_scale_processes = []
    validation_calls = []

    class _ProducerData:
        process_order = ("p1", "p2", "p3")
        augmentation_parents = (None, None, None)

        def select_training_parents(self, _collection, process_names):
            selected_scale_processes.append(tuple(process_names))
            validation_calls.append(("scale", tuple(process_names)))
            return self

    producer_data = _ProducerData()
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        "hybrax.format.serialization.load_process_collection", lambda _path: collection
    )
    monkeypatch.setattr(
        loo_mod,
        "ensure_prepared_training_semantics",
        lambda candidate: validation_calls.append(("semantics", candidate)),
    )

    def validate_parents(candidate):
        validation_calls.append(("parents", candidate))
        return True, ()

    monkeypatch.setattr(loo_mod, "validate_augmented_parent_refs", validate_parents)

    def validate_training(candidate, **kwargs):
        validation_calls.append(("training", candidate, kwargs))

    monkeypatch.setattr(loo_mod, "validate_for_training", validate_training)
    monkeypatch.setattr(
        loo_mod.TrainingDataStore,
        "from_collection",
        lambda *_args, **_kwargs: store,
    )
    monkeypatch.setattr(
        loo_mod.ProducerCollectionData,
        "from_collection",
        lambda *_args: producer_data,
    )
    scale_seeds = []
    monkeypatch.setattr(
        loo_mod,
        "_resolve_estimated_scales",
        lambda **kwargs: scale_seeds.append(kwargs["custom_cfg"].train.seed),
    )
    monkeypatch.setattr(
        loo_mod.RhsNames, "from_rhs_ode", classmethod(lambda _cls, _rhs: object())
    )
    monkeypatch.setattr(loo_mod, "content_hash", lambda _collection: "sha256:data")
    monkeypatch.setattr(loo_mod, "raw_hash", lambda _path: "sha256:raw")

    def fake_write(path, **kwargs):
        captured.update(path=path, **kwargs)
        return "sha256:artifact"

    monkeypatch.setattr(loo_mod, "write_runtime_artifact", fake_write)
    bundle = tmp_path / "loo-config.json"
    bundle.write_text("{}", encoding="utf-8")
    # A seed sweep shares one artifact, with scales from its first seed.
    cfg = _run_config(seed=(37, 5))
    cfg = cfg.model_copy(
        update={
            "data": cfg.data.model_copy(update={"processes": ("p1", "p2")}),
            "output": cfg.output.model_copy(update={"predictions": "none"}),
        }
    )

    identity = loo_mod.produce_runtime_artifact(
        cfg=cfg,
        custom_module=None,
        output_dir=tmp_path,
        bundle_path=bundle,
    )

    assert identity == "sha256:artifact"
    assert validation_calls[0] == ("parents", collection)
    assert validation_calls[1][0] == "semantics"
    assert validation_calls[2] == (
        "training",
        validation_calls[1][1],
        {"strict": True, "require_reaction_ode": True},
    )
    assert [call[0] for call in validation_calls] == [
        "parents",
        "semantics",
        "training",
        "scale",
        "scale",
    ]
    validated_parent_collection = validation_calls[1][1]
    assert validated_parent_collection is captured["parent_collection"]
    assert validated_parent_collection is not collection
    assert tuple(validated_parent_collection.processes) == ("p1", "p2", "p3")
    folds = tuple(record for record, _scales in captured["folds"])
    assert [(fold.test, fold.train) for fold in folds] == [
        (("p1",), ("p2",)),
        (("p2",), ("p1",)),
    ]
    assert selected_scale_processes == [("p2",), ("p1",)]
    assert scale_seeds == [37, 37]
    assert tuple(captured["parent_collection"].processes) == ("p1", "p2", "p3")

    cfg = cfg.model_copy(
        update={"loo": LooConfig(per_fold_holdout_sets=(HoldoutSet(test=("p3",)),))}
    )
    with pytest.raises(ValueError, match="excluded by data.processes"):
        loo_mod.produce_runtime_artifact(
            cfg=cfg,
            custom_module=None,
            output_dir=tmp_path,
            bundle_path=bundle,
        )


def test_produce_runtime_artifact_validates_augmented_parent_refs(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        "hybrax.format.serialization.load_process_collection",
        lambda _path: _three_parent_collection(),
    )
    monkeypatch.setattr(
        loo_mod,
        "validate_augmented_parent_refs",
        lambda _collection: (False, ("bad parent",)),
    )
    bundle = tmp_path / "loo-config.json"
    bundle.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="bad parent"):
        loo_mod.produce_runtime_artifact(
            cfg=_run_config(),
            custom_module=None,
            output_dir=tmp_path,
            bundle_path=bundle,
        )


def test_produce_runtime_artifact_rejects_invalid_augmented_name(monkeypatch, tmp_path):
    collection = _augmented_collection()
    collection.processes["P0\0aug"] = collection.processes.pop("P0_aug")
    monkeypatch.setattr(
        "hybrax.format.serialization.load_process_collection",
        lambda _path: collection,
    )
    bundle = tmp_path / "loo-config.json"
    bundle.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="not valid file names"):
        loo_mod.produce_runtime_artifact(
            cfg=_run_config(),
            custom_module=None,
            output_dir=tmp_path,
            bundle_path=bundle,
        )


def _runtime_metadata(collection):
    folds = resolve_folds(collection, None)
    records = tuple(loo_mod._fold_record(fold) for fold in folds)
    return loo_mod.RuntimeArtifactMetadata(
        identity="sha256:artifact",
        identity_inputs={
            "run_fingerprint": "sha256:fingerprint",
            "prepared_content_hash": "sha256:prepared",
            "prepared_raw_hash": "sha256:raw",
        },
        folds=records,
    )


def _patch_runtime_metadata(monkeypatch, tmp_path, metadata):
    artifact_path = tmp_path / "runtime-artifact"
    monkeypatch.setattr(
        loo_mod,
        "_runtime_metadata",
        lambda *_args, **_kwargs: (artifact_path, metadata),
    )
    return artifact_path


def test_runtime_metadata_rejects_replacement_artifact(monkeypatch, tmp_path):
    bundle = tmp_path / "loo-config.json"
    bundle.write_text("{}", encoding="utf-8")
    metadata = loo_mod.RuntimeArtifactMetadata(
        identity="sha256:replacement",
        identity_inputs={
            "run_fingerprint": loo_mod._fingerprint(bundle, None),
            "prepared_content_hash": "sha256:prepared",
            "prepared_raw_hash": "sha256:raw",
        },
        folds=_runtime_metadata(_three_parent_collection()).folds,
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "runtime_artifact": {
                    "format_version": loo_mod.FORMAT_VERSION,
                    "identity": "sha256:original",
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        loo_mod, "read_runtime_artifact_metadata", lambda _path: metadata
    )

    with pytest.raises(ValueError, match="does not match run config anchor"):
        loo_mod._runtime_metadata(tmp_path, bundle_path=bundle, custom_path=None)


def test_runtime_metadata_accepts_artifacts_without_a_raw_hash(monkeypatch, tmp_path):
    """LOO runs started before raw hashes were recorded can still resume."""
    bundle = tmp_path / "loo-config.json"
    bundle.write_text("{}", encoding="utf-8")
    metadata = loo_mod.RuntimeArtifactMetadata(
        identity="sha256:artifact",
        identity_inputs={
            "run_fingerprint": loo_mod._fingerprint(bundle, None),
            "prepared_content_hash": "sha256:prepared",
        },
        folds=_runtime_metadata(_three_parent_collection()).folds,
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "runtime_artifact": {
                    "format_version": loo_mod.FORMAT_VERSION,
                    "identity": "sha256:artifact",
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        loo_mod, "read_runtime_artifact_metadata", lambda _path: metadata
    )

    _path, loaded = loo_mod._runtime_metadata(
        tmp_path, bundle_path=bundle, custom_path=None
    )
    assert loaded is metadata


@pytest.mark.parametrize(
    "anchor",
    [
        {"format_version": True, "identity": "sha256:artifact"},
        {"format_version": loo_mod.FORMAT_VERSION, "identity": 1},
        {
            "format_version": loo_mod.FORMAT_VERSION,
            "identity": "sha256:artifact",
            "extra": 1,
        },
    ],
)
def test_runtime_metadata_requires_exact_typed_anchor(monkeypatch, tmp_path, anchor):
    bundle = tmp_path / "loo-config.json"
    bundle.write_text("{}", encoding="utf-8")
    (tmp_path / "config.json").write_text(
        json.dumps({"runtime_artifact": anchor}), encoding="utf-8"
    )
    monkeypatch.setattr(
        loo_mod,
        "read_runtime_artifact_metadata",
        lambda _path: pytest.fail("manifest read for invalid anchor"),
    )

    with pytest.raises(ValueError, match="invalid runtime artifact anchor"):
        loo_mod._runtime_metadata(tmp_path, bundle_path=bundle, custom_path=None)


def test_runtime_metadata_rejects_config_fingerprint_mismatch(monkeypatch, tmp_path):
    bundle = tmp_path / "loo-config.json"
    bundle.write_text("{}", encoding="utf-8")
    metadata = loo_mod.RuntimeArtifactMetadata(
        identity="sha256:artifact",
        identity_inputs={
            "run_fingerprint": "sha256:wrong",
            "prepared_content_hash": "sha256:prepared",
            "prepared_raw_hash": "sha256:raw",
        },
        folds=_runtime_metadata(_three_parent_collection()).folds,
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "runtime_artifact": {
                    "format_version": loo_mod.FORMAT_VERSION,
                    "identity": metadata.identity,
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        loo_mod, "read_runtime_artifact_metadata", lambda _path: metadata
    )

    with pytest.raises(ValueError, match="fingerprint does not match"):
        loo_mod._runtime_metadata(tmp_path, bundle_path=bundle, custom_path=None)


@pytest.mark.parametrize(
    "runtime",
    [
        None,
        {
            "artifact_format_version": loo_mod.FORMAT_VERSION,
            "artifact_identity": "sha256:artifact",
        },
        {
            "artifact_format_version": loo_mod.FORMAT_VERSION,
            "artifact_identity": "sha256:artifact",
            "fold_id": 0,
            "extra": True,
        },
        {
            "artifact_format_version": True,
            "artifact_identity": "sha256:artifact",
            "fold_id": 0,
        },
        {
            "artifact_format_version": loo_mod.FORMAT_VERSION,
            "artifact_identity": "sha256:artifact",
            "fold_id": False,
        },
        {
            "artifact_format_version": loo_mod.FORMAT_VERSION + 1,
            "artifact_identity": "sha256:artifact",
            "fold_id": 0,
        },
        {
            "artifact_format_version": loo_mod.FORMAT_VERSION,
            "artifact_identity": "sha256:other",
            "fold_id": 0,
        },
        {
            "artifact_format_version": loo_mod.FORMAT_VERSION,
            "artifact_identity": "sha256:artifact",
            "fold_id": 1,
        },
    ],
)
def test_fold_complete_rejects_malformed_binding_without_deleting(tmp_path, runtime):
    metadata = _runtime_metadata(_three_parent_collection())
    record = metadata.folds[0]
    fold_dir = tmp_path / record.slug
    fold_dir.mkdir()
    (fold_dir / "config.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "loo_runtime": runtime,
                "config": {"train": {"seed": 10}},
            }
        ),
        encoding="utf-8",
    )
    (fold_dir / "losses.csv").write_text("loss", encoding="utf-8")

    with pytest.raises(ValueError, match="does not match manifest"):
        loo_mod._fold_complete(fold_dir, metadata.identity, record, 10)

    assert fold_dir.is_dir()
    assert (fold_dir / "config.json").is_file()


@pytest.mark.parametrize(
    ("status", "runtime", "losses"),
    [
        ("complete", None, True),
        ("running", "valid", True),
        ("complete", "valid", False),
    ],
)
def test_fold_complete_reruns_interrupted_records(tmp_path, status, runtime, losses):
    metadata = _runtime_metadata(_three_parent_collection())
    record = metadata.folds[0]
    fold_dir = tmp_path / record.slug
    fold_dir.mkdir()
    document = {"status": status, "config": {"train": {"seed": 10}}}
    if runtime == "valid":
        document.update(loo_mod._fold_runtime_metadata(metadata.identity, record.idx))
    (fold_dir / "config.json").write_text(json.dumps(document), encoding="utf-8")
    if losses:
        (fold_dir / "losses.csv").write_text("loss", encoding="utf-8")

    assert not loo_mod._fold_complete(fold_dir, metadata.identity, record, 10)


def test_fold_complete_rejects_a_fold_of_another_seed(tmp_path):
    metadata = _runtime_metadata(_three_parent_collection())
    record = metadata.folds[0]
    fold_dir = tmp_path / record.slug
    fold_dir.mkdir()
    document = {
        "status": "complete",
        "config": {"train": {"seed": 3}},
        **loo_mod._fold_runtime_metadata(metadata.identity, record.idx),
    }
    (fold_dir / "config.json").write_text(json.dumps(document), encoding="utf-8")
    (fold_dir / "losses.csv").write_text("loss", encoding="utf-8")

    assert loo_mod._fold_complete(fold_dir, metadata.identity, record, 3)
    with pytest.raises(ValueError, match="not trained with seed 5"):
        loo_mod._fold_complete(fold_dir, metadata.identity, record, 5)


def test_run_loo_cv_resume_validates_all_folds_before_deleting(monkeypatch, tmp_path):
    metadata = _runtime_metadata(_three_parent_collection())
    _patch_runtime_metadata(monkeypatch, tmp_path, metadata)
    first, second = metadata.folds[:2]
    first_dir = tmp_path / "folds" / first.slug
    first_dir.mkdir(parents=True)
    sentinel = first_dir / "sentinel"
    sentinel.write_text("keep", encoding="utf-8")
    second_dir = tmp_path / "folds" / second.slug
    second_dir.mkdir()
    (second_dir / "config.json").write_text(
        json.dumps(
            {
                "status": "complete",
                **loo_mod._fold_runtime_metadata("sha256:other", second.idx),
            }
        ),
        encoding="utf-8",
    )
    (second_dir / "losses.csv").write_text("loss", encoding="utf-8")
    monkeypatch.setattr(
        loo_mod,
        "run_job_pool",
        lambda *_args: pytest.fail("workers dispatched after invalid completion"),
    )
    cfg = RunConfig(
        data=DataConfig(prepared=Path("prepared.json")),
        train=TrainConfig(epochs=2, seed=10),
    )

    with pytest.raises(ValueError, match="does not match manifest"):
        run_loo_cv(
            cfg=cfg,
            config_path=tmp_path / "loo-config.json",
            output_dir=tmp_path,
            resume=True,
        )

    assert sentinel.read_text(encoding="utf-8") == "keep"


def _patch_dispatch(monkeypatch, output_dir: Path) -> dict[str, Any]:
    """Replace the subprocess pool with a stub-fold writer (no real training).

    Records each job's label (its fold dir under ``output_dir``) and the worker
    command's artifact path and seed.
    """
    seen: dict[str, Any] = {}
    folds = {
        fold.slug: fold for fold in resolve_folds(_three_parent_collection(), None)
    }

    def fake_pool(jobs, parallel):
        seen["pool_folds"] = [job.label for job in jobs]
        cmd = jobs[0].cmd
        seen["artifact_path"] = Path(cmd[cmd.index("--runtime-artifact") + 1])
        seen["seeds"] = [
            int(job.cmd[job.cmd.index("--seed") + 1]) if "--seed" in job.cmd else None
            for job in jobs
        ]
        seen["parallel"] = parallel
        for job in jobs:
            fold_dir = output_dir / job.label
            _write_stub_fold(fold_dir.parent.parent, folds[fold_dir.name])

    monkeypatch.setattr(loo_mod, "run_job_pool", fake_pool)
    return seen


def test_run_loo_cv_dispatches_only_manifest_folds(monkeypatch, tmp_path):
    metadata = _runtime_metadata(_three_parent_collection())
    artifact_path = _patch_runtime_metadata(monkeypatch, tmp_path, metadata)
    seen = _patch_dispatch(monkeypatch, tmp_path)
    cfg = RunConfig(
        data=DataConfig(prepared=Path("prepared.json")),
        train=TrainConfig(epochs=2, seed=10),
        parallel=ParallelConfig(runs=2),
    )

    result = run_loo_cv(
        cfg=cfg, config_path=tmp_path / "loo-config.json", output_dir=tmp_path
    )

    assert isinstance(result, LOOResult)
    assert seen["pool_folds"] == ["folds/p1", "folds/p2", "folds/p3"]
    assert seen["artifact_path"] == artifact_path
    assert seen["seeds"] == [None, None, None]
    assert seen["parallel"] == 2
    assert result.runs == 2
    assert result.aggregates[0]["n_folds"] == 3


@pytest.mark.parametrize(
    ("workers_per_run", "batch_size", "n_cpu", "parallel", "workers"),
    [
        # Three CPUs fit only one fold with two workers.
        (2, None, 3, 1, 2),
        # Each fold trains on two processes, so it never starts more than two
        # workers (full batch) or one (batch_size=1).
        (8, None, 4, 2, 2),
        (8, 1, 3, 3, 1),
    ],
)
def test_run_loo_cv_reserves_the_workers_folds_start(
    monkeypatch, tmp_path, workers_per_run, batch_size, n_cpu, parallel, workers
):
    monkeypatch.setattr(loo_mod.os, "cpu_count", lambda: n_cpu)
    metadata = _runtime_metadata(_three_parent_collection())
    _patch_runtime_metadata(monkeypatch, tmp_path, metadata)
    seen = _patch_dispatch(monkeypatch, tmp_path)
    cfg = RunConfig(
        data=DataConfig(prepared=Path("prepared.json")),
        train=TrainConfig(epochs=2, seed=10, batch_size=batch_size),
        parallel=ParallelConfig(runs=3, workers_per_run=workers_per_run),
    )

    result = run_loo_cv(
        cfg=cfg,
        config_path=tmp_path / "loo-config.json",
        output_dir=tmp_path,
    )

    assert seen["parallel"] == parallel
    assert result.workers_per_run == workers


def test_run_loo_cv_resume_requires_identity_bound_completion(monkeypatch, tmp_path):
    metadata = _runtime_metadata(_three_parent_collection())
    _patch_runtime_metadata(monkeypatch, tmp_path, metadata)
    seen = _patch_dispatch(monkeypatch, tmp_path)
    first = loo_mod._fold_from_record(metadata.folds[0])
    _write_stub_fold(tmp_path, first)
    # losses.csv alone is incomplete: it must be cleared and rerun.
    cfg = RunConfig(
        data=DataConfig(prepared=Path("prepared.json")),
        train=TrainConfig(epochs=2, seed=10),
    )

    run_loo_cv(
        cfg=cfg,
        config_path=tmp_path / "loo-config.json",
        output_dir=tmp_path,
        resume=True,
    )

    assert seen["pool_folds"] == ["folds/p1", "folds/p2", "folds/p3"]


def test_run_loo_cv_resume_skips_matching_completed_fold(monkeypatch, tmp_path):
    metadata = _runtime_metadata(_three_parent_collection())
    _patch_runtime_metadata(monkeypatch, tmp_path, metadata)
    seen = _patch_dispatch(monkeypatch, tmp_path)
    fold = loo_mod._fold_from_record(metadata.folds[0])
    _write_stub_fold(tmp_path, fold)
    (tmp_path / "folds" / fold.slug / "config.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "config": {"train": {"seed": 10}},
                **loo_mod._fold_runtime_metadata(metadata.identity, fold.idx),
            }
        )
    )
    cfg = RunConfig(
        data=DataConfig(prepared=Path("prepared.json")),
        train=TrainConfig(epochs=2, seed=10),
    )

    run_loo_cv(
        cfg=cfg,
        config_path=tmp_path / "loo-config.json",
        output_dir=tmp_path,
        resume=True,
    )

    assert seen["pool_folds"] == ["folds/p2", "folds/p3"]


def test_run_seed_reaches_fold_config_and_provenance(monkeypatch, tmp_path):
    metadata = _runtime_metadata(_three_parent_collection())
    record = metadata.folds[1]
    metadata = loo_mod.RuntimeArtifactMetadata(
        metadata.identity,
        metadata.identity_inputs,
        (record,),
    )
    artifact_path = _patch_runtime_metadata(monkeypatch, tmp_path, metadata)
    monkeypatch.setattr(
        loo_mod,
        "load_runtime_artifact",
        lambda *_args, **_kwargs: SimpleNamespace(
            identity=metadata.identity,
            fold=record,
            training_data=object(),
            scales=object(),
            training_parent_collection=object(),
            augmentation_parents=(None, None, None),
        ),
    )
    captured = {}

    def fake_prepare(_artifact, *, config, **_kwargs):
        captured["harness_seed"] = config.seed
        return PreparedTraining(
            store=object(),
            reaction_module=object(),
            loss_module=SimpleNamespace(loss_names=("X",)),
            config=config,
            optimizer=object(),
            prediction_parent_process_names=("p1", "p2", "p3"),
        )

    monkeypatch.setattr(loo_mod, "prepare_training_from_runtime_artifact", fake_prepare)
    prepared = loo_mod.prepare_single_fold_from_runtime_artifact(
        cfg=_run_config(seed=901),
        custom_module=None,
        output_dir=tmp_path,
        bundle_path=tmp_path / "loo-config.json",
        artifact_path=artifact_path,
        fold_idx=record.idx,
    )

    # Every fold trains with train.seed, whatever its index.
    assert prepared.effective_cfg.train.seed == 901
    assert captured["harness_seed"] == 901
    fold_document = json.loads(prepared.config_json.read_text())
    assert fold_document["config"]["train"]["seed"] == 901
    # The fold inherits the producer-validated prepared hash, so the fold model is
    # loadable on the shared reconstruction path.
    recorded_hash = fold_document["inputs"]["prepared_input"]["content_hash"]
    assert recorded_hash == metadata.identity_inputs["prepared_content_hash"]
    assert (
        fold_document["inputs"]["prepared_input"]["raw_hash"]
        == metadata.identity_inputs["prepared_raw_hash"]
    )

    monkeypatch.setattr(
        loo_mod, "train_collection", lambda *_args, **_kwargs: _stub_train_result()
    )
    monkeypatch.setattr(loo_mod, "save_model", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        loo_mod, "load_trained_wrapper", lambda _path, *, template: template
    )
    monkeypatch.setattr(
        loo_mod,
        "save_model_metadata",
        lambda _path, value: captured.update(model_metadata=value),
    )
    loo_mod.train_prepared_fold(prepared)

    assert "fold_seed" not in captured["model_metadata"]
    assert captured["model_metadata"]["training"]["seed"] == 901

    _write_stub_fold(tmp_path, prepared.fold)
    loo_mod._write_summary_and_aggregate(
        folds=(prepared.fold,),
        output_dir=tmp_path,
        summary_csv_path=tmp_path / "loo_summary.csv",
        aggregate_json_path=tmp_path / "loo_aggregate.json",
        seed=901,
    )
    aggregate = json.loads((tmp_path / "loo_aggregate.json").read_text())
    assert aggregate["seed"] == 901


def test_loo_survives_cross_fold_loss_plot_failure(monkeypatch, tmp_path, caplog):
    fold = Fold(idx=0, test=("p1",), train=("p2",), slug="p1")
    fold_dir = tmp_path / "folds" / fold.slug
    fold_dir.mkdir(parents=True)
    pd.DataFrame({"step": [1], "mean_loss": [0.5]}).to_csv(
        fold_dir / "metrics.csv", index=False
    )

    def fail_plot(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("hybrax.train.loo.plot_cross_fold_loss_curves", fail_plot)

    loo_mod._plot_cross_fold_losses(folds=(fold,), output_dir=tmp_path)

    assert "failed to write cross-fold loss curve" in caplog.text


# ---------------------------------------------------------------------------
# CLI dispatch
# ---------------------------------------------------------------------------


def _write_min_config(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "data": {"prepared": "prepared.json"},
                "train": {"epochs": 2, "seed": 7},
            }
        )
    )


def test_loo_cli_worker_is_collection_free(monkeypatch, tmp_path):
    cfg_path = tmp_path / "config.json"
    _write_min_config(cfg_path)
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        cli,
        "load_process_collection",
        lambda *_a: pytest.fail("worker loaded prepared collection"),
    )
    monkeypatch.setattr(
        cli,
        "prepare_single_fold_from_runtime_artifact",
        lambda **kwargs: captured.update(kwargs) or object(),
    )
    monkeypatch.setattr(cli, "train_prepared_fold", lambda _prepared: object())
    monkeypatch.setattr(cli, "execute_trained_fold", lambda _trained: None)

    assert (
        cli.main(
            [
                "loo",
                "--config",
                str(cfg_path),
                "--output-dir",
                str(tmp_path / "out"),
                "--runtime-artifact",
                str(tmp_path / "artifact"),
                "--fold",
                "2",
            ]
        )
        == 0
    )
    assert captured["fold_idx"] == 2
    assert captured["artifact_path"] == tmp_path / "artifact"


def test_loo_cli_producer_is_the_only_collection_owner(monkeypatch, tmp_path):
    cfg_path = tmp_path / "config.json"
    _write_min_config(cfg_path)
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        cli,
        "produce_runtime_artifact",
        lambda **kwargs: captured.update(kwargs),
    )

    assert (
        cli.main(
            [
                "loo",
                "--config",
                str(cfg_path),
                "--output-dir",
                str(tmp_path / "out"),
                "--produce-runtime",
            ]
        )
        == 0
    )
    assert captured["bundle_path"] == cfg_path


def test_loo_cli_orchestrator_produces_before_dispatch(monkeypatch, tmp_path):
    cfg_path = tmp_path / "config.json"
    _write_min_config(cfg_path)
    (tmp_path / "prepared.json").write_text("{}")
    out_dir = tmp_path / "out"
    bundled_cfg = None
    events: list[str] = []
    monkeypatch.setattr(
        cli,
        "load_process_collection",
        lambda *_a: pytest.fail("orchestrator loaded collection"),
    )
    metadata = _runtime_metadata(_three_parent_collection())
    monkeypatch.setattr(
        cli, "_dispatch_producer", lambda *_a: events.append("producer") or 0
    )
    monkeypatch.setattr(cli, "_validated_runtime_metadata", lambda *_a, **_k: metadata)

    def fake_run(**kwargs):
        nonlocal bundled_cfg
        bundled_cfg = kwargs["cfg"]
        events.append("workers")
        document = json.loads((out_dir / "config.json").read_text())
        assert document["runtime_artifact"] == {
            "format_version": loo_mod.FORMAT_VERSION,
            "identity": metadata.identity,
        }
        return LOOResult(
            run_dirs=(),
            seeds=None,
            fold_dirs=(),
            n_folds=1,
            runs=1,
            workers_per_run=1,
            aggregates=({"n_folds": 1},),
        )

    monkeypatch.setattr(cli, "run_loo_cv", fake_run)

    assert (
        cli.main(
            [
                "loo",
                "--config",
                str(cfg_path),
                "--output-dir",
                str(out_dir),
            ]
        )
        == 0
    )
    assert events == ["producer", "workers"]
    assert (out_dir / "loo-config.json").is_file()
    assert not (out_dir / "prepared.json").exists()
    assert gzip.decompress((out_dir / "prepared.json.gz").read_bytes()) == b"{}"
    # Folds keep this path, so their checkpoints copy the file.
    fold = loo_mod._fold_from_record(metadata.folds[0])
    fold_cfg, fold_dir, _ = loo_mod._effective_fold_config(
        bundled_cfg, fold, out_dir, None
    )
    harness_cfg = loo_mod._fold_harness_config(fold_cfg, fold, fold_dir)
    assert harness_cfg.prepared_path == (out_dir / "prepared.json.gz").resolve()


def _stub_loo_result(output_dir: Path) -> LOOResult:
    return LOOResult(
        run_dirs=(),
        seeds=None,
        fold_dirs=(),
        n_folds=1,
        runs=1,
        workers_per_run=1,
        aggregates=({"n_folds": 0},),
    )


def _patch_successful_orchestration(monkeypatch, output_dir: Path):
    metadata = _runtime_metadata(_three_parent_collection())
    monkeypatch.setattr(cli, "_dispatch_producer", lambda *_args: 0)
    monkeypatch.setattr(
        cli, "_validated_runtime_metadata", lambda *_args, **_kwargs: metadata
    )
    monkeypatch.setattr(
        cli, "run_loo_cv", lambda **_kwargs: _stub_loo_result(output_dir)
    )
    return metadata


@pytest.mark.parametrize("existing", ["empty", "config", "artifact"])
def test_loo_cli_fresh_rejects_every_existing_output_before_changes(
    monkeypatch, tmp_path, existing
):
    cfg_path = tmp_path / "config.json"
    _write_min_config(cfg_path)
    (tmp_path / "prepared.json").write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    if existing == "config":
        (output_dir / "config.json").write_text("sentinel", encoding="utf-8")
    elif existing == "artifact":
        artifact = output_dir / "runtime-artifact"
        artifact.mkdir()
        (artifact / "sentinel").write_text("keep", encoding="utf-8")
    before = {
        path.relative_to(output_dir): (None if path.is_dir() else path.read_bytes())
        for path in output_dir.rglob("*")
    }
    monkeypatch.setattr(
        cli,
        "_dispatch_producer",
        lambda *_args: pytest.fail("producer ran for an existing output"),
    )

    assert (
        cli.main(["loo", "--config", str(cfg_path), "--output-dir", str(output_dir)])
        == 1
    )

    after = {
        path.relative_to(output_dir): (None if path.is_dir() else path.read_bytes())
        for path in output_dir.rglob("*")
    }
    assert after == before


def test_loo_cli_overwrite_removes_and_reclaims_output(monkeypatch, tmp_path):
    cfg_path = tmp_path / "config.json"
    _write_min_config(cfg_path)
    (tmp_path / "prepared.json").write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "sentinel").write_text("old", encoding="utf-8")
    _patch_successful_orchestration(monkeypatch, output_dir)

    assert (
        cli.main(
            [
                "loo",
                "--config",
                str(cfg_path),
                "--output-dir",
                str(output_dir),
                "--overwrite",
            ]
        )
        == 0
    )

    assert not (output_dir / "sentinel").exists()
    assert json.loads((output_dir / "config.json").read_text())["status"] == "complete"


@pytest.mark.parametrize("cli_override", [False, True])
def test_loo_cli_overwrite_replaces_symlink_without_touching_target(
    monkeypatch, tmp_path, cli_override
):
    cfg_path = tmp_path / "config.json"
    _write_min_config(cfg_path)
    config = json.loads(cfg_path.read_text())
    config["data"]["prepared"] = "target/prepared.json"
    if not cli_override:
        config["output"] = {"dir": "out"}
    cfg_path.write_text(json.dumps(config))
    target = tmp_path / "target"
    target.mkdir()
    prepared = target / "prepared.json"
    prepared.write_text("{}", encoding="utf-8")
    sentinel = target / "sentinel"
    sentinel.write_text("keep", encoding="utf-8")
    output_dir = tmp_path / "out"
    output_dir.symlink_to(target, target_is_directory=True)
    _patch_successful_orchestration(monkeypatch, output_dir)
    argv = ["loo", "--config", str(cfg_path), "--overwrite"]
    if cli_override:
        argv.extend(["--output-dir", str(output_dir)])

    assert cli.main(argv) == 0

    assert output_dir.is_dir()
    assert not output_dir.is_symlink()
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert prepared.read_text(encoding="utf-8") == "{}"
    assert json.loads((output_dir / "config.json").read_text())["status"] == "complete"


def test_loo_cli_claims_missing_output_below_existing_parent(monkeypatch, tmp_path):
    cfg_path = tmp_path / "config.json"
    _write_min_config(cfg_path)
    (tmp_path / "prepared.json").write_text("{}", encoding="utf-8")
    parent = tmp_path / "parent"
    parent.mkdir()
    output_dir = parent / "out"
    _patch_successful_orchestration(monkeypatch, output_dir)

    assert (
        cli.main(["loo", "--config", str(cfg_path), "--output-dir", str(output_dir)])
        == 0
    )
    assert output_dir.is_dir()


def test_loo_cli_fresh_claim_race_has_one_unmodified_loser(monkeypatch, tmp_path):
    cfg_path = tmp_path / "config.json"
    _write_min_config(cfg_path)
    (tmp_path / "prepared.json").write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "out"
    _patch_successful_orchestration(monkeypatch, output_dir)

    argv = ["loo", "--config", str(cfg_path), "--output-dir", str(output_dir)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(cli.main, (argv, argv)))

    assert sorted(results) == [0, 1]
    assert json.loads((output_dir / "config.json").read_text())["status"] == "complete"


def test_loo_cli_producer_failure_leaves_no_commit_marker(monkeypatch, tmp_path):
    cfg_path = tmp_path / "config.json"
    _write_min_config(cfg_path)
    (tmp_path / "prepared.json").write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "out"
    monkeypatch.setattr(cli, "_dispatch_producer", lambda *_args: 17)
    monkeypatch.setattr(
        cli,
        "run_loo_cv",
        lambda **_kwargs: pytest.fail("workers dispatched after producer failure"),
    )

    with pytest.raises(RuntimeError, match="exit 17"):
        cli.main(["loo", "--config", str(cfg_path), "--output-dir", str(output_dir)])

    assert not (output_dir / "config.json").exists()


def test_loo_cli_manifest_failure_preserves_error_and_cleans_artifact(
    monkeypatch, tmp_path
):
    cfg_path = tmp_path / "config.json"
    _write_min_config(cfg_path)
    (tmp_path / "prepared.json").write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "out"

    def produce(*_args):
        artifact = output_dir / "runtime-artifact"
        artifact.mkdir()
        (artifact / "sentinel").write_text("published", encoding="utf-8")
        return 0

    monkeypatch.setattr(cli, "_dispatch_producer", produce)
    monkeypatch.setattr(
        cli,
        "_validated_runtime_metadata",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ValueError("manifest sentinel")
        ),
    )
    monkeypatch.setattr(
        cli,
        "run_loo_cv",
        lambda **_kwargs: pytest.fail("workers dispatched after manifest failure"),
    )

    with pytest.raises(ValueError, match="manifest sentinel"):
        cli.main(["loo", "--config", str(cfg_path), "--output-dir", str(output_dir)])

    assert not (output_dir / "config.json").exists()
    assert not (output_dir / "runtime-artifact").exists()


def test_loo_cli_config_publication_failure_cleans_unanchored_artifact(
    monkeypatch, tmp_path
):
    cfg_path = tmp_path / "config.json"
    _write_min_config(cfg_path)
    (tmp_path / "prepared.json").write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "out"
    metadata = _runtime_metadata(_three_parent_collection())

    def produce(*_args):
        artifact = output_dir / "runtime-artifact"
        artifact.mkdir()
        return 0

    monkeypatch.setattr(cli, "_dispatch_producer", produce)
    monkeypatch.setattr(
        cli, "_validated_runtime_metadata", lambda *_args, **_kwargs: metadata
    )
    real_replace = serialization.os.replace

    def fail_config_publication(source, destination):
        if Path(destination).name == "config.json":
            raise OSError("config publication sentinel")
        real_replace(source, destination)

    monkeypatch.setattr(serialization.os, "replace", fail_config_publication)
    monkeypatch.setattr(
        cli,
        "run_loo_cv",
        lambda **_kwargs: pytest.fail("workers dispatched after config failure"),
    )

    with pytest.raises(OSError, match="config publication sentinel"):
        cli.main(["loo", "--config", str(cfg_path), "--output-dir", str(output_dir)])

    assert not (output_dir / "config.json").exists()
    assert not (output_dir / "runtime-artifact").exists()
    assert list(output_dir.glob(".config.json.*.tmp")) == []


def test_loo_cli_resume_does_not_load_collection(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_min_config(run_dir / "loo-config.json")
    (run_dir / "config.json").write_text(json.dumps({"status": "running"}))
    monkeypatch.setattr(
        cli,
        "load_process_collection",
        lambda *_a: pytest.fail("resume loaded collection"),
    )
    monkeypatch.setattr(
        cli,
        "_runtime_metadata",
        lambda *_a, **_kw: (run_dir / "runtime-artifact", None),
    )
    monkeypatch.setattr(
        cli,
        "run_loo_cv",
        lambda **kwargs: LOOResult(
            run_dirs=(),
            seeds=None,
            fold_dirs=(),
            n_folds=1,
            runs=1,
            workers_per_run=1,
            aggregates=({"n_folds": 2},),
        ),
    )

    assert cli.main(["loo", "--resume", str(run_dir)]) == 0


def test_loo_cli_resume_rejects_uninitialized_run_dir(capsys, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_min_config(run_dir / "loo-config.json")

    assert cli.main(["loo", "--resume", str(run_dir)]) == 1
    # cli.main's logging.basicConfig(..., force=True) replaces root's handlers
    # (including pytest's caplog one) with its own real stderr handler, so this
    # asserts on captured stderr rather than caplog.text.
    stderr = capsys.readouterr().err
    assert "initialization did not complete" in stderr
    assert "--overwrite" in stderr


def test_loo_cli_rejects_config_and_resume_together(tmp_path):
    assert cli.main(["loo", "--config", "x.json", "--resume", str(tmp_path)]) == 1


def test_fold_harness_config_gets_run_seed_and_workers(tmp_path):
    cfg = RunConfig(
        data=DataConfig(prepared=Path("data.json")),
        train=TrainConfig(seed=42),
        parallel=ParallelConfig(workers_per_run=2),
    )
    fold = loo_mod.Fold(3, ("test",), ("train",), "fold-3")
    effective, fold_dir, _ = loo_mod._effective_fold_config(cfg, fold, tmp_path, None)
    harness_cfg = loo_mod._fold_harness_config(effective, fold, fold_dir)
    assert harness_cfg.seed == 42
    assert harness_cfg.workers == 2


def test_fold_configs_do_not_share_mutable_custom_state(tmp_path):
    """The producer runs every fold's scale hook in one process: no shared config."""
    cfg = _run_config().model_copy(update={"custom": {"weights": {"biomass": 1.0}}})
    folds = resolve_folds(_three_parent_collection(), cfg.loo)
    first, _dir, _custom = loo_mod._effective_fold_config(cfg, folds[0], tmp_path, None)
    second, _dir, _custom = loo_mod._effective_fold_config(
        cfg, folds[1], tmp_path, None
    )

    first.custom["weights"]["biomass"] = 99.0

    assert second.custom["weights"]["biomass"] == 1.0
    assert cfg.custom["weights"]["biomass"] == 1.0


def test_fold_records_the_hash_of_its_custom_py(tmp_path):
    """Loading a fold model checks its bundled custom.py against this hash."""
    custom_py = tmp_path / "custom.py"
    custom_py.write_text("X = 1\n")
    cfg = _run_config().model_copy(update={"custom_py": custom_py})

    inputs = loo_mod._fold_inputs(cfg, "sha256:data", None)["inputs"]

    assert inputs["custom_py"] == {
        "bundled": "custom.py",
        "file_hash": serialization.file_hash(custom_py),
    }


# ---------------------------------------------------------------------------
# Seed sweeps
# ---------------------------------------------------------------------------


def test_run_loo_cv_sweep_runs_every_seed_and_fold_in_one_pool(monkeypatch, tmp_path):
    metadata = _runtime_metadata(_three_parent_collection())
    _patch_runtime_metadata(monkeypatch, tmp_path, metadata)
    seen = _patch_dispatch(monkeypatch, tmp_path)
    cfg = RunConfig(
        data=DataConfig(prepared=Path("prepared.json")),
        train=TrainConfig(epochs=2, seed=(4, 7)),
        parallel=ParallelConfig(runs=8),
    )

    result = run_loo_cv(
        cfg=cfg, config_path=tmp_path / "loo-config.json", output_dir=tmp_path
    )

    assert seen["pool_folds"] == [
        f"seed_{seed}/folds/{slug}" for seed in (4, 7) for slug in ("p1", "p2", "p3")
    ]
    assert seen["seeds"] == [4, 4, 4, 7, 7, 7]
    assert seen["parallel"] == 6  # capped at the 2 x 3 fold runs
    assert result.seeds == (4, 7)
    assert result.run_dirs == (tmp_path / "seed_4", tmp_path / "seed_7")
    assert result.fold_dirs == tuple(
        tmp_path / f"seed_{seed}" / "folds" / slug
        for seed in (4, 7)
        for slug in ("p1", "p2", "p3")
    )
    assert [aggregate["seed"] for aggregate in result.aggregates] == [4, 7]
    for seed in (4, 7):
        aggregate = json.loads(
            (tmp_path / f"seed_{seed}/loo_aggregate.json").read_text()
        )
        assert aggregate["seed"] == seed
        assert aggregate["n_folds"] == 3
        assert (tmp_path / f"seed_{seed}" / "loo_summary.csv").is_file()
    assert not (tmp_path / "loo_aggregate.json").exists()


def test_run_loo_cv_sweep_resume_reruns_only_incomplete_fold_runs(
    monkeypatch, tmp_path
):
    metadata = _runtime_metadata(_three_parent_collection())
    _patch_runtime_metadata(monkeypatch, tmp_path, metadata)
    seen = _patch_dispatch(monkeypatch, tmp_path)
    fold = loo_mod._fold_from_record(metadata.folds[0])
    for seed in (4, 7):
        _write_stub_fold(tmp_path / f"seed_{seed}", fold)
    # seed 7's p1 has losses but no completion record, so it reruns.
    (tmp_path / "seed_4" / "folds" / fold.slug / "config.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "config": {"train": {"seed": 4}},
                **loo_mod._fold_runtime_metadata(metadata.identity, fold.idx),
            }
        )
    )
    cfg = RunConfig(
        data=DataConfig(prepared=Path("prepared.json")),
        train=TrainConfig(epochs=2, seed=(4, 7)),
    )

    run_loo_cv(
        cfg=cfg,
        config_path=tmp_path / "loo-config.json",
        output_dir=tmp_path,
        resume=True,
    )

    assert seen["pool_folds"] == [
        "seed_4/folds/p2",
        "seed_4/folds/p3",
        "seed_7/folds/p1",
        "seed_7/folds/p2",
        "seed_7/folds/p3",
    ]


def test_sweep_fold_trains_with_its_seed_in_its_seed_dir(monkeypatch, tmp_path):
    metadata = _runtime_metadata(_three_parent_collection())
    record = metadata.folds[1]
    artifact_path = _patch_runtime_metadata(monkeypatch, tmp_path, metadata)
    monkeypatch.setattr(
        loo_mod,
        "load_runtime_artifact",
        lambda *_args, **_kwargs: SimpleNamespace(
            identity=metadata.identity, fold=record
        ),
    )
    monkeypatch.setattr(
        loo_mod,
        "prepare_training_from_runtime_artifact",
        lambda _artifact, *, config, **_kwargs: config,
    )

    prepared = loo_mod.prepare_single_fold_from_runtime_artifact(
        cfg=_run_config(seed=(4, 7)),
        custom_module=None,
        output_dir=tmp_path,
        bundle_path=tmp_path / "loo-config.json",
        artifact_path=artifact_path,
        fold_idx=record.idx,
        seed=7,
    )

    assert prepared.fold_dir == tmp_path / "seed_7" / "folds" / record.slug
    assert prepared.effective_cfg.train.seed == 7
    assert prepared.training.seed == 7
    document = json.loads(prepared.config_json.read_text())
    assert document["config"]["train"]["seed"] == 7


@pytest.mark.parametrize(("train_seed", "seed"), [((4, 7), 5), ((4, 7), None), (4, 4)])
def test_loo_job_seed_must_be_a_sweep_member(tmp_path, train_seed, seed):
    with pytest.raises(ValueError, match="does not match train.seed"):
        loo_mod._seed_run(_run_config(seed=train_seed), tmp_path, seed, None)


def test_loo_cli_records_each_seed_aggregate_of_a_sweep(tmp_path):
    result = LOOResult(
        run_dirs=(tmp_path / "seed_4", tmp_path / "seed_7"),
        seeds=(4, 7),
        fold_dirs=(),
        n_folds=3,
        runs=2,
        workers_per_run=1,
        aggregates=({"seed": 4}, {"seed": 7}),
    )

    fields = cli._loo_completion(result)

    assert fields["n_folds"] == 3
    assert fields["aggregates"] == {"seed_4": {"seed": 4}, "seed_7": {"seed": 7}}
    assert "aggregate" not in fields
