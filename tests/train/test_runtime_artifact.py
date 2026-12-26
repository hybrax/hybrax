from __future__ import annotations

import dataclasses
import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from test_wrapper import _make_mixed_flow_process

from hybrax.format.dataclasses import (
    AugmentedBioProcess,
    BioProcess,
    BioProcessCollection,
    BioProcessMetadata,
    FeedMedium,
    FeedMediumComponent,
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
)
from hybrax.format.mechanistic import build_rhs_ode
from hybrax.format.serialization import load_process_collection, save_process_collection
from hybrax.format.time_series import PPoly
from hybrax.format.time_series.spline_ops import rebase_to_breaks
from hybrax.train import runtime_artifact
from hybrax.train.defaults import default_build_reaction_module
from hybrax.train.harness import (
    TrainHarnessConfig,
    _resolve_estimated_scales,
    prepare_training_from_runtime_artifact,
)
from hybrax.train.model_api import AffineScaler, EstimatedScales
from hybrax.train.runtime_artifact import (
    RhsNames,
    RuntimeArtifactFold,
    load_runtime_artifact,
    read_runtime_artifact_metadata,
)
from hybrax.train.runtime_artifact import (
    write_runtime_artifact as _write_runtime_artifact,
)
from hybrax.train.runtime_context import (
    ProducerCollectionData,
    canonical_training_parents,
    original_parent_processes,
    select_parent_collection,
)
from hybrax.train.training_data import TrainingDataStore

_FEED_TIMES = jnp.asarray([0.0, 0.5, 1.0])
_FEED_VOLUMES = jnp.asarray([0.0, 0.03, 0.1])
_TEMPERATURE_VALUES = jnp.asarray([30.0, 30.5, 31.0])


def _process(name: str, feed_concentration: float, parent: str | None = None):
    process_type = AugmentedBioProcess if parent is not None else BioProcess
    process_kwargs = {"parent_process": parent} if parent is not None else {}
    feed_medium = FeedMedium(
        name="feed",
        density=1.0,
        density_unit="kg/L",
        components={
            component: FeedMediumComponent(
                name=component,
                unit="g/L",
                concentration=StaticVariable(
                    feed_concentration if component == "substrate" else 0.0
                ),
            )
            for component in ("biomass", "substrate", "product")
        },
    )
    return process_type(
        metadata=BioProcessMetadata(name=name, process_type="fed_batch"),
        time_axis=TimeAxis(unit="h", start=0.0, end=1.0, time_reference="start"),
        volume=Volume(
            initial_volume=1.0,
            unit="L",
            volume_changes={
                "sample_1": Outflow(
                    name="sample_1",
                    unit="L",
                    is_controlled=True,
                    is_continuous=False,
                    values=TimeSeries(
                        times=jnp.asarray([0.3, 0.7]),
                        values=jnp.asarray([-0.05, -0.05]),
                    ),
                    retention={},
                ),
                "feed_A": Inflow(
                    name="feed_A",
                    unit="L",
                    is_controlled=True,
                    is_continuous=True,
                    values=TimeSeries(
                        times=_FEED_TIMES,
                        values=_FEED_VOLUMES,
                        poly=PPoly.from_samples_pchip(_FEED_TIMES, _FEED_VOLUMES),
                        segment_start_piece_idx=jnp.asarray([0], dtype=jnp.int32),
                    ),
                    feed_medium=feed_medium,
                ),
                "feed_B": Inflow(
                    name="feed_B",
                    unit="L",
                    is_controlled=False,
                    is_continuous=True,
                    values=TimeSeries(times=[0.0, 1.0], values=[0.0, 0.02]),
                    feed_medium=feed_medium,
                ),
                "bleed": Outflow(
                    name="bleed",
                    unit="L",
                    is_controlled=False,
                    is_continuous=True,
                    values=TimeSeries(times=[0.0, 1.0], values=[0.0, -0.01]),
                    retention={"biomass": 0.5},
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
                    concentration=TimeSeries(
                        times=[0.0, 0.5, 1.0], values=[0.1, 0.15, 0.2]
                    ),
                ),
                "substrate": ReactorMediumComponent(
                    name="substrate",
                    unit="g/L",
                    concentration=TimeSeries(
                        times=[0.0, 0.5, 1.0], values=[20.0, 15.0, 10.0]
                    ),
                ),
                "product": ReactorMediumComponent(
                    name="product",
                    unit="g/L",
                    concentration=TimeSeries(
                        times=[0.0, 0.5, 1.0], values=[0.0, 0.5, 1.0]
                    ),
                ),
            },
        ),
        process_variables={
            "temperature": ProcessVariable(
                name="temperature",
                unit="C",
                is_controlled=True,
                values=TimeSeries(
                    times=_FEED_TIMES,
                    values=_TEMPERATURE_VALUES,
                    poly=PPoly.from_samples_pchip(_FEED_TIMES, _TEMPERATURE_VALUES),
                    segment_start_piece_idx=jnp.asarray([0], dtype=jnp.int32),
                ),
            )
        },
        **process_kwargs,
    )


def _make_runtime_artifact_collection() -> BioProcessCollection:
    processes = {
        "DoE1_R1": _process("DoE1_R1", 100.0),
        "DoE1_R2": _process("DoE1_R2", 200.0),
        "DoE1_R1__aug_000": _process("DoE1_R1__aug_000", 100.0, parent="DoE1_R1"),
        "DoE3_R4": _process("DoE3_R4", 300.0),
    }
    return BioProcessCollection(
        processes=processes,
        metadata={
            "case_study": {"case_id": "runtime-artifact-synthetic"},
            "hybrax.train": {
                "process_order": list(processes),
                "processes": {name: {} for name in processes},
            },
        },
    )


@cache
def _source_collection() -> BioProcessCollection:
    return _make_runtime_artifact_collection()


def write_runtime_artifact(
    path,
    *,
    producer_data,
    folds,
    rhs_names,
    parent_collection=None,
    **kwargs,
):
    """Write a test artifact with all canonical original parents."""
    if parent_collection is None:
        parent_collection = select_parent_collection(
            _source_collection(),
            original_parent_processes(
                producer_data.process_order, producer_data.augmentation_parents
            ),
        )
    return _write_runtime_artifact(
        path,
        training_data=producer_data.training_data,
        parent_collection=parent_collection,
        augmentation_parents=producer_data.augmentation_parents,
        folds=tuple(folds),
        rhs_names=rhs_names,
        **kwargs,
    )


def _write_manifest(artifact: Path, manifest: dict) -> None:
    manifest.pop("identity", None)
    encoded = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    manifest["identity"] = "sha256:" + hashlib.sha256(encoded).hexdigest()
    (artifact / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
    )


def _read_array(artifact: Path, name: str) -> np.ndarray:
    manifest = json.loads((artifact / "manifest.json").read_text())
    return np.load(artifact / manifest["arrays"][name]["file"], allow_pickle=False)


def _rewrite_array(artifact: Path, name: str, array: np.ndarray) -> None:
    manifest = json.loads((artifact / "manifest.json").read_text())
    record = manifest["arrays"][name]
    array_path = artifact / record["file"]
    np.save(array_path, array, allow_pickle=False)
    record.update(
        dtype=array.dtype.str,
        shape=list(array.shape),
        sha256="sha256:" + hashlib.sha256(array_path.read_bytes()).hexdigest(),
    )
    _write_manifest(artifact, manifest)


def _rewrite_parent_collection(artifact: Path, collection) -> None:
    parent_path = artifact / "training-parents.json"
    save_process_collection(collection, parent_path)
    manifest = json.loads((artifact / "manifest.json").read_text())
    manifest["training_parent_collection"]["sha256"] = runtime_artifact._file_digest(
        parent_path
    )
    _write_manifest(artifact, manifest)


@pytest.fixture(scope="module")
def producer_data() -> ProducerCollectionData:
    collection = _source_collection()
    store = TrainingDataStore.from_collection(
        collection, target_source="reactor_components"
    )
    return ProducerCollectionData.from_collection(store, collection)


@pytest.fixture(scope="module")
def scales(producer_data: ProducerCollectionData) -> EstimatedScales:
    collection = _source_collection()
    return _resolve_estimated_scales(
        custom_module=SimpleNamespace(),
        runtime_data=producer_data.select_training_parents(
            collection, producer_data.training_data.process_order
        ),
        custom_cfg={},
    )


@pytest.fixture(scope="module")
def rhs_names(producer_data: ProducerCollectionData) -> RhsNames:
    return RhsNames.from_rhs_ode(producer_data.training_data.rhs_ode)


def test_round_trip_parent_collection_is_filtered(
    tmp_path, producer_data, scales, rhs_names
):
    source = deepcopy(_source_collection())
    process_order = producer_data.process_order
    child = "DoE1_R1__aug_000"
    other_parent = "DoE1_R2"
    source.metadata["trusted-test-metadata"] = {
        "process-shaped": list(process_order),
        "held-out": process_order[-1],
    }
    trusted_metadata = deepcopy(source.metadata["trusted-test-metadata"])
    parent_collection = select_parent_collection(
        source,
        original_parent_processes(process_order, producer_data.augmentation_parents),
    )
    fold = RuntimeArtifactFold(
        0,
        (process_order[-1],),
        (child, other_parent),
        "selected-parents",
    )
    expected_parents = ("DoE1_R1", "DoE1_R2")
    assert (
        canonical_training_parents(
            process_order,
            producer_data.augmentation_parents,
            fold.train,
        )
        == expected_parents
    )
    artifact = tmp_path / "artifact"

    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
        parent_collection=parent_collection,
    )
    serialized = load_process_collection(artifact / "training-parents.json")
    loaded = load_runtime_artifact(artifact, fold_id=0)

    assert tuple(serialized.processes) == original_parent_processes(
        process_order, producer_data.augmentation_parents
    )
    assert tuple(loaded.training_parent_collection.processes) == expected_parents
    assert loaded.training_parent_collection.metadata["hybrax.train"][
        "process_order"
    ] == list(expected_parents)
    assert (
        tuple(loaded.training_parent_collection.metadata["hybrax.train"]["processes"])
        == expected_parents
    )
    assert (
        loaded.training_parent_collection.metadata["trusted-test-metadata"]
        == trusted_metadata
    )
    # The rebuilt store keeps the provenance the mid-run latent guard reads.
    assert (
        loaded.training_data.augmentation_parents == producer_data.augmentation_parents
    )


def test_artifact_fold_parents_are_accepted_by_the_harness(
    tmp_path, producer_data, scales, rhs_names
):
    """The fold-narrowed sidecar is exactly what the training harness expects.

    Covers the junction in `prepare_single_fold_from_runtime_artifact`, where a
    loaded artifact's parent collection is handed to
    `prepare_training_from_runtime_artifact`. The writer stores every original
    parent while the harness derives only the parents represented by the fold's
    training processes, so the two agree only because the loader re-narrows.
    Parent names are literal here so the assertion does not re-derive them
    through `canonical_training_parents`.
    """
    parent_collection = select_parent_collection(
        _source_collection(),
        original_parent_processes(
            producer_data.process_order,
            producer_data.augmentation_parents,
        ),
    )
    fold = RuntimeArtifactFold(
        0, ("DoE3_R4",), ("DoE1_R1__aug_000", "DoE1_R2"), "junction"
    )
    artifact = tmp_path / "artifact"
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
        parent_collection=parent_collection,
    )
    loaded = load_runtime_artifact(artifact, fold_id=0)
    seen = []

    class _CustomModule:
        @staticmethod
        def build_reaction_module(*, training_parent_collection, **kwargs):
            seen.append(tuple(training_parent_collection.processes))
            return default_build_reaction_module(
                training_parent_collection=training_parent_collection, **kwargs
            )

    prepared = prepare_training_from_runtime_artifact(
        loaded,
        config=TrainHarnessConfig(
            process_names=fold.train, holdout_processes=fold.test, epochs=1
        ),
        custom_module=_CustomModule,
        custom_cfg={},
    )

    assert seen == [("DoE1_R1", "DoE1_R2")]
    assert prepared.config.process_names == ("DoE1_R1__aug_000", "DoE1_R2")


def test_round_trip_affine_scales_and_selected_fold(
    tmp_path, producer_data, scales, rhs_names
):
    scales = replace(
        scales,
        SCALE_modeled_RMCs=AffineScaler(jnp.array([2.0, 3.0, 4.0]), jnp.ones(3)),
    )
    process_order = tuple(producer_data.training_data.process_order)
    # Train on a parent whose feed composition differs from the canonical row 0,
    # so the loader substituting the training parent's own Cin instead of row 0
    # would show up below rather than being masked by equal rows.
    canonical_cin = np.asarray(producer_data.training_data.Cin_controlled_Inflows)
    other = next(
        index
        for index in range(1, len(process_order))
        if not np.array_equal(canonical_cin[0], canonical_cin[index])
    )
    folds = (
        RuntimeArtifactFold(3, (process_order[other],), (process_order[0],), "a"),
        RuntimeArtifactFold(4, (process_order[0],), (process_order[other],), "b"),
    )
    artifact = tmp_path / "artifact"

    selected_scales = replace(
        scales,
        SCALE_modeled_RMCs=AffineScaler(jnp.array([5.0, 6.0, 7.0]), jnp.full(3, 2.0)),
    )
    identity = write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((folds[0], scales), (folds[1], selected_scales)),
        rhs_names=rhs_names,
    )
    loaded = load_runtime_artifact(artifact, fold_id=4)

    assert loaded.identity == identity
    assert loaded.fold == folds[1]
    assert loaded.training_data.process_order == tuple(
        producer_data.training_data.process_order
    )
    np.testing.assert_array_equal(
        np.asarray(loaded.training_data.y_measured),
        np.asarray(producer_data.training_data.y_measured),
    )
    scaler = loaded.scales.SCALE_modeled_RMCs
    np.testing.assert_array_equal(np.asarray(scaler.scale), [5.0, 6.0, 7.0])
    np.testing.assert_array_equal(np.asarray(scaler.offset), [2.0, 2.0, 2.0])

    # The reconstructed RHS uses the selected parent's verified matrix rows.
    selected_row = process_order.index(folds[1].train[0])
    for name in (
        "Cin_controlled_Inflows",
        "Cin_modeled_Inflows",
        "retention_controlled_Outflows",
        "retention_modeled_Outflows",
    ):
        np.testing.assert_array_equal(
            np.asarray(getattr(loaded.training_data.rhs_ode, name)),
            np.asarray(getattr(producer_data.training_data, name)[selected_row]),
        )


def test_metadata_inspection_never_parses_parent_collection_or_reads_arrays(
    tmp_path, producer_data, scales, rhs_names, monkeypatch
):
    artifact = tmp_path / "artifact"
    process_order = tuple(producer_data.training_data.process_order)
    folds = (
        RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one"),
        RuntimeArtifactFold(2, (process_order[1],), (process_order[0],), "two"),
    )
    identity = write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=tuple((fold, scales) for fold in folds),
        rhs_names=rhs_names,
        identity_inputs={"run_fingerprint": "sha256:expected"},
    )

    monkeypatch.setattr(
        runtime_artifact,
        "_read_array",
        lambda *_args: pytest.fail("metadata inspection read a numeric array"),
    )
    monkeypatch.setattr(
        runtime_artifact,
        "load_process_collection",
        lambda *_args, **_kwargs: pytest.fail(
            "metadata inspection parsed the parent collection"
        ),
    )
    metadata = read_runtime_artifact_metadata(artifact)

    assert metadata.identity == identity
    assert dict(metadata.identity_inputs) == {"run_fingerprint": "sha256:expected"}
    assert metadata.folds == folds
    with pytest.raises(TypeError):
        metadata.identity_inputs["evil"] = "value"


def test_parent_collection_checksum_is_checked_before_parsing(
    tmp_path, producer_data, scales, rhs_names, monkeypatch
):
    artifact = tmp_path / "artifact"
    fold = RuntimeArtifactFold(
        0,
        (producer_data.process_order[0],),
        (producer_data.process_order[1],),
        "fold",
    )
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    with (artifact / "training-parents.json").open("a") as stream:
        stream.write("\n")
    calls = 0

    def fail_if_called(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        pytest.fail("parent collection parsed before checksum validation")

    monkeypatch.setattr(runtime_artifact, "load_process_collection", fail_if_called)

    with pytest.raises(ValueError, match="collection checksum mismatch"):
        load_runtime_artifact(artifact, fold_id=0)
    assert calls == 0


def test_missing_parent_collection_is_rejected(
    tmp_path, producer_data, scales, rhs_names
):
    artifact = tmp_path / "artifact"
    fold = RuntimeArtifactFold(
        0,
        (producer_data.process_order[0],),
        (producer_data.process_order[1],),
        "fold",
    )
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    (artifact / "training-parents.json").unlink()

    with pytest.raises(ValueError, match="collection checksum mismatch"):
        load_runtime_artifact(artifact, fold_id=0)


def test_parent_collection_symlink_is_rejected(
    tmp_path, producer_data, scales, rhs_names
):
    artifact = tmp_path / "artifact"
    fold = RuntimeArtifactFold(
        0,
        (producer_data.process_order[0],),
        (producer_data.process_order[1],),
        "fold",
    )
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    parent_path = artifact / "training-parents.json"
    outside_path = tmp_path / "outside-training-parents.json"
    parent_path.rename(outside_path)
    parent_path.symlink_to(outside_path)

    with pytest.raises(ValueError, match="collection checksum mismatch"):
        load_runtime_artifact(artifact, fold_id=0)


def test_parent_collection_is_parsed_once(
    tmp_path, producer_data, scales, rhs_names, monkeypatch
):
    artifact = tmp_path / "artifact"
    fold = RuntimeArtifactFold(
        0,
        (producer_data.process_order[0],),
        (producer_data.process_order[1],),
        "fold",
    )
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    original_loader = runtime_artifact.load_process_collection
    calls = 0

    def counting_loader(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_loader(*args, **kwargs)

    monkeypatch.setattr(runtime_artifact, "load_process_collection", counting_loader)

    load_runtime_artifact(artifact, fold_id=0)
    assert calls == 1


def test_writer_requires_all_original_parents(
    tmp_path, producer_data, scales, rhs_names
):
    parent_names = original_parent_processes(
        producer_data.process_order,
        producer_data.augmentation_parents,
    )
    parent_collection = select_parent_collection(_source_collection(), parent_names)
    parent_collection.processes.pop(parent_names[-1])
    fold = RuntimeArtifactFold(
        0,
        (producer_data.process_order[0],),
        (producer_data.process_order[1],),
        "fold",
    )

    with pytest.raises(ValueError, match="exactly all original parents"):
        write_runtime_artifact(
            tmp_path / "artifact",
            producer_data=producer_data,
            folds=((fold, scales),),
            rhs_names=rhs_names,
            parent_collection=parent_collection,
        )


@pytest.mark.parametrize("mode", ["missing", "extra"])
def test_loader_rejects_parent_collection_key_mismatch(
    tmp_path, producer_data, scales, rhs_names, mode
):
    artifact = tmp_path / "artifact"
    process_order = tuple(producer_data.training_data.process_order)
    fold = RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one")
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    parent_names = original_parent_processes(
        producer_data.process_order,
        producer_data.augmentation_parents,
    )
    collection = select_parent_collection(_source_collection(), parent_names)
    if mode == "missing":
        collection.processes.pop(parent_names[0])
    else:
        process_name, process = next(iter(collection.processes.items()))
        collection.processes[f"{process_name}_extra"] = deepcopy(process)
    _rewrite_parent_collection(artifact, collection)

    with pytest.raises(ValueError, match="must contain exactly all original parents"):
        load_runtime_artifact(artifact, fold_id=1)


@pytest.mark.parametrize(
    "mode",
    [
        "augmented",
        "process_order",
        "process_order_type",
        "processes",
        "processes_type",
    ],
)
def test_loader_rejects_invalid_parent_collection_identity(
    tmp_path, producer_data, scales, rhs_names, mode
):
    artifact = tmp_path / "artifact"
    process_order = producer_data.process_order
    augmentation_parents = producer_data.augmentation_parents
    parent_names = original_parent_processes(process_order, augmentation_parents)
    fold = RuntimeArtifactFold(0, (parent_names[0],), (parent_names[1],), "one")
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    collection = select_parent_collection(_source_collection(), parent_names)
    if mode == "augmented":
        child_name = process_order[
            next(i for i, p in enumerate(augmentation_parents) if p)
        ]
        child = deepcopy(_source_collection().processes[child_name])
        assert isinstance(child, AugmentedBioProcess)
        collection.processes[parent_names[0]] = child
        error = "contains an augmented process"
    elif mode == "process_order":
        collection.metadata["hybrax.train"]["process_order"] = list(
            reversed(parent_names)
        )
        error = "structural metadata"
    elif mode == "process_order_type":
        collection.metadata["hybrax.train"]["process_order"] = None
        error = "structural metadata"
    elif mode == "processes":
        process_metadata = collection.metadata["hybrax.train"]["processes"]
        process_metadata["wrong-parent"] = process_metadata.pop(parent_names[0])
        error = "structural metadata"
    else:
        collection.metadata["hybrax.train"]["processes"] = None
        error = "structural metadata"
    _rewrite_parent_collection(artifact, collection)

    with pytest.raises(ValueError, match=error):
        load_runtime_artifact(artifact, fold_id=0)


def test_parent_collection_changes_artifact_identity(
    tmp_path, producer_data, scales, rhs_names
):
    parent_names = original_parent_processes(
        producer_data.process_order,
        producer_data.augmentation_parents,
    )
    first = select_parent_collection(_source_collection(), parent_names)
    second = select_parent_collection(_source_collection(), parent_names)
    first.metadata["trusted-test-value"] = "first"
    second.metadata["trusted-test-value"] = "second"
    fold = RuntimeArtifactFold(
        0,
        (producer_data.process_order[0],),
        (producer_data.process_order[1],),
        "fold",
    )

    first_identity = write_runtime_artifact(
        tmp_path / "first",
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
        parent_collection=first,
    )
    second_identity = write_runtime_artifact(
        tmp_path / "second",
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
        parent_collection=second,
    )

    assert first_identity != second_identity


@pytest.mark.parametrize("extra_path", ["unexpected.json", "arrays/unexpected.npy"])
def test_rejects_extra_artifact_files(
    tmp_path, producer_data, scales, rhs_names, extra_path
):
    artifact = tmp_path / "artifact"
    fold = RuntimeArtifactFold(
        0,
        (producer_data.process_order[0],),
        (producer_data.process_order[1],),
        "fold",
    )
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    extra_file = artifact / extra_path
    extra_file.parent.mkdir(parents=True, exist_ok=True)
    extra_file.write_text("{}")

    with pytest.raises(ValueError, match="missing or extra files"):
        read_runtime_artifact_metadata(artifact)
    with pytest.raises(ValueError, match="missing or extra files"):
        load_runtime_artifact(artifact, fold_id=0)


def test_identity_is_deterministic_and_publication_never_overwrites(
    tmp_path, producer_data, scales, rhs_names
):
    process_order = tuple(producer_data.training_data.process_order)
    folds = (RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one"),)
    first = tmp_path / "first"
    second = tmp_path / "second"

    folds_with_scales = ((folds[0], scales),)
    first_identity = write_runtime_artifact(
        first,
        producer_data=producer_data,
        folds=folds_with_scales,
        rhs_names=rhs_names,
    )
    second_identity = write_runtime_artifact(
        second,
        producer_data=producer_data,
        folds=folds_with_scales,
        rhs_names=rhs_names,
    )

    assert first_identity == second_identity
    with pytest.raises(FileExistsError):
        write_runtime_artifact(
            first,
            producer_data=producer_data,
            folds=folds_with_scales,
            rhs_names=rhs_names,
        )


def test_publication_race_preserves_destination(
    tmp_path, producer_data, scales, rhs_names, monkeypatch
):
    artifact = tmp_path / "artifact"
    process_order = tuple(producer_data.training_data.process_order)
    fold = RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one")
    publish = runtime_artifact._publish_directory

    def create_destination_before_publish(source, destination):
        destination.mkdir()
        (destination / "owner").write_text("other producer")
        publish(source, destination)

    monkeypatch.setattr(
        runtime_artifact, "_publish_directory", create_destination_before_publish
    )
    with pytest.raises(FileExistsError):
        write_runtime_artifact(
            artifact,
            producer_data=producer_data,
            folds=((fold, scales),),
            rhs_names=rhs_names,
        )

    assert (artifact / "owner").read_text() == "other producer"
    assert list(tmp_path.glob(".artifact.*.tmp")) == []


def test_selected_fold_checksum_isolated(tmp_path, producer_data, scales, rhs_names):
    artifact = tmp_path / "artifact"
    process_order = tuple(producer_data.training_data.process_order)
    folds = (
        RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one"),
        RuntimeArtifactFold(2, (process_order[1],), (process_order[0],), "two"),
    )
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=(
            (folds[0], scales),
            (folds[1], scales),
        ),
        rhs_names=rhs_names,
    )
    manifest = json.loads((artifact / "manifest.json").read_text())
    unselected = next(name for name in manifest["arrays"] if name.startswith("fold.1."))
    (artifact / manifest["arrays"][unselected]["file"]).write_bytes(b"corrupt")

    assert load_runtime_artifact(artifact, fold_id=2).fold == folds[1]

    selected = next(name for name in manifest["arrays"] if name.startswith("fold.2."))
    selected_path = artifact / manifest["arrays"][selected]["file"]
    corrupted = bytearray(selected_path.read_bytes())
    corrupted[-1] ^= 1
    selected_path.write_bytes(corrupted)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_runtime_artifact(artifact, fold_id=2)


def test_rejects_checksum_consistent_semantic_corruption(
    tmp_path, producer_data, scales, rhs_names
):
    artifact = tmp_path / "artifact"
    process_order = tuple(producer_data.training_data.process_order)
    fold = RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one")
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    # Rewriting through `_rewrite_array` keeps the record's dtype, shape and
    # checksum internally consistent, so only the semantic pass can catch it.
    original = np.asarray(producer_data.training_data.n_measured)
    _rewrite_array(artifact, "shared.store.n_measured", original[None, :])

    with pytest.raises(ValueError, match="invalid semantic dtype or shape"):
        load_runtime_artifact(artifact, fold_id=1)


def test_rejects_invalid_measurement_counts(tmp_path, producer_data, scales, rhs_names):
    artifact = tmp_path / "artifact"
    process_order = tuple(producer_data.training_data.process_order)
    fold = RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one")
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    original = np.asarray(producer_data.training_data.n_measured)
    padded_width = producer_data.training_data.t_measured.shape[1]

    for invalid in (-1, padded_width + 1):
        corrupted = original.copy()
        corrupted[0] = invalid
        _rewrite_array(artifact, "shared.store.n_measured", corrupted)
        with pytest.raises(ValueError, match="values exceed padded dimensions"):
            load_runtime_artifact(artifact, fold_id=1)


def test_rejects_invalid_loaded_scaler_values(
    tmp_path, producer_data, scales, rhs_names
):
    artifact = tmp_path / "artifact"
    process_order = tuple(producer_data.training_data.process_order)
    fold = RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one")
    scales = replace(
        scales,
        SCALE_modeled_RMCs=AffineScaler(jnp.ones(3), jnp.zeros(3)),
    )
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )

    scale_name = "fold.1.scale.SCALE_modeled_RMCs.scale"
    offset_name = "fold.1.scale.SCALE_modeled_RMCs.offset"
    for invalid in (-1.0, 0.0, np.nan, np.inf):
        corrupted = np.ones(3)
        corrupted[0] = invalid
        _rewrite_array(artifact, scale_name, corrupted)
        with pytest.raises(ValueError, match="invalid semantic scale values"):
            load_runtime_artifact(artifact, fold_id=1)

    _rewrite_array(artifact, scale_name, np.ones(3))
    for invalid in (np.nan, np.inf):
        corrupted = np.zeros(3)
        corrupted[0] = invalid
        _rewrite_array(artifact, offset_name, corrupted)
        with pytest.raises(ValueError, match="invalid semantic scale values"):
            load_runtime_artifact(artifact, fold_id=1)


def test_rejects_invalid_in_memory_scalers(producer_data, scales, rhs_names, tmp_path):
    process_order = tuple(producer_data.training_data.process_order)
    fold = RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one")
    invalid_scalers = (
        AffineScaler(jnp.array([-1.0, 1.0, 1.0]), jnp.zeros(3)),
        AffineScaler(jnp.array([0.0, 1.0, 1.0]), jnp.zeros(3)),
        AffineScaler(jnp.ones(3), jnp.array([jnp.inf, 0.0, 0.0])),
    )

    for index, scaler in enumerate(invalid_scalers):
        scales = replace(scales, SCALE_modeled_RMCs=scaler)
        with pytest.raises(ValueError, match="invalid semantic scale values"):
            write_runtime_artifact(
                tmp_path / f"artifact-{index}",
                producer_data=producer_data,
                folds=((fold, scales),),
                rhs_names=rhs_names,
            )


def test_rejects_invalid_fold_membership(tmp_path, producer_data, scales, rhs_names):
    process_order = tuple(producer_data.training_data.process_order)
    artifact = tmp_path / "artifact"
    fold = RuntimeArtifactFold(
        1,
        (process_order[0],),
        (process_order[0],),
        "one",
    )

    with pytest.raises(ValueError, match="invalid fold metadata"):
        write_runtime_artifact(
            artifact,
            producer_data=producer_data,
            folds=((fold, scales),),
            rhs_names=rhs_names,
        )


def test_rejects_active_nonfinite_values(tmp_path, producer_data, scales, rhs_names):
    artifact = tmp_path / "artifact"
    process_order = tuple(producer_data.training_data.process_order)
    fold = RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one")
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    mutations = (
        ("shared.store.y0_measured", (0, 0)),
        ("shared.controls.sample_event_times", (0, 0)),
        ("shared.controls.linear_grid", (0, 0)),
        ("shared.store.t_measured", (0, 0)),
    )
    manifest = json.loads((artifact / "manifest.json").read_text())
    for name, index in mutations:
        original = np.load(
            artifact / manifest["arrays"][name]["file"], allow_pickle=False
        )
        corrupted = original.copy()
        corrupted[index] = np.nan
        _rewrite_array(artifact, name, corrupted)
        with pytest.raises(ValueError, match="non-finite"):
            load_runtime_artifact(artifact, fold_id=1)
        _rewrite_array(artifact, name, original)
        manifest = json.loads((artifact / "manifest.json").read_text())


def test_rejects_invalid_control_lengths_and_masks(
    tmp_path, producer_data, scales, rhs_names
):
    artifact = tmp_path / "artifact"
    process_order = tuple(producer_data.training_data.process_order)
    fold = RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one")
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    cases = (
        ("shared.controls.grid_lengths", -1),
        (
            "shared.controls.grid_lengths",
            producer_data.training_data.controls_store.linear_grid.shape[1] + 1,
        ),
        ("shared.controls.jump_ts_lengths", -1),
        (
            "shared.controls.jump_ts_lengths",
            producer_data.training_data.controls_store.jump_ts.shape[1] + 1,
        ),
    )
    manifest = json.loads((artifact / "manifest.json").read_text())
    for name, invalid in cases:
        original = np.load(
            artifact / manifest["arrays"][name]["file"], allow_pickle=False
        )
        corrupted = original.copy()
        corrupted[0] = invalid
        _rewrite_array(artifact, name, corrupted)
        with pytest.raises(ValueError, match="invalid active lengths"):
            load_runtime_artifact(artifact, fold_id=1)
        _rewrite_array(artifact, name, original)
        manifest = json.loads((artifact / "manifest.json").read_text())

    name = "shared.controls.sample_event_mask"
    original = np.load(artifact / manifest["arrays"][name]["file"], allow_pickle=False)
    if original.shape[1] >= 2:
        corrupted = original.copy()
        corrupted[0, :2] = (False, True)
        _rewrite_array(artifact, name, corrupted)
        with pytest.raises(ValueError, match="active prefix"):
            load_runtime_artifact(artifact, fold_id=1)


def test_rejects_invalid_solver_window_bounds(
    tmp_path, producer_data, scales, rhs_names
):
    process_order = tuple(producer_data.training_data.process_order)
    fold = RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one")
    for index, (name, value) in enumerate(
        (
            ("max_event_gap_fraction", -0.1),
            ("max_event_gap_fraction", 1.1),
            ("max_measurements_per_event_gap", -1),
        )
    ):
        artifact = tmp_path / f"artifact-{index}"
        write_runtime_artifact(
            artifact,
            producer_data=producer_data,
            folds=((fold, scales),),
            rhs_names=rhs_names,
        )
        manifest = json.loads((artifact / "manifest.json").read_text())
        manifest["base"]["controls"][name] = value
        _write_manifest(artifact, manifest)
        with pytest.raises(ValueError, match="invalid runtime controls metadata"):
            load_runtime_artifact(artifact, fold_id=1)


def test_loaded_metadata_is_immutable(tmp_path, producer_data, scales, rhs_names):
    artifact = tmp_path / "artifact"
    process_order = tuple(producer_data.training_data.process_order)
    fold = RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one")
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    loaded = load_runtime_artifact(artifact, fold_id=1)
    store = loaded.training_data
    controls = store.controls_store

    with pytest.raises(AttributeError):
        store.process_order.append("evil")
    with pytest.raises(TypeError):
        controls.shape_metadata["n_processes"] = 0
    with pytest.raises(TypeError):
        controls._process_md_by_name[process_order[0]]["control_metadata"] = {}

    metadata = controls.get_controls(process_order[0]).control_metadata
    with pytest.raises(TypeError):
        metadata["evil"] = {}
    first = next(iter(metadata))
    with pytest.raises(TypeError):
        metadata[first]["evil"] = True


def test_rejects_invalid_ordered_time_axes(tmp_path, producer_data, scales, rhs_names):
    artifact = tmp_path / "artifact"
    process_order = tuple(producer_data.training_data.process_order)
    fold = RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one")
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    names = (
        "shared.controls.linear_grid",
        "shared.controls.spline_breaks",
        "shared.store.t_measured",
    )
    for name in names:
        manifest = json.loads((artifact / "manifest.json").read_text())
        original = np.load(
            artifact / manifest["arrays"][name]["file"], allow_pickle=False
        )
        corrupted = original.copy()
        if corrupted.ndim == 2:
            corrupted[0, 1] = corrupted[0, 0]
        else:
            corrupted[1] = corrupted[0]
        _rewrite_array(artifact, name, corrupted)
        with pytest.raises(ValueError, match="time axis|strictly increasing"):
            load_runtime_artifact(artifact, fold_id=1)
        _rewrite_array(artifact, name, original)


def test_rejects_invalid_runtime_metadata(tmp_path, producer_data, scales, rhs_names):
    process_order = tuple(producer_data.training_data.process_order)
    fold = RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one")

    missing_metadata = tmp_path / "missing-metadata"
    write_runtime_artifact(
        missing_metadata,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    manifest = json.loads((missing_metadata / "manifest.json").read_text())
    control_metadata = manifest["base"]["controls"]["_process_md_by_name"]
    control_metadata[process_order[0]].pop("control_metadata")
    _write_manifest(missing_metadata, manifest)
    with pytest.raises(ValueError, match="per-process control metadata"):
        load_runtime_artifact(missing_metadata, fold_id=1)

    chained_parent = tmp_path / "chained-parent"
    write_runtime_artifact(
        chained_parent,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    manifest = json.loads((chained_parent / "manifest.json").read_text())
    parents = manifest["base"]["augmentation_parents"]
    child = next(index for index, parent in enumerate(parents) if parent is not None)
    parents[parents.index(None)] = process_order[child]
    _write_manifest(chained_parent, manifest)
    with pytest.raises(ValueError, match="invalid augmentation parent"):
        load_runtime_artifact(chained_parent, fold_id=1)


def test_rejects_invalid_active_sample_events(
    tmp_path, producer_data, scales, rhs_names
):
    artifact = tmp_path / "artifact"
    process_order = tuple(producer_data.training_data.process_order)
    fold = RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one")
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    manifest = json.loads((artifact / "manifest.json").read_text())
    for name, invalid, message in (
        ("shared.controls.sample_event_volumes", -1.0, "values must be positive"),
        ("shared.controls.sample_event_times", -1.0, "invalid active time axis"),
    ):
        original = np.load(
            artifact / manifest["arrays"][name]["file"], allow_pickle=False
        )
        corrupted = original.copy()
        corrupted[0, 0] = invalid
        _rewrite_array(artifact, name, corrupted)
        with pytest.raises(ValueError, match=message):
            load_runtime_artifact(artifact, fold_id=1)
        _rewrite_array(artifact, name, original)
        manifest = json.loads((artifact / "manifest.json").read_text())


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ({"file": "training-parents.json"}, "record must contain exactly"),
        (
            {"file": "other.json", "sha256": "sha256:" + "0" * 64},
            "must use file",
        ),
        (
            {"file": "../training-parents.json", "sha256": "sha256:" + "0" * 64},
            "must use file",
        ),
        (
            {"file": "training-parents.json", "sha256": "bad"},
            "invalid digest",
        ),
        (
            {"file": "training-parents.json", "sha256": f"sha256:{'g' * 64}"},
            "invalid digest",
        ),
    ],
)
def test_rejects_invalid_parent_collection_record(
    tmp_path, producer_data, scales, rhs_names, record, message
):
    artifact = tmp_path / "artifact"
    process_order = tuple(producer_data.training_data.process_order)
    fold = RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one")
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["training_parent_collection"] = record
    manifest.pop("identity")
    manifest["identity"] = runtime_artifact._digest(
        runtime_artifact._canonical_json(manifest)
    )
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match=message):
        load_runtime_artifact(artifact, fold_id=1)


def test_rejects_unsupported_artifact_format(
    tmp_path, producer_data, scales, rhs_names
):
    process_order = tuple(producer_data.training_data.process_order)
    artifact = tmp_path / "artifact"
    fold = RuntimeArtifactFold(
        1,
        (process_order[0],),
        (process_order[1],),
        "one",
    )
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["format_version"] = 3
    _write_manifest(artifact, manifest)

    with pytest.raises(ValueError, match="unsupported runtime artifact format"):
        read_runtime_artifact_metadata(artifact)
    with pytest.raises(ValueError, match="unsupported runtime artifact format"):
        load_runtime_artifact(artifact, fold_id=1)


def test_rejects_manifest_schema_changes(tmp_path, producer_data, scales, rhs_names):
    process_order = tuple(producer_data.training_data.process_order)
    artifact = tmp_path / "artifact"
    fold = RuntimeArtifactFold(
        1,
        (process_order[0],),
        (process_order[1],),
        "one",
    )
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=((fold, scales),),
        rhs_names=rhs_names,
    )
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["unexpected"] = True
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="manifest schema"):
        load_runtime_artifact(artifact, fold_id=1)


def _piecewise_collection():
    """A small collection whose algebraic law needs a `Piecewise` branch.

    The artifact never serializes the expression: hybrax.format rebuilds it from
    the parents, so an expression hybrax.train could not have parsed still works.
    """
    collection = _differing_parent_augmented_collection()
    for process in collection.processes.values():
        process.reaction_ode.algebraic["X_active"] = (
            "Piecewise((biomass, biomass > 1), (0.0, True))"
        )
    return collection


def _artifact_from_collection(
    path, collection, holdout, train, *, corrupt_augmented_matrix=False
):
    store = TrainingDataStore.from_collection(
        collection, target_source="reactor_components"
    )
    if corrupt_augmented_matrix:
        augmented_row = store.process_order.index("p2_aug")
        store = dataclasses.replace(
            store,
            Cin_controlled_Inflows=store.Cin_controlled_Inflows.at[
                augmented_row, 0, 0
            ].add(0.25),
        )
    producer = ProducerCollectionData.from_collection(store, collection)
    process_order = tuple(store.process_order)
    scales = _resolve_estimated_scales(
        custom_module=None,
        runtime_data=producer.select_training_parents(collection, train),
        custom_cfg={},
    )
    _write_runtime_artifact(
        path,
        training_data=store,
        parent_collection=select_parent_collection(
            collection,
            original_parent_processes(process_order, producer.augmentation_parents),
        ),
        augmentation_parents=producer.augmentation_parents,
        folds=((RuntimeArtifactFold(0, holdout, train, "fold"), scales),),
        rhs_names=RhsNames.from_rhs_ode(store.rhs_ode),
    )
    return store


def _differing_parent_augmented_collection():
    p1 = _make_mixed_flow_process()
    p1.metadata.name = "p1"
    p2 = deepcopy(p1)
    p2.metadata.name = "p2"
    controlled_feed = p2.volume.volume_changes["feed_A"]
    modeled_feed = p2.volume.volume_changes["modeled_feed"]
    controlled_feed.feed_medium = deepcopy(controlled_feed.feed_medium)
    modeled_feed.feed_medium = deepcopy(modeled_feed.feed_medium)
    controlled_feed.feed_medium.components["biomass"].concentration.value = 3.0
    modeled_feed.feed_medium.components["biomass"].concentration.value = 5.0
    p2.volume.volume_changes["perfusion"].retention["biomass"] = 0.75
    augmented = AugmentedBioProcess(
        metadata=deepcopy(p2.metadata),
        time_axis=deepcopy(p2.time_axis),
        volume=deepcopy(p2.volume),
        reactor_medium=deepcopy(p2.reactor_medium),
        process_variables=deepcopy(p2.process_variables),
        other_discrete_events=deepcopy(p2.other_discrete_events),
        reaction_ode=deepcopy(p2.reaction_ode),
        pseudobatch_transform=deepcopy(p2.pseudobatch_transform),
        parent_process="p2",
    )
    augmented.metadata.name = "p2_aug"
    return BioProcessCollection(
        processes={"p1": p1, "p2": p2, "p2_aug": augmented}, metadata={}
    )


def test_jump_ts_padding_round_trips_and_must_stay_inf(tmp_path):
    collection = _differing_parent_augmented_collection()
    collection.processes["p1"].other_discrete_events = [
        OtherDiscreteEvent(0.5),
        OtherDiscreteEvent(1.0),
    ]
    artifact = tmp_path / "artifact"
    _artifact_from_collection(artifact, collection, ("p1",), ("p2",))

    loaded = load_runtime_artifact(artifact, fold_id=0).training_data.controls_store
    np.testing.assert_array_equal(
        np.asarray(loaded.jump_ts), [[0.5, 1.0], [np.inf, np.inf], [np.inf, np.inf]]
    )
    name = "shared.controls.jump_ts"
    manifest = json.loads((artifact / "manifest.json").read_text())
    original = np.load(artifact / manifest["arrays"][name]["file"], allow_pickle=False)
    lengths_name = "shared.controls.jump_ts_lengths"
    lengths = np.load(
        artifact / manifest["arrays"][lengths_name]["file"], allow_pickle=False
    )
    # A finite padded slot, and a NaN as a process's only active stop.
    corrupted_padding = original.copy()
    corrupted_padding[1, 0] = 0.0
    nan_stop = original.copy()
    nan_stop[1, 0] = np.nan
    singleton = lengths.copy()
    singleton[1] = 1
    for jump_ts, jump_lengths in ((corrupted_padding, lengths), (nan_stop, singleton)):
        _rewrite_array(artifact, name, jump_ts)
        _rewrite_array(artifact, lengths_name, jump_lengths)
        with pytest.raises(ValueError, match="jump_ts: invalid active time axis"):
            load_runtime_artifact(artifact, fold_id=0)


def test_mixed_flow_artifact_rhs_matches_direct_process_matrices(tmp_path):
    collection = _differing_parent_augmented_collection()
    artifact = tmp_path / "artifact"
    _artifact_from_collection(artifact, collection, ("p1",), ("p2",))

    reconstructed = load_runtime_artifact(artifact, fold_id=0).training_data.rhs_ode
    direct_p2 = build_rhs_ode(collection.processes["p2"])
    state = jnp.asarray([10.0, 2.0])
    rates = jnp.zeros(len(direct_p2.name_modeled_rates))
    controlled_rates = {
        "feed_A": 0.2,
        "harvest": -0.1,
        "evaporation": -0.3,
    }
    controls = jnp.asarray(
        [
            controlled_rates[name]
            for name in (
                direct_p2.name_controlled_Inflows + direct_p2.name_controlled_Outflows
            )
        ]
    )
    modeled_Inflows = jnp.asarray([0.4])
    modeled_Outflows = jnp.asarray([-0.2])

    reconstructed_derivative = reconstructed(
        state, rates, controls, modeled_Inflows, modeled_Outflows
    )
    direct_p2_derivative = direct_p2(
        state, rates, controls, modeled_Inflows, modeled_Outflows
    )

    np.testing.assert_allclose(reconstructed_derivative, direct_p2_derivative)
    # At V=2, retained removal is 0.3 + 0.75*0.2 = 0.45 L/h.
    # Dilution is -0.75; controlled and modeled additions are 0.3 and 1.0.
    # Swapping their distinct Cin rows would instead produce dc/dt=0.35.
    np.testing.assert_allclose(reconstructed_derivative, [0.55, 0.0])


def test_runtime_artifact_writer_rejects_noncanonical_augmented_matrix(tmp_path):
    with pytest.raises(ValueError, match="cached process matrices"):
        _artifact_from_collection(
            tmp_path / "artifact",
            _differing_parent_augmented_collection(),
            ("p1",),
            ("p2",),
            corrupt_augmented_matrix=True,
        )


def test_differing_parent_and_augmented_process_matrices_are_verified(tmp_path):
    collection = _differing_parent_augmented_collection()
    artifact = tmp_path / "artifact"
    store = _artifact_from_collection(artifact, collection, ("p1",), ("p2",))

    p1_row = store.process_order.index("p1")
    p2_row = store.process_order.index("p2")
    augmented_row = store.process_order.index("p2_aug")
    assert not np.array_equal(
        store.Cin_controlled_Inflows[p1_row], store.Cin_controlled_Inflows[p2_row]
    )
    assert not np.array_equal(
        store.retention_modeled_Outflows[p1_row],
        store.retention_modeled_Outflows[p2_row],
    )
    loaded_rhs = load_runtime_artifact(artifact, fold_id=0).training_data.rhs_ode
    for name in runtime_artifact._PROCESS_MATRIX_NAMES:
        np.testing.assert_array_equal(
            getattr(store, name)[augmented_row], getattr(store, name)[p2_row]
        )
        np.testing.assert_array_equal(
            getattr(loaded_rhs, name), getattr(store, name)[p2_row]
        )

    corrupted = np.asarray(store.Cin_controlled_Inflows).copy()
    corrupted[augmented_row, 0, 0] += 0.25
    _rewrite_array(artifact, "shared.store.Cin_controlled_Inflows", corrupted)
    with pytest.raises(ValueError, match="cached process matrices"):
        load_runtime_artifact(artifact, fold_id=0)


@pytest.mark.parametrize(
    ("name", "invalid", "message"),
    [
        ("Cin_controlled_Inflows", np.nan, "non-finite values"),
        ("retention_controlled_Outflows", np.inf, "non-finite values"),
        ("retention_controlled_Outflows", -0.1, "within \\[0, 1\\]"),
        ("retention_modeled_Outflows", 1.1, "within \\[0, 1\\]"),
    ],
)
def test_runtime_artifact_rejects_invalid_process_matrices(
    tmp_path, name, invalid, message
):
    artifact = tmp_path / "artifact"
    store = _artifact_from_collection(
        artifact,
        _differing_parent_augmented_collection(),
        ("p1",),
        ("p2",),
    )
    corrupted = np.asarray(getattr(store, name)).copy()
    corrupted.reshape(-1)[0] = invalid
    _rewrite_array(artifact, f"shared.store.{name}", corrupted)
    with pytest.raises(ValueError, match=message):
        load_runtime_artifact(artifact, fold_id=0)


@pytest.mark.parametrize("name", ["control_values", "control_derivatives"])
def test_runtime_artifact_rejects_sign_invalid_controlled_flows(tmp_path, name):
    artifact = tmp_path / "artifact"
    _artifact_from_collection(
        artifact,
        _differing_parent_augmented_collection(),
        ("p1",),
        ("p2",),
    )
    key = f"shared.controls.{name}"
    corrupted = _read_array(artifact, key).copy()
    corrupted[0, 0, 0] = -1.0
    _rewrite_array(artifact, key, corrupted)
    with pytest.raises(ValueError, match="sign-invalid flows"):
        load_runtime_artifact(artifact, fold_id=0)


def test_batched_polynomial_sign_matches_scalar_at_boundaries():
    pieces = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -1.0, 1.0, 0.0],
            [1.0, -2.0, 1.0, 0.0],
            [1.0, -3.0, 2.0, 0.0],
            [-np.nextafter(0.0, 1.0), 0.0, 0.0, 0.0],
            # Cubics: interior minimum below zero, and one above zero.
            [0.1, -1.0, 0.0, 1.0],
            [1.0, -1.0, 0.0, 1.0],
        ]
    )
    widths = np.ones(len(pieces))
    for positive in (True, False):
        for piece, width in zip(pieces, widths, strict=True):
            expected = runtime_artifact._polynomial_has_wrong_sign(
                piece, float(width), positive=positive
            )
            assert (
                runtime_artifact._polynomials_have_wrong_sign(
                    piece[None], np.array([width]), positive=positive
                )
                == expected
            )
            derivative = np.polynomial.polynomial.polyder(piece)
            expected_derivative = runtime_artifact._polynomial_has_wrong_sign(
                derivative, float(width), positive=positive
            )
            assert (
                runtime_artifact._polynomials_have_wrong_sign(
                    derivative[None], np.array([width]), positive=positive
                )
                == expected_derivative
            )


def test_batched_polynomial_sign_matches_scalar_for_mixed_batches():
    rng = np.random.default_rng(0)
    pieces = rng.normal(size=(64, 4))
    pieces[::4, 3] = 0.0
    pieces[::8, 2:] = 0.0
    widths = rng.uniform(0.1, 2.0, size=len(pieces))
    for positive in (True, False):
        expected = any(
            runtime_artifact._polynomial_has_wrong_sign(
                piece, float(width), positive=positive
            )
            for piece, width in zip(pieces, widths, strict=True)
        )
        assert (
            runtime_artifact._polynomials_have_wrong_sign(
                pieces, widths, positive=positive
            )
            == expected
        )


@pytest.mark.parametrize(
    ("coefficients", "width"),
    [
        # The derivative's interior minimum is negative only in float32 rounding.
        ([1.0, 0.17864391207695007, -0.4226628839969635, 0.3333333432674408], 1.0),
        # The derivative at the right end is -6e-8 in float64, 0.0 in float32.
        ([1.0, 1.0, -2.0, 1.3333332538604736], 0.5),
    ],
)
def test_flow_sign_validation_keeps_float32_rounding(coefficients, width):
    cumulative = np.array(coefficients, dtype=np.float32)
    derivative = np.polynomial.polynomial.polyder(cumulative)
    assert runtime_artifact._polynomial_has_wrong_sign(derivative, width, positive=True)
    controls = {"linear_indices": [], "spline_indices": [0]}
    arrays = {
        "shared.controls.grid_lengths": np.zeros(1, dtype=np.int32),
        "shared.controls.control_values": np.zeros((1, 0, 0), dtype=np.float32),
        "shared.controls.control_derivatives": np.zeros((1, 0, 0), dtype=np.float32),
        "shared.controls.spline_breaks": np.array([[0.0, width]], dtype=np.float32),
        "shared.controls.spline_coeffs": cumulative[None, None, None, :],
    }
    with pytest.raises(ValueError, match="sign-invalid flows"):
        runtime_artifact._validate_flow_control_signs(
            controls, arrays, n_inflows=1, n_outflows=0
        )


@pytest.mark.parametrize(
    ("src_end", "volume", "crop_start"),
    [
        # (1 - (1 - t/2)^3) / 8 on [0, 2]: exact derivative 0 at t=2.
        (2.0, 0.125, 2.0 / 3.0),
        # Large late crop with heavier float64 cancellation (~3.6e-13 at t=12).
        (12.0, 5000.0, 11.0),
    ],
)
def test_flow_sign_validation_tolerates_float64_rebase_roundoff(
    src_end, volume, crop_start
):
    """A monotone cubic cropped at a non-binary or late timestamp keeps float64
    roundoff at a zero-slope endpoint and must pass runtime validation."""
    src_breaks = np.array([0.0, src_end], dtype=np.float64)
    src_coeffs = np.array(
        [
            [
                0.0,
                3.0 * volume / src_end,
                -3.0 * volume / src_end**2,
                volume / src_end**3,
            ]
        ]
    )
    target_breaks = np.array([crop_start, src_end], dtype=np.float64)
    rebased = np.array(
        rebase_to_breaks(src_breaks, src_coeffs, target_breaks), dtype=np.float64
    )
    rebased[:, 0] -= rebased[0, 0]
    controls = {"linear_indices": [], "spline_indices": [0]}
    arrays = {
        "shared.controls.grid_lengths": np.zeros(1, dtype=np.int32),
        "shared.controls.control_values": np.zeros((1, 0, 0), dtype=np.float64),
        "shared.controls.control_derivatives": np.zeros((1, 0, 0), dtype=np.float64),
        "shared.controls.spline_breaks": target_breaks[None, :],
        "shared.controls.spline_coeffs": rebased[None, :, None, :],
    }

    runtime_artifact._validate_flow_control_signs(
        controls, arrays, n_inflows=1, n_outflows=0
    )


def test_flow_sign_validation_runs_once_at_publication(tmp_path, monkeypatch):
    artifact = tmp_path / "artifact"
    calls = []
    validate = runtime_artifact._validate_flow_control_signs

    def counting_validator(*args, **kwargs):
        calls.append(True)
        return validate(*args, **kwargs)

    monkeypatch.setattr(
        runtime_artifact, "_validate_flow_control_signs", counting_validator
    )
    _artifact_from_collection(
        artifact,
        _differing_parent_augmented_collection(),
        ("p1",),
        ("p2",),
    )
    assert len(calls) == 1
    load_runtime_artifact(artifact, fold_id=0)
    load_runtime_artifact(artifact, fold_id=0)
    assert len(calls) == 1


@pytest.mark.parametrize("record_state", ["outdated", "changed"])
def test_flow_sign_validation_requires_matching_record(
    tmp_path, monkeypatch, record_state
):
    artifact = tmp_path / "artifact"
    _artifact_from_collection(
        artifact,
        _differing_parent_augmented_collection(),
        ("p1",),
        ("p2",),
    )
    manifest = json.loads((artifact / "manifest.json").read_text())
    if record_state == "outdated":
        manifest["flow_sign_validation"]["version"] = 0
    else:
        manifest["flow_sign_validation"]["identity"] = "sha256:" + "0" * 64
    _write_manifest(artifact, manifest)
    calls = []
    validate = runtime_artifact._validate_flow_control_signs

    def counting_validator(*args, **kwargs):
        calls.append(True)
        return validate(*args, **kwargs)

    monkeypatch.setattr(
        runtime_artifact, "_validate_flow_control_signs", counting_validator
    )
    load_runtime_artifact(artifact, fold_id=0)
    assert len(calls) == 1


def test_flow_sign_validation_record_is_required(tmp_path):
    artifact = tmp_path / "artifact"
    _artifact_from_collection(
        artifact,
        _differing_parent_augmented_collection(),
        ("p1",),
        ("p2",),
    )
    manifest = json.loads((artifact / "manifest.json").read_text())
    del manifest["flow_sign_validation"]
    _write_manifest(artifact, manifest)
    with pytest.raises(ValueError, match="manifest schema"):
        load_runtime_artifact(artifact, fold_id=0)


@pytest.mark.parametrize(
    "piece",
    [
        [-1.0, 0.0, 0.0, 0.0],
        # Positive cumulative flow over any plausible piece, but decreasing.
        [1e6, -1.0, 0.0, 0.0],
    ],
)
def test_writer_rejects_sign_invalid_controlled_flows(
    tmp_path, producer_data, scales, rhs_names, piece
):
    store = producer_data.training_data
    controls = dataclasses.replace(
        store.controls_store,
        spline_coeffs=store.controls_store.spline_coeffs.at[0, 0, 0, :].set(
            np.asarray(piece)
        ),
    )
    invalid = dataclasses.replace(
        producer_data,
        training_data=dataclasses.replace(store, controls_store=controls),
    )
    process_order = store.process_order
    fold = RuntimeArtifactFold(0, (process_order[0],), (process_order[1],), "fold")
    artifact = tmp_path / "artifact"
    with pytest.raises(ValueError, match="sign-invalid flows"):
        write_runtime_artifact(
            artifact,
            producer_data=invalid,
            folds=((fold, scales),),
            rhs_names=rhs_names,
        )
    assert not artifact.exists()


@pytest.mark.parametrize("name", ["y_measured", "y0_measured"])
def test_runtime_artifact_rejects_sign_invalid_modeled_outflows(tmp_path, name):
    artifact = tmp_path / "artifact"
    store = _artifact_from_collection(
        artifact,
        _differing_parent_augmented_collection(),
        ("p1",),
        ("p2",),
    )
    key = f"shared.store.{name}"
    corrupted = _read_array(artifact, key).copy()
    modeled_outflow_column = (
        len(store.name_measured_RMCs)
        + len(store.name_measured_PVs)
        + len(store.name_modeled_Inflows)
        if name == "y_measured"
        else corrupted.shape[-1] - len(store.name_modeled_Outflows)
    )
    if name == "y_measured":
        corrupted[0, 0, modeled_outflow_column] = 0.1
    else:
        corrupted[0, modeled_outflow_column] = 0.1
    _rewrite_array(artifact, key, corrupted)
    with pytest.raises(ValueError, match="sign-invalid flows"):
        load_runtime_artifact(artifact, fold_id=0)


def test_runtime_artifact_rejects_negative_plain_scale(tmp_path):
    artifact = tmp_path / "artifact"
    _artifact_from_collection(
        artifact,
        _differing_parent_augmented_collection(),
        ("p1",),
        ("p2",),
    )
    key = "fold.0.scale.SCALE_V_in_cumulative.scale"
    _rewrite_array(artifact, key, np.asarray(-1.0))
    with pytest.raises(ValueError, match="invalid semantic scale values"):
        load_runtime_artifact(artifact, fold_id=0)


def test_reconstructed_rhs_matches_direct_build_including_piecewise(tmp_path):
    collection = _piecewise_collection()
    names = tuple(collection.processes)
    artifact = tmp_path / "artifact"
    store = _artifact_from_collection(artifact, collection, names[:1], names[1:])

    loaded = load_runtime_artifact(artifact, fold_id=0)
    reconstructed = loaded.training_data.rhs_ode
    selected_row = store.process_order.index(names[1])
    direct = build_rhs_ode(collection.processes[names[1]])

    for field in dataclasses.fields(RhsNames):
        assert getattr(reconstructed, field.name) == getattr(direct, field.name)

    n_state = (
        len(direct.name_modeled_RMCs)
        + len(direct.name_modeled_PVs)
        + 1
        + len(direct.name_modeled_Inflows)
        + len(direct.name_modeled_Outflows)
    )
    n_u = (
        len(direct.name_controlled_Inflows)
        + len(direct.name_controlled_Outflows)
        + len(direct.name_controlled_PVs)
    )
    biomass_index = direct.name_modeled_RMCs.index("biomass")
    # Straddle the Piecewise branch point (biomass > 1) so both arms are exercised.
    for biomass in (0.5, 5.0):
        c = jnp.full(n_state, 2.0).at[biomass_index].set(biomass)
        rates = jnp.linspace(0.1, 0.9, len(direct.name_modeled_rates))
        u = jnp.full(n_u, 0.25)
        f_inflow = jnp.full(len(direct.name_modeled_Inflows), 0.1)
        f_outflow = jnp.full(len(direct.name_modeled_Outflows), -0.1)
        np.testing.assert_allclose(
            np.asarray(reconstructed(c, rates, u, f_inflow, f_outflow)),
            np.asarray(
                dataclasses.replace(
                    direct,
                    **{
                        name: getattr(store, name)[selected_row]
                        for name in (
                            "Cin_controlled_Inflows",
                            "Cin_modeled_Inflows",
                            "retention_controlled_Outflows",
                            "retention_modeled_Outflows",
                        )
                    },
                )(c, rates, u, f_inflow, f_outflow)
            ),
        )


def test_exact_inventory_carries_no_expression_or_trace_payload(
    tmp_path, producer_data, scales, rhs_names
):
    """The whole point of the format: canonical arrays, and nothing per-child.

    The counts are derived from the field sets rather than hard-coded, so adding
    a canonical array updates them, while any reappearance of a per-process trace,
    descriptor Cin, bounds snapshot or expression payload fails.
    """
    process_order = tuple(producer_data.training_data.process_order)
    folds = tuple(
        RuntimeArtifactFold(
            idx, (process_order[idx],), (process_order[idx - 1],), f"f{idx}"
        )
        for idx in (1, 2)
    )
    artifact = tmp_path / "artifact"
    write_runtime_artifact(
        artifact,
        producer_data=producer_data,
        folds=tuple((fold, scales) for fold in folds),
        rhs_names=rhs_names,
    )

    files = {
        item.relative_to(artifact).as_posix()
        for item in artifact.rglob("*")
        if item.is_file()
    }
    shared = {name for name in files if name.startswith("arrays/shared/")}
    fold_files = {name for name in files if name.startswith("arrays/folds/")}
    n_affine = sum(
        1
        for name in runtime_artifact._SCALE_NAMES
        if isinstance(getattr(scales, name), AffineScaler)
    )

    assert files == {"manifest.json", "training-parents.json"} | shared | fold_files
    assert len(shared) == len(runtime_artifact._CONTROL_ARRAYS) + len(
        runtime_artifact._STORE_ARRAYS
    )
    assert "arrays/shared/controls.min_V.npy" in shared
    assert len(fold_files) == len(folds) * (
        len(runtime_artifact._SCALE_NAMES) + n_affine
    )

    manifest = json.loads((artifact / "manifest.json").read_text())
    encoded = json.dumps(manifest)
    for forbidden in ("trace", "bound_snapshot", "expression", "plot", "shared.rhs."):
        assert forbidden not in encoded
    assert set(manifest["base"]) == {
        "identity_inputs",
        "augmentation_parents",
        "rhs",
        "store",
        "controls",
    }
    # Every rhs entry is a list of bare semantic names. Flatten before testing:
    # iterating the dict's values yields lists, so a per-value isinstance check
    # would pass no matter what the payload contained.
    declared_names = [
        name for group in manifest["base"]["rhs"].values() for name in group
    ]
    assert declared_names
    assert all(isinstance(name, str) for name in declared_names)
    assert not any(token in name for name in declared_names for token in "+-*/()<>, ")


def test_loader_rejects_parent_derived_control_partition_mismatch(
    tmp_path, producer_data, scales, rhs_names
):
    """The stored `ControlsStore` statics are re-derived, not trusted.

    Loading arrays straight from `.npy` bypasses `ControlsStore.__post_init__`,
    so without this check a tampered partition or side would silently change how
    every control is evaluated. Both corruptions keep every array shape valid,
    which is exactly why nothing else catches them.
    """
    process_order = tuple(producer_data.training_data.process_order)
    fold = RuntimeArtifactFold(1, (process_order[0],), (process_order[1],), "one")

    def permute_spline_columns(controls):
        """Reorder the spline columns; every array shape stays valid."""
        controls["spline_indices"] = list(reversed(controls["spline_indices"]))

    def flip_continuity_side(controls):
        controls["continuity_side"] = (
            "left" if controls["continuity_side"] == "right" else "right"
        )

    for label, corrupt, message in (
        ("partition", permute_spline_columns, "control partition"),
        ("side", flip_continuity_side, "continuity side"),
    ):
        artifact = tmp_path / f"artifact-{label}"
        write_runtime_artifact(
            artifact,
            producer_data=producer_data,
            folds=((fold, scales),),
            rhs_names=rhs_names,
        )
        manifest = json.loads((artifact / "manifest.json").read_text())
        corrupt(manifest["base"]["controls"])
        _write_manifest(artifact, manifest)

        with pytest.raises(ValueError, match=message):
            load_runtime_artifact(artifact, fold_id=1)


def test_loader_rejects_parent_with_different_biological_expression(tmp_path):
    collection = _piecewise_collection()
    names = tuple(collection.processes)
    artifact = tmp_path / "artifact"
    _artifact_from_collection(artifact, collection, names[:1], names[1:])

    tampered = load_process_collection(artifact / "training-parents.json")
    process = tuple(tampered.processes.values())[1]
    derivative = next(iter(process.reaction_ode.derivatives))
    expression = process.reaction_ode.derivatives[derivative]
    process.reaction_ode.derivatives[derivative] = f"({expression}) + 1.0"
    _rewrite_parent_collection(artifact, tampered)

    with pytest.raises(ValueError, match="reaction_ode.derivatives differs"):
        load_runtime_artifact(artifact, fold_id=0)


def test_loader_rejects_parent_collection_with_different_rhs_axes(tmp_path):
    """A parent collection whose equations moved must not silently reshape the RHS."""
    collection = _piecewise_collection()
    names = tuple(collection.processes)
    artifact = tmp_path / "artifact"
    _artifact_from_collection(artifact, collection, names[:1], names[1:])

    tampered = load_process_collection(artifact / "training-parents.json")
    for process in tampered.processes.values():
        process.reaction_ode.algebraic["extra"] = "biomass"
        process.reaction_ode.derivatives["biomass"] = "q_biomass * extra"
    _rewrite_parent_collection(artifact, tampered)

    with pytest.raises(ValueError, match="reconstructed RhsOde axes differ"):
        load_runtime_artifact(artifact, fold_id=0)
