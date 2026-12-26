from __future__ import annotations

import dataclasses
import gc
import json
import logging
import re
import warnings
import weakref
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
import pytest

import hybrax.train.harness as harness_module
from hybrax.format.crop import crop_process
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
from hybrax.format.mechanistic import build_rhs_ode
from hybrax.train.checkpointing import CheckpointWriter
from hybrax.train.controls_store import ControlsStore
from hybrax.train.defaults import DefaultLossModule, default_build_reaction_module
from hybrax.train.harness import (
    TrainHarnessConfig,
    _build_batch_index_stream,
    _build_optimizer,
    _build_reaction_module,
    _build_template_wrapper,
    _ensure_process_names,
    _resolve_estimated_scales,
    _target_state_indices,
    _validate_batching_config,
    compute_dense_exports,
    prepare_training_from_runtime_artifact,
    train_collection,
    train_from_collection,
)
from hybrax.train.model_api import (
    AffineScaler,
    EstimatedScales,
    LinearScaler,
    LossOutputs,
    RateModule,
    ReactionOutputs,
    UserLossModule,
    frozen_field,
    partition_trainable,
    supports_mid_run_latent,
    trainable_field,
)
from hybrax.train.physical_solve import solve_physical_states
from hybrax.train.runtime_artifact import RuntimeArtifact, RuntimeArtifactFold
from hybrax.train.runtime_context import (
    ProducerCollectionData,
    RuntimeDataContext,
    select_parent_collection,
)
from hybrax.train.serialization import load_opt_state, load_trained_wrapper
from hybrax.train.trainer import build_batched_loss_fn
from hybrax.train.training_data import (
    TrainingDataStore,
    replace_rhs_ode_process_matrices,
)


def _runtime_artifact(store, collection, parent_names) -> RuntimeArtifact:
    """A loaded artifact standing in for one produced by `write_runtime_artifact`.

    Provenance comes from the store, as the real loader builds it.
    """
    return RuntimeArtifact(
        "sha256:" + "0" * 64,
        store,
        EstimatedScales(**_DEFAULT_LINEAR_SCALES),
        RuntimeArtifactFold(0, ("holdout",), tuple(store.process_order), "fold-0"),
        select_parent_collection(collection, parent_names),
        store.augmentation_parents,
    )


def _collection_with_augmented_third() -> BioProcessCollection:
    """Three processes where ``p3`` is an augmented child of ``p1``."""
    collection = _make_multi_process_collection(3)
    child = collection.processes.pop("p3")
    collection.processes["p3"] = AugmentedBioProcess(**vars(child), parent_process="p1")
    return collection


def _biomass_loss() -> DefaultLossModule:
    return DefaultLossModule(target_names=["biomass"])


_DEFAULT_LINEAR_SCALES: dict[str, jnp.ndarray] = {
    # Defaults sized for ``_make_collection`` (single biomass species, one sample
    # event, no feeds). Tests with different layouts pass explicit kwargs to
    # override these.
    "SCALE_modeled_RMCs": jnp.ones(1),
    "SCALE_V_in_cumulative": jnp.asarray(1.0),
    "SCALE_modeled_PVs": jnp.ones(0),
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


class _StatefulHarnessModule(RateModule):
    def __init__(self, **scale_kwargs):
        merged = {
            **_DEFAULT_LINEAR_SCALES,
            "SCALE_latent": jnp.ones(1),
            **scale_kwargs,
        }
        super().__init__(**merged)

    def __call__(self, t, inputs):
        del t
        return ReactionOutputs(
            SCL_modeled_ReactionOde_rates=jnp.zeros(1),
            SCL_modeled_Inflows_rates=jnp.zeros(0),
            SCL_modeled_Outflows_rates=jnp.zeros(0),
            SCL_latent_derivative=jnp.zeros_like(inputs.SCL_latent),
        )


class _LinearReactionModule(RateModule):
    model: eqx.nn.Linear = trainable_field()
    non_model_bias: jax.Array = frozen_field()

    def __init__(self, **scale_kwargs):
        merged = {**_DEFAULT_LINEAR_SCALES, **scale_kwargs}
        super().__init__(**merged)
        self.model = eqx.nn.Linear(1, 1, key=jax.random.key(42))
        self.non_model_bias = jnp.asarray([0.05])

    def __call__(self, t, inputs):
        del t
        SCL_modeled_RMCs = inputs.SCL_modeled_RMCs
        rate = self.model(SCL_modeled_RMCs)[0] + self.non_model_bias[0]
        return ReactionOutputs(
            SCL_modeled_ReactionOde_rates=jnp.asarray(
                [rate], dtype=SCL_modeled_RMCs.dtype
            ),
            SCL_modeled_Inflows_rates=jnp.zeros((0,), dtype=SCL_modeled_RMCs.dtype),
            SCL_modeled_Outflows_rates=jnp.zeros(0),
        )


def _harness_unit_scale_kwargs(collection, process_name: str) -> dict[str, jnp.ndarray]:
    """Build unit SCALE_* kwargs sized to a process / its controls."""
    rhs_ode = build_rhs_ode(collection.processes[process_name])
    controls = ControlsStore.from_collection(collection).get_controls(process_name)
    n_RMCs = len(rhs_ode.name_modeled_RMCs)
    n_Inflows = len(rhs_ode.name_modeled_Inflows)
    n_Outflows = len(rhs_ode.name_modeled_Outflows)
    n_rates = len(rhs_ode.name_modeled_rates)
    n_Inflow = len(controls.name_controlled_Inflows)
    n_Outflow = len(controls.name_controlled_Outflows)
    n_PV = len(controls.name_controlled_PVs)
    return {
        "SCALE_modeled_RMCs": jnp.ones(n_RMCs),
        "SCALE_V_in_cumulative": jnp.asarray(1.0),
        "SCALE_modeled_Inflows_cumulative": jnp.ones(n_Inflows),
        "SCALE_modeled_Outflows_cumulative": jnp.ones(n_Outflows),
        "SCALE_controlled_Inflows_cumulative": jnp.ones(n_Inflow),
        "SCALE_controlled_Inflows_rates": jnp.ones(n_Inflow),
        "SCALE_controlled_Outflows_cumulative": jnp.ones(n_Outflow),
        "SCALE_controlled_Outflows_rates": jnp.ones(n_Outflow),
        "SCALE_controlled_Inflows_Cin": jnp.ones((n_Inflow, n_RMCs)),
        "SCALE_controlled_PVs": jnp.ones(n_PV),
        "SCALE_modeled_Inflows_Cin": jnp.ones((n_Inflows, n_RMCs)),
        "SCALE_modeled_ReactionOde_rates": jnp.ones(n_rates),
        "SCALE_modeled_Inflows_rates": jnp.ones(n_Inflows),
        "SCALE_modeled_Outflows_rates": jnp.ones(n_Outflows),
    }


class _StatefulCustomModule:
    @staticmethod
    def build_reaction_module(
        *,
        target_names,
        process_names,
        config,
        seed,
        training_parent_collection,
        **scale_kwargs,
    ):
        del target_names, process_names, config, seed, training_parent_collection
        return _StatefulHarnessModule(**scale_kwargs)


def test_build_reaction_module_rejects_stateful_without_opt_in():
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )

    with pytest.raises(ValueError, match="allow_stateful_models"):
        _build_reaction_module(
            config=TrainHarnessConfig(),
            custom_module=_StatefulCustomModule,
            custom_config={},
            store=store,
            scales=EstimatedScales(**_DEFAULT_LINEAR_SCALES),
            training_parent_collection=collection,
        )


def test_build_reaction_module_accepts_stateful_with_opt_in():
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )

    module = _build_reaction_module(
        config=TrainHarnessConfig(allow_stateful_models=True),
        custom_module=_StatefulCustomModule,
        custom_config={},
        store=store,
        scales=EstimatedScales(**_DEFAULT_LINEAR_SCALES),
        training_parent_collection=collection,
    )

    assert module.n_latent == 1


def test_train_collection_rejects_direct_stateful_without_opt_in():
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )

    with pytest.raises(ValueError, match="allow_stateful_models"):
        train_collection(
            store,
            reaction_module=_StatefulHarnessModule(),
            loss_module=_biomass_loss(),
            config=TrainHarnessConfig(epochs=1),
        )


def _collection_with_child(start: float) -> BioProcessCollection:
    """`_make_collection` plus a child of `p1` cut to `[start, 2]`."""
    collection = _make_collection()
    child = crop_process(collection.processes["p1"], start, 2.0)
    collection.processes["p1__aug_000"] = AugmentedBioProcess(
        **vars(child), parent_process="p1"
    )
    return collection


@pytest.mark.parametrize(
    ("start", "custom_module", "rejected"),
    [
        (1.0, _StatefulCustomModule, True),
        (0.0, _StatefulCustomModule, False),
        (1.0, None, False),
    ],
)
def test_stateful_training_rejects_mid_run_children(start, custom_module, rejected):
    collection = _collection_with_child(start)
    config = TrainHarnessConfig(allow_stateful_models=True)

    if rejected:
        with pytest.raises(ValueError, match=r"start after their parent.*aug_000"):
            harness_module.prepare_training(
                collection, config=config, custom_module=custom_module
            )
    else:
        harness_module.prepare_training(
            collection, config=config, custom_module=custom_module
        )


class _MidRunStatefulModule(_StatefulHarnessModule):
    """Stateful module whose initializer reconstructs the latent start state."""

    @supports_mid_run_latent
    def initial_latent(self, t0, inputs):
        del inputs
        return jnp.atleast_1d(jnp.asarray(t0, dtype=jnp.float64))


class _InheritedMidRunModule(_MidRunStatefulModule):
    """Inherits the marked initializer unchanged, so it keeps the support."""


class _UnmarkedOverrideModule(_MidRunStatefulModule):
    """Overrides the marked initializer without the marker, so it loses it."""

    def initial_latent(self, t0, inputs):
        del t0, inputs
        return jnp.zeros(1)


def _biomass_store(collection: BioProcessCollection) -> TrainingDataStore:
    return TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )


@pytest.mark.parametrize(
    ("module_cls", "rejected"),
    [
        (_StatefulHarnessModule, True),
        (_MidRunStatefulModule, False),
        (_InheritedMidRunModule, False),
        (_UnmarkedOverrideModule, True),
    ],
    ids=["default-zeros", "marked", "inherits-marked", "unmarked-override"],
)
def test_mid_run_support_follows_the_resolved_initializer(module_cls, rejected):
    store = _biomass_store(_collection_with_child(1.0))
    config = TrainHarnessConfig(epochs=1, batch_size=1, allow_stateful_models=True)

    if rejected:
        with pytest.raises(ValueError, match=r"supports_mid_run_latent.*aug_000"):
            train_collection(
                store,
                reaction_module=module_cls(),
                loss_module=_biomass_loss(),
                config=config,
            )
    else:
        result = train_collection(
            store,
            reaction_module=module_cls(),
            loss_module=_biomass_loss(),
            config=config,
        )
        assert len(result.mean_loss_by_step) == 3


@pytest.mark.parametrize(
    ("child_start", "selected", "holdout", "rejected"),
    [
        (1.0, ("p1", "p2", "p1__aug_000"), None, True),
        (1.0, ("p1", "p2"), None, False),
        (0.0, ("p1", "p2", "p1__aug_000"), None, False),
        # Timestamp roundoff is not a window: same tolerance as augmentation's.
        (1e-12, ("p1", "p2", "p1__aug_000"), None, False),
        (1.0, ("p2",), ("p1__aug_000",), True),
    ],
    ids=[
        "selected-child",
        "unselected-child",
        "same-start-child",
        "roundoff-start-child",
        "holdout-child",
    ],
)
def test_train_collection_guards_every_solved_mid_run_child(
    child_start, selected, holdout, rejected
):
    store = _biomass_store(_collection_with_child(child_start))
    config = TrainHarnessConfig(
        epochs=1,
        batch_size=1,
        process_names=selected,
        holdout_processes=holdout,
        allow_stateful_models=True,
    )

    def run():
        return train_collection(
            store,
            reaction_module=_StatefulHarnessModule(),
            loss_module=_biomass_loss(),
            config=config,
        )

    if rejected:
        with pytest.raises(ValueError, match=r"supports_mid_run_latent.*aug_000"):
            run()
    else:
        run()


def test_compute_dense_exports_rejects_unmarked_stateful_mid_run_children():
    """The guard sits where the batched solves are, so a direct call is covered."""
    store = _biomass_store(_collection_with_child(1.0))
    wrapper = _build_template_wrapper(
        store,
        reaction_module=_StatefulHarnessModule(),
        selected_processes=("p1",),
        loss_module=_biomass_loss(),
    )

    with pytest.raises(ValueError, match=r"evaluate augmented children.*aug_000"):
        compute_dense_exports(
            wrapper,
            store,
            ("p1__aug_000",),
            solver_max_steps=1000,
            solver_rtol=1e-5,
            solver_atol=1e-7,
            solver_use_jump_ts=False,
        )


def test_mid_run_guard_names_a_child_whose_parent_is_absent():
    """Without the parent there is no start to compare against; say so."""
    collection = _collection_with_child(1.0)
    del collection.processes["p1"]
    store = _biomass_store(collection)

    with pytest.raises(ValueError, match=r"p1__aug_000.*parent 'p1'"):
        harness_module._reject_stateful_mid_run_children(
            _StatefulHarnessModule(),
            store,
            ("p1__aug_000",),
            action="evaluate",
        )


def test_prepare_training_rejects_a_mid_run_holdout_child():
    """Setup fails before the optimizer, so a dry run cannot report a trainable
    config that train_collection would reject."""
    collection = _collection_with_child(1.0)

    with pytest.raises(ValueError, match=r"supports_mid_run_latent.*aug_000"):
        harness_module.prepare_training(
            collection,
            config=TrainHarnessConfig(
                target_variable_order=("biomass",),
                target_source="reactor_components",
                holdout_processes=("p1__aug_000",),
                allow_stateful_models=True,
            ),
            custom_module=_StatefulCustomModule,
        )


def test_forward_evaluation_rejects_a_mid_run_child_before_any_solve(monkeypatch):
    """A mixed scope fails on the whole selection, not after the exports."""
    store = _biomass_store(_collection_with_child(1.0))
    wrapper = _build_template_wrapper(
        store,
        reaction_module=_StatefulHarnessModule(),
        selected_processes=("p1",),
        loss_module=_biomass_loss(),
    )
    monkeypatch.setattr(
        harness_module,
        "_BATCHED_LOSS_FN_JIT",
        lambda *_args, **_kwargs: pytest.fail("solved before rejecting the child"),
    )

    with pytest.raises(ValueError, match=r"evaluate augmented children.*aug_000"):
        harness_module.evaluate_trained_wrapper(
            wrapper,
            store,
            config=harness_module.ForwardConfig(process_names=("p1", "p1__aug_000")),
            target_names=("biomass",),
            # The child is loss-only: only the parent would be exported.
            prediction_process_names=("p1",),
        )


@pytest.mark.parametrize("predicted", [True, False], ids=["exported", "loss-only"])
def test_forward_evaluation_rejects_unmarked_stateful_mid_run_children(predicted):
    store = _biomass_store(_collection_with_child(1.0))
    wrapper = _build_template_wrapper(
        store,
        reaction_module=_StatefulHarnessModule(),
        selected_processes=("p1",),
        loss_module=_biomass_loss(),
    )

    with pytest.raises(ValueError, match=r"evaluate augmented children.*aug_000"):
        harness_module.evaluate_trained_wrapper(
            wrapper,
            store,
            config=harness_module.ForwardConfig(process_names=("p1", "p1__aug_000")),
            target_names=("biomass",),
            prediction_process_names=None if predicted else (),
        )


def test_stateful_training_allows_full_run_child_with_one_ulp_parent_meas_start():
    """Full-run children with identical time_axis.start pass even if the parent's
    first measurement timestamp sits 1 ULP below time_axis.start."""
    collection = _make_collection()
    axis_start = 0.1 + 0.2
    for pname in ("p1", "p2"):
        proc = collection.processes[pname]
        proc.time_axis.start = axis_start
        proc.reactor_medium.components["biomass"].concentration = TimeSeries(
            times=[0.3, 1.0, 2.0], values=[1.0, 1.2, 1.5]
        )
    child = deepcopy(collection.processes["p1"])
    child.reactor_medium.components["biomass"].concentration = TimeSeries(
        times=[axis_start, 1.0, 2.0], values=[1.0, 1.2, 1.5]
    )
    collection.processes["p1__aug_000"] = AugmentedBioProcess(
        **vars(child), parent_process="p1"
    )

    harness_module.prepare_training(
        collection,
        config=TrainHarnessConfig(allow_stateful_models=True),
        custom_module=_StatefulCustomModule,
    )


def test_prepare_training_rejects_augmented_child_without_post_start_targets():
    collection = _collection_with_child(1.0)
    child = collection.processes["p1__aug_000"]
    biomass = child.reactor_medium.components["biomass"].concentration
    child.reactor_medium.components["biomass"].concentration = TimeSeries(
        times=biomass.times[:1], values=biomass.values[:1]
    )

    with pytest.raises(ValueError, match=r"single measurement row.*p1__aug_000"):
        harness_module.prepare_training(
            collection,
            config=TrainHarnessConfig(
                target_variable_order=("biomass",),
                target_source="reactor_components",
            ),
        )


def test_dense_exports_succeed_with_asynchronous_measurement_window_targets():
    """Output-window sizing uses resolved target grids, not all offline states."""
    collection = _make_collection()
    parent = collection.processes["p1"]
    # Add a second reactor component measured on a denser grid ([0, 1, 2])
    # while biomass has a sample event at t=1 and no row at t=2 on a [0, 2] crop.
    parent.reactor_medium.components["biomass"].concentration = TimeSeries(
        times=[0.0, 1.0, 2.0], values=[1.0, 1.2, 1.5]
    )
    parent.reactor_medium.components["product"] = ReactorMediumComponent(
        name="product",
        unit="g/L",
        concentration=TimeSeries(times=[0.0, 0.5, 1.0, 1.5, 2.0], values=[0.0] * 5),
    )
    parent.volume.volume_changes["sample_1"] = Outflow(
        name="sample_1",
        unit="L",
        is_controlled=True,
        is_continuous=False,
        values=TimeSeries(times=[1.0, 1.5], values=[-0.01, -0.01]),
    )
    # Build a child cropped to [0, 2] whose biomass ends at 1.0 while product
    # reaches 2.0 (simulating an asynchronous measurement window).
    child = crop_process(parent, 0.0, 2.0)
    child.reactor_medium.components["biomass"].concentration = TimeSeries(
        times=[0.0, 1.0], values=[1.0, 1.2]
    )
    collection.processes["p1__aug_000"] = AugmentedBioProcess(
        **vars(child), parent_process="p1"
    )
    # Keep p2 consistent in components.
    collection.processes["p2"].reactor_medium.components["product"] = (
        ReactorMediumComponent(
            name="product",
            unit="g/L",
            concentration=TimeSeries(times=[0.0, 1.0, 2.0], values=[0.0] * 3),
        )
    )
    prepared = harness_module.prepare_training(
        collection,
        config=TrainHarnessConfig(
            target_variable_order=("biomass",),
            target_source="reactor_components",
            epochs=1,
        ),
    )
    assert prepared.store.controls_store.max_event_gap_fraction == pytest.approx(1.0)
    wrapper = harness_module._build_template_wrapper(
        prepared.store,
        reaction_module=prepared.reaction_module,
        selected_processes=("p1__aug_000",),
        loss_module=prepared.loss_module,
    )
    _, _, exports = compute_dense_exports(
        wrapper,
        prepared.store,
        ("p1__aug_000",),
        solver_max_steps=10_000,
        solver_rtol=1e-5,
        solver_atol=1e-7,
        solver_use_jump_ts=False,
        prediction_grid_n=200,
    )
    assert bool(np.all(exports["p1__aug_000"].prediction_valid))


def test_train_collection_rejects_complex_trainable_parameters():
    store = TrainingDataStore.from_collection(
        _make_collection(),
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    module = _LinearReactionModule()
    module = eqx.tree_at(
        lambda m: m.model.weight, module, module.model.weight.astype(jnp.complex128)
    )

    with pytest.raises(TypeError, match=r"complex: .*model\.weight"):
        train_collection(
            store,
            reaction_module=module,
            loss_module=_biomass_loss(),
            config=TrainHarnessConfig(epochs=1),
        )


def test_train_collection_accepts_direct_stateful_with_opt_in():
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )

    result = train_collection(
        store,
        reaction_module=_StatefulHarnessModule(),
        loss_module=_biomass_loss(),
        config=TrainHarnessConfig(
            process_names=("p1",),
            epochs=1,
            batch_size=1,
            allow_stateful_models=True,
        ),
    )

    assert len(result.mean_loss_by_step) == 1


def _make_collection() -> BioProcessCollection:
    p1 = BioProcess(
        metadata=BioProcessMetadata(name="p1", process_type="fed_batch"),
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
                        values=jnp.asarray([1.0, 0.8, 0.64]),
                    ),
                ),
            },
        ),
        process_variables={},
    )
    p2 = BioProcess(
        metadata=BioProcessMetadata(name="p2", process_type="fed_batch"),
        time_axis=TimeAxis(unit="h", start=0.0, end=2.0, time_reference="start"),
        volume=Volume(
            initial_volume=1.1,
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
                        values=jnp.asarray([0.9, 0.72, 0.58]),
                    ),
                ),
            },
        ),
        process_variables={},
    )
    return BioProcessCollection(processes={"p1": p1, "p2": p2}, metadata={})


def _make_multi_process_collection(n: int) -> BioProcessCollection:
    """``n`` processes sharing ``_make_collection``'s layout (single biomass
    species, one sample event, no feeds/PVs) but with distinct biomass curves.
    """
    processes = {}
    for i in range(1, n + 1):
        name = f"p{i}"
        base = 1.0 + 0.05 * i
        processes[name] = BioProcess(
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
                            values=jnp.asarray([base, base * 0.8, base * 0.64]),
                        ),
                    ),
                },
            ),
            process_variables={},
        )
    return BioProcessCollection(processes=processes, metadata={})


def _make_feed_mismatch_collection() -> BioProcessCollection:
    """Two processes with different Inflow and Outflow matrices."""

    def _make_process(
        name: str,
        feed_biomass_concentration: float,
        biomass_retention: float,
    ) -> BioProcess:
        feed_medium = FeedMedium(
            name="feed",
            density=1.0,
            density_unit="kg/L",
            components={
                "biomass": FeedMediumComponent(
                    name="biomass",
                    unit="g/L",
                    concentration=StaticVariable(feed_biomass_concentration),
                )
            },
        )
        return BioProcess(
            metadata=BioProcessMetadata(name=name, process_type="fed_batch"),
            time_axis=TimeAxis(
                unit="h",
                start=0.0,
                end=2.0,
                time_reference="start",
            ),
            volume=Volume(
                initial_volume=1.0,
                unit="L",
                volume_changes={
                    "feed_A": Inflow(
                        name="feed_A",
                        unit="L",
                        is_controlled=True,
                        is_continuous=True,
                        values=TimeSeries(
                            times=jnp.asarray([0.0, 2.0]),
                            values=jnp.asarray([0.0, 0.4]),
                        ),
                        feed_medium=feed_medium,
                    ),
                    "bleed": Outflow(
                        name="bleed",
                        unit="L",
                        is_controlled=True,
                        is_continuous=True,
                        values=TimeSeries(
                            times=jnp.asarray([0.0, 2.0]),
                            values=jnp.asarray([0.0, -0.2]),
                        ),
                        retention={"biomass": biomass_retention},
                    ),
                    "sample_1": Outflow(
                        name="sample_1",
                        unit="L",
                        is_controlled=False,
                        is_continuous=False,
                        values=TimeSeries(
                            times=jnp.asarray([1.0]),
                            values=jnp.asarray([-0.1]),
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
                        name="biomass",
                        unit="g/L",
                        concentration=TimeSeries(
                            times=jnp.asarray([0.0, 2.0]),
                            values=jnp.asarray([1.0, 1.0]),
                        ),
                    ),
                },
            ),
            process_variables={},
        )

    return BioProcessCollection(
        processes={
            "p1": _make_process("p1", 0.0, 0.25),
            "p2": _make_process("p2", 1.0, 0.75),
        },
        metadata={},
    )


def _make_combined_target_collection() -> BioProcessCollection:
    process = BioProcess(
        metadata=BioProcessMetadata(name="p1", process_type="batch"),
        time_axis=TimeAxis(unit="h", start=0.0, end=2.0, time_reference="start"),
        volume=Volume(initial_volume=1.0, unit="L", volume_changes={}),
        reactor_medium=ReactorMedium(
            name="rm",
            density=1.0,
            density_unit="kg/L",
            components={
                "biomass": ReactorMediumComponent(
                    name="biomass",
                    unit="g/L",
                    concentration=TimeSeries(
                        times=jnp.asarray([0.0, 2.0]),
                        values=jnp.asarray([1.0, 1.0]),
                    ),
                ),
            },
        ),
        process_variables={
            "ratio": ProcessVariable(
                name="ratio",
                unit="-",
                is_controlled=False,
                values=TimeSeries(
                    times=jnp.asarray([0.0, 2.0]),
                    values=jnp.asarray([0.0, 1.0]),
                ),
            ),
        },
    )
    return BioProcessCollection(processes={"p1": process}, metadata={})


def test_target_state_indices_map_pv_only_targets_to_pv_state_column():
    collection = _make_combined_target_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_source="process_variables",
    )
    rhs_ode = build_rhs_ode(collection.processes["p1"])

    indices = _target_state_indices(store, rhs_ode)

    assert jnp.array_equal(indices, jnp.asarray([1], dtype=jnp.int32))


def test_default_reaction_module_scales_rmc_axis_not_combined_targets():
    collection = _make_combined_target_collection()

    module = default_build_reaction_module(
        target_names=["biomass", "ratio"],
        process_names=["p1"],
        config=TrainHarnessConfig(),
        seed=0,
        training_parent_collection=collection,
    )

    assert module.SCALE_modeled_RMCs.shape == (1,)
    assert module.SCALE_modeled_PVs.shape == (1,)


def test_train_collection_process_variable_target_uses_full_initial_state():
    collection = _make_combined_target_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_source="process_variables",
    )
    module = default_build_reaction_module(
        target_names=list(store.name_measured),
        process_names=list(store.process_order),
        config=TrainHarnessConfig(),
        seed=0,
        training_parent_collection=collection,
    )

    result = train_collection(
        store,
        reaction_module=module,
        loss_module=DefaultLossModule(target_names=["ratio"]),
        config=TrainHarnessConfig(process_names=("p1",), epochs=1, batch_size=1),
    )

    assert len(result.mean_loss_by_step) == 1


def test_train_collection_single_process_loss_decreases():
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    result = train_collection(
        store,
        reaction_module=_LinearReactionModule(),
        loss_module=_biomass_loss(),
        config=TrainHarnessConfig(
            process_names=("p1",),
            epochs=8,
            batch_size=1,
            optimizer_name="adam",
            learning_rate=5e-2,
        ),
    )

    assert len(result.mean_loss_by_step) == 8
    assert result.mean_loss_by_step[-1] < result.mean_loss_by_step[0]
    assert result.compile_warmup_seconds > 0.0
    assert len(result.step_time_seconds) == 8
    assert all(dt > 0.0 for dt in result.step_time_seconds)
    assert len(result.batch_process_names_by_step) == 8
    assert all(names == ("p1",) for names in result.batch_process_names_by_step)


def test_train_collection_runs_with_nonzero_affine_state_offset():
    # End-to-end training arm for OP12. Offset=1 centers the initial biomass at
    # SCL=0; the solver, targets, loss, optimizer and trained wrapper all carry
    # the affine scaler through a real update loop.
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    scaler = AffineScaler(
        jnp.asarray([1.0]),
        jnp.asarray([1.0]),
    )
    assert jnp.array_equal(jnp.asarray([1.0]) / scaler, jnp.asarray([0.0]))
    result = train_collection(
        store,
        reaction_module=_LinearReactionModule(SCALE_modeled_RMCs=scaler),
        loss_module=_biomass_loss(),
        config=TrainHarnessConfig(
            process_names=("p1",),
            epochs=3,
            batch_size=1,
            optimizer_name="adam",
            learning_rate=5e-2,
        ),
    )
    trained_scaler = result.trained_wrapper.reaction_module.SCALE_modeled_RMCs
    assert isinstance(trained_scaler, AffineScaler)
    assert jnp.array_equal(trained_scaler.offset, jnp.asarray([1.0]))
    assert result.updates_completed == 3
    assert np.all(np.isfinite(result.mean_loss_by_step))


def test_train_collection_multi_process_tracks_per_process_histories():
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    result = train_collection(
        store,
        reaction_module=_LinearReactionModule(),
        loss_module=_biomass_loss(),
        config=TrainHarnessConfig(
            process_names=("p1", "p2"),
            epochs=5,
            optimizer_name="sgd",
            learning_rate=2e-2,
        ),
    )

    assert len(result.mean_loss_by_step) == 5
    assert all(jnp.isfinite(jnp.asarray(result.mean_loss_by_step)))
    assert len(result.batch_process_names_by_step) == 5
    assert result.compile_warmup_seconds > 0.0
    assert len(result.step_time_seconds) == 5
    assert all(
        set(names) == {"p1", "p2"} for names in result.batch_process_names_by_step
    )


def test_store_rejects_different_biological_equations():
    collection = _make_collection()
    collection.processes["p2"].reaction_ode.derivatives["biomass"] = (
        "2 * q_biomass * biomass"
    )
    collection.processes["p2"].__post_init__()

    with pytest.raises(ValueError, match="reaction_ode.derivatives differs"):
        TrainingDataStore.from_collection(
            collection,
            target_variable_order=["biomass"],
            target_source="reactor_components",
        )


def test_store_retains_batched_cin_without_retaining_collection():
    collection = _make_feed_mismatch_collection()
    expected = jnp.stack(
        [
            build_rhs_ode(collection.processes[name]).Cin_controlled_Inflows
            for name in ("p1", "p2")
        ]
    )
    collection_ref = weakref.ref(collection)

    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    del collection
    gc.collect()

    assert collection_ref() is None
    assert store.rhs_ode.name_modeled_RMCs == ("biomass",)
    assert jnp.array_equal(store.Cin_controlled_Inflows, expected)


def test_subset_wrapper_uses_selected_process_cin_and_controls():
    collection = _make_feed_mismatch_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )

    result = train_collection(
        store,
        reaction_module=_LinearReactionModule(
            **_harness_unit_scale_kwargs(collection, "p1")
        ),
        loss_module=_biomass_loss(),
        config=TrainHarnessConfig(
            process_names=("p2",),
            epochs=1,
            batch_size=1,
        ),
    )

    assert result.trained_wrapper.controls.process_name == "p2"
    assert jnp.array_equal(
        result.trained_wrapper.rhs_ode.Cin_controlled_Inflows,
        store.Cin_controlled_Inflows[1],
    )
    assert jnp.array_equal(
        result.trained_wrapper.rhs_ode.Cin_modeled_Inflows,
        store.Cin_modeled_Inflows[1],
    )


def test_train_collection_cycles_batches_across_multiple_batches_per_epoch():
    """5 selected processes with batch_size=2 gives batches_per_epoch=2 (one
    process dropped per epoch as the incomplete tail), exercising per-epoch
    batch cycling that batches_per_epoch == 1 fixtures never touch.
    """
    n_selected = 5
    batch_size = 2
    epochs = 3
    batches_per_epoch = n_selected // batch_size  # 2
    total_updates = epochs * batches_per_epoch  # 6

    collection = _make_multi_process_collection(n_selected)
    process_names = tuple(f"p{i}" for i in range(1, n_selected + 1))
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    result = train_collection(
        store,
        reaction_module=_LinearReactionModule(),
        loss_module=_biomass_loss(),
        config=TrainHarnessConfig(
            process_names=process_names,
            epochs=epochs,
            batch_size=batch_size,
            shuffle_batches=False,
            optimizer_name="adam",
            learning_rate=5e-2,
        ),
    )

    assert total_updates == epochs * batches_per_epoch
    assert result.updates_completed == total_updates
    assert len(result.mean_loss_by_step) == total_updates
    assert len(result.batch_process_names_by_step) == total_updates

    # Every batch is full (batch_size processes); the dropped tail process
    # never appears in any batch.
    used_names = {
        name for batch in result.batch_process_names_by_step for name in batch
    }
    assert all(len(batch) == batch_size for batch in result.batch_process_names_by_step)
    assert used_names == set(process_names[: batches_per_epoch * batch_size])
    assert process_names[-1] not in used_names

    # With shuffling disabled, batch_in_epoch cycles 1..batches_per_epoch and
    # the exact same batch grouping repeats identically every epoch.
    per_epoch_batches = [
        result.batch_process_names_by_step[
            epoch * batches_per_epoch : (epoch + 1) * batches_per_epoch
        ]
        for epoch in range(epochs)
    ]
    assert all(batches == per_epoch_batches[0] for batches in per_epoch_batches)


def test_train_collection_with_different_flow_matrices_per_process():
    """Process-aligned composition and retention rows train without error."""
    collection = _make_feed_mismatch_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    assert jnp.array_equal(
        store.Cin_controlled_Inflows[:, 0, 0], jnp.asarray([0.0, 1.0])
    )
    assert jnp.array_equal(
        store.retention_controlled_Outflows[:, 0, 0],
        jnp.asarray([0.25, 0.75]),
    )
    selected = store.select_processes(
        ("p2",),
        BioProcessCollection(processes={"p2": collection.processes["p2"]}),
    )
    assert selected.rhs_ode.retention_controlled_Outflows[0, 0] == 0.75

    result = train_collection(
        store,
        reaction_module=_LinearReactionModule(
            **_harness_unit_scale_kwargs(collection, "p1")
        ),
        loss_module=_biomass_loss(),
        config=TrainHarnessConfig(
            process_names=("p1", "p2"),
            epochs=4,
            batch_size=2,
            optimizer_name="adam",
            learning_rate=2e-2,
        ),
    )

    assert len(result.mean_loss_by_step) == 4
    assert all(jnp.isfinite(jnp.asarray(result.mean_loss_by_step)))

    _, _, dense_exports = compute_dense_exports(
        result.trained_wrapper,
        store,
        ("p2", "p1"),
        solver_max_steps=10_000,
        solver_rtol=1e-5,
        solver_atol=1e-7,
        solver_use_jump_ts=False,
        prediction_grid_n=8,
    )
    for process_name in ("p2", "p1"):
        process_data = store.get_process(process_name)
        direct_states = np.asarray(
            _direct_measurement_states(result.trained_wrapper, process_data)
        )
        dense = dense_exports[process_name]
        for time_index, time in enumerate(np.asarray(process_data.active_t_measured)):
            dense_index = int(np.flatnonzero(np.isclose(dense.t, time))[0])
            assert dense.c_species[dense_index, 0] == pytest.approx(
                direct_states[time_index, 0], rel=1e-5, abs=1e-7
            )
            assert dense.v_real[dense_index] == pytest.approx(
                direct_states[time_index, 1], rel=1e-5, abs=1e-7
            )


def _direct_measurement_states(wrapper, process_data):
    """Solve one process directly: an oracle independent of the batched path.

    Substitutes the process's own controls and feed/retention matrices into the
    template wrapper, as the batched path does per row.
    """
    rhs_ode = replace_rhs_ode_process_matrices(
        wrapper.rhs_ode,
        process_data.Cin_controlled_Inflows,
        process_data.Cin_modeled_Inflows,
        process_data.retention_controlled_Outflows,
        process_data.retention_modeled_Outflows,
    )
    process_wrapper = eqx.tree_at(
        lambda w: (w.controls, w.rhs_ode), wrapper, (process_data.controls, rhs_ode)
    )
    states, _, _ = solve_physical_states(
        process_wrapper,
        t_eval=process_data.active_t_measured,
        n_measured=process_data.n_measured,
        RAW_y0=process_data.y0_measured,
        max_steps=100_000,
        rtol=1e-5,
        atol=1e-7,
        n_linspace=0,
    )
    return states


def test_train_collection_rejects_unknown_process_selection():
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    with pytest.raises(ValueError, match="unknown process names"):
        train_collection(
            store,
            reaction_module=_LinearReactionModule(),
            config=TrainHarnessConfig(process_names=("unknown",), epochs=2),
        )


def test_train_collection_rejects_nonpositive_solver_max_steps():
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    with pytest.raises(ValueError, match="solver_max_steps must be positive"):
        train_collection(
            store,
            reaction_module=_LinearReactionModule(),
            config=TrainHarnessConfig(
                process_names=("p1",),
                epochs=2,
                solver_max_steps=0,
            ),
        )


def test_train_collection_rejects_nonpositive_solver_tolerances():
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    with pytest.raises(ValueError, match="solver_rtol must be positive"):
        train_collection(
            store,
            reaction_module=_LinearReactionModule(),
            config=TrainHarnessConfig(
                process_names=("p1",),
                epochs=2,
                solver_rtol=0.0,
            ),
        )
    with pytest.raises(ValueError, match="solver_atol must be positive"):
        train_collection(
            store,
            reaction_module=_LinearReactionModule(),
            config=TrainHarnessConfig(
                process_names=("p1",),
                epochs=2,
                solver_atol=0.0,
            ),
        )


def test_train_collection_rejects_unsupported_optimizer_name():
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    with pytest.raises(ValueError, match="optimizer_name"):
        train_collection(
            store,
            reaction_module=_LinearReactionModule(),
            config=TrainHarnessConfig(
                process_names=("p1",),
                epochs=2,
                optimizer_name="rmsprop",
            ),
        )


def test_harness_process_name_validation_rejects_duplicates_and_empty():
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    with pytest.raises(ValueError, match="duplicate entries in process_names"):
        _ensure_process_names(store, ("p1", "p1"))
    with pytest.raises(ValueError, match="non-empty"):
        _ensure_process_names(store, ())


def test_build_optimizer_evaluates_schedule_with_int64_count():
    """Prevent Optax's int32 counter from reducing schedule arithmetic to float32.

    A no-decay schedule and scalar rate must produce bitwise-identical float64
    updates; equality fails if the schedule receives Optax's original int32 count.
    The wrapper in ``_build_optimizer`` prevents this (fixed in commit b8ddce1).
    """
    scalar = _build_optimizer("sgd", 0.01, grad_clip_norm=0)
    # decay_rate=1 makes the schedule mathematically identical to the scalar rate.
    schedule = _build_optimizer(
        "sgd",
        optax.exponential_decay(0.01, transition_steps=10, decay_rate=1.0),
        grad_clip_norm=0,
    )
    params = jnp.asarray(1.0, dtype=jnp.float64)
    gradient = jnp.asarray(1.0, dtype=jnp.float64)

    scalar_update, _ = scalar.update(gradient, scalar.init(params))
    schedule_update, _ = schedule.update(gradient, schedule.init(params))

    # Exact equality catches float32 rounding that is later widened to float64.
    assert jnp.array_equal(schedule_update, scalar_update)


def test_harness_phase1_batching_validation_checks_basics():
    cfg = TrainHarnessConfig(
        epochs=3,
        batch_size=None,
        optimizer_name="adam",
        learning_rate=1e-3,
    )
    assert _validate_batching_config(cfg, selected_process_count=2) == 2

    with pytest.raises(ValueError, match="epochs"):
        _validate_batching_config(
            TrainHarnessConfig(epochs=0),
            selected_process_count=2,
        )
    with pytest.raises(ValueError, match="learning_rate"):
        _validate_batching_config(
            TrainHarnessConfig(epochs=1, learning_rate=0.0),
            selected_process_count=2,
        )
    with pytest.raises(ValueError, match="cannot exceed"):
        _validate_batching_config(
            TrainHarnessConfig(epochs=1, batch_size=3),
            selected_process_count=2,
        )
    with pytest.raises(ValueError, match="optimizer_name"):
        _validate_batching_config(
            TrainHarnessConfig(epochs=1, learning_rate=1e-3, optimizer_name="rmsprop"),
            selected_process_count=2,
        )
    with pytest.raises(ValueError, match="effective batch_size"):
        _validate_batching_config(
            TrainHarnessConfig(epochs=1, batch_size=0),
            selected_process_count=2,
        )
    with pytest.raises(ValueError, match="effective batch_size"):
        _validate_batching_config(
            TrainHarnessConfig(epochs=1, batch_size=-1),
            selected_process_count=2,
        )


@pytest.mark.parametrize("width", [0, -1])
def test_harness_rejects_nonpositive_microbatch_size(width):
    with pytest.raises(ValueError, match="microbatch_size must be positive"):
        _validate_batching_config(
            TrainHarnessConfig(microbatch_size=width), selected_process_count=2
        )


def test_harness_batch_stream_preserves_order_and_drops_each_epoch_tail():
    stream = _build_batch_index_stream(
        selected_process_indices=jnp.asarray([5, 7, 9, 11, 13], dtype=jnp.int32),
        epochs=2,
        batch_size=2,
        shuffle_batches=False,
        seed=123,
    )
    assert tuple(stream.shape) == (4, 2)
    assert stream.tolist() == [[5, 7], [9, 11], [5, 7], [9, 11]]


def test_harness_batch_stream_shuffle_is_deterministic_and_seeded():
    kwargs = {
        "selected_process_indices": jnp.asarray([0, 1, 2], dtype=jnp.int32),
        "epochs": 4,
        "batch_size": 2,
        "shuffle_batches": True,
    }
    s1 = _build_batch_index_stream(seed=999, **kwargs)
    s2 = _build_batch_index_stream(seed=999, **kwargs)
    s3 = _build_batch_index_stream(seed=1000, **kwargs)
    assert s1.tolist() == s2.tolist()
    assert s1.tolist() != s3.tolist()
    for epoch in np.asarray(s1).reshape(4, -1):
        assert len(set(epoch.tolist())) == 2


def test_harness_batch_stream_pins_seeded_order():
    # Golden values: a change to the RNG or permutation scheme reorders training.
    stream = _build_batch_index_stream(
        selected_process_indices=np.asarray([2, 0, 1], dtype=np.int32),
        epochs=3,
        batch_size=2,
        shuffle_batches=True,
        seed=41,
    )
    assert isinstance(stream, np.ndarray)
    assert stream.dtype == np.int32
    assert stream.tolist() == [[2, 0], [2, 0], [2, 1]]


def _assert_same_trainables(a, b):
    leaves_a = jax.tree.leaves(partition_trainable(a)[0])
    leaves_b = jax.tree.leaves(partition_trainable(b)[0])
    for x, y in zip(leaves_a, leaves_b, strict=True):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("microbatch_size", [None, 2])
def test_holdout_and_checkpoints_use_the_updated_wrapper(
    tmp_path, monkeypatch, microbatch_size
):
    # The step returns only the trainable params, so the harness must rebuild the
    # full wrapper before each holdout evaluation and checkpoint write.
    store = TrainingDataStore.from_collection(
        _make_multi_process_collection(4),
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    evaluated = []
    original = harness_module._BATCHED_LOSS_FN_JIT

    def record(wrapper, *args, **kwargs):
        evaluated.append(wrapper)
        return original(wrapper, *args, **kwargs)

    monkeypatch.setattr(harness_module, "_BATCHED_LOSS_FN_JIT", record)
    module = _LinearReactionModule()
    result = train_collection(
        store,
        reaction_module=module,
        loss_module=_biomass_loss(),
        config=TrainHarnessConfig(
            process_names=("p3", "p1", "p2"),
            holdout_processes=("p4",),
            epochs=3,
            batch_size=3,
            microbatch_size=microbatch_size,
            learning_rate=0.05,
            checkpoint_dir=tmp_path,
            checkpoint_every=1,
            checkpoint_keep_best=1,
            checkpoint_select_by="holdout_loss",
        ),
    )
    trained = result.trained_wrapper
    assert not np.array_equal(trained.reaction_module.model.weight, module.model.weight)
    # Holdout at the final boundary and the latest checkpoint see the final params.
    _assert_same_trainables(trained, evaluated[-1])
    saved = load_trained_wrapper(tmp_path / "latest" / "params.eqx", template=trained)
    _assert_same_trainables(trained, saved)


def test_returned_wrapper_is_updated_without_checkpoints():
    store = TrainingDataStore.from_collection(
        _make_multi_process_collection(3),
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    module = _LinearReactionModule()
    result = train_collection(
        store,
        reaction_module=module,
        loss_module=_biomass_loss(),
        config=TrainHarnessConfig(epochs=2, batch_size=3, learning_rate=0.05),
    )
    weight = result.trained_wrapper.reaction_module.model.weight
    assert not np.array_equal(weight, module.model.weight)


def test_train_step_routes_batch_rows_cin_and_jump_times(monkeypatch):
    # Replace the loss with a per-sample fingerprint of the inputs the step hands
    # it, so each logged per-process loss reveals which rows were gathered.
    collection = _make_feed_mismatch_collection()
    collection.processes["p3"] = dataclasses.replace(
        deepcopy(collection.processes["p2"]),
        metadata=dataclasses.replace(collection.processes["p2"].metadata, name="p3"),
    )
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    # Distinct jump times per process (the fixture's are all identical).
    jump = jnp.broadcast_to(jnp.arange(1, 4)[:, None] / 10, (3, 2))
    store = eqx.tree_at(lambda s: s.controls_store.jump_ts, store, jump)
    store = eqx.tree_at(
        lambda s: s.controls_store.jump_ts_lengths,
        store,
        jnp.full((3,), 2, dtype=jnp.int32),
    )

    def fingerprint(wrapper, batch, cin, cinm, jump_rows, **kwargs):
        del cinm, kwargs
        values = (
            batch.y0_measured[:, 0]
            + jnp.sum(cin[batch.process_indices], axis=(1, 2))
            + jnp.sum(jump_rows, axis=1)
        )
        loss = jnp.mean(values) + 0 * wrapper.reaction_module.model.weight.sum()
        return loss, values[:, None], values, jnp.full(values.shape, jnp.inf)

    monkeypatch.setattr(harness_module, "_BATCHED_LOSS_FN", fingerprint)
    result = train_collection(
        store,
        reaction_module=_LinearReactionModule(
            **_harness_unit_scale_kwargs(collection, "p1")
        ),
        loss_module=_biomass_loss(),
        config=TrainHarnessConfig(
            process_names=("p3", "p1", "p2"),
            epochs=2,
            batch_size=1,
            shuffle_batches=False,
            solver_use_jump_ts=True,
        ),
    )
    expected = (
        np.asarray(store.y0_measured)[:, 0]
        + np.asarray(store.Cin_controlled_Inflows).sum(axis=(1, 2))
        + np.asarray(jump).sum(axis=1)
    )
    np.testing.assert_allclose(
        np.asarray(result.per_process_loss_by_step)[:, 0],
        expected[[2, 0, 1, 2, 0, 1]],
        rtol=0,
        atol=1e-14,
    )


def test_harness_config_has_no_drop_last_batch_field():
    assert "drop_last_batch" not in TrainHarnessConfig.__dataclass_fields__


def test_train_collection_passes_store_arrays_as_dynamic_inputs(monkeypatch):
    store = TrainingDataStore.from_collection(
        _make_collection(),
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    original_gather = TrainingDataStore._gather_batch_rows
    traced_gathers = []

    def gather(current_store, indices):
        if isinstance(indices, jax.core.Tracer):
            # Concrete arrays here become full-store constants in the train step.
            arrays = eqx.filter(current_store, eqx.is_array)
            captured_paths = [
                jax.tree_util.keystr(path)
                for path, value in jax.tree_util.tree_leaves_with_path(arrays)
                if not isinstance(value, jax.core.Tracer)
            ]
            assert not captured_paths, f"captured store arrays: {captured_paths}"
            traced_gathers.append(True)
        return original_gather(current_store, indices)

    monkeypatch.setattr(TrainingDataStore, "_gather_batch_rows", gather)
    # This test exercises the in-process step, where gathering is jitted.
    train_collection(
        store,
        reaction_module=_LinearReactionModule(),
        config=TrainHarnessConfig(epochs=2, batch_size=1),
    )
    assert traced_gathers


def test_train_collection_logs_sampled_losses_only_at_log_steps(caplog):
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    caplog.set_level(logging.INFO, logger="hybrax.train.harness")
    train_collection(
        store,
        reaction_module=_LinearReactionModule(),
        config=TrainHarnessConfig(
            process_names=("p1", "p2"),
            epochs=4,
            batch_size=2,
            optimizer_name="adam",
            learning_rate=2e-2,
        ),
    )

    # The tabular layout emits one row per update.
    # " HH:MM:SS | <step> | <loss> | <tgt> | <dt> ", surrounded by an
    # initial header (column-name row + separator row) that re-prints every
    # `header_every` steps. Filter to data rows by matching the leading
    # whitespace + clock pattern.
    row_re = re.compile(r"^\s\d{2}:\d{2}:\d{2}\s\|")
    step_rows = [
        record.message for record in caplog.records if row_re.match(record.message)
    ]
    assert len(step_rows) == 4
    sampled_logs = [
        record.message for record in caplog.records if "per-process:" in record.message
    ]
    assert sampled_logs == []


def test_host_evaluation_gather_matches_device_gather():
    store = TrainingDataStore.from_collection(
        _make_collection(),
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    # Padded jump-time rows (+inf tails) are passed on as they are.
    store = eqx.tree_at(
        lambda s: (s.controls_store.jump_ts, s.controls_store.jump_ts_lengths),
        store,
        (
            jnp.asarray([[0.25, 1.25, np.inf], [np.inf, np.inf, np.inf]]),
            jnp.asarray([2, 0], dtype=jnp.int32),
        ),
    )
    # Repeated rows, as in a padded final evaluation batch.
    indices = np.asarray([1, 0, 1], dtype=np.int32)
    batch, jump_ts_rows = harness_module._gather_evaluation_batch(
        harness_module._host_view(store), indices, solver_use_jump_ts=True
    )
    expected_batch = store.gather_batch(indices)
    for actual, expected in zip(
        jax.tree.leaves(batch), jax.tree.leaves(expected_batch), strict=True
    ):
        assert isinstance(actual, np.ndarray)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(jump_ts_rows, store.controls_store.jump_ts[indices])


def test_holdout_runs_once_at_periodic_final_collision(tmp_path, monkeypatch):
    assert harness_module._BATCHED_LOSS_FN_JIT is not harness_module._BATCHED_LOSS_FN
    jit_calls = []
    batched_loss_jit = harness_module._BATCHED_LOSS_FN_JIT

    def record_jit_call(*args, **kwargs):
        jit_calls.append(kwargs)
        return batched_loss_jit(*args, **kwargs)

    monkeypatch.setattr(harness_module, "_BATCHED_LOSS_FN_JIT", record_jit_call)
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    result = train_collection(
        store,
        reaction_module=_LinearReactionModule(),
        loss_module=_biomass_loss(),
        config=TrainHarnessConfig(
            process_names=("p1",),
            holdout_processes=("p2",),
            holdout_prediction_processes=("p2",),
            epochs=2,
            batch_size=1,
            checkpoint_dir=tmp_path / "checkpoints",
            checkpoint_every=2.0,
        ),
    )

    assert set(result.holdout_loss_by_step) == {2}
    holdout_steps = [
        kwargs["step"] for kwargs in jit_calls if kwargs["step"] is not None
    ]
    assert len(holdout_steps) == 1
    assert int(holdout_steps[0]) == 2
    assert [p.name for p in (tmp_path / "checkpoints").glob("step_*")] == ["step_00002"]
    state = json.loads(
        (tmp_path / "checkpoints" / "latest" / "train_state.json").read_text()
    )
    assert state["holdout_loss"] == pytest.approx(result.holdout_loss_by_step[2])
    holdout_predictions = pd.read_csv(
        tmp_path / "checkpoints" / "latest" / "holdout_predictions.csv"
    )
    assert holdout_predictions["process"].unique().tolist() == ["p2"]
    assert holdout_predictions["t"].tolist() == [0.0, 1.0, 2.0]
    assert np.isfinite(holdout_predictions["c_biomass"]).all()


def test_holdout_batches_weight_valid_samples_and_ignore_padding(tmp_path, monkeypatch):
    collection = _make_collection()
    for name in ("p3", "p4"):
        process = deepcopy(collection.processes["p2"])
        process.metadata.name = name
        collection.processes[name] = process
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    holdout_names = ("p2", "p3", "p4")

    def fake_batches(wrapper, received_store, process_names, **kwargs):
        del wrapper
        assert received_store is store
        assert process_names == holdout_names
        assert "prediction_grid_n" not in kwargs
        yield (
            process_names[:2],
            (
                jnp.asarray(0.0),
                jnp.asarray([[0.0], [0.0]]),
                jnp.asarray([0.0, 0.0]),
                jnp.zeros((2, 1)),
                None,
                None,
                jnp.zeros((2, 1)),
                None,
                jnp.ones((2, 1), dtype=bool),
                jnp.asarray([jnp.inf, jnp.inf]),
            ),
        )
        yield (
            process_names[2:],
            (
                jnp.asarray(514.5),
                jnp.asarray([[30.0], [999.0]]),
                jnp.asarray([30.0, 999.0]),
                jnp.zeros((2, 1)),
                None,
                None,
                jnp.zeros((2, 1)),
                None,
                jnp.ones((2, 1), dtype=bool),
                jnp.asarray([jnp.inf, jnp.inf]),
            ),
        )

    monkeypatch.setattr(harness_module, "_iter_batched_loss_outputs", fake_batches)
    exported_processes = []

    def fake_dense_exports(
        measurement_t,
        measurement_save_outputs,
        wrapper,
        process_names,
        *,
        prediction_valid,
    ):
        del measurement_save_outputs, wrapper
        exported_processes.extend(process_names)
        assert measurement_t.shape == (1, 1)
        assert prediction_valid.shape == (1, 1)
        return {}

    monkeypatch.setattr(
        harness_module,
        "dense_exports_from_save_outputs",
        fake_dense_exports,
    )
    result = train_collection(
        store,
        reaction_module=_LinearReactionModule(),
        loss_module=_biomass_loss(),
        config=TrainHarnessConfig(
            process_names=("p1",),
            holdout_processes=holdout_names,
            holdout_prediction_processes=("p2",),
            epochs=1,
            batch_size=1,
            checkpoint_dir=tmp_path / "checkpoints",
            checkpoint_every=1.0,
            metrics_csv=str(tmp_path / "metrics.csv"),
        ),
    )

    assert result.holdout_loss_by_step[1] == pytest.approx(10.0)
    assert result.holdout_per_target_by_step[1] == pytest.approx((10.0,))
    row = pd.read_csv(tmp_path / "metrics.csv").iloc[0]
    assert row["holdout_per_target_loss"] == pytest.approx(10.0)
    assert row["holdout_per_process_loss"] == "0;0;30"
    assert row["holdout_process_names"] == "p2;p3;p4"
    assert exported_processes == ["p2"]


def test_train_from_collection_warns_and_logs_when_targets_default(monkeypatch, caplog):
    collection = _make_collection()

    class _DummyStore:
        name_measured_RMCs = ("biomass",)
        name_measured_PVs: tuple[str, ...] = ()
        name_measured = ("biomass",)
        process_order = ("p1", "p2")
        augmentation_parents = (None, None)

    def fake_from_collection(collection, *, target_variable_order, target_source):
        del collection, target_variable_order, target_source
        return _DummyStore()

    monkeypatch.setattr(
        "hybrax.train.harness.TrainingDataStore.from_collection",
        fake_from_collection,
    )
    monkeypatch.setattr("hybrax.train.harness.load_custom_module", lambda _p: object())
    monkeypatch.setattr("hybrax.train.harness.resolve_config", lambda _m, _r: {})
    monkeypatch.setattr(
        "hybrax.train.harness._ensure_process_names", lambda _s, _n: ("p1",)
    )
    monkeypatch.setattr(
        "hybrax.train.harness.ProducerCollectionData.from_collection",
        lambda store, _collection: ProducerCollectionData(store, (), (), (), ()),
    )
    monkeypatch.setattr(
        "hybrax.train.harness.ProducerCollectionData.select_training_parents",
        lambda self, collection, *_args: RuntimeDataContext(
            self.training_data,
            select_parent_collection(collection, ("p1",)),
            (),
            (),
            (),
            (),
        ),
    )
    monkeypatch.setattr(
        "hybrax.train.harness._resolve_estimated_scales",
        lambda **_kw: EstimatedScales(**_DEFAULT_LINEAR_SCALES),
    )
    monkeypatch.setattr(
        "hybrax.train.harness._build_reaction_module",
        lambda **_kw: SimpleNamespace(n_latent=0),
    )
    monkeypatch.setattr(
        "hybrax.train.harness._build_loss_module", lambda **_kw: object()
    )
    monkeypatch.setattr(
        "hybrax.train.harness.train_collection",
        lambda *args, **kwargs: "train-result",
    )

    caplog.set_level(logging.INFO, logger="hybrax.train.harness")
    with pytest.warns(UserWarning, match="No training targets specified"):
        result = train_from_collection(
            collection,
            config=TrainHarnessConfig(target_variable_order=None, epochs=1),
            custom_py=None,
            runtime_config=None,
        )

    assert result == "train-result"
    assert "Training targets: ('biomass',)" in caplog.text
    assert "train hooks detected: none" in caplog.text
    assert (
        "train hooks default: estimate_all_scales, build_reaction_module, "
        "build_learning_rate, build_optimizer, build_loss_module" in caplog.text
    )


def test_train_from_collection_uses_custom_config_targets_without_warning(
    monkeypatch, caplog
):
    collection = _make_collection()
    captured: dict[str, object] = {}

    class _DummyStore:
        name_measured_RMCs = ("cfg_biomass",)
        name_measured_PVs: tuple[str, ...] = ()
        name_measured = ("cfg_biomass",)
        process_order = ("p1", "p2")
        augmentation_parents = (None, None)

    def fake_from_collection(collection, *, target_variable_order, target_source):
        del collection, target_source
        captured["target_variable_order"] = target_variable_order
        return _DummyStore()

    monkeypatch.setattr(
        "hybrax.train.harness.TrainingDataStore.from_collection",
        fake_from_collection,
    )
    monkeypatch.setattr("hybrax.train.harness.load_custom_module", lambda _p: object())
    monkeypatch.setattr(
        "hybrax.train.harness.resolve_config",
        lambda _m, _r: {"target_variable_order": ["cfg_biomass"]},
    )
    monkeypatch.setattr(
        "hybrax.train.harness._ensure_process_names", lambda _s, _n: ("p1",)
    )
    monkeypatch.setattr(
        "hybrax.train.harness.ProducerCollectionData.from_collection",
        lambda store, _collection: ProducerCollectionData(store, (), (), (), ()),
    )
    monkeypatch.setattr(
        "hybrax.train.harness.ProducerCollectionData.select_training_parents",
        lambda self, collection, *_args: RuntimeDataContext(
            self.training_data,
            select_parent_collection(collection, ("p1",)),
            (),
            (),
            (),
            (),
        ),
    )
    monkeypatch.setattr(
        "hybrax.train.harness._resolve_estimated_scales",
        lambda **_kw: EstimatedScales(**_DEFAULT_LINEAR_SCALES),
    )
    monkeypatch.setattr(
        "hybrax.train.harness._build_reaction_module",
        lambda **_kw: SimpleNamespace(n_latent=0),
    )
    monkeypatch.setattr(
        "hybrax.train.harness._build_loss_module", lambda **_kw: object()
    )
    monkeypatch.setattr(
        "hybrax.train.harness.train_collection",
        lambda *args, **kwargs: "train-result",
    )

    caplog.set_level(logging.INFO, logger="hybrax.train.harness")
    with warnings.catch_warnings(record=True) as warns:
        warnings.simplefilter("always")
        result = train_from_collection(
            collection,
            config=TrainHarnessConfig(target_variable_order=None, epochs=1),
            custom_py="custom.py",
            runtime_config=None,
        )

    assert result == "train-result"
    assert len(warns) == 0
    assert captured["target_variable_order"] == ("cfg_biomass",)
    assert "Training targets: ('cfg_biomass',)" in caplog.text


def _patch_train_from_collection_deps(monkeypatch, custom_module, captured):
    """Shared monkeypatch setup for hook wiring tests."""

    class _DummyStore:
        name_measured_RMCs = ("biomass",)
        name_measured_PVs: tuple[str, ...] = ()
        name_measured = ("biomass",)
        process_order = ("p1", "p2")
        augmentation_parents = (None, None)

    def fake_from_collection(collection, *, target_variable_order, target_source):
        del collection, target_variable_order, target_source
        return _DummyStore()

    monkeypatch.setattr(
        "hybrax.train.harness.TrainingDataStore.from_collection",
        fake_from_collection,
    )
    monkeypatch.setattr(
        "hybrax.train.harness.load_custom_module",
        lambda _p: custom_module,
    )
    monkeypatch.setattr("hybrax.train.harness.resolve_config", lambda _m, _r: {})
    monkeypatch.setattr(
        "hybrax.train.harness._ensure_process_names", lambda _s, _n: ("p1",)
    )
    monkeypatch.setattr(
        "hybrax.train.harness.ProducerCollectionData.from_collection",
        lambda store, _collection: ProducerCollectionData(store, (), (), (), ()),
    )

    def select_training_parents(runtime_data, collection, process_names):
        captured["scale_process_names"] = tuple(process_names)
        return RuntimeDataContext(
            runtime_data.training_data,
            select_parent_collection(collection, tuple(process_names)),
            (),
            (),
            (),
            (),
        )

    monkeypatch.setattr(
        "hybrax.train.harness.ProducerCollectionData.select_training_parents",
        select_training_parents,
    )
    monkeypatch.setattr(
        "hybrax.train.harness._resolve_estimated_scales",
        lambda **_kw: EstimatedScales(**_DEFAULT_LINEAR_SCALES),
    )
    monkeypatch.setattr(
        "hybrax.train.harness._build_reaction_module",
        lambda **_kw: SimpleNamespace(n_latent=0),
    )
    monkeypatch.setattr(
        "hybrax.train.harness._build_loss_module", lambda **_kw: object()
    )

    def fake_train_collection(*args, **kwargs):
        del args
        captured["optimizer"] = kwargs.get("optimizer")
        captured["loss_module"] = kwargs.get("loss_module")
        return "train-result"

    monkeypatch.setattr("hybrax.train.harness.train_collection", fake_train_collection)


def test_train_from_collection_wires_build_optimizer_hook(monkeypatch):
    collection = _make_collection()
    captured: dict[str, object] = {}
    sentinel = optax.adam(1e-3)

    class _CustomModule:
        @staticmethod
        def build_optimizer(config, train_cfg):
            del config, train_cfg
            return sentinel

    _patch_train_from_collection_deps(monkeypatch, _CustomModule(), captured)

    result = train_from_collection(
        collection,
        config=TrainHarnessConfig(target_variable_order=("biomass",), epochs=1),
        custom_py="custom.py",
        runtime_config=None,
    )

    assert result == "train-result"
    assert captured["scale_process_names"] == ("p1",)
    assert captured["optimizer"] is sentinel


def test_learning_rate_hook_receives_derived_update_budget(monkeypatch):
    collection = _make_collection()
    captured: dict[str, object] = {}
    seen: dict[str, int] = {}

    class _CustomModule:
        @staticmethod
        def build_learning_rate(config, train_cfg, total_updates):
            del config, train_cfg
            seen["total_updates"] = total_updates
            return 1e-3

    _patch_train_from_collection_deps(monkeypatch, _CustomModule(), captured)
    monkeypatch.setattr(
        "hybrax.train.harness._ensure_process_names",
        lambda _store, _names: ("p1", "p2"),
    )

    train_from_collection(
        collection,
        config=TrainHarnessConfig(
            target_variable_order=("biomass",), epochs=3, batch_size=1
        ),
        custom_py="custom.py",
    )

    assert seen["total_updates"] == 6


def test_train_from_collection_uses_default_optimizer_when_no_hook(monkeypatch):
    collection = _make_collection()
    captured: dict[str, object] = {}

    class _CustomModule:
        """No build_optimizer hook -> default _build_optimizer path."""

    _patch_train_from_collection_deps(monkeypatch, _CustomModule(), captured)

    result = train_from_collection(
        collection,
        config=TrainHarnessConfig(target_variable_order=("biomass",), epochs=1),
        custom_py="custom.py",
        runtime_config=None,
    )

    assert result == "train-result"
    # Optimizer construction is centralized in build_optimizer_for_run (shared
    # with serialization.load_run for resume): with no build_optimizer hook the
    # default chain is built eagerly and passed concretely (no longer None).
    import optax

    assert isinstance(captured["optimizer"], optax.GradientTransformation)


def test_build_loss_module_discovers_custom_hook():
    from hybrax.train.harness import _build_loss_module

    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    sentinel = DefaultLossModule(target_names=["biomass"])
    seen: dict[str, object] = {}

    class _CustomModule:
        @staticmethod
        def build_loss_module(
            *,
            target_names,
            process_names,
            config,
            seed,
            training_parent_collection,
        ):
            del process_names, config, seed, training_parent_collection
            seen["target_names"] = tuple(target_names)
            return sentinel

    module = _build_loss_module(
        config=TrainHarnessConfig(epochs=1),
        custom_module=_CustomModule(),
        custom_config={},
        store=store,
        training_parent_collection=collection,
    )
    assert module is sentinel
    assert seen["target_names"] == ("biomass",)


def test_build_loss_module_defaults_when_no_hook():
    from hybrax.train.harness import _build_loss_module

    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    module = _build_loss_module(
        config=TrainHarnessConfig(epochs=1),
        custom_module=None,
        custom_config={},
        store=store,
        training_parent_collection=collection,
    )
    assert isinstance(module, DefaultLossModule)
    assert tuple(module.loss_names) == ("biomass",)


def test_prepare_training_from_runtime_artifact_never_constructs_or_scales(
    monkeypatch, caplog
):
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )

    monkeypatch.setattr(
        "hybrax.train.harness.ProducerCollectionData.from_collection",
        lambda *_args, **_kwargs: pytest.fail("constructed runtime data"),
    )
    monkeypatch.setattr(
        "hybrax.train.harness._resolve_estimated_scales",
        lambda **_kwargs: pytest.fail("estimated scales"),
    )

    caplog.set_level(logging.INFO, logger="hybrax.train.harness")
    prepared = prepare_training_from_runtime_artifact(
        _runtime_artifact(store, collection, ("p1",)),
        config=TrainHarnessConfig(process_names=("p1",), epochs=1),
        custom_module=None,
        custom_cfg={},
    )

    assert prepared.store is store
    assert prepared.config.process_names == ("p1",)
    assert "train hooks detected: none" in caplog.text
    assert (
        "train hooks default: estimate_all_scales, build_reaction_module, "
        "build_learning_rate, build_optimizer, build_loss_module" in caplog.text
    )


def test_prepare_training_preserves_all_original_prediction_parents():
    collection = _collection_with_augmented_third()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    artifact = _runtime_artifact(store, collection, ("p1",))

    prepared = prepare_training_from_runtime_artifact(
        artifact,
        config=TrainHarnessConfig(
            process_names=("p3",),
            holdout_processes=("p1", "p3"),
            epochs=1,
        ),
        custom_module=None,
        custom_cfg={},
    )

    assert prepared.config.process_names == ("p3",)
    assert prepared.config.holdout_prediction_processes == ("p1",)
    assert prepared.prediction_parent_process_names == ("p1", "p2")


def test_constructor_hooks_receive_selected_processes_and_represented_parents():
    collection = _collection_with_augmented_third()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    artifact = _runtime_artifact(store, collection, ("p1", "p2"))
    seen = []

    class CustomModule:
        @staticmethod
        def build_reaction_module(
            *,
            target_names,
            process_names,
            config,
            seed,
            training_parent_collection,
            **scale_kwargs,
        ):
            seen.append(
                (
                    "reaction",
                    tuple(process_names),
                    tuple(training_parent_collection.processes),
                )
            )
            return default_build_reaction_module(
                target_names=target_names,
                process_names=process_names,
                config=config,
                seed=seed,
                training_parent_collection=training_parent_collection,
                **scale_kwargs,
            )

        @staticmethod
        def build_loss_module(
            *,
            target_names,
            process_names,
            config,
            seed,
            training_parent_collection,
        ):
            del config, seed
            seen.append(
                (
                    "loss",
                    tuple(process_names),
                    tuple(training_parent_collection.processes),
                )
            )
            return DefaultLossModule(target_names=target_names)

    prepare_training_from_runtime_artifact(
        artifact,
        config=TrainHarnessConfig(process_names=("p3", "p2"), epochs=1),
        custom_module=CustomModule,
        custom_cfg={},
    )

    # process_names keeps the caller's order and its augmented child; the parents
    # are deduplicated into canonical order, so the two tuples differ in order as
    # well as in content.
    assert seen == [
        ("reaction", ("p3", "p2"), ("p1", "p2")),
        ("loss", ("p3", "p2"), ("p1", "p2")),
    ]


def test_parent_collection_mismatch_fails_before_constructor_hooks():
    collection = _make_multi_process_collection(2)
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )

    class CustomModule:
        @staticmethod
        def build_reaction_module(
            *,
            target_names,
            process_names,
            config,
            seed,
            training_parent_collection,
            **scale_kwargs,
        ):
            pytest.fail("reaction hook called")

        @staticmethod
        def build_loss_module(
            *,
            target_names,
            process_names,
            config,
            seed,
            training_parent_collection,
        ):
            pytest.fail("loss hook called")

    with pytest.raises(ValueError, match="keys differ from represented parents"):
        prepare_training_from_runtime_artifact(
            _runtime_artifact(store, collection, ("p2",)),
            config=TrainHarnessConfig(process_names=("p1",), epochs=1),
            custom_module=CustomModule,
            custom_cfg={},
        )


@pytest.mark.parametrize("construction_path", ["runtime", "artifact"])
def test_reaction_hook_mutating_parent_collection_fails_before_loss_hook(
    construction_path,
):
    collection = _make_multi_process_collection(2)
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )

    class CustomModule:
        @staticmethod
        def build_reaction_module(
            *,
            target_names,
            process_names,
            config,
            seed,
            training_parent_collection,
            **scale_kwargs,
        ):
            module = default_build_reaction_module(
                target_names=target_names,
                process_names=process_names,
                config=config,
                seed=seed,
                training_parent_collection=training_parent_collection,
                **scale_kwargs,
            )
            training_parent_collection.processes.pop("p2")
            return module

        @staticmethod
        def build_loss_module(**kwargs):
            pytest.fail("loss hook called")

    config = TrainHarnessConfig(process_names=("p1", "p2"), epochs=1)
    with pytest.raises(ValueError, match="keys differ from represented parents"):
        if construction_path == "runtime":
            harness_module._build_runtime_modules(
                store=store,
                collection=collection,
                config=config,
                custom_module=CustomModule,
                custom_config={},
            )
        else:
            prepare_training_from_runtime_artifact(
                _runtime_artifact(store, collection, ("p1", "p2")),
                config=config,
                custom_module=CustomModule,
                custom_cfg={},
            )


def test_build_runtime_modules_selects_scale_processes(monkeypatch):
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    runtime_data = ProducerCollectionData.from_collection(store, collection)
    seen = {}
    select_training_parents = ProducerCollectionData.select_training_parents

    def select(self, received_collection, process_names):
        seen["selection"] = (received_collection, process_names)
        return select_training_parents(self, received_collection, process_names)

    monkeypatch.setattr(
        "hybrax.train.harness.ProducerCollectionData.from_collection",
        lambda *_args: runtime_data,
    )
    monkeypatch.setattr(ProducerCollectionData, "select_training_parents", select)
    scales = EstimatedScales(**_DEFAULT_LINEAR_SCALES)

    def resolve_scales(**kwargs):
        seen["scale_data"] = kwargs["runtime_data"]
        return scales

    monkeypatch.setattr(
        "hybrax.train.harness._resolve_estimated_scales", resolve_scales
    )
    sentinel = object()

    def build_reaction_module(**kwargs):
        seen["scales"] = kwargs["scales"]
        seen["training_parent_collection"] = kwargs["training_parent_collection"]
        return sentinel

    monkeypatch.setattr(
        "hybrax.train.harness._build_reaction_module", build_reaction_module
    )

    reaction_module, loss_module = harness_module._build_runtime_modules(
        store=store,
        collection=collection,
        config=TrainHarnessConfig(process_names=("p1",), epochs=1),
        custom_module=None,
        custom_config={},
        build_loss=False,
    )

    assert reaction_module is sentinel
    assert loss_module is None
    assert seen["selection"] == (collection, ("p1",))
    assert seen["scale_data"].process_order == ("p1",)
    assert seen["scales"] is scales
    assert tuple(seen["training_parent_collection"].processes) == ("p1",)


def test_scale_hook_mutating_parent_collection_fails_before_constructor_hooks():
    """The guard in `_build_runtime_modules` exists for exactly this case.

    `estimate_all_scales` runs before the constructor hooks and is handed the same
    mutable parent collection, so it can desynchronize the collection from the
    process order the scales were selected for. `TrainingDataStore.select_processes`
    has already run by then, so nothing else catches it.
    """
    collection = _make_multi_process_collection(2)
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )

    class CustomModule:
        @staticmethod
        def estimate_all_scales(data, target_names, config):
            del target_names, config
            data.training_parent_collection.processes.pop("p2")
            return EstimatedScales(
                **{
                    field.name: jnp.zeros(())
                    for field in dataclasses.fields(EstimatedScales)
                }
            )

        @staticmethod
        def build_reaction_module(**kwargs):
            pytest.fail("reaction hook called")

        @staticmethod
        def build_loss_module(**kwargs):
            pytest.fail("loss hook called")

    with pytest.raises(ValueError, match="keys differ from represented parents"):
        harness_module._build_runtime_modules(
            store=store,
            collection=collection,
            config=TrainHarnessConfig(process_names=("p1", "p2"), epochs=1),
            custom_module=CustomModule,
            custom_config={},
        )


def test_resolve_estimated_scales_receives_runtime_data():
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    runtime_data = RuntimeDataContext(
        store, select_parent_collection(collection, ("p1",)), (), (), (), ()
    )
    scales = EstimatedScales(
        **{field.name: jnp.zeros(()) for field in dataclasses.fields(EstimatedScales)}
    )
    seen: dict[str, Any] = {}

    class CustomModule:
        @staticmethod
        def estimate_all_scales(data, target_names, config):
            seen["data"] = data
            return scales

    estimated = _resolve_estimated_scales(
        custom_module=CustomModule,
        runtime_data=runtime_data,
        custom_cfg={},
    )
    assert seen == {"data": runtime_data}
    for field in dataclasses.fields(EstimatedScales):
        assert isinstance(getattr(estimated, field.name), LinearScaler)


def _resolve_with_hook_scales(scales: EstimatedScales) -> EstimatedScales:
    collection = _make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    runtime_data = RuntimeDataContext(
        store, select_parent_collection(collection, ("p1",)), (), (), (), ()
    )

    class CustomModule:
        @staticmethod
        def estimate_all_scales(data, target_names, config):
            return scales

    return _resolve_estimated_scales(
        custom_module=CustomModule, runtime_data=runtime_data, custom_cfg={}
    )


def test_resolve_estimated_scales_fills_omitted_empty_axes():
    estimated = _resolve_with_hook_scales(
        EstimatedScales(
            SCALE_V_in_cumulative=jnp.asarray(1.0),
            SCALE_modeled_RMCs=jnp.asarray([2.0]),
            SCALE_modeled_ReactionOde_rates=jnp.asarray([3.0]),
        )
    )
    for name, value in _DEFAULT_LINEAR_SCALES.items():
        assert getattr(estimated, name).scale.shape == value.shape, name


def test_resolve_estimated_scales_rejects_omitted_nonempty_axis():
    scales = EstimatedScales(
        SCALE_V_in_cumulative=jnp.asarray(1.0),
        SCALE_modeled_RMCs=jnp.asarray([2.0]),
    )
    with pytest.raises(ValueError, match="did not set SCALE_modeled_ReactionOde_rates"):
        _resolve_with_hook_scales(scales)


@pytest.mark.parametrize("metric", ["holdout_loss", "train_loss", "epoch_mean_loss"])
def test_checkpoint_selection_uses_requested_metric(tmp_path, metric):
    metrics = tmp_path / "metrics.csv"
    result = train_from_collection(
        _make_multi_process_collection(3),
        config=TrainHarnessConfig(
            process_names=("p1", "p2"),
            holdout_processes=("p3",),
            target_variable_order=("biomass",),
            target_source="reactor_components",
            epochs=3,
            batch_size=1,
            shuffle_batches=False,
            checkpoint_dir=tmp_path / "checkpoints",
            checkpoint_every=1,
            checkpoint_keep_best=1,
            checkpoint_select_by=metric,
            metrics_csv=str(metrics),
        ),
    )
    rows = pd.read_csv(metrics)
    rows = rows.loc[rows["batch_in_epoch"] == 2]
    column = "mean_loss" if metric == "train_loss" else metric
    assert not np.allclose(rows["mean_loss"], rows["epoch_mean_loss"])
    best_step = int(rows.loc[rows[column].idxmin(), "step"])
    manifest = json.loads((tmp_path / "checkpoints" / "retention.json").read_text())
    assert manifest["best"][0]["step"] == best_step
    assert manifest["best"][0]["score"] == pytest.approx(rows[column].min())
    state = json.loads(
        (tmp_path / "checkpoints" / "latest" / "train_state.json").read_text()
    )
    assert state["selection_score"] == pytest.approx(rows.iloc[-1][column])
    assert set(result.holdout_loss_by_step) == {2, 4, 6}
    assert {p.name for p in (tmp_path / "checkpoints").glob("step_*")} == {
        f"step_{best_step:05d}",
        "step_00006",
    }


class _P2BlowUp(_LinearReactionModule):
    """Explodes p2 (the only process starting above 1.05 L) after t=0.5, so its
    solve fails before the t=1 measurement and only the t=0 row stays valid."""

    def __call__(self, t, inputs):
        state = inputs.SCL_modeled_RMCs[0]
        blow_up = (t > 0.5) & (inputs.SCL_modeled_V > 1.05)
        rate = jnp.where(blow_up, 1.0e4 * state, 0.0)
        return ReactionOutputs(
            SCL_modeled_ReactionOde_rates=jnp.asarray([rate], dtype=state.dtype),
            SCL_modeled_Inflows_rates=jnp.zeros((0,), dtype=state.dtype),
            SCL_modeled_Outflows_rates=jnp.zeros(0),
        )


@pytest.mark.parametrize("recover", [False, True])
def test_training_epoch_with_failed_solves(tmp_path, monkeypatch, recover):
    def failed_solve_loss(wrapper, batch, *args, **kwargs):
        # All solves fail. In the recovery case p4 reaches a measurement
        # after the initial condition, so the second batch has a usable loss.
        fail_time = ((batch.process_indices == 3) & recover).astype(
            batch.t_measured.dtype
        )
        # Give even missing batches a gradient, as a custom loss can do.
        losses = fail_time + wrapper.reaction_module.model.weight.sum()
        return losses.mean(), losses[:, None], losses, fail_time

    monkeypatch.setattr(harness_module, "_BATCHED_LOSS_FN", failed_solve_loss)
    store = TrainingDataStore.from_collection(
        _make_multi_process_collection(4),
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    metrics = tmp_path / "metrics.csv"
    module = _LinearReactionModule()

    def train():
        return train_collection(
            store,
            reaction_module=module,
            loss_module=_biomass_loss(),
            config=TrainHarnessConfig(
                epochs=2,
                batch_size=2,
                shuffle_batches=False,
                optimizer_name="sgd",
                learning_rate=0.1,
                metrics_csv=str(metrics),
            ),
        )

    if recover:
        result = train()
        weight = result.trained_wrapper.reaction_module.model.weight
        np.testing.assert_allclose(weight, module.model.weight - 0.4, atol=1e-7)
    else:
        with pytest.raises(RuntimeError, match="Epoch 1 ended at step 2"):
            train()

    rows = pd.read_csv(metrics)
    assert rows["n_failed_samples"].eq(2).all()
    loss_columns = ["mean_loss", "per_target_loss"]
    assert rows.loc[0, loss_columns].isna().all()
    assert rows.loc[0, "per_process_loss"] == "nan;nan"
    if recover:
        assert rows["mean_loss"].isna().tolist() == [True, False, True, False]
        assert (
            rows.loc[[1, 3], "epoch_mean_loss"].tolist()
            == rows.loc[[1, 3], "mean_loss"].tolist()
        )
    else:
        assert len(rows) == 2
        assert rows["mean_loss"].isna().all()


def test_failed_holdout_solve_is_never_selected(tmp_path):
    store = TrainingDataStore.from_collection(
        _make_collection(),
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    metrics = tmp_path / "metrics.csv"
    train_collection(
        store,
        reaction_module=_P2BlowUp(),
        loss_module=_biomass_loss(),
        config=TrainHarnessConfig(
            process_names=("p1",),
            holdout_processes=("p2",),
            epochs=2,
            batch_size=1,
            solver_max_steps=512,
            checkpoint_dir=tmp_path / "checkpoints",
            checkpoint_every=1,
            checkpoint_keep_best=1,
            checkpoint_select_by="holdout_loss",
            metrics_csv=str(metrics),
        ),
    )
    rows = pd.read_csv(metrics)
    # The masked loss would be zero (only the exact t=0 row is left), but the
    # failed solve makes the evaluation invalid.
    assert np.isinf(rows["holdout_loss"]).all()
    assert rows["failed_holdout_processes"].tolist() == ["p2", "p2"]
    assert (rows["n_failed_samples"] == 0).all()
    manifest = json.loads((tmp_path / "checkpoints" / "retention.json").read_text())
    assert manifest["best"] == []
    # The final checkpoint is still written.
    assert {p.name for p in (tmp_path / "checkpoints").glob("step_*")} == {"step_00002"}


@pytest.mark.parametrize("metric", ["holdout_loss", "train_loss", "epoch_mean_loss"])
def test_failed_holdout_checkpoint_does_not_displace_valid_best(
    tmp_path, monkeypatch, metric
):
    iterate = harness_module._iter_batched_loss_outputs

    def fail_at_step_6(*args, **kwargs):
        for names, outputs in iterate(*args, **kwargs):
            if int(kwargs["step"]) == 6:
                # A finite fail_time with an otherwise unchanged (low) loss.
                outputs = (*outputs[:-1], jnp.zeros_like(outputs[-1]))
            yield names, outputs

    monkeypatch.setattr(harness_module, "_iter_batched_loss_outputs", fail_at_step_6)
    metrics = tmp_path / "metrics.csv"
    train_from_collection(
        _make_multi_process_collection(3),
        config=TrainHarnessConfig(
            process_names=("p1", "p2"),
            holdout_processes=("p3",),
            target_variable_order=("biomass",),
            target_source="reactor_components",
            epochs=4,
            batch_size=1,
            shuffle_batches=False,
            checkpoint_dir=tmp_path / "checkpoints",
            checkpoint_every=1,
            checkpoint_keep_best=2,
            checkpoint_select_by=metric,
            metrics_csv=str(metrics),
        ),
    )
    rows = pd.read_csv(metrics).set_index("step")
    column = "mean_loss" if metric == "train_loss" else metric
    assert np.isinf(rows.loc[6, "holdout_loss"])
    assert rows.loc[6, "failed_holdout_processes"] == "p3"
    assert np.isfinite(rows.loc[[2, 4, 8], "holdout_loss"]).all()
    valid = rows.loc[[2, 4, 8], column]
    manifest = json.loads((tmp_path / "checkpoints" / "retention.json").read_text())
    # Step 6 keeps its low loss, so only the failure flag keeps it out.
    assert {entry["step"] for entry in manifest["best"]} == set(
        valid.nsmallest(2).index
    )
    assert not (tmp_path / "checkpoints" / "step_00006").exists()


def test_failed_holdout_marks_only_its_process_loss(tmp_path, monkeypatch):
    iterate = harness_module._iter_batched_loss_outputs

    def fail_p4(*args, **kwargs):
        for names, outputs in iterate(*args, **kwargs):
            fail = np.full(outputs[-1].shape, np.inf)
            fail[list(names).index("p4")] = 0.0
            yield names, (*outputs[:-1], jnp.asarray(fail))

    monkeypatch.setattr(harness_module, "_iter_batched_loss_outputs", fail_p4)
    metrics = tmp_path / "metrics.csv"
    train_from_collection(
        _make_multi_process_collection(4),
        config=TrainHarnessConfig(
            process_names=("p1", "p2"),
            holdout_processes=("p3", "p4"),
            target_variable_order=("biomass",),
            target_source="reactor_components",
            epochs=1,
            batch_size=2,
            checkpoint_dir=tmp_path / "checkpoints",
            checkpoint_every=1,
            metrics_csv=str(metrics),
        ),
    )
    row = pd.read_csv(metrics).iloc[-1]
    assert np.isinf(row["holdout_loss"])
    assert np.isinf(float(row["holdout_per_target_loss"]))
    assert row["holdout_process_names"] == "p3;p4"
    p3, p4 = (float(v) for v in row["holdout_per_process_loss"].split(";"))
    assert np.isfinite(p3) and np.isinf(p4)


def test_keep_best_writes_only_new_bests_and_the_final_step(tmp_path, monkeypatch):
    written_steps = []
    write = CheckpointWriter.write

    def record_write(self, **kwargs):
        written_steps.append(kwargs["step"])
        return write(self, **kwargs)

    monkeypatch.setattr(CheckpointWriter, "write", record_write)
    metrics = tmp_path / "metrics.csv"
    train_from_collection(
        _make_multi_process_collection(2),
        config=TrainHarnessConfig(
            process_names=("p1", "p2"),
            target_variable_order=("biomass",),
            target_source="reactor_components",
            epochs=4,
            batch_size=1,
            shuffle_batches=False,
            checkpoint_dir=tmp_path / "checkpoints",
            checkpoint_every=0.5,
            checkpoint_keep_best=1,
            checkpoint_select_by="train_loss",
            metrics_csv=str(metrics),
        ),
    )
    rows = pd.read_csv(metrics)
    losses = rows["mean_loss"].tolist()
    new_bests = [
        int(step)
        for i, step in enumerate(rows["step"])
        if all(losses[i] < earlier for earlier in losses[:i])
    ]
    # Batches alternate between processes, so some boundaries are not new bests.
    assert len(new_bests) < len(rows) - 1
    assert written_steps == sorted({*new_bests, len(rows)})


def test_epoch_mean_selection_rejects_mid_epoch_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="epoch ends"):
        train_from_collection(
            _make_collection(),
            config=TrainHarnessConfig(
                batch_size=1,
                checkpoint_dir=tmp_path,
                checkpoint_every=0.5,
                checkpoint_keep_best=1,
                checkpoint_select_by="epoch_mean_loss",
            ),
        )


def test_holdout_selection_requires_holdout(tmp_path):
    store = TrainingDataStore.from_collection(
        _make_collection(),
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    with pytest.raises(ValueError, match="requires holdout"):
        train_collection(
            store,
            reaction_module=_LinearReactionModule(),
            config=TrainHarnessConfig(
                checkpoint_dir=tmp_path,
                checkpoint_keep_best=1,
                checkpoint_select_by="holdout_loss",
            ),
        )


def test_train_holdout_group_is_removed_before_scaling(monkeypatch):
    collection = _make_multi_process_collection(3)
    child = collection.processes["p3"]
    collection.processes["p3"] = AugmentedBioProcess(
        **{f.name: getattr(child, f.name) for f in dataclasses.fields(child)},
        parent_process="p2",
    )
    original = harness_module._resolve_estimated_scales
    seen = []

    def record_scales(**kwargs):
        seen.append(tuple(kwargs["runtime_data"].training_parent_collection.processes))
        return original(**kwargs)

    monkeypatch.setattr(harness_module, "_resolve_estimated_scales", record_scales)
    prepared = harness_module.prepare_training(
        collection, config=TrainHarnessConfig(holdout_processes=("p2",))
    )
    assert prepared.config.process_names == ("p1",)
    assert seen == [("p1",)]
    with pytest.raises(ValueError, match="overlaps"):
        harness_module.prepare_training(
            collection,
            config=TrainHarnessConfig(process_names=("p3",), holdout_processes=("p2",)),
        )


def _with_events(process, name, sample_value, bolus_concentration):
    process = deepcopy(process)
    sample = process.volume.volume_changes["sample_1"]
    sample = dataclasses.replace(
        sample,
        values=dataclasses.replace(sample.values, values=jnp.asarray([sample_value])),
    )
    bolus = Inflow(
        name="bolus",
        unit="L",
        is_controlled=True,
        is_continuous=False,
        values=TimeSeries(times=jnp.asarray([0.5]), values=jnp.asarray([0.1])),
        feed_medium=FeedMedium(
            name="feed",
            density=1.0,
            density_unit="kg/L",
            components={
                "biomass": FeedMediumComponent(
                    name="biomass",
                    unit="g/L",
                    concentration=StaticVariable(bolus_concentration),
                )
            },
        ),
    )
    volume = dataclasses.replace(
        process.volume,
        volume_changes={
            **process.volume.volume_changes,
            "sample_1": sample,
            "bolus": bolus,
        },
    )
    metadata = dataclasses.replace(process.metadata, name=name)
    return dataclasses.replace(process, metadata=metadata, volume=volume)


def _make_event_collection():
    collection = _make_collection()
    collection.processes["p1"] = _with_events(
        collection.processes["p1"], "p1", -0.1, 2.0
    )
    collection.processes["p2"] = _with_events(
        collection.processes["p2"], "p2", -0.2, 4.0
    )
    collection.processes["p3"] = _with_events(
        collection.processes["p1"], "p3", -0.3, 6.0
    )
    return collection


class _MicrobatchLoss(UserLossModule):
    weight: jax.Array = trainable_field(default_factory=lambda: jnp.asarray(0.4))

    @property
    def loss_names(self):
        return ("fit", "dense")

    @property
    def dense_grid_n(self):
        return 3

    def __call__(self, inputs):
        residual = inputs.SCL_target_pred - inputs.SCL_target_measured
        fit = jnp.mean(jnp.where(inputs.mask_measured, residual**2, 0))
        return LossOutputs(
            {
                "fit": self.weight * fit + 0.01 * inputs.step * self.weight**2,
                "dense": 0.02 * jnp.mean(inputs.dense_SCL_states[:, 0] ** 2),
            }
        )


@pytest.mark.parametrize("use_jump", [False, True])
def test_microbatch_ode_gradients_and_adam_state_match_full_batch(use_jump):
    """Check the complete solve outputs and raw gradients before active clipping."""
    collection = _make_event_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    names = ("p3", "p1", "p2")
    batch = store.gather_batch(jnp.asarray([2, 0, 1]))
    wrapper = _build_template_wrapper(
        store,
        reaction_module=_LinearReactionModule(),
        selected_processes=names,
        loss_module=_MicrobatchLoss(),
    )
    params, static = partition_trainable(wrapper)
    jump = store.controls_store.jump_ts[batch.process_indices] if use_jump else None
    loss_fn = build_batched_loss_fn()

    def objective(params, width):
        outputs = loss_fn(
            eqx.combine(params, static),
            batch,
            store.Cin_controlled_Inflows,
            store.Cin_modeled_Inflows,
            jump,
            max_solver_steps=2048,
            solver_rtol=1e-5,
            solver_atol=1e-7,
            step=7,
            microbatch_size=width,
        )
        return outputs[0], outputs

    evaluate = eqx.filter_jit(eqx.filter_value_and_grad(objective, has_aux=True))
    expected, full_grad = evaluate(params, None)
    assert float(optax.tree.norm(full_grad)) > 0.001
    assert abs(float(full_grad.loss_module.weight)) > 0
    optimizer = _build_optimizer(
        "adam",
        optax.linear_schedule(0.02, 0.001, 10),
        grad_clip_norm=0.001,
    )
    # Nonzero moments expose incorrect update counts and optimizer transforms.
    _, state = optimizer.update(full_grad, optimizer.init(params), params=params)
    expected_update, expected_state = optimizer.update(full_grad, state, params=params)
    for width in (1, 2):
        actual, grad = evaluate(params, width)
        update, next_state = optimizer.update(grad, state, params=params)
        for observed, reference in zip(
            jax.tree.leaves((actual, grad, update, next_state)),
            jax.tree.leaves((expected, full_grad, expected_update, expected_state)),
            strict=True,
        ):
            np.testing.assert_allclose(observed, reference, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(
            optax.tree.norm(grad),
            optax.tree.norm(full_grad),
            rtol=1e-7,
            atol=1e-8,
        )


@pytest.mark.parametrize(
    ("make_collection", "names"),
    [
        (_make_event_collection, ("p3", "p1", "p2")),
        (_make_feed_mismatch_collection, ("p2", "p1")),
    ],
)
def test_single_process_batch_matches_its_row_in_a_full_batch(make_collection, names):
    """A one-process batch skips vmap; outputs and gradients must not change."""
    collection = make_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    order = jnp.asarray([store.process_order.index(name) for name in names])
    wrapper = _build_template_wrapper(
        store,
        reaction_module=_LinearReactionModule(
            **_harness_unit_scale_kwargs(collection, "p1")
        ),
        selected_processes=names,
        loss_module=_MicrobatchLoss(),
    )
    params, static = partition_trainable(wrapper)
    loss_fn = build_batched_loss_fn()

    # Process-specific jump times: rows must follow the batch order too.
    jump_table = 0.3 + 0.4 * jnp.arange(len(store.process_order))[:, None]

    def objective(params, batch, row):
        outputs = loss_fn(
            eqx.combine(params, static),
            batch,
            store.Cin_controlled_Inflows,
            store.Cin_modeled_Inflows,
            jump_table[batch.process_indices],
            max_solver_steps=2048,
            solver_rtol=1e-5,
            solver_atol=1e-7,
            step=7,
            prediction_grid_n=4,
        )
        # Index 2 holds the per-sample totals; drop the batch mean at index 0.
        rows = jax.tree.map(lambda x: x[row], outputs[1:])
        return outputs[2][row], rows

    evaluate = eqx.filter_jit(eqx.filter_value_and_grad(objective, has_aux=True))
    full = store.gather_batch(order)
    for row in range(order.shape[0]):
        (_, expected), expected_grad = evaluate(params, full, row)
        single = store.gather_batch(order[row : row + 1])
        (_, actual), grad = evaluate(params, single, 0)
        assert float(optax.tree.norm(grad)) > 0.001
        for observed, reference in zip(
            jax.tree.leaves((actual, grad)),
            jax.tree.leaves((expected, expected_grad)),
            strict=True,
        ):
            np.testing.assert_allclose(observed, reference, rtol=1e-7, atol=1e-8)


def test_microbatch_harness_preserves_updates_and_checkpoint_state(tmp_path, caplog):
    collection = _make_event_collection()
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    schedule = optax.linear_schedule(0.02, 0.001, 10)
    optimizer = _build_optimizer("adam", schedule, grad_clip_norm=0.001)
    loss_module = _MicrobatchLoss()
    # A weak-typed trainable leaf would retrace the step after the first update.
    assert loss_module.weight.weak_type
    caplog.set_level(logging.WARNING, logger="jax")

    reference = None
    for width in (None, 2):
        run_dir = tmp_path / str(width)
        caplog.clear()
        with jax.log_compiles():
            result = train_collection(
                store,
                reaction_module=_LinearReactionModule(),
                loss_module=loss_module,
                config=TrainHarnessConfig(
                    process_names=("p3", "p1", "p2"),
                    epochs=3,
                    batch_size=3,
                    microbatch_size=width,
                    shuffle_batches=False,
                    learning_rate=schedule,
                    grad_clip_norm=0.001,
                    metrics_jsonl=run_dir / "metrics.jsonl",
                    checkpoint_dir=run_dir / "checkpoints",
                    checkpoint_every=0,
                ),
            )
        step_compiles = [
            record
            for record in caplog.records
            if "compilation of jit(_step_fn)" in record.getMessage()
        ]
        assert len(step_compiles) == 1
        params, _ = partition_trainable(result.trained_wrapper)
        latest = run_dir / "checkpoints/latest"
        state = load_opt_state(
            latest / "opt_state.eqx", template=optimizer.init(params)
        )
        metadata = json.loads((latest / "train_state.json").read_text())
        assert metadata["step"] == result.updates_completed == 3
        assert metadata["samples_seen"] == 9
        counts = [
            int(x)
            for x in jax.tree.leaves(state)
            if jnp.issubdtype(x.dtype, jnp.integer)
        ]
        assert counts and all(count == 3 for count in counts)
        assert result.batch_process_names_by_step == (("p3", "p1", "p2"),) * 3
        rows = [
            json.loads(line)
            for line in (run_dir / "metrics.jsonl").read_text().splitlines()
        ]
        assert [row["step"] for row in rows] == [1, 2, 3]
        assert [row["samples_seen"] for row in rows] == [3, 6, 9]
        assert all(norm > 0.001 for norm in result.grad_norm_by_step)
        observed = (
            params,
            state,
            result.mean_loss_by_step,
            result.per_process_loss_by_step,
            result.grad_norm_by_step,
        )
        if reference is None:
            reference = observed
        else:
            for actual, expected in zip(
                jax.tree.leaves(observed), jax.tree.leaves(reference), strict=True
            ):
                np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8)


class _P2OnlyBlowUp(_LinearReactionModule):
    def __call__(self, t, inputs):
        state = inputs.SCL_modeled_RMCs[0]
        is_p2 = inputs.SCL_modeled_V > 0.95
        rate = jnp.where((t > 1.0) & is_p2, 1.0e4 * state, 0.0)
        return ReactionOutputs(
            SCL_modeled_ReactionOde_rates=jnp.asarray([rate], dtype=state.dtype),
            SCL_modeled_Inflows_rates=jnp.zeros((0,), dtype=state.dtype),
            SCL_modeled_Outflows_rates=jnp.zeros(0),
        )


def test_microbatch_failure_in_short_tail_keeps_process_identity(tmp_path):
    collection = _make_collection()
    collection.processes["p3"] = dataclasses.replace(
        deepcopy(collection.processes["p1"]),
        metadata=dataclasses.replace(collection.processes["p1"].metadata, name="p3"),
    )
    store = TrainingDataStore.from_collection(
        collection,
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )
    metrics = tmp_path / "metrics.jsonl"
    train_collection(
        store,
        reaction_module=_P2OnlyBlowUp(),
        loss_module=_biomass_loss(),
        config=TrainHarnessConfig(
            process_names=("p1", "p3", "p2"),
            epochs=1,
            batch_size=3,
            microbatch_size=2,
            shuffle_batches=False,
            solver_max_steps=512,
            metrics_jsonl=metrics,
        ),
    )
    row = json.loads(metrics.read_text())
    assert row["process_names"] == ["p1", "p3", "p2"]
    assert row["failed_processes"] == ["p2"]
    assert row["n_failed_samples"] == 1
