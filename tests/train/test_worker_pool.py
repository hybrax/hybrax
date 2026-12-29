from __future__ import annotations

import multiprocessing
import tempfile
import threading
import time
from functools import partial
from pathlib import Path

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import pytest
from test_harness import _biomass_loss, _make_multi_process_collection

from hybrax.train.harness import TrainHarnessConfig, train_collection
from hybrax.train.training_data import TrainingDataStore
from hybrax.train.utils import load_custom_module
from hybrax.train.worker_pool import (
    GradientWorkerPool,
    _compile,
    _flatten,
    _load,
    _restore,
)

_CUSTOM_PY = '''
import equinox as eqx
import jax
import jax.numpy as jnp

from hybrax.train.model_api import (
    RateModule,
    ReactionOutputs,
    frozen_field,
    trainable_field,
)


class CustomModule(RateModule):
    """Holds a lambda and a JAX function (inside the MLP) plus a frozen array."""

    model: eqx.nn.MLP = trainable_field()
    offset: jax.Array = frozen_field()

    def __init__(self, **scales):
        super().__init__(**scales)
        self.model = eqx.nn.MLP(1, 1, 4, 1, jax.nn.tanh, key=jax.random.key(0))
        self.offset = jnp.asarray([0.05])

    def __call__(self, t, inputs):
        rate = self.model(inputs.SCL_modeled_RMCs)[0] + self.offset[0]
        return ReactionOutputs(
            SCL_modeled_ReactionOde_rates=jnp.asarray([rate]),
            SCL_modeled_Inflows_rates=jnp.zeros(0),
            SCL_modeled_Outflows_rates=jnp.zeros(0),
        )
'''

_SCALES = {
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


def test_flat_transport_restores_dtypes_and_shapes():
    tree = {
        "a": jnp.arange(6, dtype=jnp.float32).reshape(2, 3),
        "b": (jnp.asarray(1.5, dtype=jnp.float64), jnp.asarray([7.0, 8.0])),
        # NumPy cannot promote this pair on its own.
        "c": (jnp.asarray([0.5], jnp.bfloat16), jnp.asarray([0.25], jnp.float16)),
    }

    restored = _restore(_flatten(tree), tree)

    for expected, actual in zip(
        jtu.tree_leaves(tree), jtu.tree_leaves(restored), strict=True
    ):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="length differs"):
        _restore(np.zeros(8), tree)
    assert _restore(_flatten({}), {}) == {}


def test_workers_match_in_process_training(tmp_path):
    """Two workers reproduce in-process training for a custom.py model with an
    implicit solver, partial shuffled batches, and a frozen field."""
    custom_py = tmp_path / "custom.py"
    custom_py.write_text(_CUSTOM_PY)
    module = load_custom_module(custom_py).CustomModule(**_SCALES)
    store = TrainingDataStore.from_collection(
        _make_multi_process_collection(4),
        target_variable_order=["biomass"],
        target_source="reactor_components",
    )

    def train(workers):
        return train_collection(
            store,
            reaction_module=module,
            loss_module=_biomass_loss(),
            config=TrainHarnessConfig(
                epochs=3,
                batch_size=3,
                workers=workers,
                learning_rate=1e-2,
                ode_solver=diffrax.Kvaerno5(),
            ),
        )

    in_process, pooled = train(1), train(2)

    assert pooled.batch_process_names_by_step == in_process.batch_process_names_by_step
    np.testing.assert_allclose(
        pooled.mean_loss_by_step, in_process.mean_loss_by_step, rtol=1e-9
    )
    np.testing.assert_allclose(
        pooled.per_process_loss_by_step, in_process.per_process_loss_by_step, rtol=1e-9
    )
    for expected, actual in zip(
        jtu.tree_leaves(eqx.filter(in_process.trained_wrapper, eqx.is_array)),
        jtu.tree_leaves(eqx.filter(pooled.trained_wrapper, eqx.is_array)),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-12)
    trained = pooled.trained_wrapper.reaction_module
    np.testing.assert_array_equal(trained.offset, module.offset)
    assert not np.array_equal(
        trained.model.layers[0].weight, module.model.layers[0].weight
    )


def _build_scaled_identity(scale):
    def gradient(params, batch_indices, step):
        if int(batch_indices[0]) == 13:
            raise RuntimeError("unlucky process")
        index = batch_indices[0].astype(params.dtype)
        return (index, step), scale * index * params

    return gradient


def _build_failing(scale):
    raise RuntimeError("cannot build")


def test_pool_averages_in_batch_order_and_propagates_worker_errors():
    params = jnp.asarray([1.0, 2.0])
    with GradientWorkerPool(2, _build_scaled_identity, (10.0,), params) as pool:
        outputs, grads = pool.mean_gradient(params, jnp.asarray([3, 1, 2]), 7)

        assert [(int(i), int(step)) for i, step in outputs] == [(3, 7), (1, 7), (2, 7)]
        np.testing.assert_allclose(grads, 10.0 * 2.0 * params)
        with pytest.raises(RuntimeError, match="unlucky process"):
            pool.mean_gradient(params, jnp.asarray([1, 13, 2]), 8)
        # The pool survives a failed job.
        outputs, _ = pool.mean_gradient(params, jnp.asarray([5]), 9)
        assert int(outputs[0][0]) == 5


def test_pool_submits_the_longest_solves_first(monkeypatch):
    params = jnp.asarray([1.0, 2.0])
    with GradientWorkerPool(2, _build_scaled_identity, (10.0,), params) as pool:
        submitted = []
        submit = pool._executor.submit

        def record(job, index, *args):
            submitted.append(index)
            return submit(job, index, *args)

        monkeypatch.setattr(pool._executor, "submit", record)
        pool.mean_gradient(params, jnp.asarray([3, 1, 2]), 0)
        assert submitted == [3, 1, 2]
        assert set(pool._seconds) == {1, 2, 3}

        submitted.clear()
        pool._seconds = {1: 0.1, 2: 0.3, 3: 0.2}
        outputs, _ = pool.mean_gradient(params, jnp.asarray([1, 2, 3, 4]), 1)
        # Process 4 has no time yet.
        assert submitted == [4, 2, 3, 1]
        assert [int(i) for i, _ in outputs] == [1, 2, 3, 4]


def test_pool_start_up_failure_raises_instead_of_hanging():
    params = jnp.asarray([1.0])
    with (
        GradientWorkerPool(2, _build_failing, (1.0,), params) as pool,
        pytest.raises(RuntimeError, match="failed to start or died"),
    ):
        pool.mean_gradient(params, jnp.asarray([0, 1]), 0)


def test_pool_rejects_model_classes_it_cannot_send():
    class Local(eqx.Module):
        weight: jax.Array

    with pytest.raises(TypeError, match="define it in custom.py"):
        GradientWorkerPool(2, _build_failing, (Local(jnp.ones(1)),), jnp.ones(1))
    with pytest.raises(TypeError, match="cannot be pickled: .*lock"):
        GradientWorkerPool(2, _build_failing, (threading.Lock(),), jnp.ones(1))


def test_pool_compiles_in_every_worker_at_start_up():
    # The warm-up solve runs in the initializer: a failing one breaks start-up.
    params = jnp.asarray([1.0])
    with (
        GradientWorkerPool(
            2, _build_scaled_identity, (10.0,), params, warmup_index=13
        ) as pool,
        pytest.raises(RuntimeError, match="failed to start or died"),
    ):
        pool.mean_gradient(params, jnp.asarray([0, 1]), 0)


def _build_uncompilable(scale):
    # Workers build it; compiling it in the parent fails.
    if multiprocessing.parent_process() is None:
        assert len(multiprocessing.active_children()) == 2, "workers start first"
        raise RuntimeError("cannot compile")
    return _build_scaled_identity(scale)


def test_pool_starts_workers_before_compiling_and_cleans_up_after_failure(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(RuntimeError, match="cannot compile"):
        GradientWorkerPool(
            2, _build_uncompilable, (1.0,), jnp.asarray([1.0]), warmup_index=0
        )
    assert multiprocessing.active_children() == []
    assert list(tmp_path.iterdir()) == []


def _build_with_a_killed_worker(directory):
    if multiprocessing.parent_process() is not None:
        Path(directory, str(multiprocessing.current_process().pid)).touch()
        return _build_scaled_identity(1.0)
    # The parent compiles: kill a worker that already waits for it, as the
    # system does when memory runs out.
    while len(list(Path(directory).iterdir())) < 2:
        time.sleep(0.05)
    time.sleep(1.0)
    worker = multiprocessing.active_children()[0]
    worker.kill()
    worker.join()
    return _build_scaled_identity(1.0)


def test_pool_worker_killed_during_the_compile_does_not_hang(tmp_path):
    raised = []

    def run():
        params = jnp.asarray([1.0])
        try:
            with GradientWorkerPool(
                2, _build_with_a_killed_worker, (str(tmp_path),), params, warmup_index=0
            ) as pool:
                pool.mean_gradient(params, jnp.asarray([0]), 0)
        except RuntimeError as exc:
            raised.append(str(exc))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=60.0)
    assert not thread.is_alive(), "the pool hangs"
    assert "failed to start or died" in raised[0]


def _jitted_gradient(params, batch_indices, step, *, scale):
    # An Equinox runtime check puts a host callback into the executable.
    params = eqx.error_if(params, step < 0, "negative step")
    index = batch_indices[0].astype(params.dtype)
    return (index, step), scale * index * params


def test_parent_compiled_executable_runs_without_compiling():
    params = jnp.asarray([1.0, 2.0])
    gradient = partial(eqx.filter_jit(_jitted_gradient), scale=jnp.asarray(10.0))
    executable = _compile(gradient, params, 0)
    assert executable is not None
    loaded = _load(
        partial(eqx.filter_jit(_jitted_gradient), scale=jnp.asarray(10.0)), executable
    )
    # The pool sends int32 indices and steps, as compiled.
    index, step = jnp.asarray([3], dtype=jnp.int32), jnp.asarray(7, dtype=jnp.int32)
    expected = gradient(params, index, step)
    actual = loaded(params, index, step)
    for e, a in zip(jtu.tree_leaves(expected), jtu.tree_leaves(actual), strict=True):
        np.testing.assert_array_equal(a, e)
    with pytest.raises(Exception, match="negative step"):
        loaded(params, index, -step)
    # Plain functions cannot be compiled ahead: the workers compile them.
    assert _compile(_build_scaled_identity(10.0), params, 0) is None
