"""CPU worker processes that compute per-process gradients for one training run.

``parallel.workers_per_run > 1`` spreads the ODE solves of one optimizer update over
spawned computer processes. The parent keeps the optimizer, checkpoints, and
holdout evaluation. Per update it sends every worker the same parameters,
collects one loss and gradient per batch process, averages them in batch
order, and applies a single optimizer update.

Each worker receives the parent's prepared training context once, as a pickle.
The parent compiles the gradient of a one-process batch once and sends the
executable along, so the workers do not each trace and compile it again (on a
laptop they would all compile at once on the same few cores). The workers start
before that compile, so their imports run alongside it. Context and executable go
through temporary files, not the process start: a spawn start sends its arguments
through a pipe and waits until the new process has read them, after its imports, so
workers would start one after another. ``cloudpickle`` sends lambdas and JAX
functions by value. Model classes are sent by reference, so
they must come from ``custom.py`` (re-imported in each worker) or another
importable module, not from a script's ``__main__``, a notebook or a function.
"""

from __future__ import annotations

import ctypes
import gc
import io
import logging
import math
import multiprocessing
import pickle
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Self

import cloudpickle
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from diffrax._root_finder._with_tols import use_stepsize_tol
from equinox import _compile_utils, _jit
from equinox._module._flatten import MISSING
from jax.experimental import serialize_executable
from jaxlib import lapack

from .utils import CUSTOM_MODULE_NAME, load_custom_module

logger = logging.getLogger(__name__)

# Set by ``_initialize`` in each worker: the compiled gradient, the parameter
# template for the flat transport, and whether the first job has run.
_WORKER: dict[str, Any] = {}


class _Pickler(cloudpickle.Pickler):
    def persistent_id(self, obj):
        # Diffrax and Equinox test these markers by identity, so send a
        # reference to the singleton instead of a copy.
        if obj is use_stepsize_tol:
            return "use_stepsize_tol"
        return "eqx_missing" if obj is MISSING else None

    def reducer_override(self, obj):
        # cloudpickle would send classes from ``__main__`` or a function body
        # by value, but Equinox does not register the fields of a class rebuilt
        # that way, so the worker would see a model without its arrays.
        if (
            isinstance(obj, type)
            and issubclass(obj, eqx.Module)
            and (obj.__module__ == "__main__" or "<locals>" in obj.__qualname__)
        ):
            raise TypeError(
                f"{obj.__qualname__} is defined in a script, notebook or function; "
                "define it in custom.py or another importable module"
            )
        return super().reducer_override(obj)


class _Unpickler(pickle.Unpickler):
    def persistent_load(self, pid):
        return {"use_stepsize_tol": use_stepsize_tol, "eqx_missing": MISSING}[pid]


def _dumps(obj) -> bytes:
    buffer = io.BytesIO()
    _Pickler(buffer).dump(obj)
    return buffer.getvalue()


def _flatten(tree) -> np.ndarray:
    """Concatenate all array leaves into one float64 host vector.

    float64 holds every float dtype exactly and avoids NumPy's missing
    promotions (e.g. bfloat16 with float16); :func:`_restore` casts back.
    """
    leaves = [
        np.asarray(leaf, dtype=np.float64).ravel() for leaf in jtu.tree_leaves(tree)
    ]
    # A fully frozen model has no trainable leaves.
    return np.concatenate(leaves) if leaves else np.zeros(0)


def _restore(flat: np.ndarray, template):
    """Inverse of :func:`_flatten`, with the dtypes and shapes of ``template``."""
    leaves, treedef = jtu.tree_flatten(template)
    if flat.size != sum(leaf.size for leaf in leaves):
        raise ValueError("flat vector length differs from the parameter template")
    restored, offset = [], 0
    for leaf in leaves:
        chunk = flat[offset : offset + leaf.size]
        restored.append(jnp.asarray(chunk, dtype=leaf.dtype).reshape(leaf.shape))
        offset += leaf.size
    return jtu.tree_unflatten(treedef, restored)


def _trim_memory() -> None:
    """Return free allocator pages to the OS (glibc only; a no-op elsewhere)."""
    gc.collect()
    if sys.platform == "linux":
        trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if trim is not None:
            trim(0)


class _ExecutablePickler(cloudpickle.Pickler):
    """JAX's executable pickler, but sending host callbacks (Equinox runtime
    errors) by value, as they are local functions."""

    device_types = serialize_executable._JaxPjrtPickler.device_types
    client_types = serialize_executable._JaxPjrtPickler.client_types
    persistent_id = serialize_executable._JaxPjrtPickler.persistent_id


class _ExecutableUnpickler(serialize_executable._JaxPjrtUnpickler):
    """Leaves the executable serialised: :func:`_load` loads it with its callbacks."""

    def persistent_load(self, pid):
        return pid[1] if pid[0] == "exec" else super().persistent_load(pid)


def _compile(gradient, params, index: int) -> bytes | None:
    """Compile ``gradient`` for a one-process batch and serialise it.

    ``gradient`` must be a ``functools.partial`` of an ``eqx.filter_jit``
    function, as Hybrax builds it. Returns None for anything else, or if the
    executable cannot be serialised; the workers then compile themselves.
    Follows ``jax.experimental.serialize_executable.serialize``, which cannot
    send host callbacks.
    """
    if not (isinstance(gradient, partial) and hasattr(gradient.func, "lower")):
        return None
    compiled = (
        gradient.func.lower(
            params,
            jnp.asarray([index], dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            **gradient.keywords,
        )
        .compile()
        .compiled
    )
    unloaded = compiled._executable._unloaded_executable
    args_info_flat, in_tree = jtu.tree_flatten(compiled.args_info)
    buffer = io.BytesIO()
    try:
        if compiled._params.const_args or (unloaded.mut and unloaded.mut.in_mut):
            raise ValueError("constant or mutable arguments")
        _ExecutablePickler(buffer).dump((unloaded, args_info_flat, compiled._no_kwargs))
        return _dumps((buffer.getvalue(), in_tree, compiled.out_tree))
    except (pickle.PicklingError, AttributeError, TypeError, ValueError) as exc:
        logger.warning("workers compile the gradient themselves: %s", exc)
        return None


def _load(gradient, executable: bytes):
    """``gradient`` (see :func:`_compile`) running the parent's executable.

    Follows ``jax.experimental.serialize_executable.deserialize_and_load``, but
    loads the executable with its host callbacks, as JAX does when it shares an
    executable between hosts; without them a runtime error crashes the worker.
    """
    # LAPACK kernels (implicit solvers) are set up while lowering, which never
    # happens here; ``jax.export`` deserialisation does the same.
    lapack._lapack.initialize()
    serialized, in_tree, out_tree = _Unpickler(io.BytesIO(executable)).load()
    backend = jax.devices("cpu")[0].client
    unloaded, args_info_flat, no_kwargs = _ExecutableUnpickler(
        io.BytesIO(serialized), backend
    ).load()
    unloaded.xla_executable = backend.deserialize_executable(
        unloaded.xla_executable, unloaded.device_list, None, unloaded.host_callbacks
    )
    compiled = jax.stages.Compiled(
        unloaded.load(),
        [],
        in_tree.unflatten(args_info_flat),
        out_tree,
        no_kwargs=no_kwargs,
    )
    jitted = gradient.func
    info = (
        jitted._signature,
        jitted._dynamic_fun,
        jitted._static_fun,
        jitted.donate_first,
        jitted.donate_rest,
    )
    return partial(
        _compile_utils.Compiled(compiled, info, _jit._preprocess, _jit._postprocess),
        **gradient.keywords,
    )


def _initialize(
    custom_py: str | None, directory: str, warmup_index: int | None, compiled
) -> None:
    """Worker start-up: rebuild the parent's context and the gradient function.

    ``directory`` holds the pickled context and, once ``compiled`` is released, the
    parent's executable (or None). Without an executable file the parent failed and is
    shutting down. With the executable, nothing is compiled here. Otherwise, with
    ``warmup_index``, compile the gradient now by solving that process once; without it,
    each worker compiles on its first job, the free, already compiled workers then take
    most jobs, so the others reach their first job, and every update waits for their
    compile, one update after another.
    """
    if custom_py is not None:
        # The payload refers to custom classes by module name.
        load_custom_module(custom_py)
    payload = Path(directory, "context").read_bytes()
    build_gradient, context, params = _Unpickler(io.BytesIO(payload)).load()
    gradient = build_gradient(*context)
    while not compiled.acquire(timeout=1.0):
        if not multiprocessing.parent_process().is_alive():
            raise RuntimeError("the training process died")
    executable_path = Path(directory, "executable")
    if not executable_path.exists():
        return
    executable = pickle.loads(executable_path.read_bytes())
    if executable is not None:
        gradient = _load(gradient, executable)
    _WORKER.update(gradient=gradient, params=params, first_job_done=False)
    jax.clear_caches()
    if executable is None and warmup_index is not None:
        _gradient_job(warmup_index, _flatten(params), 0)
    _trim_memory()


def _gradient_job(index: int, flat_params: np.ndarray, step: int):
    """Loss outputs, flat gradient and seconds taken for the batch ``[index]``."""
    start = time.perf_counter()
    outputs, grads = _WORKER["gradient"](
        _restore(flat_params, _WORKER["params"]),
        jnp.asarray([index], dtype=jnp.int32),
        jnp.asarray(step, dtype=jnp.int32),
    )
    result = jax.device_get(outputs), _flatten(grads), time.perf_counter() - start
    if not _WORKER["first_job_done"]:
        # Compilation leaves a lot of free scratch memory behind. Release it
        # once; the compiled function itself stays cached.
        _WORKER["first_job_done"] = True
        _trim_memory()
    return result


class GradientWorkerPool:
    """Persistent worker processes that evaluate one-process gradients.

    Use as a context manager around the training loop::

        with GradientWorkerPool(4, build_gradient, context, params) as pool:
            outputs, grads = pool.mean_gradient(params, batch_indices, step)

    ``build_gradient(*context)`` runs once in every worker and must return a
    function ``(params, batch_indices, step) -> (outputs, grads)``, where
    ``grads`` has the structure of ``params``. It has to be a module-level
    function, and ``context`` and ``params`` have to be picklable.
    """

    def __init__(
        self,
        workers: int,
        build_gradient: Callable,
        context: tuple,
        params,
        warmup_index: int | None = None,
    ) -> None:
        if jax.default_backend() != "cpu":
            raise ValueError("parallel.workers_per_run > 1 is only supported on CPU")
        try:
            payload = _dumps((build_gradient, context, params))
        except Exception as exc:
            raise TypeError(
                "parallel.workers_per_run > 1 must send the model to workers, but "
                f"it cannot be pickled: {exc}"
            ) from exc
        custom_module = sys.modules.get(CUSTOM_MODULE_NAME)
        self._directory = TemporaryDirectory(prefix="hybrax-workers-")
        Path(self._directory.name, "context").write_bytes(payload)
        mp_context = multiprocessing.get_context("spawn")
        # Not an Event: its set() blocks forever if a waiting worker was killed.
        compiled = mp_context.Semaphore(0)
        self._seconds: dict[int, float] = {}  # last solve time per process
        self._executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp_context,
            initializer=_initialize,
            initargs=(
                None if custom_module is None else custom_module.__file__,
                self._directory.name,
                warmup_index,
                compiled,
            ),
        )
        try:
            # The executor starts one process per job while none is idle.
            for _ in range(workers):
                self._executor.submit(int)
            # Compile once here instead of in every worker (see the module docstring).
            executable = (
                None
                if warmup_index is None
                else _compile(build_gradient(*context), params, warmup_index)
            )
            Path(self._directory.name, "executable").write_bytes(
                pickle.dumps(executable)
            )
        except BaseException:
            for _ in range(workers):
                compiled.release()
            self._executor.shutdown(cancel_futures=True)
            self._directory.cleanup()
            raise
        for _ in range(workers):
            compiled.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, *_exc) -> None:
        # After an error, hand it on at once instead of waiting for the solves
        # that are still running; their workers exit once those finish. Killing
        # the workers instead can deadlock the executor when one of them is in
        # the middle of sending a result.
        self._executor.shutdown(wait=exc_type is None, cancel_futures=True)
        self._directory.cleanup()

    def mean_gradient(self, params, batch_indices, step) -> tuple[list, Any]:
        """Evaluate every batch process at the same ``params`` and ``step``.

        Returns the per-process ``outputs`` in batch order and the mean of the
        per-process gradients. A failing or dying worker raises here.
        """
        flat_params = _flatten(params)
        indices = [int(index) for index in np.asarray(batch_indices)]
        # Longest solves first (new processes before all), so that no worker starts
        # a long one while the others run out of work.
        order = sorted(
            range(len(indices)),
            key=lambda i: self._seconds.get(indices[i], math.inf),
            reverse=True,
        )
        try:
            futures = {
                i: self._executor.submit(
                    _gradient_job, indices[i], flat_params, int(step)
                )
                for i in order
            }
            # Collect in batch order, whatever order the workers finish in.
            results = [futures[i].result() for i in range(len(indices))]
        except BrokenProcessPool as exc:
            raise RuntimeError(
                "a gradient worker process failed to start or died. A start-up "
                "error is printed above (e.g. custom.py failing to import in a "
                "fresh process); otherwise the machine may have run out of "
                "memory, since every worker holds its own copy of the model "
                "and data"
            ) from exc
        for index, (_, _, seconds) in zip(indices, results, strict=True):
            self._seconds[index] = seconds
        mean_grads = np.mean([grads for _, grads, _ in results], axis=0)
        return [outputs for outputs, _, _ in results], _restore(mean_grads, params)
