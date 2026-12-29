"""Replace indexing at fixed positions in the reaction module by plain slices.

``x[index_array]``, ``jnp.take`` and ``x.at[index_array].set(...)`` put a scatter
into the solve or its gradient, and one scatter keeps XLA:CPU from compiling the
solver loop as a single function (about 2x slower gradients in worker processes). When
the positions are known while tracing, slices give the same values without it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend.core import Literal
from jax.lax import GatherScatterMode

_INDEXING = ("gather", "scatter", "scatter-add")
_JIT = ("jit", "pjit")
_MAX_SLICES = 32


def with_static_indexing(fn: Callable) -> Callable:
    """Return ``fn`` with its fixed-position indexing expressed as slices.

    Indexing at positions computed from the state, and indexing inside
    ``jax.lax`` control flow, is left as written.
    """

    def call(*args):
        leaves, treedef = jax.tree.flatten(args)
        if all(map(_is_known, leaves)):  # called by hand, nothing to compile
            return fn(*args)
        out_treedef = None

        def flat_fn(*leaves):
            nonlocal out_treedef
            out, out_treedef = jax.tree.flatten(
                fn(*jax.tree.unflatten(treedef, leaves))
            )
            return out

        closed = jax.make_jaxpr(flat_fn)(*leaves)
        out = _evaluate(closed.jaxpr, closed.consts, leaves)
        return jax.tree.unflatten(out_treedef, out)

    return call


def _evaluate(jaxpr, consts, args) -> list[Any]:
    env = dict(zip((*jaxpr.constvars, *jaxpr.invars), (*consts, *args), strict=True))

    def read(var):
        return var.val if isinstance(var, Literal) else env[var]

    for eqn in jaxpr.eqns:
        values = [read(v) for v in eqn.invars]
        name = eqn.primitive.name
        fold = _is_index_arithmetic(eqn, values)
        if name in _JIT and (
            all(map(_is_known, values)) or _has_indexing(eqn.params["jaxpr"].jaxpr)
        ):
            inner = eqn.params["jaxpr"]
            out = _evaluate(inner.jaxpr, inner.consts, values)
        elif (
            name in _INDEXING
            and not fold
            and (new := _as_slices(eqn, *values)) is not None
        ):
            out = [new]
        else:
            subfuns, params = (), eqn.primitive.get_bind_params(eqn.params)
            if isinstance(params, tuple):  # older JAX: (subfuns, params)
                subfuns, params = params
            if fold:
                with jax.ensure_compile_time_eval():
                    out = eqn.primitive.bind(*subfuns, *values, **params)
            else:
                out = eqn.primitive.bind(*subfuns, *values, **params)
            if not eqn.primitive.multiple_results:
                out = [out]
        env.update(zip(eqn.outvars, out, strict=True))
    return [read(v) for v in jaxpr.outvars]


def _has_indexing(jaxpr) -> bool:
    return any(
        eqn.primitive.name in _INDEXING
        or (eqn.primitive.name in _JIT and _has_indexing(eqn.params["jaxpr"].jaxpr))
        for eqn in jaxpr.eqns
    )


def _is_known(value) -> bool:
    return not isinstance(value, jax.core.Tracer)


def _is_index_arithmetic(eqn, values) -> bool:
    """Integer or boolean results of known values, e.g. wrapping negative indices."""
    if not all(map(_is_known, values)):
        return False
    if (  # user callbacks, also inside control flow, must run with the solve
        eqn.effects
        or eqn.primitive.name == "pure_callback"
        or any(hasattr(p, "eqns") for p in jax.tree.leaves(eqn.params))
    ):
        return False
    return all(
        jnp.issubdtype(v.aval.dtype, jnp.integer) or v.aval.dtype == bool
        for v in eqn.outvars
    )


def _as_slices(eqn, x, indices, updates=None):
    """The equation's result from static slices, or None to keep it as written.

    Running the same indexing on element numbers instead of values tells which
    element ends up where.
    """
    if not _is_known(indices):
        return None
    x_numbers = np.arange(x.size).reshape(x.shape)
    if eqn.primitive.name == "gather":
        options = {**eqn.params, "fill_value": -1}
        if options["mode"] == GatherScatterMode.PROMISE_IN_BOUNDS:
            options["mode"] = GatherScatterMode.FILL_OR_DROP  # to find them
        source = _known(jax.lax.gather, x_numbers, indices, **options)
        if (source < 0).any():  # out of bounds: keep JAX's value and gradient
            return None
        return _take(x, source)

    options = {
        key: eqn.params[key]
        for key in ("dimension_numbers", "indices_are_sorted", "unique_indices", "mode")
    }
    numbers = np.arange(updates.size).reshape(updates.shape)
    if eqn.primitive.name == "scatter":
        if eqn.params["update_jaxpr"] is not None:  # x.at[...].apply(f)
            return None
        source = _known(
            jax.lax.scatter, x_numbers, indices, x.size + numbers, **options
        )
        return _take(jnp.concatenate([jnp.ravel(x), jnp.ravel(updates)]), source)
    nothing = np.zeros_like(x_numbers)
    ones = np.ones_like(numbers)
    if (_known(jax.lax.scatter_add, nothing, indices, ones, **options) > 1).any():
        return None  # several updates of one element must be summed
    source = _known(jax.lax.scatter, nothing, indices, 1 + numbers, **options)
    zero = jnp.full(1, -0.0, updates.dtype)  # x + -0.0 is x, also for x = -0.0
    added = _take(jnp.concatenate([zero, jnp.ravel(updates)]), source)
    return None if added is None else x + added


def _known(indexing, x, indices, *updates, **options) -> np.ndarray:
    with jax.ensure_compile_time_eval():
        arrays = map(jnp.asarray, (x, indices, *updates))
        return np.asarray(indexing(*arrays, **options))


def _take(x, source):
    """``x.ravel()[source]`` as concatenated slices; None if there are too many."""
    flat = source.ravel()
    if flat.size == 0:
        return None
    runs = np.split(flat, np.flatnonzero(np.diff(flat) != 1) + 1)
    if len(runs) > _MAX_SLICES:
        return None
    x = jnp.ravel(x)
    parts = [jax.lax.slice_in_dim(x, int(run[0]), int(run[-1]) + 1) for run in runs]
    return jnp.concatenate(parts).reshape(source.shape)
