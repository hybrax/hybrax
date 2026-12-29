"""Fixed-position indexing is rewritten to slices with the same values and gradients."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybrax.train._static_indexing import with_static_indexing

IDX = jnp.array([1, 0, 3, 4, -1])
X = jnp.array([0.3, -1.2, 2.5, 0.7, -0.4, 1.9])


def _bounded(x):
    return jax.nn.softplus(x) * jax.nn.relu(x - 0.1)


class _Net(eqx.Module):
    mlp: eqx.nn.MLP
    idx: jax.Array

    def __call__(self, x):
        rates = self.mlp(x[self.idx])
        return jnp.zeros(4).at[jnp.array([2, 0, 3])].set(rates)


REWRITTEN = {
    "add_scalar": lambda x: x.at[1].add(x[0] * x[1]),
    "take": lambda x: jnp.take(x, IDX) ** 2,
    "index_array": lambda x: jnp.sin(x)[IDX],
    "numpy_index": lambda x: x[np.array([4, 2])] * x[0],
    "scalar_index": lambda x: x[IDX[2]] * x,
    "mask": lambda x: x[np.array([True, False, True, True, False, False])] ** 3,
    "matrix_rows": lambda x: (x.reshape(3, 2) ** 2)[jnp.array([2, 0])],
    "matrix_column": lambda x: jnp.outer(x, x)[:, jnp.array([3, 1])],
    "set": lambda x: jnp.zeros(8).at[IDX].set(x[:5] ** 2),
    "set_scalar": lambda x: x.at[2].set(x[0] * x[1]),
    "set_twice": lambda x: x.at[jnp.array([2, 2])].set(x[:2] ** 2),
    "set_out_of_bounds": lambda x: x.at[jnp.array([1, 9])].set(x[:2] ** 2),
    "add": lambda x: x.at[IDX].add(x[:5] ** 2),
    "add_constant": lambda x: x.at[1].add(5.0),
    "set_constant": lambda x: (x**2).at[IDX].set(3.0),
    "in_jit": lambda x: jax.jit(lambda y: _bounded(y)[IDX])(x),
    "indexed_index": lambda x: x[IDX[jnp.array([2, 0])]] ** 2,
    "sorted_index": lambda x: x[jnp.argsort(IDX)] ** 2,
    "module": _Net(eqx.nn.MLP(5, 3, 4, 1, key=jax.random.key(0)), IDX),
}
KEPT = {
    "computed_index": lambda x: x[jnp.argmax(x)] * x,
    "computed_set": lambda x: x.at[jnp.argmax(x)].set(0.0),
    "add_twice": lambda x: x.at[jnp.array([2, 2])].add(x[:2] ** 2),
    "take_out_of_bounds": lambda x: jnp.take(x, jnp.array([1, 9])),
    "index_out_of_bounds": lambda x: x[jnp.array([1, 9])],
    "checked_index": lambda x: x[eqx.error_if(IDX, IDX > 99, "bad index")],
    "many_slices": lambda x: jnp.tile(x, 20)[jnp.arange(0, 120, 2)],
    "random": lambda x: x * jax.random.normal(jax.random.key(0), x.shape),
    "in_control_flow": lambda x: jax.lax.cond(
        x[0] > 0, lambda y: y[IDX], lambda y: y[:5], x
    ),
}


def _loss(fn):
    return lambda x: jnp.sum(jnp.sin(fn(x)))


def _scatters(fn, x):
    text = jax.jit(jax.grad(_loss(fn))).lower(x).as_text()
    return text.count("stablehlo.scatter")


@pytest.mark.parametrize("name", [*REWRITTEN, *KEPT])
def test_same_values_and_gradients(name):
    module = (REWRITTEN | KEPT)[name]
    fn = lambda x: module(x)
    new = with_static_indexing(fn)
    batch = jnp.stack([X, -X, 2 * X])
    for transform, x in ((jax.jit, X), (lambda f: jax.jit(jax.vmap(f)), batch)):
        np.testing.assert_allclose(
            transform(new)(x), transform(fn)(x), rtol=1e-14, atol=0, equal_nan=True
        )
    np.testing.assert_allclose(
        jax.jit(jax.grad(_loss(new)))(X),
        jax.jit(jax.grad(_loss(fn)))(X),
        rtol=1e-14,
        atol=1e-15,
        equal_nan=True,
    )


@pytest.mark.parametrize("name", REWRITTEN)
def test_no_scatter_in_gradient(name):
    assert _scatters(with_static_indexing(REWRITTEN[name]), X) == 0


def test_plain_code_is_unchanged():
    fn = lambda x: _bounded(x) @ x
    before, after = (str(jax.make_jaxpr(f)(X)) for f in (fn, with_static_indexing(fn)))
    assert before == after


def test_keeps_structure_and_none_leaves():
    fn = lambda x, extra: {"a": x[IDX], "b": None, "c": (extra["k"], 2.0)}
    out = jax.jit(with_static_indexing(fn))(X, {"k": X, "none": None})
    assert out["b"] is None
    np.testing.assert_array_equal(out["a"], X[IDX])
    np.testing.assert_array_equal(out["c"][0], X)


def test_apply_at_fixed_positions():
    # JAX has no gradient for .apply; only the values can be compared.
    fn = lambda x: x.at[IDX].apply(jnp.sin)
    np.testing.assert_array_equal(jax.jit(with_static_indexing(fn))(X), jax.jit(fn)(X))


def test_callbacks_run_on_every_call():
    calls = []

    def count(i):
        calls.append(1)
        return np.asarray(i)

    def fn(x):
        jax.debug.callback(lambda: calls.append(1))
        return x[jax.pure_callback(count, IDX, IDX)]

    compiled = jax.jit(with_static_indexing(fn))
    for _ in range(3):
        compiled(X)
    jax.effects_barrier()
    assert len(calls) == 6


def test_add_keeps_negative_zero():
    fn = with_static_indexing(lambda x: x.at[1].add(5.0))
    assert np.signbit(jax.jit(fn)(jnp.array([-0.0, 1.0])))[0]


def test_eager_call_runs_the_function_itself():
    fn = with_static_indexing(lambda x: x[IDX] if x[0] > 0 else x)
    np.testing.assert_array_equal(fn(X), X[IDX])
