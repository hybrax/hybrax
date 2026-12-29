import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybrax.train import BoundedParameter, frozen_field, trainable_field
from hybrax.train.model_api import partition_trainable
from hybrax.train.serialization import load_trained_wrapper, save_model


class _Holder(eqx.Module):
    trained: BoundedParameter = trainable_field()
    fixed: BoundedParameter = frozen_field()
    untagged: BoundedParameter


def _holder(trained=0.5):
    return _Holder(
        trained=BoundedParameter(trained, (1e-3, 10.0), log=True),
        fixed=BoundedParameter(1.0, (0.0, 2.0)),
        untagged=BoundedParameter(1.0, (0.0, 2.0)),
    )


@pytest.mark.parametrize(
    ("value", "bounds", "log"),
    [
        (307.5, (300.0, 315.0), False),
        (-0.25, (-1.0, 3.0), False),
        (1e-9, (1e-12, 1e-5), True),
        ([1e-6, 0.3, 50.0], (1e-8, 1e2), True),
    ],
)
def test_value_round_trips_and_is_strong_float64(value, bounds, log):
    parameter = BoundedParameter(value, bounds, log=log)

    np.testing.assert_allclose(parameter.value, value, rtol=1e-12)
    assert parameter.unconstrained.dtype == jnp.float64
    assert not parameter.unconstrained.weak_type


def test_log_space_spreads_the_unconstrained_range_over_decades():
    # The unconstrained midpoint is the geometric mean of the bounds with log=True
    # and the arithmetic mean without.
    midpoint = BoundedParameter(1.0, (1e-4, 1e4), log=True).unconstrained
    np.testing.assert_allclose(midpoint, 0.0, atol=1e-12)
    np.testing.assert_allclose(
        BoundedParameter(1.0, (1e-4, 1e4)).unconstrained, -9.21, atol=0.01
    )


@pytest.mark.parametrize("log", [False, True])
def test_any_unconstrained_value_maps_inside_the_bounds(log):
    parameter = BoundedParameter(1.0, (1e-3, 10.0), log=log)
    extreme = eqx.tree_at(
        lambda p: p.unconstrained, parameter, jnp.linspace(-1e3, 1e3, 2001)
    )

    values = extreme.value
    assert np.all((values >= 1e-3 * (1 - 1e-15)) & (values <= 10.0 * (1 + 1e-15)))
    assert np.all(np.diff(values) >= 0)


@pytest.mark.parametrize(
    ("value", "bounds", "log"),
    [
        (0.0, (0.0, 1.0), False),
        (1.0, (0.0, 1.0), False),
        (2.0, (0.0, 1.0), False),
        (0.5, (1.0, 0.0), False),
        (0.5, (0.0, np.inf), False),
        (0.5, (0.0, 1.0), True),
        ([0.5, 1.5], (0.0, 1.0), False),
    ],
)
def test_invalid_values_or_bounds_raise(value, bounds, log):
    with pytest.raises(ValueError):
        BoundedParameter(value, bounds, log=log)


def test_field_tags_decide_trainability():
    trainable, _ = partition_trainable(_holder())

    assert trainable.trained.unconstrained is not None
    assert trainable.fixed.unconstrained is None
    assert trainable.untagged.unconstrained is None


@pytest.mark.parametrize("log", [False, True])
def test_gradient_flows_through_the_sigmoid(log):
    low, high = 1e-3, 10.0
    module = BoundedParameter(0.5, (low, high), log=log)

    @eqx.filter_jit
    @eqx.filter_value_and_grad
    def loss(parameter):
        return parameter.value

    _, grad = loss(module)

    s = jax.nn.sigmoid(module.unconstrained)
    span = np.log(high / low) * 0.5 if log else high - low
    np.testing.assert_allclose(grad.unconstrained, span * s * (1 - s), rtol=1e-12)


def test_checkpoints_store_only_the_unconstrained_value(tmp_path):
    trained = eqx.tree_at(
        lambda m: m.trained.unconstrained, _holder(), jnp.asarray(1.25)
    )
    save_model(trained, tmp_path / "params.eqx")

    # The template's bounds, not the saved ones, give the loaded value its meaning.
    template = _Holder(
        trained=BoundedParameter(2.0, (1e-2, 100.0)),
        fixed=BoundedParameter(1.0, (0.0, 2.0)),
        untagged=BoundedParameter(1.0, (0.0, 2.0)),
    )
    loaded = load_trained_wrapper(tmp_path / "params.eqx", template=template)

    assert loaded.trained.unconstrained == 1.25
    np.testing.assert_allclose(
        loaded.trained.value, 1e-2 + jax.nn.sigmoid(1.25) * (100.0 - 1e-2)
    )
