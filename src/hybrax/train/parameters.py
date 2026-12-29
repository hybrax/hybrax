"""Trainable parameters that stay inside physical bounds."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


class BoundedParameter(eqx.Module):
    """A parameter whose physical value stays between two bounds.

    Build it from a physical starting value, tag the field that holds it with
    ``trainable_field()`` like any other parameter, and read the physical value
    with ``.value``::

        class Monod(RateModule):
            mu_max: BoundedParameter = trainable_field()

            def __init__(self, **scale_kwargs):
                super().__init__(**scale_kwargs)
                self.mu_max = BoundedParameter(0.1, (1e-4, 2.0), log=True)

            def __call__(self, t, inputs):
                mu = self.mu_max.value * ...

    The optimizer updates ``unconstrained``, and a sigmoid maps it between the
    bounds, so one learning rate suits parameters of very different magnitudes.
    With ``log=True`` the sigmoid interpolates between the logarithms of the
    bounds: use it for positive parameters whose bounds span orders of magnitude.
    The gradient vanishes towards either bound, so start well inside.

    ``value`` may be an array; its elements then share the bounds. ``bounds`` and
    ``log`` are static, so checkpoints store only ``unconstrained`` and the bounds
    come from the copy of ``custom.py`` bundled with the checkpoint.
    """

    unconstrained: jax.Array
    bounds: tuple[float, float] = eqx.field(static=True)
    log: bool = eqx.field(static=True)

    def __init__(
        self,
        value: float | jax.Array,
        bounds: tuple[float, float],
        *,
        log: bool = False,
    ):
        low, high = map(float, bounds)
        if not (0.0 if log else -np.inf) < low < high < np.inf:
            raise ValueError(
                f"bounds must be finite and increasing, and positive with log=True; "
                f"got {bounds} with log={log}"
            )
        # A float64 (not weakly typed) leaf keeps its type across optimizer updates.
        value = jnp.asarray(value, dtype=jnp.float64)
        if not np.all((low < value) & (value < high)):
            raise ValueError(f"value {value} must lie strictly inside {bounds}")
        self.bounds = (low, high)
        self.log = log
        if log:
            low, high, value = np.log(low), np.log(high), jnp.log(value)
        fraction = (value - low) / (high - low)
        self.unconstrained = jnp.log(fraction) - jnp.log1p(-fraction)

    @property
    def value(self) -> jax.Array:
        """The physical value, between ``bounds`` up to rounding."""
        low, high = np.log(self.bounds) if self.log else self.bounds
        value = low + jax.nn.sigmoid(self.unconstrained) * (high - low)
        return jnp.exp(value) if self.log else value
