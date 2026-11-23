"""Tutorial 4: a reaction module and scale estimation for demo_batch.

Two hooks, nothing else. Everything not defined here keeps its default.
`config.custom.estimate_scales` switches the scale hook between data-driven
scales and all-ones scales, so the two can be compared on the same network.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hybrax.train import (
    EstimatedScales,
    RateModule,
    ReactionInputs,
    ReactionOutputs,
    trainable_field,
)


# --------------------------------------------------------------------------
# 1. The reaction module: modeled state -> specific rates
# --------------------------------------------------------------------------
class BatchReactionModule(RateModule):
    """One MLP mapping the modeled state to the three specific rates."""

    # `trainable_field()` is what makes these weights visible to the optimizer.
    # Untagged array leaves default to FROZEN.
    mlp: eqx.nn.MLP = trainable_field()

    def __init__(self, *, key, **scale_kwargs):
        # The base class stores every SCALE_* axis; always forward them.
        super().__init__(**scale_kwargs)
        self.mlp = eqx.nn.MLP(
            in_size=self.n_modeled_RMCs,  # biomass, glucose, product
            out_size=self.n_modeled_ReactionOde_rates,  # q_biomass, q_glucose,
            # q_product
            # Far more capacity than three species in a batch need. It is
            # this large on purpose: small networks train acceptably even
            # without scaling, which would hide what scaling does.
            width_size=32,
            depth=3,
            # tanh, as in the built-in default module. It is sometimes more
            # robust in training. With estimated scales, relu works here as well.
            activation=jax.nn.tanh,
            key=key,
        )

    def __call__(self, t, inputs: ReactionInputs) -> ReactionOutputs:
        del t  # this model has no explicit time dependence
        # ReactionOutputs always expects SCL rates. This MLP is trained to emit
        # SCL rates, so return them directly. See the note in the tutorial text.
        return ReactionOutputs(
            SCL_modeled_ReactionOde_rates=self.mlp(inputs.SCL_modeled_RMCs),
            # demo_batch has no modeled feeds, but the field is still required.
            SCL_modeled_Outflows_rates=jnp.zeros(0),
            SCL_modeled_Inflows_rates=jnp.zeros(0),
        )


def build_reaction_module(*, seed, **kwargs):
    scale_kwargs = {k: v for k, v in kwargs.items() if k.startswith("SCALE_")}
    return BatchReactionModule(key=jax.random.key(seed), **scale_kwargs)


# --------------------------------------------------------------------------
# 2. Scale estimation: make every axis O(1)
# --------------------------------------------------------------------------
def estimate_all_scales(runtime_data, target_names, config):
    del target_names
    rhs = runtime_data.rhs_ode
    n_processes = len(runtime_data.process_order)

    # A state scale is just "how big does this species get, anywhere in the data".
    def max_abs_state(name):
        best = 0.0
        for i in range(n_processes):
            _, values = runtime_data.raw_state_trace(i, name)
            if values.size:
                best = max(best, float(np.max(np.abs(values))))
        return max(best, 1e-6)  # floor: never divide by zero

    rmc_scale = {name: max_abs_state(name) for name in rhs.name_modeled_RMCs}

    # Rate scales are estimated from the data too: concentration change divided
    # by the trapezoidal biomass integral, keeping the largest estimate across
    # runs. Peak biomass times duration also works as a simpler estimate of the
    # biomass integral here.
    def rate_scale_for(species):
        per_process = []
        for i in range(n_processes):
            _c_times, c_values = runtime_data.raw_state_trace(i, species)
            x_times, x_values = runtime_data.raw_state_trace(i, "biomass")
            exposure = np.trapezoid(x_values, x_times)
            per_process.append(abs(c_values[-1] - c_values[0]) / max(exposure, 1e-9))
        return max(max(per_process), 1e-9)

    # Rates are named q_<species> here ("q_glucose" -> "glucose").
    rate_scale = [rate_scale_for(name[2:]) for name in rhs.name_modeled_rates]

    # `"custom": {"estimate_scales": false}` in the config keeps every state
    # and rate scale at 1. For demo_batch (1 L, no feeds) that is exactly the
    # all-ones default you would get without this hook.
    if not config.custom.estimate_scales:
        rmc_scale = dict.fromkeys(rmc_scale, 1.0)
        rate_scale = [1.0] * len(rate_scale)

    empty = jnp.zeros(0)  # demo_batch has no feeds and no process variables
    return EstimatedScales(
        SCALE_modeled_RMCs=jnp.asarray([rmc_scale[n] for n in rhs.name_modeled_RMCs]),
        SCALE_modeled_ReactionOde_rates=jnp.asarray(rate_scale),
        SCALE_V_in_cumulative=jnp.asarray(
            max(runtime_data.initial_volume(i) for i in range(n_processes))
        ),
        SCALE_modeled_Inflows_cumulative=empty,
        SCALE_modeled_Inflows_rates=empty,
        SCALE_modeled_Outflows_cumulative=empty,
        SCALE_modeled_Outflows_rates=empty,
        SCALE_controlled_Inflows_cumulative=empty,
        SCALE_controlled_Inflows_rates=empty,
        SCALE_controlled_Outflows_cumulative=empty,
        SCALE_controlled_Outflows_rates=empty,
        SCALE_controlled_PVs=empty,
        SCALE_controlled_Inflows_Cin=jnp.maximum(
            jnp.abs(jnp.asarray(rhs.Cin_controlled_Inflows)), 1.0
        ),
        SCALE_modeled_Inflows_Cin=jnp.maximum(
            jnp.abs(jnp.asarray(rhs.Cin_modeled_Inflows)), 1.0
        ),
    )
