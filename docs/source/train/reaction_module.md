# The Reaction Module

> The object that predicts biological rates inside the ODE solve: the half of the model
> that is actually yours. On real data, the default MLP is rarely what you want.

## What it is

The docs call it the reaction module, after the `build_reaction_module` hook that
creates it. In code it is a subclass of `RateModule` (itself an `eqx.Module`), with one
required method:

```python
def __call__(self, t: jax.Array, inputs: ReactionInputs) -> ReactionOutputs
```

It is called *inside* the solve, at every step the solver takes. It reads the current
state and controls, and returns the rates. Everything else (the mass balance, the
dilution, the events) is hybrax.format's.

```python
from hybrax.train import (
    RateModule, ReactionInputs, ReactionOutputs, trainable_field,
)

class MyReactionModule(RateModule):
    mlp: eqx.nn.MLP = trainable_field()

    def __init__(self, *, key, **scale_kwargs):
        super().__init__(**scale_kwargs)       # always; the base owns the scales
        self.mlp = eqx.nn.MLP(
            in_size=self.n_modeled_RMCs,
            out_size=self.n_modeled_ReactionOde_rates,
            width_size=32, depth=2, key=key,
        )

    def __call__(self, t, inputs):
        del t
        return ReactionOutputs(
            SCL_modeled_ReactionOde_rates=self.mlp(inputs.SCL_modeled_RMCs),
            SCL_modeled_Inflows_rates=jnp.zeros(self.n_modeled_Inflows),
            SCL_modeled_Outflows_rates=jnp.zeros(self.n_modeled_Outflows),
        )
```

A complete, runnable version is in [Tutorial 4](../tutorials/04_your_first_custom_py.md).

## The hook

**Fires:** at training setup, after `estimate_all_scales`.
**Signature:** `(*, target_names, process_names, config, seed, training_parent_collection, **scale_kwargs) -> RateModule`
**Default:** `DefaultReactionModule`, a 2-layer MLP.
**Type-checked:** returning something that is not a `RateModule` raises `TypeError`.

```python
def build_reaction_module(*, seed, **kwargs):
    scale_kwargs = {k: v for k, v in kwargs.items() if k.startswith("SCALE_")}
    return MyReactionModule(key=jax.random.key(seed), **scale_kwargs)
```

`scale_kwargs` carries the `SCALE_*` axes produced by
[`estimate_all_scales`](scaling.md). Forward them to `super().__init__`: the reaction
module is the **single source of truth** for every scale in `hybrax.train`, and the wrapper,
trainer and loss module all read them off it.

## What you get in `ReactionInputs`

Every field is in SCL space, except those named `RAW_*`. Stop guessing at shapes, ask:

```python
hxt.print_reaction_schema(wrapper)
```

which prints each axis with its shape *and its biological names*, so you know that index
0 of `SCL_modeled_RMCs` is biomass. `hybrax train --config train-config.json --dry-run`
prints the same table before any training. There is a worked example in
[Tutorial 4](../tutorials/04_your_first_custom_py.md#check-the-setup-before-training).

| Field | What it is |
|---|---|
| `SCL_modeled_RMCs` | The modeled concentrations: usually your main features. |
| `SCL_modeled_PVs` | Modeled process variables. |
| `SCL_modeled_V` | Reactor volume (scalar). |
| `RAW_modeled_V` | The same volume in physical units. |
| `SCL_controlled_PVs` | Controlled process variables at this `t`: pH, temperature, DO. Real inputs to the biology. |
| `SCL_controlled_Inflows_rates` | Current flow rate of each controlled feed. |
| `SCL_controlled_Inflows_cumulative` | Cumulative volume delivered so far. |
| `SCL_controlled_Inflows_Cin` | Feed composition matrix (feeds × species). |
| `SCL_modeled_Inflows_*` | The same, for feeds the model itself predicts. |

`t` is passed separately. Most models ignore it: an explicit time dependence is a model
that knows what hour it is, which is rarely what you mean.

For individual modeled RMCs, modeled PVs, or controlled PVs (including static
values), look them up by biological name instead of storing integer indices:

```python
S = inputs.raw("glucose")             # physical value, before scaling or clipping
T_scl = inputs.scaled("temperature")  # same scalar as indexing SCL_controlled_PVs
```

Names are resolved in Python at trace time, so they lower to the same compiled
code as integer indexing. Unknown names raise `KeyError`. Flows are not looked
up by name because a flow can mean either a cumulative volume or a flow rate;
index the `SCL_*_cumulative` or `SCL_*_rates` arrays explicitly. The reactor volume
is not looked up by name either, since an RMC or PV may itself be called `V`: read
`inputs.RAW_modeled_V` for the physical volume and `inputs.SCL_modeled_V` for the
scaled one.

## What you must return

```python
ReactionOutputs(
    SCL_modeled_ReactionOde_rates=...,   # (n_modeled_ReactionOde_rates,)
    SCL_modeled_Inflows_rates=...,            # (n_modeled_Inflows,)
    SCL_modeled_Outflows_rates=...,           # (n_modeled_Outflows,)
)
```

:::{admonition} All three fields are required, even when empty
:class: warning
There is no default for `SCL_modeled_Inflows_rates` or `SCL_modeled_Outflows_rates`. A
process with no modeled feeds or outflows still needs `jnp.zeros(0)` for each. Omitting
either is a `TypeError` at the first solve: not at import, so it surfaces a few seconds
into a run.
:::

The rate vector is **flat and positional**, aligned with `rhs_ode.name_modeled_rates`: 
not a dict, not a `(q, r)` tuple. Its order is the insertion order of
`ReactionOde.rates`.

:::{admonition} Modeled feed rates must be non-negative
:class: warning
Nothing enforces it. A feed pump cannot run backwards, so apply your own
`jax.nn.softplus` and do not rely on the optimizer to discover the constraint.
:::

## The SCL/RAW convention

The one thing to get right.

**`ReactionOutputs` always expects SCL rates. Compute in whichever space you like, but
return SCL.**

The wrapper unscales your output by `SCALE_modeled_*_rates` on the way back to physical
units. A network trained to emit SCL rates returns them directly; if you *also* call a
`scale_*` helper on that output, your rates are off by the scale factor: with no error,
just a model that will not fit.

When you *do* need physical units (a Monod term with a real `K_s` in g/L, say),
read named scalars with `inputs.raw(name)` (or unscale a whole axis with
`self.unscale_*`), compute in RAW, then scale the result back:

```python
def __call__(self, t, inputs):
    del t
    S = inputs.raw("glucose")                    # glucose, g/L
    mu = self.mu_max * S / (self.K_s + S)        # honest physical units
    RAW_rates = jnp.array([mu, -mu / self.Y_xs, self.alpha * mu])
    return ReactionOutputs(
        SCL_modeled_ReactionOde_rates=self.scale_modeled_ReactionOde_rates(RAW_rates),
        SCL_modeled_Inflows_rates=jnp.zeros(0),
        SCL_modeled_Outflows_rates=jnp.zeros(0),
    )
```

Both conventions are correct; what is not correct is mixing them. Ask "what space is this
number in?" at every line. See [Gallery: mechanistic models](../gallery/mechanistic_rates.md)
for the full mechanistic version.

## Trainable and frozen

Parameters are declared with field tags, not a partition function:

```python
mu_max: jax.Array = trainable_field()    # optimized
K_s:    jax.Array = frozen_field()       # held fixed
n_in:   int = eqx.field(static=True)     # not an array at all
```

**Untagged array leaves default to frozen.** This is the rule that catches people: a
field you forgot to tag is silently never optimized. The resolution rule is *first
explicit tag on the path wins*, and it applies to the whole wrapper: including the loss
module, so trainable loss parameters are optimized alongside the model.

Check before committing to a long run, without training anything:

```bash
hybrax train --config train-config.json --dry-run
```

This runs the full training setup and prints the trainable structure, the reaction
schema and the scale values. In Python:

```python
wrapper = hxt.build_untrained_wrapper("train-config.json")
hxt.print_trainable_structure(wrapper)
```

### Bounded parameters

A kinetic constant usually has a physical range, and its plausible values can span
orders of magnitude. `BoundedParameter` keeps it in range: the optimizer updates an
unconstrained number, and a sigmoid maps it between the bounds every time you read
`.value`. With `log=True` it interpolates between the logarithms of the bounds, so a
range of `(1e-6, 1.0)` is covered evenly decade by decade.

```python
from hybrax.train import BoundedParameter, RateModule, trainable_field

class Monod(RateModule):
    mu_max: BoundedParameter = trainable_field()
    K_s: BoundedParameter = trainable_field()

    def __init__(self, **scale_kwargs):
        super().__init__(**scale_kwargs)
        self.mu_max = BoundedParameter(0.3, (0.01, 2.0))            # 1/h
        self.K_s = BoundedParameter(0.1, (1e-4, 10.0), log=True)    # g/L

    def __call__(self, t, inputs):
        S = inputs.raw("glucose")
        mu = self.mu_max.value * S / (self.K_s.value + S)
        ...
```

Tag the holding field like any other parameter: `trainable_field()` trains it,
`frozen_field()` or no tag fixes it. Start well inside the bounds, because the
gradient vanishes towards either one. A checkpoint stores only the unconstrained
number; the bounds come from the copy of `custom.py` bundled with it. `--init-from`
is the exception: it maps the saved numbers through the new `custom.py`, so keep the
bounds unchanged there.
[Gallery: OptFed](../gallery/optfed.md) fits eleven bounded parameters this way.

For "freeze these layers, train those" (e.g. a fixed encoder feeding a trainable head),
split the MLP into separate fields with their own tags rather than one field mixing
both. See [Freezing parameters](../gallery/freezing.md) for a full worked example.

## Passing auxiliary values to the loss

`ReactionOutputs` can carry an `auxiliary` dict, which reappears on `LossInputs`. Use it
when the loss needs an internal quantity the model computed anyway (a latent, an
intermediate flux) rather than recomputing it.

## Customize built-in ANN inputs

`DefaultReactionModule`, `DefaultGruReactionModule`, and
`DefaultLstmReactionModule` inherit `RateModule.input_features`. Its default
features are scaled modeled RMCs, modeled PVs, volume, cumulative modeled
inflows and outflows, cumulative controlled inflows and their rates, cumulative
controlled outflows and their rates, and controlled PVs. Time and latent state are excluded.

A [constant](../format/data_model.md#constants) is a controlled PV, so it is already in
that default vector, once, for the whole run.

Each constructor accepts optional keyword-only `input_size`. Omit it to infer
the default feature count from the scale axes. To change features without
rewriting the forward pass, override `input_features(t, inputs)` and set
`input_size` to the returned vector's length. For example, select 25 RMCs, volume, and time:

```python
import jax
import jax.numpy as jnp

import hybrax.train as hxt

class TimeLstm(hxt.DefaultLstmReactionModule):
    def input_features(self, t, inputs):
        return jnp.concatenate([
            inputs.SCL_modeled_RMCs,
            jnp.atleast_1d(inputs.SCL_modeled_V),
            jnp.atleast_1d(t / 240.0),
        ])

# In build_reaction_module, with this dataset's resolved scale_kwargs:
module = TimeLstm(
    key=jax.random.key(seed), hidden_width=4, input_size=27, **scale_kwargs,
)
```

The method must return a one-dimensional array. To pick out one named RMC, modeled PV or
controlled PV — a constant such as `g0`, say — use `jnp.atleast_1d(inputs.scaled("g0"))`
instead of indexing an axis by position; every name you add or drop changes `input_size`
by one. Constructors do not call it, so
it can use attributes initialized after `super().__init__`. The FFNN consumes
these features directly. GRU and LSTM cells consume them with their separate
hidden state; their output heads consume the current hidden state concatenated
with the same features. LSTM cell state is not passed directly to the heads.

The framework applies your configured scaling before this method runs. If you
add time, choose its scaling here. Without an `estimate_all_scales` hook, unit
scales leave values unchanged, so choose suitable scales for volume and
cumulative flows as well as concentrations.

The expanded FFNN inputs and recurrent readouts change parameter shapes and
training results. Load older checkpoints with their matching implementation;
retrain to evaluate the revised architecture.

## Stateful (latent-ODE) modules

A module with `n_latent > 0` adds its own integrated latent state. That is a genuinely
different model class, and it requires explicit opt-in:

```json
{ "train": { "allow_stateful_models": true } }
```

Without it you get a clear `ValueError`. Hybrax exports
`DefaultGruReactionModule` and `DefaultLstmReactionModule` for the standard
recurrent cases; the LSTM integrates `[hidden | cell]`, so its latent width is
twice `hidden_width`. See the [stateful gallery](../gallery/stateful.md).

### Where the latent state starts

`initial_latent(t0, inputs)` returns the RAW latent vector the solve starts from, zeros
by default. It runs once per solve, on the physical state *before* any sample or bolus
at `t0`, with the solve's own `t0` and with controls evaluated there; `inputs` is the
same `ReactionInputs` the forward pass gets, except that `inputs.SCL_latent` is empty,
since there is no latent state yet. Gradients flow through it, so an encoder there is
trained like the rest of the module.

```python
import jax.numpy as jnp
import hybrax.train as hxt

class GenerationCount(hxt.DefaultGruReactionModule):
    @hxt.supports_mid_run_latent
    def initial_latent(self, t0, inputs):
        del t0
        # g0: generations completed before this solve started, a constant.
        return jnp.concatenate([jnp.asarray([inputs.raw("g0")]), jnp.zeros(
            self.n_latent - 1
        )])
```

A solve that starts part-way through a run — an [augmentation window
child](prepare.md#window-children) — has history the default zeros silently ignore. So
training, holdout and forward evaluation reject a stateful module on such a process
unless its `initial_latent` carries `@supports_mid_run_latent`, which declares that it
reconstructs the start state. The marker is read off the resolved class method: a
subclass inherits it with the implementation and loses it by overriding `initial_latent`
without marking the override.

## Writing a fast `__call__`

The solver evaluates `__call__` many thousands of times per update, and once more in
reverse for the gradient. Write it the way the biology reads; one thing is worth
knowing.

On CPU, JAX can compile the whole solver loop into a single function, which can halve
the gradient time when each worker process solves one process at a time
(`parallel.workers_per_run`). Indexing with an *array* of positions can prevent that:
`x[index_array]`, `jnp.take(x, index_array)`, `x.at[index_array].set(...)`. A single
position, such as `x[2]` or `x[jnp.argmax(y)]`, is always fine.

**Fixed positions are handled for you.** When the positions do not depend on the state
or on trainable values, Hybrax replaces such indexing with equivalent slices. These are
all fine:

```python
fluxes = jnp.take(all_fluxes, self.flux_idx)      # a frozen index array
rates = jnp.zeros(3).at[jnp.array([2, 0, 1])].set(jnp.stack([q_X, q_S, q_P]))
```

**Arrays of positions computed during the solve are left as written**, for example
`x[jnp.argsort(y)[:2]]`. So is indexing inside `jax.lax.cond` or `jax.lax.scan`, and
indexing that would need more than 32 separate slices. The results are correct, only
the gradient can be slower. Where speed matters, choose between values with `jnp.where`
or index one position at a time.

## Gotchas

- **Forgetting `super().__init__(**scale_kwargs)`** leaves the module without scales.
- **A misspelled `build_reaction_module`** silently uses the default MLP.
- **`eqx.Module` is frozen.** Use `eqx.tree_at` for functional updates; you cannot assign
  to fields after construction.
- **The module runs inside `jit` and `grad`.** No Python branching on traced values, no
  `.item()`, no printing.

## See also

- [Scaling](scaling.md), where `scale_kwargs` comes from. Read it next.
- [The Loss Module](loss_module.md): the other half.
- [Gallery: mechanistic models](../gallery/mechanistic_rates.md): real kinetics.
- [Gallery: a modeled process variable](../gallery/modeled_pv.md): `SCALE_modeled_PVs`
  and `SCL_modeled_PVs` in a real, worked reaction module.
- [API reference](../autoapi/hybrax/train/model_api/index).
