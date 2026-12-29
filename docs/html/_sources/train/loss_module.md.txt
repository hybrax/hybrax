# The Loss Module

> Turns one solved trajectory into a dict of **named** scalar losses, whose **mean** is
> what gets differentiated. Needed as soon as plain MSE on every target is not what you
> want: weighting, penalties, physical constraints.

## What it is

An `eqx.Module` with two things:

```python
from hybrax.train import UserLossModule, LossInputs, LossOutputs

class MyLossModule(UserLossModule):
    target_names: tuple[str, ...] = eqx.field(static=True)

    @property
    def loss_names(self):
        return (*self.target_names, "smoothness")

    def __call__(self, inputs: LossInputs) -> LossOutputs:
        ...
        return LossOutputs(named_losses={...})
```

`loss_names` is declared up front and `__call__` must return **exactly** those keys, in
that order. Mismatch is a hard error: the names are what label the plot panels and the
metrics columns, so they cannot vary between steps.

## The hook

**Fires:** at training setup, last.
**Signature:** `(*, target_names, process_names, config, seed, training_parent_collection) -> UserLossModule`
**Default:** `DefaultLossModule`: one MSE term per measured target.
**Type-checked:** yes.

## Mean, not sum

The total loss for backprop is `mean(named_losses.values())`.

This is deliberate and it matters. `hybrax.train` clips the **raw** gradient before Adam, so
with a sum, adding a loss term scales the gradient by the term count, pushes it past the
clip threshold, and (because the clip sits before Adam) holds the step size large near
the optimum. On a stiff neural ODE that overshoots and diverges.

With a mean, a `grad_clip_norm` you tuned once keeps behaving the same as you add terms.
If you want weighted-sum behaviour, scale the individual terms inside `__call__` and
retune the clip.

## MSE, MAE or Huber

`DefaultLossModule` applies an elementwise `penalty` to every measured residual and
averages per target. The default is `jnp.square` (MSE). For another loss, pass another
function from your `build_loss_module` hook:

```python
import jax.numpy as jnp
from hybrax.train import DefaultLossModule

def build_loss_module(*, target_names, **kwargs):
    return DefaultLossModule(target_names=target_names, penalty=jnp.abs)
```

Common choices (Huber needs `import functools` and `import optax`):

| Loss | `penalty` |
|---|---|
| MSE | `jnp.square` (default) |
| MAE | `jnp.abs` |
| Huber | `functools.partial(optax.huber_loss, delta=0.5)`: quadratic up to a residual of 0.5 in scaled units, linear beyond |

MAE and Huber let single large residuals, such as outliers, pull less on the fit than MSE
does.

`penalty` receives the whole `(n_meas, n_target)` residual array in SCL space, so it can
also weight targets, in the order of `target_names`:

```python
weights = jnp.array([1.0, 1.0, 5.0])  # one per target
DefaultLossModule(
    target_names=target_names, penalty=lambda r: weights * jnp.square(r)
)
```

The function must be elementwise (each output cell depends only on its own input cell),
return 0 at 0, never be negative and have finite values and gradients.
`DefaultLossModule` tests this on a small sample input when it is built and raises a
`ValueError` if it fails. `jnp.sqrt(jnp.abs(r))`, for example, is rejected because its
gradient at 0 is infinite.

Two things stay the same for every penalty:

- Each target is divided by *its own* active-cell count, so a sparsely measured species
  is not diluted by padding rows.
- Row 0 is left out. That row is the solve's initial time: its measurements seed the
  initial state and the solve reports that state back there, so its residual is constant
  and carries no gradient. Counting it would only dilute the mean.

### Losses that are not a mean of penalties

Override `residual_reduction` when the loss is not a per-target mean of cell penalties.
RMSE, for example, takes a root after the mean:

```python
class RMSELossModule(DefaultLossModule):
    def residual_reduction(self, residual, mask):
        mse = super().residual_reduction(residual, mask)
        return jnp.sqrt(mse + 1e-12)  # keeps the gradient finite at 0
```

`residual` and `mask` are `(n_meas, n_target)`; you return `(n_target,)`. The `mask` you
receive already excludes row 0.

## Penalizing bound violations

`BoundsViolationLossModule` adds one term for every finite bound that
[the data](../format/data_model.md) declares on a modeled component, a modeled process
variable, the volume or a reaction rate. It takes the same `penalty` for the fit and a
separate `bound_penalty` for the violations, which also defaults to `jnp.square`:

```python
import jax.numpy as jnp
from hybrax.train import BoundsViolationLossModule

def build_loss_module(*, target_names, training_parent_collection, **kwargs):
    return BoundsViolationLossModule.from_collection(
        training_parent_collection,
        target_names=target_names,
        weight=1.0,
        penalty=jnp.abs,  # MAE on the measurements
        # bound_penalty=jnp.abs for absolute instead of squared violations
    )
```

A squared violation has almost no gradient close to the bound, so small violations
remain. An absolute one pushes with constant strength until the bound holds. Retune
`weight` when you change `bound_penalty`.

By default, violations are only evaluated at measurement times. Set `dense_grid_n` to
also evaluate them [between measurements](#the-dense-grid).

To penalize only some bounds, filter the records and pass them to the constructor. The
first entry of each record is its loss name, `lwr_bnd/<name>` or `upr_bnd/<name>`:

```python
from hybrax.train import BoundsViolationLossModule, bound_records_from_collection

records = bound_records_from_collection(training_parent_collection)
BoundsViolationLossModule(
    target_names=target_names,
    bound_records=[r for r in records if r[0].startswith("lwr_bnd/")],
    weight=1.0,
)
```

## What you get in `LossInputs`

Predictions arrive in **both** SCL and RAW space: the conversion is a cheap elementwise
broadcast, so you pick whichever the term needs. Fit residuals belong in SCL, where
targets are comparable; physical penalties belong in RAW, where the units mean something.

| Field | What it is |
|---|---|
| `SCL_target_pred` | Predictions sliced to the targets. The convenience path. |
| `SCL_target_measured` | Ground truth. |
| `SCL_states` / `RAW_states` | Full trajectories. |
| `SCL_modeled_ReactionOde_rates` / `RAW_…` | The rates over time. |
| `SCL_V` / `RAW_V` | Volume. |
| `mask_measured` | `(n_meas, n_target)`: is this cell a real measurement? Row 0 is the initial time, where every species target is measured. |
| `mask_measured_any` | `(n_meas,)` float: is this *row* real? Multiply trajectory-wide penalties by it. |
| `t_measured`, `n_measured` | Times, and the unpadded row count. |
| `reaction_module` | The scales, via `inputs.reaction_module.SCALE_*`. |
| `step` | Training step, or −1 outside training. For annealing. |
| `jump_ts` | The solver's stops (the controls' jumps and kinks and `other_discrete_events`), for masking near them. Padded slots hold `+inf`, which the dense-mask helpers ignore. |
| `auxiliary` | Whatever the reaction module passed along. |

### The masks are not optional

Real datasets measure different species at different times, and batches are padded to a
common length. A term that ignores `mask_measured` is fitting padding.

```python
residual = inputs.SCL_target_pred - jnp.where(
    inputs.mask_measured, inputs.SCL_target_measured, 0.0)
# Row 0 is the initial time: fixed by the data, no gradient. Leave it out of the mean.
fit_mask = inputs.mask_measured.at[0].set(False)
squared = jnp.where(fit_mask, jnp.square(residual), 0.0)
per_target = jnp.sum(squared, axis=0) / jnp.maximum(jnp.sum(fit_mask, axis=0), 1)
```

This is what `DefaultLossModule` computes by default.

For a penalty that applies to the whole trajectory rather than to specific measurements,
multiply by `mask_measured_any`.

:::{admonition} `penalty * mask` is safe for finite penalties
:class: note
If a solve bailed partway (a stiff segment hitting the step cap) every point past the
failure is masked out *before* `LossInputs` is built, and the trajectory values carry a
finite fallback rather than `inf`/`nan`. So the `penalty * mask` idiom cannot produce
`0 * inf` as long as the penalty itself stays finite. If it can overflow, like
`log(cosh(x))`, mask its input instead: `penalty(x * mask)`. Dense penalties need a
different mask: gate those by `dense_valid_time`.
:::

## Adding a physical penalty

For a penalty of your own, extend `DefaultLossModule`. This one is a minimal hinge on
negative concentrations:

```python
def __call__(self, inputs):
    # The inherited per-target fit terms (row 0 already excluded).
    fit = super().__call__(inputs).named_losses

    # Concentrations must not go negative: in RAW space, where it means something.
    below = jnp.clip(-inputs.RAW_states, min=0.0)
    hinge = jnp.mean(jnp.square(below) * inputs.mask_measured_any[:, None])

    return LossOutputs(named_losses={
        **fit,
        "negativity": hinge,
    })
```

Remember to add `"negativity"` to `loss_names`.

## Trainable loss parameters

The loss module is partitioned by the same field tags as the reaction module, so a
parameter tagged `trainable_field()` here is optimized alongside the model. That is how
learned uncertainty weighting (Kendall-style) works:

```python
class KendallLoss(UserLossModule):
    log_sigma: jax.Array = trainable_field()   # one per target, learned
```

## The dense grid

By default a loss only sees measurement times. Declaring `dense_grid_n` asks the trainer
to also save on a dense linspace, and populates the `dense_*` mirror fields:

```python
@property
def dense_grid_n(self):
    return 200
```

This is how you penalise behaviour *between* measurements: smoothness, curvature, bounds
across the whole trajectory.

:::{admonition} Dense points are cheap, but not free
:class: note
A dense time is **not** a segment boundary. The solve still splits only at bolus and
sample events and reads the grid off `SaveAt` inside each segment: interpolation, not
extra solver steps. So a finer grid does not subdivide the integration or change which
samples bail. It does cost one interpolant evaluation per point per segment, and the
`dense_*` arrays are real arrays in the loss.
:::

Gate every dense penalty by `dense_valid_time`, which marks the rows before a failed
solve's bail point. The measurement masks do not cover the dense grid.

See [Gallery: dense losses](../gallery/dense_loss.md).

## Gotchas

- **`loss_names` must equal the returned keys, in order.** Fail-fast, by design.
- **A misspelled `build_loss_module`** silently uses per-target MSE.
- **Do not put scales on your loss module.** Read them from
  `inputs.reaction_module`.
- **`step` is −1 outside training** (in `forward`). Guard any annealing schedule that
  reads it.
- **The loss runs under `jit` and `grad`.** No Python control flow on traced values.

## See also

- [The Reaction Module](reaction_module.md): the other half.
- [Gallery: dense losses](../gallery/dense_loss.md): a full custom loss.
- [Design rationale](../under_the_hood/design_rationale.md): the mean-versus-sum argument.
- [API reference](../autoapi/hybrax/train/model_api/index).
