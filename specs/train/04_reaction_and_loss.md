# Reaction & Loss Modules

Source: [`src/hybrax/train/model_api.py`](../../src/hybrax/train/model_api.py),
[`src/hybrax/train/defaults.py`](../../src/hybrax/train/defaults.py),
[`src/hybrax/train/runtime_context.py`](../../src/hybrax/train/runtime_context.py),
[`src/hybrax/train/bounds_loss.py`](../../src/hybrax/train/bounds_loss.py),
[`src/hybrax/train/wrapper.py`](../../src/hybrax/train/wrapper.py),
[`src/hybrax/train/dense.py`](../../src/hybrax/train/dense.py)

## Purpose

The two user-pluggable halves of a hybrid model. The **reaction module**
(`RateModule`) predicts the biological rates that drive the ODE; the
**loss module** (`UserLossModule`) maps the resulting trajectory to a dict of
named scalar losses. You supply each via a `custom.py` hook, or take the default.

## Design Rationale

- Both are `eqx.Module`s, partitioned into trainable/static by field tags — one
  mechanism for both (see
  [01_design_rationale.md](01_design_rationale.md#5-trainable-partition-via-field-tags)).
- The reaction module is the **single source of truth for every `SCALE_*`
  axis**; the loss module reads scales through `inputs.reaction_module`.
- A sample is **solved once**; the reaction module runs inside the solve, the
  loss module reads its saved outputs after.

---

## The reaction module

### The `build_reaction_module` hook

Define this in `custom.py` to supply a reaction module; omit it for the default
MLP.

```python
def build_reaction_module(*, target_names, process_names, config, seed,
                          training_parent_collection, **scale_kwargs):
    return MyReactionModule(key=jax.random.key(seed), **scale_kwargs)
```

`process_names` is the exact list of selected training processes, **including
any augmented children**. `training_parent_collection` contains the ordered
unique original parents those processes represent, so it is generally shorter
and in a different order; augmented children and held-out parents are not
included. Size a module by the collection when it must match the model's
structure, and by `process_names` only when it must match the training batch.
For artifact-backed LOO workers, the manifest declares every fold, but loading
opens and checksums only shared arrays and the selected fold's scale arrays.
Unselected-fold scale files therefore cannot supply constructor inputs; the
selected fold alone determines `process_names`, scales, and
`training_parent_collection`.

`scale_kwargs` carries the promoted `SCALE_*` scaler instances from
[`estimate_all_scales`](02_cli_and_config.md#estimate_all_scales); pass them to
`super().__init__(**scale_kwargs)`. Bare hook arrays become `LinearScaler`;
`AffineScaler(scale, offset)` opts one value axis into affine scaling. The hook
is discovered the same way as the
loss hook ([`get_hook`](02_cli_and_config.md#custompy-hooks-reference), falling
back to `default_build_reaction_module`).

### `RateModule`

Override `__call__`; everything else is inherited.

```python
def __call__(self, t: jax.Array, inputs: ReactionInputs) -> ReactionOutputs
```

- Inputs arrive in SCL space; return rates in SCL space. Use `self.unscale_*`
  when you need RAW physical **values** (chemistry / FBA / kinetic laws), then
  `self.scale_*` on the way back out. All helpers except the five `*_rates`
  pairs have value semantics, so an affine value transform subtracts/adds the
  offset. The rate pairs use offset-free derivative semantics
  (`d((RAW-b)/s)/dt = dRAW/dt/s`); call the scaler's explicit
  `scale_derivative` / `unscale_derivative` for any other derivative. In
  particular, `ReactionOutputs.SCL_latent_derivative` is a derivative, not a
  value.
- The 16 stored `SCALE_*` fields (including `SCALE_latent`) are inherited frozen
  `Scaler` fields; **do not redeclare** them — pass values to
  `super().__init__()`. Rate-axis scalers cannot have non-zero offsets. Axis
  dimensions are available as properties (`n_modeled_RMCs`, `n_modeled_PVs`,
  `n_modeled_ReactionOde_rates`, `n_modeled_Inflows`,
  `n_modeled_Outflows`, `n_controlled_Inflows`, `n_controlled_Outflows`,
  `n_controlled_PVs`, `n_latent`) so you size MLPs after `super().__init__()`
  without threading `n_*` kwargs.

Three further methods exist for stateful modules; the defaults are fine for a
stateless one:

| Member | Default | Override when |
|---|---|---|
| `initial_latent(t0, inputs)` | zeros of length `n_latent` | the latent state should be seeded from the solve's start, e.g. from a named constant or an encoder |
| `latent_observables` | `()` | some observable needs live latent state *during* the solve |
| `observe(states)` | identity | the physical state needs a post-hoc observation map |

### `ReactionInputs`

Built by the wrapper at each RHS evaluation; in SCL space except the `RAW_*`
fields. Read only the axes you need — unused fields cost nothing under JIT.

The input fields are:

- `SCL_modeled_RMCs` (`n_RMC`): species concentrations, unclipped for gradient
  flow.
- `SCL_modeled_PVs` (`n_modeled_PV`): modeled dynamic PV states.
- `SCL_modeled_V` (scalar): integrated reactor volume at `t`. The `min_V` floor
  applies only to the transport divisor in the mass balance, not to this input.
- `RAW_modeled_V` (scalar): the same volume in physical units, read directly from
  the state rather than unscaled from `SCL_modeled_V`.
- `SCL_modeled_Inflows_cumulative` (`n_modeled_Inflow`): non-negative
  cumulative inflows.
- `SCL_modeled_Outflows_cumulative` (`n_modeled_Outflow`): non-positive
  cumulative outflows.
- `SCL_controlled_Inflows_cumulative` (`n_ctrl_Inflow`): controlled cumulative
  inflows.
- `SCL_controlled_Inflows_rates` (`n_ctrl_Inflow`): non-negative controlled
  inflow rates.
- `SCL_controlled_Inflows_Cin` (`n_ctrl_Inflow × n_RMC`): feed compositions.
- `SCL_controlled_Outflows_cumulative` (`n_ctrl_Outflow`): controlled cumulative
  outflows.
- `SCL_controlled_Outflows_rates` (`n_ctrl_Outflow`): non-positive controlled
  outflow rates.
- `RAW_controlled_Outflows_retention` (`n_controlled_Outflows × n_RMC`): raw
  retention, where 0 means removed and 1 means retained.
- `SCL_controlled_PVs` (`n_ctrl_PV`): controlled PV signals.
- `SCL_modeled_Inflows_Cin` (`n_modeled_Inflow × n_RMC`): modeled feed
  compositions.
- `RAW_modeled_Outflows_retention` (`n_modeled_Outflows × n_RMC`): raw
  retention, where 0 means removed and 1 means retained.
- `SCL_latent` (`n_latent`): integrated latent state; empty for stateless
  modules, and empty inside `initial_latent`, which runs before there is one.

Named lookup helpers:

- `inputs.raw(name)` returns the physical scalar before scaling or clipping for
  any modeled RMC, modeled PV, or controlled PV (including `StaticVariable`).
- `inputs.scaled(name)` returns the matching scalar from `SCL_modeled_RMCs`,
  `SCL_modeled_PVs`, or `SCL_controlled_PVs`.
- Names are resolved in Python at trace time using the cross-group uniqueness
  invariant of `get_process_ordering`. Unknown names and flow names raise
  `KeyError` (flows are selected explicitly via their cumulative or rate array).
- The reactor volume has no name lookup, because an RMC or PV may itself be named
  `V`; use `RAW_modeled_V` / `SCL_modeled_V`.

### `ReactionOutputs`

The output fields are:

- `SCL_modeled_ReactionOde_rates` (`n_rates`): aligned with
  `rhs_ode.name_modeled_rates`, not one-to-one with RMCs.
- `SCL_modeled_Inflows_rates` (`n_modeled_Inflow`): non-negative modeled inflow
  rates; apply a positivity transform before scaling.
- `SCL_modeled_Outflows_rates` (`n_modeled_Outflow`): non-positive modeled
  outflow rates.
- `SCL_latent_derivative` (`n_latent`): derivative aligned with `SCL_latent`.
- `auxiliary` (`dict[str, array] | None`): optional observables saved at solver
  times.

### `DefaultReactionModule`

An `eqx.nn.MLP` over `input_features(t, inputs)` →
`SCL_modeled_ReactionOde_rates` (includes any `r_<pv>` PV rates). It emits
zero-valued modeled Inflow and Outflow rates. Defaults use
two hidden layers with width `max(8, 2 * max(n_inputs, n_outputs))`; pass
`depth` and
`width_size` to override them. Networks through three hidden layers use tanh with
Glorot-uniform weights; deeper networks use SiLU with He-uniform weights. Biases
are zero, and the output weights use `0.01 × Glorot uniform` to start the ODE
rates near zero. The single trainable leaf is the MLP
(`model: eqx.nn.MLP = trainable_field()`).

### Built-in recurrent modules

Import `DefaultGruReactionModule` or `DefaultLstmReactionModule` from
`hybrax.train`. `DefaultStatefulReactionModule` remains a documented alias for
`DefaultGruReactionModule`. Using any module with `n_latent > 0` also requires
`train.allow_stateful_models: true` in the config; otherwise training fails fast.

`initial_latent(t0, inputs)` returns the RAW latent state the solve starts from.
It is called once per solve, on the physical state before any event at `t0` and
with the solve's own `t0`; controls are evaluated at `t0` as usual and
`inputs.SCL_latent` is empty. Gradients flow through it, so an encoder there
trains. Training and forward evaluation reject a stateful module on augmented
children that start after their parent unless its `initial_latent` is marked
with `@supports_mid_run_latent` (`hybrax.train`), which declares that it
reconstructs the missing history. The resolved class method carries the marker,
so an inherited implementation keeps the support and an unmarked override loses
it.

`DefaultGruReactionModule` is a latent ODE with a standard GRU:
`dh/dt = GRUCell(x, h) - h`. Its cell input `x` contains the scaled physical
and control inputs only; the latent state is passed only as the GRU hidden
argument. The reset and keep gates use sigmoid and the candidate uses tanh.

Each reset/keep/candidate input-kernel block starts from independent
Glorot-uniform weights, and each recurrent block from independent orthogonal
weights. The GRU's trainable `bias` and `bias_n` both start at zero. Its signed
biological-rate head uses `0.01 × Glorot` weights and a zero bias, giving a
near-zero initial output. When modeled Inflows exist, their Softplus head also
uses `0.01 × Glorot` weights, but its trainable bias is calibrated so a zero
readout emits `0.01` in SCL derivative units. The separate modeled Outflow
head uses `-softplus`, so its rates remain non-positive. These flow-head biases
are separate from, and do not change, the zero initialization of internal GRU
biases.

`DefaultLstmReactionModule` has the same physical/control input and calibrated
biological, Inflow, and Outflow heads. Its `hidden_width` argument sets the LSTM
width; `SCL_latent` stores `[hidden | cell]`, so its integrated width is
`2 * hidden_width`. It uses
`d([h | c])/dt = LSTMCell(x, (h, c)) - [h | c]`, with independent
per-gate Glorot input kernels, orthogonal recurrent kernels, and zero internal
biases. This deliberately leaves the forget gate near 0.5 at zero input rather
than applying the discrete-LSTM convention of a +1 forget bias; the
continuous-time derivative already expresses relaxation toward the cell target.

### Shared ANN feature selection

All three built-in modules accept optional keyword-only `input_size`. When it is
omitted, the module infers the width from its scale axes. The default
`input_features(t, inputs)` inherited from `RateModule` returns a scaled vector
in this order:

1. Modeled RMCs and modeled PVs.
2. Total reactor volume.
3. Cumulative modeled Inflows and Outflows.
4. Cumulative controlled Inflows and their rates.
5. Cumulative controlled Outflows and their rates.
6. Controlled PVs.

Time and latent state are excluded. Override `input_features` to select or add
features, and supply `input_size` if the width changes. Return a one-dimensional
array with that width. Constructors do not call the override, so it may use fields
initialized after `super().__init__`.

Each forward call computes features once. Recurrent cells receive the features
and their separate hidden/cell state; every recurrent output head receives
`[current hidden | features]`. The FFNN receives features directly. Output widths
remain tied to the physical model's rate and flow axes.

Without `estimate_all_scales`, default scales are one. Volume and cumulative
flows then retain physical magnitudes; choose suitable scales to keep ANN inputs
in a useful numerical range. This applies to all three architectures.

This changes FFNN input and recurrent-head parameter shapes relative to earlier
versions. Existing checkpoints require their matching implementation. Refit
models before reporting results for the revised architectures.

### Field tagging

Declare trainable leaves with [`trainable_field()`](../../src/hybrax/train/model_api.py),
frozen leaves with `frozen_field()`; untagged array leaves default to frozen.
[`partition_trainable(module)`](../../src/hybrax/train/model_api.py) splits the module into
`(trainable, static)`. The harness partitions the whole wrapper this way, so
reaction- and loss-module trainable leaves are optimized together. Details in
[01_design_rationale.md](01_design_rationale.md#5-trainable-partition-via-field-tags).

[`BoundedParameter(value, bounds, *, log=False)`](../../src/hybrax/train/parameters.py)
is a small `eqx.Module` for a parameter with physical bounds. Its one array leaf,
`unconstrained`, is a strongly typed float64 that `.value` maps through a sigmoid
between the bounds (between their logarithms with `log=True`). It carries no tag, so
the field holding it decides trainability by the rule above; `bounds` and `log` are
static, so checkpoints store only `unconstrained`.

### The `HybridOdeWrapper` bridge

[`HybridOdeWrapper`](../../src/hybrax/train/wrapper.py) is the `eqx.Module` that joins your
reaction module, the controls store, the `SCALE_*` axes, and the hybrax.format
`RhsOde`. Its `__call__` is the ODE RHS: it assembles `ReactionInputs`, calls the
reaction module, unscales the rates, and feeds the physical mass balance;
`physical_save_outputs` produces the states/rates the loss module reads.
`validate_rhs_ode_compatibility` checks the reaction module's axes against the
`RhsOde` at construction. You rarely build it directly — the harness does.

---

## The loss module

hybrax.train computes the training loss through a user-defined `UserLossModule`, the
loss-side twin of `RateModule`. You write one class that maps a
`LossInputs` bundle to a dict of **named scalar losses**; the harness averages
them for backprop, names every log column and loss-curve panel by the dict keys,
and optimizes any `trainable_field()` you declare — all from the single shared
ODE solve. There
is no separate "default loss" callback: the default *is* a `UserLossModule`
(`DefaultLossModule`), and you subclass or replace it.

### The `build_loss_module` hook

Define this in your `custom.py` to supply a loss module; omit it to get the
default per-target MSE.

```python
def build_loss_module(
    *, target_names, process_names, config, seed, training_parent_collection
):
    return MyLossModule(...)
```

- `target_names` — the loss target-column labels: measured species followed by
  cumulative modeled Inflow/Outflow columns (`B_<flow>_cum`). These label
  `LossInputs.SCL_target_pred`, so a per-target module emits one term per label.
- `process_names`, `config` (your `CONFIG` dict), `seed`, and
  `training_parent_collection` — same as `build_reaction_module`.

The hook is discovered the same way as `build_reaction_module`
([`get_hook`](02_cli_and_config.md#custompy-hooks-reference), falling back to
`DefaultLossModule`). It must return a `UserLossModule` instance.

### `LossInputs` — what your `__call__` receives

One per sample, evaluated on the measurement-time grid. Predicted trajectories
come in both SCL and RAW space (scaling is a cheap elementwise broadcast); pick
whichever you need.

The measurement-grid fields are:

- `SCL_states` / `RAW_states` (`n_meas × n_state`): scaled and physical
  integrated states.
- `SCL_modeled_ReactionOde_rates` / `RAW_…` (`n_meas × n_rates`): reaction
  rates over time.
- `SCL_modeled_Inflows_rates` / `RAW_…` (`n_meas × n_modeled_Inflows`): modeled
  inflow rates.
- `SCL_modeled_Outflows_rates` / `RAW_…` (`n_meas × n_modeled_Outflows`):
  modeled outflow rates.
- `SCL_V` / `RAW_V` (`n_meas`): reactor volume.
- `auxiliary` (`dict[str, (n_meas, …)]`): model-defined observables; empty if
  none.
- `SCL_target_pred` (`n_meas × n_target`): predicted target columns selected as
  `SCL_states[:, target_state_indices]`.
- `SCL_target_measured` (`n_meas × n_target`): SCL-scaled measurements.
- `mask_measured` (`n_meas × n_target`): per-cell validity; see below.
- `mask_measured_any` (`n_meas`): per-row validity as float values, equivalent
  to `any(mask_measured, axis=1)`.
- `t_measured` (`n_meas`): measurement times.
- `n_measured` (scalar): unpadded row count.
- `reaction_module`: the `RateModule`, the source of all `SCALE_*`.
- `step` (scalar): training step, or −1 during forward evaluation.
- `jump_ts` (`n_jump_ts` or `None`): this sample's row of the padded
  `ControlsStore.jump_ts` batch: the vector-field discontinuity times (the
  controls' jumps and kinks plus `BioProcess.other_discrete_events`; see
  [03_data_preparation.md](03_data_preparation.md)), with padded slots holding
  `+inf`. `None` when `solver.jump_ts` is off. Use them to mask dense points or
  triples near jumps; the dense-mask helpers ignore `+inf`.

**Dense-grid view** — populated iff the loss module declares
`dense_grid_n: int` (see [Dense-grid losses](#dense-grid-losses)); otherwise all
dense fields are `None`. Same dtypes and column layout as the measurement-grid
fields above, leading dim `n_dense`:

The dense-grid fields are:

- `dense_t` (`n_dense`): evenly spaced times inside `[t_start, t_end]`.
- `dense_SCL_states` / `dense_RAW_states` (`n_dense × n_state`): mirrors the
  measurement-grid state pair.
- `dense_SCL_modeled_ReactionOde_rates` / `dense_RAW_…`
  (`n_dense × n_rates`): reaction-rate pair.
- `dense_SCL_modeled_Inflows_rates` / `dense_RAW_…`
  (`n_dense × n_modeled_Inflows`): modeled inflow-rate pair.
- `dense_SCL_modeled_Outflows_rates` / `dense_RAW_…`
  (`n_dense × n_modeled_Outflows`): modeled outflow-rate pair.
- `dense_SCL_V` / `dense_RAW_V` (`n_dense`): floored volume pair.
- `dense_RAW_V_unclamped` (`n_dense`): volume before the `min_V` safety floor.
- `dense_auxiliary` (`dict[str, (n_dense, …)]`): mirrors `auxiliary`.
- `dense_valid_time` (`n_dense`, Boolean): marks real prediction rows; see
  below.

#### Failed solves

If the ODE solve bailed partway (a stiff segment hit the step cap), every point
past the failure time is dropped **before** `LossInputs` is built:

- On the measurement grid, `mask_measured` / `mask_measured_any` are already
  zeroed on those rows.
- On the dense grid, `dense_valid_time` marks the still-valid rows. It is
  all-`True` when the solve succeeded, and `None` when the dense grid is off.

Every predicted trajectory here — measurement and dense — is guaranteed finite:
post-failure rows carry a finite fallback, never `inf`/`nan`. So the
`penalty * mask` idiom is safe (no `0 * inf`) as long as the penalty itself stays
finite; if it can overflow, mask its input instead. **Gate dense penalties by
`dense_valid_time`** the way measurement terms use `mask_measured`; the dense
grid has no other failure mask.

#### Masks (sparse, unaligned measurements)

When species are sampled on different time grids, the data is built on the
*union* grid and padded per batch. Two masks express what is real:

- `mask_measured[t, j]` is True iff target `j` has a real measurement at time
  `t`. It is False for padding rows **and** for targets not sampled at that
  time. Always zero out / skip masked-off cells in a loss term.
- `mask_measured_any[t]` is True iff *any* target is real at time `t`. Multiply
  trajectory-wide penalties (e.g. a bounds hinge that applies at every real
  timestep regardless of which species was sampled) by this float mask.

Scales live only on `reaction_module` — read them via
`inputs.reaction_module.SCALE_*` or its `scale_*` / `unscale_*` helpers. They
are never duplicated onto `LossInputs`.

### `LossOutputs` and aggregation

```python
return LossOutputs(named_losses={"biomass": ..., "glucose": ..., "lwr_bnd/q_glc": ...})
```

- The **total** loss for backprop is `mean(named_losses.values())`.
- Why mean and not sum: hybrax.train clips the **raw** gradient
  (`clip_by_global_norm`) *before* Adam. Mean keeps the gradient magnitude in
  the same range regardless of how many named terms you add, so a tuned
  `grad_clip_norm` keeps behaving the same — the clip stays dormant in normal
  training. Sum would scale the gradient by the term count, push it past the
  clip threshold, and (because the clip sits before Adam) hold the step size
  large near the optimum → overshoot / divergence on stiff neural-ODE problems.
  If you genuinely want sum-style weighting, scale the individual terms inside
  `__call__` and retune `grad_clip_norm` accordingly.

### `loss_names` — required property

Declare the term names up front; they must equal the keys your `__call__`
returns, in order:

```python
@property
def loss_names(self) -> tuple[str, ...]:
    return ("biomass", "glucose", "lwr_bnd/q_glc")
```

The harness reads `loss_names` once at setup to build the console table,
`metrics.csv`, and `loss_curve.png` panels, and to size/validate the loss
vector. A mismatch between `loss_names` and the returned keys is a fail-fast
error.

### Choosing the loss type (MAE / MSE / Huber)

`DefaultLossModule` applies an elementwise `penalty` to the scaled residuals and
averages it per target over the measured cells. The default is `jnp.square` (MSE):

```python
DefaultLossModule(target_names=target_names, penalty=jnp.abs)  # MAE
DefaultLossModule(  # Huber
    target_names=target_names,
    penalty=functools.partial(optax.huber_loss, delta=0.5),
)
```

`penalty` receives the `(n_meas, n_target)` residuals, so it can also weight targets.
It must be elementwise, 0 at 0, never negative, and have finite values and gradients. The
constructor checks this on a sample input and raises `ValueError` otherwise.

Override `residual_reduction(residual, mask)` for a loss that is not a per-target mean
of cell penalties, such as RMSE. It returns one value per target.

### Adding bounds penalties

`BoundsViolationLossModule` retains the default measurement loss, including its
`penalty` argument, and adds one term for each finite hybrax.format bound on a modeled
reactor-medium component, modeled process variable, reactor volume, or `ReactionOde`
rate. The separate `bound_penalty` (default `jnp.square`) shapes these terms:

```python
from hybrax.train import BoundsViolationLossModule


def build_loss_module(
    *, target_names, process_names, config, seed, training_parent_collection
):
    del process_names, seed
    return BoundsViolationLossModule.from_collection(
        training_parent_collection,
        target_names=target_names,
        weight=config.custom.bounds_weight,
        dense_grid_n=64,  # optional; omit for measurement-time bounds only
    )
```

`from_collection` penalizes every declared bound. To penalize only some, filter the
records from `bound_records_from_collection` and pass them to the constructor as
`bound_records`.

`bound_records_from_collection` requires every training parent to declare an
equivalent `ReactionOde` and to agree on each bound, and raises otherwise. It sees
only the training parents, so a bound declared on an augmented child is never read —
children are governed by their parent's bounds.

hybrax.format defaults reactor-medium component bounds to `(0.0, None)`; process
variables, reactor volume, and rates default to `(None, None)`. Set an RMC's
bounds explicitly to `(None, None)` to opt out. The bounds loss module itself
remains opt-in. Bounds for the same quantity must agree across all processes in
the collection. Violations are computed in RAW physical space,
then normalized with the corresponding offset-free derivative scale. Reactor-
volume bounds use the integrated volume before the reaction model's `min_V`
safety floor. This is safe for both linear and affine value scalers. `weight`
multiplies every bounds term and must be finite and nonnegative. At zero, the
bound terms remain in the stable loss schema and evaluate to zero; because total
loss averages all named
terms, select `DefaultLossModule` instead when no bounds terms should exist.

By default, penalties use the existing measurement grid and
`mask_measured_any`. Set `dense_grid_n` to an integer of at least 2 to evaluate
each bound over the union of measurement times and an evenly spaced dense grid.
Measurement rows that coincide with dense timestamps are counted once, every
retained timestamp has equal weight, and failed dense rows are excluded with
`dense_valid_time`. Pointwise bounds remain active at discontinuities; jump masks
are only needed for finite-difference stencils.

Each finite side is reported separately as `lwr_bnd/<state>`,
`upr_bnd/<state>`, `lwr_bnd/rate/<rate>`, or `upr_bnd/rate/<rate>`. If a modeled
state is named `V`, reactor-volume terms use the `volume/V` segment.
Reconstruction targets share the loss-name namespace; any remaining actual
collision is rejected during module construction.

### Adding other custom loss terms

Subclass a built-in loss module and add named entries; they show up
automatically as new panels and log columns. `loss_names` must include the base
module's names and every added term.

### Trainable loss parameters

Declare `trainable_field()` leaves and they are optimized alongside the reaction
module (the harness partitions the whole wrapper by field tags). Example —
Kendall uncertainty weighting:

```python
class KendallLossModule(DefaultLossModule):
    log_sigma: jax.Array = trainable_field()

    def __init__(self, *, target_names):
        super().__init__(target_names=target_names)
        self.log_sigma = jnp.zeros(len(target_names))

    def __call__(self, inputs):
        base = super().__call__(inputs).named_losses
        weighted = {
            name: jnp.exp(-self.log_sigma[i]) * base[name] + self.log_sigma[i]
            for i, name in enumerate(self.target_names)
        }
        return LossOutputs(named_losses=weighted)
```

At training start the harness prints two structure tables —
`RateModule` and `UserLossModule` — so you can verify exactly which
leaves are trainable vs frozen (see
[06_serialization_inspect.md](06_serialization_inspect.md#introspection)).
Trainability is declared solely through field tags; there is no custom
`partition_trainable()` override. For advanced sub-field control (e.g. freezing
some MLP layers), use the
[`build_optimizer`](02_cli_and_config.md#build_optimizer) hook with
`optax.masked` / `optax.multi_transform` rather than a second partition
mechanism.

### Using `auxiliary`

Emit observables from the reaction module:

```python
return ReactionOutputs(
    SCL_modeled_ReactionOde_rates=...,
    SCL_modeled_Inflows_rates=...,
    SCL_modeled_Outflows_rates=...,
    auxiliary={"q_glucose_signed": some_scalar},
)
```

They are saved at every measurement time and arrive stacked in
`inputs.auxiliary["q_glucose_signed"]` (shape `(n_meas,)`), ready to drive a
loss term.

### Dense-grid losses

Some loss terms need values *between* measurement points — e.g. a smoothness
penalty on rate time-derivatives (finite differences need >3 well-spaced
points), or a bounds hinge that should hold everywhere, not only when the
plate was sampled. Opt in by declaring a `dense_grid_n` property:

```python
class CurvatureLossModule(DefaultLossModule):
    @property
    def dense_grid_n(self):
        return 32  # any int N >= 2
```

When set, the trainer solves **once** on `union(t_measured, linspace(t_start,
t_end, N))` — the same single ODE solve, just with more `SaveAt` points (no
extra solver steps) — and populates the `dense_*` fields on `LossInputs`
alongside the existing measurement-grid fields. `jump_ts` is populated
unconditionally so any loss (measurement or dense) can locate controls
discontinuities.

Three helpers in `hybrax.train` cover the typical needs (lifted from the structured
example, exported for reuse):

```python
from hybrax.train import (
    build_union_time_grid,
    dense_point_mask_away_from_jumps,
    dense_triple_mask_away_from_jumps,
)
```

- `build_union_time_grid` — the same routine the trainer uses internally;
  exposed in case a downstream tool wants the index mapping.
- `dense_point_mask_away_from_jumps(dense_t, jump_ts, eps)` — per-point
  mask; rejects dense points within `eps` of any jump.
- `dense_triple_mask_away_from_jumps(dense_t, jump_ts, eps)` — per-triple
  mask `(i-1, i, i+1)`; rejects triples whose span crosses a jump. Use this
  for finite-difference curvature so the second derivative is never measured
  across a discontinuity.

#### Example 1 — rate-curvature penalty

```python
class CurvatureLossModule(DefaultLossModule):
    """DefaultLossModule + second-derivative penalty on selected SCL rates."""

    rate_indices: tuple = eqx.field(static=True)
    weight: float = eqx.field(static=True)
    jump_eps_h: float = eqx.field(static=True)

    @property
    def dense_grid_n(self):
        return 32  # tune to your dynamics; see practical note below

    @property
    def loss_names(self):
        return tuple(self.target_names) + tuple(
            f"curvature/{i}" for i in self.rate_indices
        )

    def __call__(self, inputs):
        base = super().__call__(inputs).named_losses
        rates = inputs.dense_SCL_modeled_ReactionOde_rates       # (n_dense, n_rates)
        t = inputs.dense_t                                          # (n_dense,)
        triple = dense_triple_mask_away_from_jumps(
            t, inputs.jump_ts, self.jump_eps_h
        ).astype(rates.dtype)                                       # (n_dense - 2,)
        dt = jnp.maximum(t[1:] - t[:-1], 1e-6)
        slopes = (rates[1:] - rates[:-1]) / dt[:, None]
        mid_dt = jnp.maximum(0.5 * (dt[1:] + dt[:-1]), 1e-6)
        curv = (slopes[1:] - slopes[:-1]) / mid_dt[:, None]         # (n_dense - 2, n_rates)
        denom = jnp.maximum(jnp.sum(triple), 1.0)
        extras = {
            f"curvature/{i}": self.weight * (jnp.sum(jnp.square(curv[:, i]) * triple) / denom)
            for i in self.rate_indices
        }
        return LossOutputs(named_losses={**base, **extras})
```

The same module can compose metadata-driven `lwr_bnd/<state>` terms with the
curvature penalty. For built-in between-measurement bounds, pass
`dense_grid_n` directly to `BoundsViolationLossModule` as shown above.

#### Practical note on `dense_grid_n` size

**A dense time is not a segment boundary.** `physical_solve` splits segments only
at bolus/sample events and reads the output grid off `SaveAt(ts=…)` *inside* each
segment — interpolation, costing no solver steps. So a finer dense grid does not
subdivide the integration, does not move `fail_time`, and does not change which
samples bail.

This was not always true. When output times *were* segment boundaries, one
240 h / 11-measurement / 10-sample-event process went from 10 segments and 38 ODE
steps at `dense_grid_n=None` to 108 segments and 229 steps at `dense_grid_n=100`.

It is still not free: each dense point costs one interpolant evaluation per
segment it lands in, and the `dense_*` arrays it populates are real arrays inside
the loss. Pick the smallest N your finite differences actually need.

### Where terms show up

Every named term flows, by its key, to:

- the per-step console table,
- `metrics.csv` (the per-step loss history in the run directory),
- the run-level `loss_curve.png`, drawn after the final update with one panel
  per term plus a `total` panel.
