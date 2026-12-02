# Scaling

> Scaling divides each kind of quantity by a typical size. The numbers the network reads
> and produces, the errors in the loss and the solver's tolerances are then on a similar
> footing across species. The hook is optional, and leaving it out raises no error or
> warning.

## The problem

A bioprocess state vector might hold biomass at 5 g/L, glucose at 20 g/L, product at
0.4 g/L, volume at 1 L and cumulative feed at 0.001 L. Spread: four orders of magnitude.

This causes three problems.

The network reads the concentrations and produces the rates. A network works best with
inputs and outputs of similar size, roughly 1. Unscaled, the rates it has to produce can
differ a lot: in [Tutorial 4](../tutorials/04_your_first_custom_py.md#did-it-help) the
estimated scale of the product rate is about 0.015 per hour, against 0.15 and 0.35 for
biomass and glucose. With rate scales, every output the network needs is of order 1.
In that tutorial, estimating the rate scales alone was enough for every seed to fit
product well.

The solver's error control (`rtol`, `atol`) applies across the whole state vector, so an
absolute tolerance suited to glucose is far too loose for a trace species.

The loss (the error score training reduces) has the same problem. By default it is the
mean squared difference between predictions and measurements for each target, in the
units the solve uses. Unscaled, a 5 % error is 1 g/L for glucose at 20 g/L but only
0.02 g/L for product at 0.4 g/L, so glucose's squared error is 2,500 times larger.
Dividing each error by its target's scale lets similar percentage errors count about
equally.

So `hybrax.train` **integrates in scaled (SCL) space**, where every quantity is divided
by its scale, and converts to physical (RAW) units only where the mass balance needs
them. A tilde marks a scaled value: `c̃ = c / s_c` for a concentration, `q̃ = q / s_q` for
a rate.

<img class="theme-diagram diagram-light" src="../_static/diagram_scaling_solve_light.svg" alt="diffrax integrates the scaled state. For each derivative it multiplies by the scales and calls physical_rhs, which divides the concentrations by their scales for the neural network, multiplies the network's scaled rates by the rate scales, and runs the mass balance in physical units. diffrax divides the resulting derivative by the scales. The loss compares predicted and measured concentrations, both scaled.">
<img class="theme-diagram diagram-dark" src="../_static/diagram_scaling_solve_dark.svg" alt="diffrax integrates the scaled state. For each derivative it multiplies by the scales and calls physical_rhs, which divides the concentrations by their scales for the neural network, multiplies the network's scaled rates by the rate scales, and runs the mass balance in physical units. diffrax divides the resulting derivative by the scales. The loss compares predicted and measured concentrations, both scaled.">

## Why one linear factor per axis

Because scaling is linear, the *same* factor converts a state and its time derivative:

```
d(x/k)/dt  =  (dx/dt)/k
```

So one number per state handles both the state and its derivative (the `÷ s` on the way
back to the solver in the figure), and the `scale_*` / `unscale_*` helper pairs work
for both. The reaction rates the network produces are a separate quantity, with their
own scales (`s_q` in the figure).

## The hook

**Fires:** at training setup, before the reaction module is built.
**Signature:** `(runtime_data, target_names, config) -> EstimatedScales`
**Default:** none, and that is the problem below.
**Type-checked:** returning something other than `EstimatedScales` raises `TypeError`.

The hook sees only the original parents represented by the training selection.
With `train.holdout_processes`, held-out parents and their augmentation groups
are excluded before scale estimation. Holdout evaluation uses these same
training scales. See [ordinary training holdouts](train.md#hold-out-processes-in-ordinary-training).

The scales must not depend on `train.seed` (`config.train.seed`). A
[LOO seed sweep](loo.md#repeat-the-cross-validation-with-several-seeds) estimates the
scales of each fold once, with the first seed, and every seed trains with them, while
loading a trained model estimates them again with that model's own seed.

:::{admonition} No hook means every scale is 1.0
:class: danger

Omitting `estimate_all_scales` does not raise, does not warn, and does not disable
anything. It leaves SCL identical to RAW: the exact ill-conditioning the architecture
exists to prevent.

Training still runs and the loss still goes down, while small targets can end up fitted
poorly, and nothing tells you.
[Tutorial 4](../tutorials/04_your_first_custom_py.md#did-it-help) trains the same
network with unit and with estimated scales over ten seeds and compares their
physical-space R² (the two losses are in different units and are not comparable).
With unit scales, how well the smallest target (product) is fitted depends heavily on
the seed; with estimated scales every seed fits it. The rate scales are what made the
difference there.
:::

## Writing one

The whole job is: for each axis, what is a characteristic magnitude?

**State axes** are easy: how big does this species get, anywhere in the data. The hook
receives a `RuntimeDataContext`, collection-free numeric traces rather than raw
hybrax.format objects: `raw_state_trace(process_index, name)` returns that state's exact
`(times, values)`.

```python
def max_abs_state(name):
    best = 0.0
    for i in range(len(runtime_data.process_order)):
        _, values = runtime_data.raw_state_trace(i, name)
        if values.size:
            best = max(best, float(np.max(np.abs(values))))
    return max(best, 1e-6)                      # floor: never divide by zero

rmc_scale = {name: max_abs_state(name) for name in rhs.name_modeled_RMCs}
```

**Rate axes** take one more step. `hybrax.train` multiplies the module's output by the
rate scale to get the physical rate, so each rate scale should be the typical size of
that physical rate. The network's output for it is then of order 1.

In a batch, where reactions are the only cause of concentration change,
`d(c)/dt = q_c · biomass` for a specific rate, so the scale needs a biomass level and a
time scale. A simple estimate uses peak biomass and the run duration:

```
scale(q_c)  ~  scale(c) / (max biomass · duration)
```

An alternative uses the concentration change and integrated biomass:

```
scale(q_c)  ~  |c_end - c_start| / ∫ biomass dt
```

For a constant specific rate in such a batch, the second formula gives its magnitude
exactly, if the measurements and the integral are exact. If the rate keeps its sign but
changes over time, it gives its average magnitude, weighted by biomass. In Tutorial 4,
peak rates are about three times the estimated scales. With feeds or dilution, account
for their contribution before using concentration changes to estimate biological rates.
Tutorial 4 explains [why the biomass integral is the right
quantity](../tutorials/04_your_first_custom_py.md#how-estimate_all_scales-works).

In the tutorial data, peak biomass times duration is about twice the biomass
integral. The simpler estimate gives a rate scale about half as large, so the module
needs outputs about twice as large to represent the same physical rates. Both are
suitable: the aim is the right order of magnitude.

For a volumetric rate, `d(p)/dt = r_p` directly, so:

```
scale(r_p)  ~  scale(p) / duration
```

A rate scale far too large can amplify the untrained network's outputs enough to
cause unrealistic concentrations or solver failure on the first solve.

**Controlled axes** come from the controls store, always reachable as
`runtime_data.controls_store`, sampled over the run:

```python
def estimate_all_scales(runtime_data, target_names, config):
    controls_store = runtime_data.controls_store
    ...
```

A complete, runnable minimal version is in
[Tutorial 4](../tutorials/04_your_first_custom_py.md); [Fed-batch](../gallery/fed_batch.md)
shows the controlled-axis case for real.

## The axes

`EstimatedScales` has one field per group of quantities: modeled RMCs, modeled PVs,
cumulative inflow volume, modeled and controlled feed cumulative volumes and rates, feed
composition matrices, controlled PVs, and the biological rate vector.
Only `SCALE_V_in_cumulative` is required. Leave out any axis your data has no entries
on, such as the feed axes of a batch process: Hybrax fills it with an empty array. If you
leave out an axis your data does have, setup stops with an error that names the field.

Exact field names and shapes are in the
[API reference](../autoapi/hybrax/train/model_api/index), and `print_reaction_schema` will
show you the shapes for *your* dataset, which is faster than reading either.

For a process with no feeds and no process variables, most axes are empty. That is
normal, not a sign you did something wrong.

## Linear or affine

By default a bare array becomes a `LinearScaler`: plain division, bit-identical to doing
it by hand. Returning an `AffineScaler(scale, offset)` for one axis opts that axis into
affine scaling, useful when a quantity varies over a narrow band far from zero
(temperature around 37 °C, pH around 7).

:::{admonition} Offsets are rejected on rate axes
:class: warning
Rate scaling must be offset-free, because the value/derivative equivalence above only
holds for a pure multiplication. Supplying an `AffineScaler` with a non-zero offset for
`SCALE_modeled_ReactionOde_rates`, `SCALE_controlled_Inflows_rates`,
`SCALE_controlled_Outflows_rates`, `SCALE_modeled_Inflows_rates` or
`SCALE_modeled_Outflows_rates` is rejected.
:::

## How do I know it worked?

Look at the values first. `hybrax train --config train-config.json --dry-run` prints
every estimated scale, labelled by species, flow and process variable, without
training; `hxt.print_scale_values(wrapper)` prints the same table for any wrapper.
Without an `estimate_all_scales` hook every scale is 1.0; the dry
run's `train hooks default:` log line says whether the hook was found.

Then three signals from training, in order of usefulness:

1. **Initial loss.** A very large initial loss is a reason to inspect the initial
   predictions and the scales. Check whether concentrations and physical rates have
   plausible sizes. Poor scales are one possible cause; initial weights or incorrect
   dynamics can also produce a large loss.
2. **Gradient norm.** `grad_norm_curve.png` plots the **raw** norm, before clipping. If it
   stays above `grad_clip_norm`, most updates are being clipped.
3. **The rate panels.** Rates that saturate immediately or oscillate wildly usually mean a
   rate scale that is too large.

## Gotchas

- **Order matters at setup:** `estimate_all_scales` → `build_reaction_module` →
  `build_loss_module` → `build_learning_rate` → `build_optimizer`. Scales exist
  before the module, which is why they arrive as `scale_kwargs`.
- **Scales are frozen, never trained.** They are a property of the dataset.
- **Do not duplicate scales onto your inputs.** They live on the reaction module; read
  them via `inputs.reaction_module.SCALE_*` or its helpers.
- **`forward_from_collection` re-runs this hook**, but always against the run's own
  recorded training input, never against the collection you hand it for evaluation.
  Scales never drift from what the model was trained under: see
  [Silent failures](../troubleshooting/silent_failures.md).

## See also

- [Tutorial 4](../tutorials/04_your_first_custom_py.md): a working hook, and the same
  network trained with and without it over ten seeds.
- [The Reaction Module](reaction_module.md): the consumer of these scales.
- [Silent failures](../troubleshooting/silent_failures.md).
