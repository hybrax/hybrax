# Prepare

> The step where a dataset stops being data and becomes a training problem: done once,
> reused by every model you fit against it.

```bash
hybrax prepare --config prepare-config.json [--output-dir DIR] [--overwrite]
```

## Why it is a separate command

Because it is deterministic and shared. Prepare handles what is a property of *the
dataset* rather than *the model*:

- **validation** of the raw dataset, and again after the hooks below, under the stricter
  training rules;
- your **preparation hooks**: `transform_process_collection`, then, if configured,
  augmentation with `transform_augmented_child`, then
  `transform_augmented_process_collection`;
- the **controls**: which inflows, outflows and process variables drive each process,
  checked against `prepare.required_control_names` and, by default, across processes;
- **provenance**: input and `custom.py` hashes, package versions and a content hash.

Which measurements are fit targets is not decided here: `train` picks them from
`data.target_source` and `data.targets`.

Once written, training reads only `prepared/prepared.json`. Twenty models fitted against
the same prepared artifact start from a byte-identical problem, which is what makes
comparisons between them meaningful.

## What it writes

```
prepared/
├── prepared.json                     the artifact: the only thing training reads
├── prepare_config.json               exactly what produced it
├── prepare_diagnostics/              if prepare.diagnostics (default) and controls exist
│   └── <process>_controls.png        how each control was interpreted
└── augmented-data.png                only if augmentation produced children
```

Each process with at least one control gets a diagnostics PNG. If drawing the control
diagnostics fails, prepare logs a warning and still succeeds.

**Look at the diagnostics the first time you prepare your own data.** They show the
fitted control traces against the raw points: a feed spline that overshoots, or a
smoothing setting that flattened a real step change, is obvious there and invisible
later.

## Configuration

```json
{
  "prepare": {
    "raw_input": "data.json",
    "strict_format_validation": false
  },
  "custom_py": "custom.py"
}
```

`raw_input` accepts a `BioProcessCollection`, as a file or a directory.
`strict_format_validation` decides whether hybrax.format validation failures
stop the run or are reported and tolerated: set it `true` for a dataset you intend to
publish.

Splines are whatever `hybrax.format` fits: an exact interpolating fit by default
(`smoothing_s=0`). To smooth a noisy control before prepare uses it, fit your own
spline in `transform_process_collection` and pass a nonzero `smoothing_s`: see
[Time series and splines](../format/time_series_and_splines.md#fitting-one).

## Hook: `transform_process_collection`

**Fires:** during prepare, on the loaded collection after `prepare.process_rename_map`
is applied, before anything is derived.
**Signature:** `(collection, config) -> collection`
**Default:** returns the collection unchanged.

The hook sees the renamed process names. Do not rename the processes in
`process_rename_map` again in the hook.

This is the hook for "my dataset needs one adjustment before it is usable". Augmentation
works from what it returns. To change augmented children too, use
[`transform_augmented_child`](#hook-transform_augmented_child) for one child at a time or
[`transform_augmented_process_collection`](#hook-transform_augmented_process_collection)
for the finished collection.

```python
def transform_process_collection(collection, config):
    """Drop the first hour of every run: the inoculation transient."""
    del config
    for process in collection.processes.values():
        for component in process.reactor_medium.components.values():
            ts = component.concentration
            if ts.times is None:
                continue
            keep = np.asarray(ts.times) >= 1.0
            component.concentration = TimeSeries(
                times=np.asarray(ts.times)[keep],
                values=np.asarray(ts.values)[keep],
            )
        process.time_axis.start = 1.0
    return collection
```

Three things it is genuinely used for:

**Making a fixed derivative learnable.** If your `reaction_ode` drives a process
variable with a hard-coded relaxation and you would rather learn it, swap the derivative
for a named rate and declare it: the reaction module then predicts it:

```python
def transform_process_collection(collection, config):
    del config
    for process in collection.processes.values():
        ode = process.reaction_ode
        if ode is None or "product_ratio" not in ode.derivatives:
            continue
        ode.derivatives["product_ratio"] = "r_product_ratio"
        ode.rates["r_product_ratio"] = (None, None)
    return collection
```

**Smoothing controlled signals.** A noisy online trace is about to be differentiated to
give a flow rate, and noise differentiates badly. Fitting a smoothing spline here
(`fit_timeseries_spline(series, smoothing_s=0.1)`) is usually worth it, and it is also
the fix for the pseudobatch performance cliff described in
[Time series and splines](../format/time_series_and_splines.md).

**Trimming events outside the time axis.** An event recorded at or after `time_axis.end`
has nowhere to be applied.

## Hook: `transform_augmented_child`

**Fires:** during prepare, once per generated augmented child, after all of its state
values are set and before it enters the collection.
**Signature:** `(*, child, parent, config) -> child`
**Default:** none; children are used as augmentation built them.

Every child goes through it — full-run children, [window children](#window-children) and
`points: "measurements"` children alike — so the hook is the place for anything one child
needs that depends on where it starts or on the parent it came from. `parent` is the
parent process itself, for reading: do not change it, or every later child of that parent
inherits the change. Return the child; it keeps the key and `parent_process` link
augmentation gave it, and returning a child of another parent is an error.

The typical use is a [constant](../format/data_model.md#constants) whose value describes
the run up to the child's start. `hxf.crop_process` copies constants unchanged, so a
window child would otherwise carry its parent's value:

```python
import numpy as np

def transform_augmented_child(*, child, parent, config):
    """Carry the generations a batch culture completed before this child starts."""
    del config
    biomass = parent.reactor_medium.components["biomass"].concentration
    start = child.time_axis.start
    grown = float(biomass.evaluate(start, side="left")) / float(
        biomass.evaluate(parent.time_axis.start)
    )
    # The parent's own value is where its run started, so add to it: a child of
    # a parent induced after three generations starts at three plus its own.
    child.constants["g0"].values.value = (
        parent.constants["g0"].values.value + np.log2(grown)
    )
    return child
```

That doubling argument holds for a batch culture with no sampling and no feed. Once
volume changes, biomass concentration no longer tracks growth — a feed dilutes it and a
sample does not — so a fed-batch run needs the dilution-corrected amount instead, for
example from `pseudobatch_concentration` or the accumulated dilution factor of
`hybrax.format.splines.build_pseudobatch_transform`.

Prepare logs one `INFO` line per run when children really start after their parent and no
hook is defined, naming the constants they inherit unchanged. A constant that does not
depend on the start — a setpoint, an inoculum property — needs nothing; the line is there
because the ones that do depend on it are silent otherwise.

For changes that need the whole collection, or that also apply to parents, use
[`transform_augmented_process_collection`](#hook-transform_augmented_process_collection),
which runs after every child has passed through this hook.

## Hook: `transform_augmented_process_collection`

**Fires:** during prepare, after augmentation and before the prepared collection is
validated.
It runs whenever `custom.py` defines it, also without `prepare.augmentation`.
**Signature:** `(collection, config) -> collection`
**Default:** none; the collection is used as augmentation left it.

Use it for anything that depends on the augmented children, such as a value computed
from where a [window child](#window-children) starts. Children are
`AugmentedBioProcess` instances with a `parent_process` name, and a window child keeps
absolute time, so `process.time_axis.start` is where its window starts. Because the hook
also runs without augmentation, one `custom.py` serves augmented and unaugmented
configs alike.

```python
from hybrax.format.dataclasses import (
    AugmentedBioProcess, ProcessVariable, StaticVariable,
)

def transform_augmented_process_collection(collection, config):
    """Give every process a static control: time since its parent started."""
    del config
    for process in collection.processes.values():
        offset = 0.0
        if isinstance(process, AugmentedBioProcess):
            parent = collection.processes[process.parent_process]
            offset = process.time_axis.start - parent.time_axis.start
        process.process_variables["t_offset"] = ProcessVariable(
            name="t_offset", unit=process.time_axis.unit, is_controlled=True,
            values=StaticVariable(offset),
        )
    return collection
```

Everything after it checks its result as it checks augmentation's: the training
validation, the `parent_process` references and the controls. Every process needs the
same process variables, so give parents the new control too, as above; this holds even
with `require_consistent_controls` off. The augmentation preview plot shows the
collection the hook returns, one row per parent with children, and is skipped if the
hook removes every child. In `semantics_provenance`, changes the hook makes to a
process's reactor or feed components are attributed to
`transform_augmented_process_collection`; a process it adds, or renames, counts as
created by it.

## Targets

A target is a measured quantity the loss is computed against. Which measurements qualify
comes from `data.target_source` ([Configuration](config.md)), filtered by
`data.targets` if you name them explicitly.

:::{admonition} Every target needs a measurement at t₀
:class: warning

This is the most common first-run failure on real data. If a target has no measured value
at the first time of the union grid, training stops with:

```
Process 'run_1': target 'glucose' has no measurement at union_grid t[0] = 0.0
```

The initial condition has to come from somewhere. Three fixes, in the message: supply a
t₀ measurement, represent the quantity as a `StaticVariable` if it genuinely does not
vary, or drop it from the targets.

Real datasets often start offline sampling at t = 1 h. Either backfill t = 0 from the
medium recipe (which you know) or move `time_axis.start`.
:::

Targets must also be **consistent across processes**. A model trained on runs that
measure different things has no single output layout; this is rejected rather than
silently intersected.

## Augmentation

`prepare.augmentation` generates synthetic sibling processes (resampled in time, with
noise) to enlarge a small dataset. Children are named `{parent}__aug_{NNN}` and carry a
`parent_process` reference so cross-validation can keep a parent and its synthetic
children in the same fold. Without that grouping, an augmented sibling in the training
set leaks the held-out parent.

The `augment_state_values` hook lets you control the generated values per state. It runs
for every state whose values augmentation sets, also for those without noise. This is
advanced; see [Gallery](../gallery/index.md).

### Children per parent

`children` (required) says which children each parent gets, as a list of groups. A group
has `n` children, and an optional [`window_fraction`](#window-children) that they share.
A plain list applies to every parent:

```json
"children": [{"n": 5}]
```

To treat parents differently, map parent names to their own lists. `"*"` stands for all
other parents:

```json
"children": {
  "*": [{"n": 10, "window_fraction": 0.2}, {"n": 5}],
  "short_run": [{"n": 15}],
  "odd_run": []
}
```

Here most parents get ten short windows and five full-length children, `short_run` is
never cropped, and `odd_run` gets no children.

- A named parent uses only its own list; nothing is added from `"*"`.
- Without `"*"`, parents that are not named get no children.
- Names are the ones after `process_rename_map` and `transform_process_collection`. A
  name that matches no parent is an error.

### Noise

`noise_std` (required) sets the standard deviation of the Gaussian noise on each modeled
state. It has two parts, and at least one is needed:

```json
"noise_std": {
  "multiplicative": {"*": 0.05, "product": 0.02},
  "additive": {"glycerol": 0.1}
}
```

- **`multiplicative`** is a fraction of the value: `0.05` is 5% of it. Values of exactly 0
  stay 0.
- **`additive`** is absolute, in the state's own units.

Each part maps state names to levels, and `"*"` stands for every modeled state the part
does not name. A plain number is short for `"*"` alone, so
`"noise_std": {"multiplicative": 0.05}` puts 5% noise on everything. A state in both
parts gets both: the standard deviation is √((multiplicative · value)² + additive²), here
2% for `product`, and 5% plus a floor of 0.1 for `glycerol`.

- **Every modeled state must be covered** by a name or `"*"` in at least one part, so that
  none is left without noise by accident. Use 0 for no noise:
  `{"multiplicative": {"biomass": 0.05, "*": 0}}` noises biomass only.
- **`"*"` in `additive` needs one unit.** Prepare raises if the states it covers have
  different units, because one absolute number would mean something else for each. Only
  `"*": 0` is always allowed.
- **A percentage needs a true zero.** Do not use `multiplicative` for a state like pH or a
  temperature in °C.
- **A constant state** (a `StaticVariable`) cannot be noised. If `"*"` covers one, set it
  to 0.
- With `points: "spline"`, a noised state needs a fitted spline. With
  `points: "measurements"`, the noise goes onto the measured values, so it does not.

Reactor-medium values are clipped at 0 after the noise is added.

### Window children

By default every child covers its parent's whole run. A group's `window_fraction` makes
its children cover a window of the run instead, so training also sees solves that start
mid-run from a real state. `points` chooses where the child's state values come from:

```json
{
  "seed": 0,
  "children": [{"n": 15, "window_fraction": {"min": 0.15, "max": 0.35}}],
  "points": "measurements",
  "noise_std": {"multiplicative": 0.05}
}
```

- **`window_fraction`** (default `1.0`) is the window length as a fraction of the
  parent's duration. It is a number in `(0, 1]`, or a `{"min": ..., "max": ...}` range
  that each child draws its own fraction from uniformly. A range practically never
  draws a full-length child, even with `"max": 1.0`; add a group without
  `window_fraction` for those.
- **`points: "spline"`** (default) resamples the parent's splines onto
  `n_time_points` jittered points, as without windows. The window start is drawn
  uniformly so that the window fits inside the parent's time axis. If a grid point
  lands just after a sampling event, the whole window is drawn again.
- **`points: "measurements"`** keeps the parent's real measurement times and values
  in the window, plus noise; leave `n_time_points` unset. The window starts at a
  measurement time at which every noised state is measured, drawn uniformly
  from those up to the first one whose window reaches the last measurement, so no
  child is a short stub at the end of the run. If one state is sampled rarely, this
  leaves few starts; set its noise to 0 to lift the limit. If no measurement falls in
  the window after its start, the window reaches to the next one. A modeled state not
  measured at the window start gets its spline value there.

A child shorter than its parent is cut from it with
[`hxf.crop_process`](../format/volume_feeds_events.md#cropping-a-process-to-a-window):
it keeps absolute time and the parent's feeds, events and controls on the window, and
starts from the parent's volume at the window start.

Windows have a few requirements:

- A child needs a value for every modeled state at its start. With `points: "spline"`,
  every modeled state of a parent with window children therefore needs a fitted spline,
  also those without noise. With `points: "measurements"`, a state needs one only if it is
  not measured at every time where a child can start. Constant states need none.
- A stateful reaction module (`n_latent > 0`) cannot train on children that start
  after their parent unless its `initial_latent` is marked with
  `@supports_mid_run_latent`: otherwise their latent state would start from the default
  zeros, without the history before the window. Training, holdout evaluation and forward
  evaluation raise when such a child is among the processes they solve.

### Initial state

A child's solve starts from its state values at its first time point.
`add_noise_to_initial_state` decides whether the noised states are noised there too:

- **`true`** (default): the value is noised like every other point of the child, so
  training sees solves that start from imprecise values, as measured ones are.
- **`false`**: the value comes from the trajectory `points` chose, without noise. That is
  the parent's spline value with `points: "spline"`, and the parent's measurement with
  `points: "measurements"`.

Set it per state with a mapping, for example `{"*": true, "biomass": false}`. The mapping
must cover every noised state, by name or with `"*"`.

Noise at the start shifts the whole solve. Compare additive noise with the start values,
above all for biomass, which often starts low: noise of similar size changes the inoculum
by a large factor, or clips it to zero so that nothing grows. Multiplicative noise avoids
that. Additive noise also pushes some starts that are truly 0, such as product, above 0;
use multiplicative noise only for such a state, or set `false` for it.

A smoothing spline need not pass through the measurement at the start of the run, and
before a state's first measurement it is extrapolated, which prepare warns about. The
spline of a parent that `hxf.crop_process` cut at a bolus starts at the value after the
bolus, although the solve still applies the bolus there. To start from another value,
such as the raw measurement, set it in
[`transform_augmented_child`](#hook-transform_augmented_child):

```python
from dataclasses import replace

import numpy as np

def transform_augmented_child(*, child, parent, config):
    """Start children that begin with their parent from its first measurement."""
    del config
    if child.time_axis.start == parent.time_axis.start:
        measured = parent.reactor_medium.components["biomass"].concentration
        assert measured.times[0] == parent.time_axis.start
        biomass = child.reactor_medium.components["biomass"]
        values = np.array(biomass.concentration.values)
        values[0] = measured.values[0]
        biomass.concentration = replace(biomass.concentration, values=values)
    return child
```

## Gotchas

- **Prepare does not overwrite without `--overwrite`.** It exits non-zero with an error.
- **`--overwrite` deletes everything already in `--output-dir`**, regardless of what put it
  there, before writing fresh output. There is no partial or selective overwrite.
- **`--output-dir` is optional.** It overrides `output.dir` from the config, which itself
  falls back to the literal `output/` if neither is set.
- **`transform_process_collection` and `transform_augmented_process_collection` must
  return the collection.** Returning anything else, such as `None` after changing it in
  place, raises `TypeError`. The same holds for `transform_augmented_child` and its
  child.
- **Prepare is where bad volume descriptions become visible**: via the diagnostic plots,
  not via an error. Look at them.
- **Programmatic prepare takes a loaded config, not a path**: call `load_prepare_config`
  first, then `prepare_artifact`.

## See also

- [Configuration](config.md): the `prepare` section in context.
- [Validating and inspecting](../format/validate_and_inspect.md): do this before preparing.
- [Training](train.md): what consumes the artifact.
- [Customization](hooks_cheatsheet.md).
