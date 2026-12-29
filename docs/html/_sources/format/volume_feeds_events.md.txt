---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Volume, feeds and events

> Everything that moves liquid, and why volume is its own category rather than a state
> or a control. Read the last section even for a pure batch: sampling counts too.

This is where most real datasets go wrong, and where hybrax.format saves you the most work.

## Why volume is its own thing

Volume is not a state variable and not a control input. It is separate because:

- **Many operations affect it**: continuous feeds, boluses and sampling, each with
  different composition and timing.
- **It enters the ODE differently**: every feed stream `k` contributes a dilution term
  `(f_k / V) · (C_in[k,i] − c_i)` to *every* species `i`, and volume itself evolves as
  `dV/dt = Σ f_k`.
- **It carries composition**: a feed is not just litres, it is litres *of something*.

Get the volume description right and every one of those terms is written for you. Get it
wrong and they are all wrong together, quietly.

## The three things that move volume

```{code-cell} ipython3
import numpy as np
import hybrax.format as hxf

cs = hxf.serialization.load_process_collection("../_data/out/demo_fedbatch/data.json")
process = cs.processes["fedbatch_1"]

for name, vc in process.volume.volume_changes.items():
    print(f"{name:15s} {type(vc).__name__:20s} continuous={vc.is_continuous}")
```

| | Type | `is_continuous` | Values are |
|---|---|---|---|
| Pump running | `Inflow` | `True` | a **cumulative volume** trace |
| Bolus | `Inflow` | `False` | one **signed delta per event** |
| Sample draw | `Outflow` | `False` | one **negative delta per event** |

Two rules that catch most import bugs:

**Volume changes are stored in the volume unit (litres, kilograms) never as a rate.**
A continuous feed is the *cumulative* volume delivered; hybrax.format differentiates it to
get the flow. If your control software exported a flow rate, integrate it first.

**Sign is fixed by the type.** Feeds are non-negative, samples non-positive. The type
system encodes the convention and a validator enforces it.

```{code-cell} ipython3
feed = process.volume.volume_changes["glucose_feed"]
print("cumulative volume delivered:",
      np.asarray(feed.values.values)[[0, -1]], feed.unit)

bolus = process.volume.volume_changes["glucose_bolus"]
print("bolus times :", np.asarray(bolus.values.times))
print("bolus deltas:", np.asarray(bolus.values.values))

sampling = process.volume.volume_changes["sampling"]
print("sample deltas:", np.asarray(sampling.values.values)[:3], "...")
```

`hxf.discrete_events(process)` lists these bolus and sampling times as `bolus` and
`sample` entries, together with the process's other discrete times.

## Feed composition

Every `Inflow` carries a `FeedMedium`. This is chemistry, not decoration: it is
what makes the difference between "add 100 mL" and "add 100 mL containing 40 g glucose".

```{code-cell} ipython3
medium = feed.feed_medium
for name, comp in medium.components.items():
    print(f"{name:10s} {comp.concentration.value:8.1f} {comp.unit}")
```

:::{admonition} Declare every nonzero feed concentration
:class: important

A reactor species missing from a feed medium has zero concentration in that feed.
Dilution still applies: a feed that contains no biomass still *dilutes* biomass.
Declare every nonzero concentration explicitly. Explicit zeros, as above, are optional
but make it clear that the species is absent rather than unrecorded.
:::

:::{admonition} Feed concentrations must be constant
:class: important
A `FeedMediumComponent` concentration is schema-wise allowed to be a `TimeSeries`, but
`build_rhs_ode` raises `NotImplementedError` for it. In practice: use
`hxf.StaticVariable`. A feed whose composition genuinely changed over time needs to be
split into separate feed streams. See [Limits and gotchas](limits_and_gotchas.md).
:::

## Sampling is not optional bookkeeping

Every offline measurement came from a physical sample, and every physical sample removed
volume. If you have offline data, you had sample draws.

A sample is a **well-mixed removal**: amount and volume drop together, so concentrations
are *unchanged* at the instant of sampling. What changes is everything afterwards: a
smaller vessel dilutes differently.

Two things to keep in mind:

- **One draw, many assays.** Glucose, biomass and product measured from the same sample
  are one volume removal, not three.
- **Whole broth only.** Every sample is a discrete `Outflow`, which removes cells and
  liquid at the bulk concentration. Filtered samples (removing liquid but leaving cells
  behind) cannot be represented, because retention is only supported on continuous
  `Outflow`s.

If sample volumes are genuinely unknown, that is under-specified metadata, not zero.
Recording them as absent is defensible; recording them as `0.0` asserts something false.

## Event ordering at a shared timestamp

When a sample and a bolus share a timestamp (which happens constantly, because you
sample then feed) the order is fixed:

1. **Sample first.** The offline row describes the pre-feed reactor state.
2. **Bolus second.** It dilutes from the post-sample volume, then adds its mass.

hybrax.format and `hybrax.train` both apply this order. It is why a measurement timestamped
strictly *before* a bolus is unaffected by that bolus, and why the alignment validator
cares about measurements landing just *after* a sample.

## Checking your bookkeeping

```{code-cell} ipython3
import json
truth = json.loads(open("../_data/out/demo_fedbatch/ground_truth.json").read())
ok, message, _ = hxf.validate_volume_consistency(
    process, final_volume=truth["final_volume"])
print(message)
```

Run this whenever you build a fed-batch dataset. A per-stream balance sheet against the
volume you actually measured localises the error to one stream immediately.

## A transport-only sanity check

The strongest test available, and it costs nothing: set every biological rate to zero and
integrate. With no biology, concentrations may only change through feed composition,
dilution and sampling. If something moves that shouldn't (or a `pseudobatch_concentration`
trace jumps at a pure sampling event) the volume accounting is wrong, and you have found
it before fitting anything.

## Cropping a process to a window

`hxf.crop_process(process, start, end)` returns a copy of a process restricted to the
time window `[start, end]`. Solving the copy from the original's pre-event state at
`start` reproduces the original on the window (when controls are spline-backed and
dynamics do not depend on cumulative-flow offsets, since cumulative flows restart at
`0`), so the volume bookkeeping has to be cut consistently:

```python
window = hxf.crop_process(process, start=48.0, end=96.0)
```

- The copy keeps absolute time: its `time_axis` runs from `start` to `end`.
- Every time series is cut to the window. A spline keeps its pieces inside the window,
  and a series with samples gets a sample at each end if it has none there. Jump and
  kink times at the window ends are dropped, since they are no longer interior.
- Continuous volume changes (feeds, outflows) are cumulative, so they restart at
  exactly `0` at `start`.
- `volume.initial_volume` becomes the volume just *before* any event at `start`: the
  original initial volume plus everything fed, added and removed before `start`.
- Samples and boluses at `start` stay in the copy and apply there, as they would
  in the original. Samples at `end` stay too; boluses at `end` are dropped, since
  they cannot change anything inside the window.
- `pseudobatch_concentration` and `pseudobatch_transform` are dropped: they depend on
  the feeds since the original start. Rebuild them on the copy if you need them.
- [Constants](data_model.md#constants) and other static process variables are copied
  unchanged. One whose value depends on where the window starts — generations completed
  so far, say — has to be recomputed on the copy.

`hybrax.train` augmentation uses it to build
[window children](../train/prepare.md#window-children).

## Gotchas

- **Continuous feed values must be cumulative and non-decreasing.** A trace that dips
  implies negative flow; `validate_cumulative_direction` flags it.
- **A continuous feed must not jump.** The solver integrates only its rate, so a step in
  the cumulative trace would be lost; `validate_breaks` rejects `jump_times` on it. A
  sudden addition is a bolus. Where the rate changes, declare a kink instead (see [Jumps
  and kinks](time_series_and_splines.md#jumps-and-kinks)).
- **An `Inflow` with no `feed_medium`** raises when the process ordering is
  built.
- **A feed naming a species that is not in `reactor_medium.components`** also raises: 
  hybrax.format will not invent a state for it.
- **Modeled feeds exist.** `is_controlled=False` on a feed means the *model* predicts the
  flow rate. That is an advanced case; see [the Reaction Module](../train/reaction_module.md).

## See also

- [Gallery: fed-batch](../gallery/fed_batch.md): all of this in one worked example.
- [The pseudobatch transform](pseudobatch_transform.md): optional utilities that remove
  dilution from measured concentrations.
- [The Bioprocess ODE](bioprocess_ode.md): the terms generated from this description.
