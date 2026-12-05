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

<!-- LOCK -->
# 1. Import your Data


> Turn a CSV of experimental measurements into a hybrax.format
> `BioProcessCollection` that you can save, share and train on.


`Hybrax` only requires you to import your training data once into its JSON format. Everything downstream 
is derived from your data entered in this step.
Here, we build a simple **batch** run with three measured species and no volume
changes. However, the `Hybrax` data format is designed to accomodate a diverse set of bioprocess conditions, for example
* [feeds, boluses and sampling volume changes](../gallery/fed_batch.md),
<!-- UNLOCK -->
* [chemical degradation rates](../gallery/glutamine_decay.md), and
* [modeled process variables](../gallery/modeled_pv.md).


```{code-cell} ipython3
:tags: [remove-cell]

%matplotlib inline
```

## 1.1 Example data

```{code-cell} ipython3
:tags: [remove-input]

from pathlib import Path
RAW = Path("../../../examples/tutorial_01_your_first_dataset/offline.csv").resolve()
print("".join(RAW.read_text().splitlines(keepends=True)[:6]), end="")
print("...")
```

One row per sample, one column per assay. Three runs share the file; we build `run_1`.

```{code-cell} ipython3
import pandas as pd

df = pd.read_csv(RAW)
run_1 = (
    df[df["run"] == "run_1"]
    .sort_values("time_h")
    .rename(columns={"time_h": "time", "biomass_gL": "biomass",
                      "glucose_gL": "glucose", "product_gL": "product"})
)

print(len(run_1), "samples from", run_1["time"].iloc[0], "to", run_1["time"].iloc[-1], "h")
```

```{code-cell} ipython3
import matplotlib.pyplot as plt

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6, 7))
for ax, name in zip(axes, ("biomass", "glucose", "product")):
    ax.plot(run_1["time"], run_1[name], marker="o", label=name)
    ax.set_ylabel(f"{name} (g/L)")
    ax.legend()
axes[-1].set_xlabel("time (h)")
fig.suptitle("run_1 measurements")
fig.tight_layout()
```

## 1.2 Measurements become `TimeSeries`

Every time-varying quantity in hybrax.format is a `TimeSeries` which pairs `times` and `values`.

```{code-cell} ipython3
import numpy as np
import hybrax.format as hxf

biomass = hxf.TimeSeries(
    times=run_1["time"].to_numpy(),
    values=run_1["biomass"].to_numpy(),
)
biomass
```

<!-- LOCK -->
:::{admonition} Notes
:class: note
- Each measured species is its own `TimeSeries` naturally enabling irregular sampling.
- The `times` vector must be **strictly increasing**.
- `jump_times` (optional) records where this series is discontinuous, and
  `kink_times` (optional) where only its slope steps. Smoothing-spline fitting
  (`hybrax.format.splines.fit_smoothing_spline`) splits at jumps and puts
  corners at kinks (at a corner the fitted value stays continuous, but its
  first derivative may step). Validation checks a stored spline against both,
  and for a control they become solver stop times. Bolus feeds and sampling
  are declared on `Volume.volume_changes` instead; see
  [Volume, feeds and events](../format/volume_feeds_events.md).
- For a quantity that genuinely does not change, use `hxf.StaticVariable(value)` instead.
:::


## 1.3 Concentrations become `ReactorMediumComponents`
<!-- UNLOCK -->

The **reactor medium** is what is in the vessel. Each component carries its own unit,
because hybrax.format never converts units for you: it only checks that you were
consistent.

```{code-cell} ipython3
components = {
    name: hxf.ReactorMediumComponent(
        name=name,
        unit="g/L",
        concentration=hxf.TimeSeries(
            times=run_1["time"].to_numpy(),
            values=run_1[name].to_numpy(),
        ),
        bounds=(0.0, None),      # metadata: a concentration cannot be negative
    )
    for name in ("biomass", "glucose", "product")
}

reactor_medium = hxf.ReactorMedium(
    name="defined_medium",
    density=1.0,
    density_unit="kg/L",
    components=components,
)

from pprint import pprint
pprint(reactor_medium.components)
```

:::{admonition} Notes
:class: note
- The `bounds` declare the valid range of a quantity. Validation flags measurements outside it, but nothing clamps model predictions and the default training loss ignores bounds. The optional `hybrax.train.BoundsViolationLossModule` turns them into soft penalties.
- The units are explicitly required. This avoids ambiguity and enables validation downstream.
:::

## 1.4 The clock and the vessel

```{code-cell} ipython3
time_axis = hxf.TimeAxis(
    unit="h",
    start=0.0,
    end=14.0,
    time_reference="inoculation",   # what t = 0 means
)

volume = hxf.Volume(initial_volume=1.0, unit="L")   # batch: nothing moves volume
```

`time_reference` is what makes runs from different sources alignable: "t = 0 is
inoculation" and "t = 0 is first feed" are different clocks, and later you will want to
know which one you had.

<!-- LOCK -->
`Volume` with no `volume_changes` is a true batch. Note what this claims: no feeds, no
boluses, and no sampling volume. That is a real assertion about the simulated experiment. If
your real world data contains volume changes, see
[Volume, feeds and events](../format/volume_feeds_events.md).
<!-- UNLOCK -->

## 1.5 Assemble the ``BioProcess``

```{code-cell} ipython3
process = hxf.BioProcess(
    metadata=hxf.BioProcessMetadata(
        name="run_1",
        process_type="batch",
        notes="Simulated E. coli batch culture on glucose.",
    ),
    time_axis=time_axis,
    volume=volume,
    reactor_medium=reactor_medium,
)
```

That is the whole process. Notice what you did **not** write: any dynamics. hybrax.format
generated a default reaction ODE for you:

```{code-cell} ipython3
print("rates      :", list(process.reaction_ode.rates))
print("derivatives:", process.reaction_ode.derivatives)
```

Each species gets a specific rate `q_<species>`, and its derivative is
`q_<species> * biomass`. Those rates are exactly what a model will predict later.

:::{admonition} This is why a component must be called `biomass`
:class: warning
Auto-generation gives every reactor-medium component a specific rate (per unit
biomass), so it needs a component named `biomass`. Without one, constructing a
`BioProcess` with auto-generated dynamics raises immediately.
To construct a `BioProcess` without biomass, supply an explicit `reaction_ode`.
Current validation and `hybrax.train` preparation still require a `biomass`
reactor component. You can also supply an explicit `reaction_ode` to replace
the default dynamics. See [The Bioprocess ODE](../format/bioprocess_ode.md).
:::

## 1.6 Collect and save

Setting `case_id`/`organism`/`citation` on a `BioProcessCollection` marks it as
a full case study, i.e. all experiments pertaining to a certain publication or
process development campaign. Leaving those unset (the default) is fine too: this
means raw or intermediate data with no case-study identity yet, the same
container either way.

```{code-cell} ipython3
collection = hxf.BioProcessCollection(
    case_id="my_first_dataset",
    organism="Escherichia coli",
    citation="Simulated data: tutorial only.",
    processes={"run_1": process},
)

out = Path("../_data/out/runs/tutorial_01").resolve()
out.mkdir(parents=True, exist_ok=True)
hxf.serialization.save_process_collection(collection, out / "data.json")
print(f"./{(out / 'data.json').relative_to(out.parents[5])}")
```

Note: save/load functions live on `hxf.serialization`, not on the package root.

Now we can have a look at the full JSON file describing the dataset we just created:

:::{dropdown} Full `data.json`
```{literalinclude} ../_data/out/runs/tutorial_01/data.json
:language: json
```
:::

## 1.7 Check the round trip

```{code-cell} ipython3
reloaded = hxf.serialization.load_process_collection(out / "data.json")
run = reloaded.processes["run_1"]

print("runs        :", list(reloaded.processes))
print("components  :", list(run.reactor_medium.components))
print("first 3 t   :", np.asarray(run.reactor_medium.components["biomass"].concentration.times)[:3])
print("first 3 X   :", np.asarray(run.reactor_medium.components["biomass"].concentration.values)[:3])
```

## What you learned

- Every time-varying quantity is a `TimeSeries`; every constant is a `StaticVariable`.
- Components are grouped by **physical role**: reactor medium, volume, process variables.
- `bounds` and `time_reference` are metadata, and both matter later.
- hybrax.format writes the default biology for you, in terms of specific rates.

## What's next

You can run the full tutorial at `examples/tutorial_01_your_first_dataset/run.py`.

- **[Tutorial 2](02_look_at_it.md)**: check that the package understood your data the
  way you meant it.
- Measuring something that is not a concentration (pH, DO, off-gas)? That is a
  **process variable**: [The data model](../format/data_model.md).
- Fed-batch? [Volume, feeds and events](../format/volume_feeds_events.md), then
  [Gallery: fed-batch](../gallery/fed_batch.md).
