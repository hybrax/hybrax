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

# Validating and inspecting

> Make the package report what it understood, before you spend a day training against a
> misdescribed dataset. The cheapest page in the guide to read.

## Validation collects data-quality problems instead of raising

For data-quality problems, validators return `(ok, message)` rather than throwing. That is
deliberate: it lets the aggregate collect **all** problems in one pass, so you fix a
dataset once instead of discovering issues one failed run at a time. Passing the wrong
object type is the exception: `validate_process` needs a `BioProcess` and
`validate_for_publication` a `BioProcessCollection`, and both raise `TypeError`
otherwise.

```{code-cell} ipython3
import hybrax.format as hxf

collection = hxf.serialization.load_process_collection("../_data/out/demo_fedbatch/data.json")
process = collection.processes["fedbatch_1"]

ok, messages = hxf.validate_process(process)
print("ok:", ok)
for line in messages:
    print(" ", line)
```

`validate_for_publication` runs the same per-process checks on every run and adds
cross-process checks that all runs share one structure: the same components, process
variables and units, and the same time-axis unit and reference (start and end may
differ). Training checks more on top of this, for example that
every run declares the same `reaction_ode`.

```{code-cell} ipython3
ok, per_process = hxf.validate_for_publication(collection)
print("ok:", ok, "| sections:", list(per_process))
```

Note the two synthetic sections: `__consistency__` holds the cross-process results and
`__augmented__` checks that augmented children reference real parents.

## What each check is actually protecting you from

| Check | The real-world bug |
|---|---|
| `validate_volume_change_sign` | A feed imported as negative or a sample as positive. The single most common import bug. |
| `validate_volume_change_states` | A feed with no feed medium, or a declared feed component whose unit differs from its dynamic reactor counterpart. |
| `validate_measurement_sampling_alignment` | An offline measurement timestamped just *after* its own sample draw. Corrupts the dilution factor and every spline built on it. |
| `validate_biomass_in_reactor_medium` | Auto-generated dynamics with nothing to be specific *to*. |
| `validate_timeseries_shape` | Mismatched `times`/`values` lengths. |
| `validate_breaks` | A stored spline that steps or kinks where its `jump_times`/`kink_times` say it does not, or a continuous feed with a jump the solver would lose. |
| `validate_cumulative_direction` | A cumulative feed that decreases, or a cumulative outflow that increases. |
| `validate_reaction_ode` | A dynamic state with no derivative entry. Omission is rejected; write `"0"` if you mean no dynamics. Also one name used twice, for example a reactor component and a process variable both called `glucose`: the ODE resolves symbols by name, so the reference would be ambiguous. |
| `validate_bounds` | An inverted or impossible `(lo, hi)`. |
| `validate_bounds_against_data` | A declared bound the data itself already violates, e.g. negative biomass with a `(0.0, None)` bound: metadata that was never checked against what was actually measured. |

:::{admonition} Measurements exactly *at* a sampling time are correct
:class: note
The alignment check is not complaining that a measurement coincides with a sample, that
is the normal case, since the sample is where the measurement came from. It flags
measurements timestamped *just after*, which implies the offline value describes
post-removal broth. Usually that is a timestamp-rounding artifact in the export.
:::

### The one that is not in the aggregate

`validate_volume_consistency` needs a number only you know (the measured final volume) 
so it is not part of `validate_process`:

```{code-cell} ipython3
import json
truth = json.loads(open("../_data/out/demo_fedbatch/ground_truth.json").read())

ok, message, total_change = hxf.validate_volume_consistency(
    process, final_volume=truth["final_volume"])
print(f"ok={ok}   total volume change = {total_change:+.4f} L\n")
print(message)
```

Initial volume plus every signed change should land on the volume you actually measured.
When it does not, the discrepancy tells you which stream is mis-scaled.

## Inspecting

### As text

```{code-cell} ipython3
hxf.print_process_structure(process, verbosity=1)
```

`verbosity` runs 1 to 3: 1 lists just the variable names, 2 adds data types and sizes,
and 3 adds units, bounds and the time and value range of each series, and the
discrete events: every bolus and sampling time, the controls' `jump_times` and
`kink_times` and the `other_discrete_events` times, each with its source and kind,
plus the number of unique solver stop times among them.
`hxf.print_process_events(process)` prints just that part. It is a summary that
shows up to five times per source and kind; `hxf.discrete_events(process)` returns
the full list.
`print_collection_structure` summarizes a whole collection; it does not list discrete
events.

### As plots

```{code-cell} ipython3
:tags: [remove-cell]

%matplotlib inline
```

```{code-cell} ipython3
fig = hxf.plot_process(process)
```

One panel per variable, shared x-axis. What you are looking for is the stuff a table
hides: a trace that never moves, a jump where no event happened, a run that starts
before inoculation.

### As equations

The most under-used call in the package:

```{code-cell} ipython3
hxf.print_rhs_ode(process)
```

This is the assembled right-hand side: the biological half you must supply, and the
physical half hybrax.format already wrote. Compare it against the fed-batch structure you
described: every feed should appear, every sample should appear, and nothing should
appear twice.

## Gotchas

- **`hxf.inspect` is not a module handle**, so `hxf.inspect.plot_process` raises on a
  fresh import. Always use `hxf.plot_process(...)` on the root; see [Limits and
  gotchas](limits_and_gotchas.md) for why.
- **`plot_timeseries` is not root-exported**: import it as
  `from hybrax.format.inspect import plot_timeseries`.
- **`validate_process` raises `TypeError`** if handed something that is not a
  `BioProcess`. That one *is* a hard error, because it is a programming mistake rather
  than a data-quality issue.
- **Validation is not run on save or load.** It is yours to call.

## See also

- [Tutorial 2](../tutorials/02_look_at_it.md): the same four calls as a walkthrough.
- [Errors](../troubleshooting/errors.md), when a check fails and you need the fix.
- [The Bioprocess ODE](bioprocess_ode.md): reading `print_rhs_ode` output properly.
