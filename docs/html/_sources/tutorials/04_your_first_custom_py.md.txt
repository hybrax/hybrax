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
# 4. Custom Models
<!-- UNLOCK -->

> Write a `custom.py` with your own reaction module and scale estimation, and train a
> model with and without scaling. For more on scaling, see
> [Scaling](../train/scaling.md).

In [Tutorial 3](03_train.md) every part of training used the defaults, but Hybrax is
very customizable. Users can define hook functions in a `custom.py` file that are executed
by Hybrax at varying stages of the training pipeline and setup (for each hook there is
a default that is used if the `custom.py` does not define it). Here we show how
to use `custom.py` to replace the default reaction module (the neural network that
predicts the reaction rates; in code this is a class derived from `RateModule`) with a
different implementation.

We also illustrate how to change the defined model based on options in the train config.
All user-defined hooks receive the parsed config as argument, which lets you use the
same `custom.py` to create different models. In this tutorial we show this by training
two models, one with and one without scaling (i.e. with every scaling factor set to 1.0;
scaling is explained [below](#scaled-and-physical-values) and on the
[Scaling](../train/scaling.md) page), and measuring the effect this has on training
robustness.

```{code-cell} ipython3
:tags: [remove-cell]

import os, shutil, subprocess, sys
from pathlib import Path
%matplotlib inline

WORK = Path("../_data/out/runs/tutorial_04").resolve()
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True)
EXAMPLE = Path("../../../examples/tutorial_04_your_first_custom_py").resolve()
shutil.copy(EXAMPLE / "data.json", WORK / "data.json")
shutil.copy(EXAMPLE / "custom.py", WORK / "custom.py")

ENV = {**os.environ, "JAX_PLATFORMS": "cpu", "MPLBACKEND": "Agg"}

def hxt_cli(*args):
    proc = subprocess.run([sys.executable, "-m", "hybrax.train.cli", *args],
                          cwd=WORK, env=ENV, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stdout + proc.stderr)
    return proc.stdout + proc.stderr

shutil.copy(EXAMPLE / "prepare-config.json", WORK / "prepare-config.json")
hxt_cli("prepare", "--config", "prepare-config.json",
         "--output-dir", "prepared", "--overwrite")

import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import hybrax.format as hxf

_collection = hxf.serialization.load_process_collection(WORK / "data.json")

def r2_by_target(run_dir):
    """Physical-space R^2 per target, averaged over processes. Scale-free, so
    it is the fair way to compare a scaled run against an unscaled one: their
    SCL losses live in different units and are not otherwise comparable."""
    df = pd.read_csv(WORK / run_dir / "predictions.csv")
    per_target = {}
    for name, process in _collection.processes.items():
        proc_df = df[df["process"] == name]
        t_pred = proc_df["t"].to_numpy()
        for species in ("biomass", "glucose", "product"):
            comp = process.reactor_medium.components[species].concentration
            t_meas = np.asarray(comp.times)
            y_meas = np.asarray(comp.values)
            y_pred = np.interp(t_meas, t_pred, proc_df[f"c_{species}"].to_numpy())
            ss_res = np.sum((y_meas - y_pred) ** 2)
            ss_tot = np.sum((y_meas - y_meas.mean()) ** 2)
            per_target.setdefault(species, []).append(1 - ss_res / ss_tot)
    return {k: float(np.mean(v)) for k, v in per_target.items()}
```

## Scaled and physical values

A bioprocess model handles numbers of very different sizes: biomass around 5 g/L,
glucose up to 20 g/L, cumulative feed around 0.1 L. Numbers of such different sizes make
training harder. Scaling divides each quantity by a typical size for it, which brings
them all into a similar range. The `estimate_all_scales` hook in `custom.py` picks these
sizes. Without it, every scaling factor is 1 and nothing is scaled.

A reaction module therefore handles values in two forms:

- **RAW** values are in physical units: g/L, litres, hours.
- **SCL** values are scaled: each RAW value divided (and optionally shifted) by a typical size for that quantity.

`hybrax.train` solves the ODE in SCL space. In this tutorial, we chose the largest
measured value of a concentration as its typical size, so scaled measurements lie
between 0 and 1.

The reaction module returns specific rates: the change in a concentration per hour,
divided by the biomass concentration. These rates have their own scales, estimated
separately (see below). For the rate scales we chose an average rate over a run, so the
scaled rates are roughly 1 in size. An untrained neural network already produces outputs of
about that size, so values like these are the easiest for it to learn.

Below, a tilde marks a scaled value: `c̃ = c / s_c` for a concentration and
`q̃ = q / s_q` for a rate, where `s_c` and `s_q` are their scales. The figure shows where
each form is used during training.

<img class="theme-diagram diagram-light" src="../_static/diagram_scaling_light.svg" alt="Diffrax integrates the scaled state. For each derivative it multiplies by the scales and calls physical_rhs, which divides the concentrations by their scales for the neural network, multiplies the network's scaled rates by the rate scales, and runs the mass balance in physical units. Diffrax divides the resulting derivative by the scales. The loss compares predicted and measured concentrations, both scaled; its gradients update the network weights.">
<img class="theme-diagram diagram-dark" src="../_static/diagram_scaling_dark.svg" alt="Diffrax integrates the scaled state. For each derivative it multiplies by the scales and calls physical_rhs, which divides the concentrations by their scales for the neural network, multiplies the network's scaled rates by the rate scales, and runs the mass balance in physical units. Diffrax divides the resulting derivative by the scales. The loss compares predicted and measured concentrations, both scaled; its gradients update the network weights.">

Diffrax, the ODE solver library hybrax uses, integrates the scaled state `ỹ`. Here `y`
holds the concentrations and the other integrated quantities, such as volume, and `s`
holds their scales. Each time diffrax needs a derivative, hybrax multiplies `ỹ` by `s`
and passes the physical state `y` to `physical_rhs`, the function that computes the
derivatives. `physical_rhs` divides the concentrations by their scales again to get
`c̃` for the neural net, multiplies the net's output `q̃` by the rate scales to get
physical rates `q`, and runs the mass balance in physical units. Diffrax divides the
resulting derivative by `s` again. The loss compares predicted and measured
concentrations, both scaled.

So the neural net only ever sees and produces scaled numbers. The concentration scales
put its inputs roughly between 0 and 1. The rate scales keep its outputs of order 1,
meaning roughly 1 in size rather than many times larger or smaller, and an output of
that size becomes a realistic physical rate.

## The `custom.py` file

First, how the two hooks fit together. When training starts, hybrax calls
`estimate_all_scales`, which reads the prepared data and returns an `EstimatedScales`
object with one `SCALE_*` field per group of quantities. hybrax then calls
`build_reaction_module` with those fields as keyword arguments, together with the seed,
the config and some information about the data, such as the target names. Our builder
keeps only the `SCALE_*` fields, passes them on to `BatchReactionModule` and
uses the seed to initialise the network's random weights reproducibly. Both hooks run
once, during setup. The module's `__call__` method is different: it runs every time the
solver needs the derivatives, several times per solver step. It receives the current
scaled state and returns the scaled specific rates for the mass balance.

A few names appear throughout. RMC stands for reactor-medium component: here biomass,
glucose and product. `inputs.SCL_modeled_RMCs` holds their scaled concentrations in that
order, and the network returns `[q_biomass, q_glucose, q_product]`, in the order the
rates are declared in the dataset. PV stands for process variable, such as pH or
temperature, and `Cin` for the composition of a feed. This batch process has no feeds
and no process variables, so most of the remaining fields in `estimate_all_scales` are
empty arrays (`jnp.zeros(0)`, an array with no entries). The two `Cin` scales are
computed from the feed compositions, which have no rows here, and the volume scale
(`SCALE_V_in_cumulative`) is the initial volume, 1 L.

Here is the whole file. The sections below go through its two parts: the reaction module
and the scale estimation.

```{literalinclude} ../../../examples/tutorial_04_your_first_custom_py/custom.py
:language: python
:linenos:
```

Three details in the reaction module matter.

`trainable_field()` marks the MLP weights as trainable. The optimizer only changes
fields marked this way. Every other array in the module stays frozen.

`super().__init__(**scale_kwargs)` must be called. It stores the scales on the reaction
module, and the rest of `hybrax.train` reads them from there.

`SCL_modeled_Inflows_rates=jnp.zeros(0)` and `SCL_modeled_Outflows_rates=jnp.zeros(0)`
are required even though `demo_batch` has no modeled feeds or outflows.
`ReactionOutputs` has no default for either. Leaving one out raises a `TypeError` when
the ODE is first solved, not when `custom.py` is imported.

:::{admonition} The double-scaling trap
:class: warning

A reaction module receives SCL inputs (`inputs.SCL_*`) and must return SCL rates in
`ReactionOutputs`. `hybrax.train` converts those rates back to physical units itself.
What the module computes in between is up to you.

The MLP (multilayer perceptron, a basic feed-forward neural network) in this tutorial
learns to output SCL rates, so it returns them directly. A module that computes physical
rates, for example Monod kinetics in g/L/h, must convert them with
`self.scale_modeled_ReactionOde_rates(...)` before returning them. Converting twice, or not at
all, leaves the rates off by the scale factor. The [gallery](../gallery/index.md) has
examples of both approaches. In short, compute in whichever form you like, but return
SCL.
:::

### How `estimate_all_scales` works

Each concentration scale is the largest absolute measured value for that species,
across all processes.

Each rate scale should be the typical size of that physical rate, so that the network's
output for it is of order 1. We estimate it from the data with

```
q_c  ~  |c_end - c_start| / ∫ biomass dt
```

:::{admonition} Why divide by the biomass integral?
:class: note

A specific rate `q_c` is the change in concentration per hour, per g/L of biomass. In a
batch, `d(c)/dt = q_c · biomass`. Every hour that biomass is present contributes to the
change in `c`, so what matters over a run is the biomass integrated over time,
`∫ biomass dt` (in g·h/L). Biomass present from the start counts for longer than biomass
grown near the end.

If `q_c` were constant, integrating over the run would give
`c_end - c_start = q_c · ∫ biomass dt`, which is the formula above.

In real runs `q_c` changes. Here the cells grow and produce quickly while glucose lasts
and slow down once it runs out. The formula then gives the average size of `q_c`,
weighted by how much biomass was present at each moment. The absolute value keeps the
scale positive. Scaling changes a rate's size, not its sign, so the scaled glucose rate
is still negative. Peak rate magnitudes are higher than this average, which is why the
scaled rates reach about 3 rather than 1 (the plot at the end of this tutorial shows
this). For a scale, that is close enough.
:::

`rate_scale_for` computes this for each process, integrating the biomass measurements
with the trapezoidal rule, and keeps the largest value across processes. Peak biomass
times run duration is a simpler estimate of the biomass integral. Here it gives a rate
scale about half as large, which also works. The scale only needs the right order of
magnitude. A rate scale far too large, though, can blow up the untrained network's
outputs into unrealistic concentrations, or make the solver fail on the first solve.

This estimate relies on the batch form `d(c)/dt = q_c · biomass`. With feeds or
dilution, concentrations also change for other reasons, so account for those before
using it (see [Scaling](../train/scaling.md)). It can also underestimate a rate that
changes sign during a run, because production and consumption cancel in
`c_end - c_start`.

## Train it

Point the config at the file with `custom_py`:

```{literalinclude} ../../../examples/tutorial_04_your_first_custom_py/train-scaled.json
:language: json
```

The `custom` section is free-form: `hybrax.train` passes it to every hook as
`config.custom`. Here it holds the one switch that `estimate_all_scales` reads.
`train-unit.json` is the same file with `"estimate_scales": false` and
`"dir": "run_unit"`. With the switch off, every scale is 1 ("unit scales"), so values
stay in their physical units. The two runs share the network, the learning rate
and the number of epochs, and differ only in their scales.

`"predictions": "parents"` writes the `predictions.csv` used for the comparison below,
with predictions for every original process (the default is `"none"`). "Parents"
excludes augmented copies of processes, which this tutorial does not use. The learning
rate is 0.01, ten times the default, in both configs, and `"checkpoint": { "every": 0 }`
turns off periodic checkpoints for these short runs.

As in [Tutorial 3](03_train.md), training reads prepared data. To follow along, work in
`examples/tutorial_04_your_first_custom_py/` and prepare the data once:

```bash
hybrax prepare --config prepare-config.json --output-dir prepared
```

```{code-cell} ipython3
:tags: [remove-cell]

shutil.copy(EXAMPLE / "train-unit.json", WORK / "train-unit.json")
shutil.copy(EXAMPLE / "train-scaled.json", WORK / "train-scaled.json")
shutil.copy(EXAMPLE / "forward-config.json", WORK / "forward-config.json")

SEEDS = range(10)

def train_seed(scales, seed):
    """Train one seed from train-<scales>.json into run_<scales>_s<seed>."""
    config = json.loads((WORK / f"train-{scales}.json").read_text())
    config["train"]["seed"] = seed
    config["output"]["dir"] = f"run_{scales}_s{seed}"
    path = WORK / f"train-{scales}-s{seed}.json"
    path.write_text(json.dumps(config, indent=2))
    hxt_cli("train", "--config", path.name, "--overwrite")
    return {"scales": scales, "seed": seed, **r2_by_target(f"run_{scales}_s{seed}")}
```

## Check the setup before training

Before a long run, check what training would build. `--dry-run` runs the whole training
setup, including every hook in `custom.py`, prints what it built and exits without
training or writing to the output directory:

```bash
hybrax train --config train-scaled.json --dry-run
```

```{code-cell} ipython3
:tags: [remove-input]

dry_run = hxt_cli("train", "--config", "train-scaled.json", "--dry-run").splitlines()
# Log lines (stderr) come after the tables in the captured text; in a terminal
# the hook lines appear first, so print them first here too.
for line in dry_run:
    if "hooks detected" in line or "hooks default" in line:
        print(line.split("harness: ", 1)[1])
tables = [line for line in dry_run if line.startswith(("+", "|")) or not line.strip()]
print("\n".join(tables).strip())
```

The first two lines list the hooks hybrax found in `custom.py` and the ones it uses the
defaults for. Here it found `estimate_all_scales` and `build_reaction_module`.

The `RhsOde` table shows the mass balance hybrax built from the data: one specific rate
per species, multiplied by biomass, with no feeds or dilution in this batch process.

The `RateModule` table lists every array in the reaction module. The MLP weights are
trainable and the scales are frozen. A field you forgot to mark with `trainable_field()`
would show up as frozen, with no warning anywhere else.

The `UserLossModule` table is empty because the default loss has no trainable
parameters.

The schema tables show which array index belongs to which species. The lengths of
`SCL_modeled_RMCs` and `SCL_modeled_ReactionOde_rates` are the values of
`self.n_modeled_RMCs` and `self.n_modeled_ReactionOde_rates`, used for `in_size` and
`out_size`. They also confirm that the outputs are ordered `q_biomass, q_glucose, q_product`.

The last table holds the scales that `estimate_all_scales` computed from the data.

The dry run builds the reaction module but never calls it, so mistakes inside
`__call__`, such as a missing `ReactionOutputs` field, only show up once training
starts.

In Python (`import hybrax.train as hxt`),
`hxt.build_untrained_wrapper("train-scaled.json")` returns the same untrained
model. `hxt.print_trainable_structure`, `hxt.print_reaction_schema` and
`hxt.print_scale_values` print the individual tables for it.

:::{admonition} A misspelled hook name is silent
:class: warning
hybrax finds hooks by their exact name. A function called `build_reaction_modul` (one
letter short) raises no error. hybrax uses the default module instead, and yours never
runs. The only sign is that the hook appears in the `train hooks default` line. If a
change to `custom.py` seems to have no effect, check that line first. See
[Silent failures](../troubleshooting/silent_failures.md).
:::

Once the setup looks right, train both settings:

```bash
hybrax train --config train-scaled.json
hybrax train --config train-unit.json
```

`run.py` in the same folder runs this for ten seeds per setting and produces the
comparison below.

## Did it help?

The loss is the error score that training tries to reduce. It is not a fair way to
compare these runs: the unscaled run's loss is a mean squared error in raw (g/L)², the
scaled run's is relative to each target's scale, and those are not the same number.

Instead we use **R²**, a score without units. We compute it from each run's predictions
and the measurements in g/L, at the measurement times. R² = 1 is a perfect fit; 0 is no
better than always predicting the average measurement.

One run per setting is not enough either. Training starts from random network weights,
and the **seed** fixes that random starting point. How well an unscaled run ends up
fitting depends a lot on where it started, so we train each setting ten times, with ten
different seeds, on the same data.

For each seed and target, we compute R² separately for each of the three processes and
average the three scores. Each dot below is that average for one seed, and the bar is
the mean over the ten seeds. In the table, "worst" is the lowest of these ten averages.
These are fits to the training data, not predictions for new processes.

```{code-cell} ipython3
:tags: [remove-input]

jobs = [(scales, seed) for scales in ("unit", "scaled") for seed in SEEDS]
with ThreadPoolExecutor(max_workers=min(len(jobs), os.cpu_count())) as pool:
    r2 = pd.DataFrame(pool.map(lambda job: train_seed(*job), jobs))

SPECIES = ("biomass", "glucose", "product")
COLORS = {"unit": "#eb6834", "scaled": "#2a78d6"}
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
for ax, species in zip(axes, SPECIES):
    for pos, scales in enumerate(COLORS):
        y = r2[r2["scales"] == scales][species].to_numpy()
        ax.plot(pos + rng.uniform(-0.12, 0.12, y.size), y, "o", ms=7,
                color=COLORS[scales], mec="white", mew=1.2, alpha=0.9)
        ax.plot([pos - 0.22, pos + 0.22], [y.mean()] * 2, color=COLORS[scales], lw=2.5)
    ax.set_xticks([0, 1], ["unit\nscales", "estimated\nscales"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_title(species, loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("R² (physical space)")
fig.suptitle("10 seeds per setting (dots) and their mean (bar)", x=0.01, ha="left",
             fontsize=10)
fig.tight_layout()
plt.show()

summary = r2.groupby("scales")[list(SPECIES)].agg(["mean", "min"])
print(f"{'target':10s} {'unit scales':>22s} {'estimated scales':>22s}")
print(f"{'':10s} {'mean':>10s} {'worst':>11s} {'mean':>10s} {'worst':>11s}")
for name in SPECIES:
    u, e = summary.loc["unit", name], summary.loc["scaled", name]
    print(f"{name:10s} {u['mean']:10.4f} {u['min']:11.4f}"
          f" {e['mean']:10.4f} {e['min']:11.4f}")
```

With estimated scales every seed fits every target well. With unit scales biomass and
glucose are mostly fine, but the product fit varies a lot between seeds. Some seeds fit
it as well as the scaled runs, and others miss it badly.

Without rate scales, the network's outputs are the physical specific rates, so it has
to learn very different magnitudes directly. The estimated rate scales show how
different: about 0.15 per hour for biomass, 0.35 for glucose and only 0.015 for product.
These are typical sizes over a run; the actual rates change over time, and the glucose
rate is negative. With estimated rate scales, every output the network needs is of order
1, and every seed fits product. Glucose pays a small price: its R² drops by about 0.001.

To see which scales matter here, we repeated the comparison (not shown here) with only
the concentration scales or only the rate scales estimated. Estimating only the rate
scales was enough to fit product well for all ten seeds. Concentration scales alone
helped product only partly. This shows that rate scaling is what helped in this example.
It does not show exactly why particular unscaled runs fit product poorly.

Concentration scales matter for a different reason. Without them, the loss adds up
squared errors in g/L, so a 5 % error on glucose (1 g/L) weighs 2,500 times more than a
5 % error on product at 0.4 g/L (0.02 g/L). Dividing each error by the target's typical
size makes similar percentage errors weigh about the same. Here that imbalance was not
what held the unscaled runs back, but with other data it can be.

:::{note}
We use a network with three hidden layers of 32 units to make the difference between
the two scaling settings visible. The built-in default has two hidden layers of 8 units
for this dataset and also starts with near-zero rates (see the tip below). It fits this
dataset reasonably well with unit scales. This dataset is deliberately simple, though.
Real data, with more species, feeds and quantities spanning wider ranges, usually
depends on scaling much more.
:::

:::{admonition} Tip: start with near-zero rates
:class: tip

The built-in default module shrinks its output layer at initialisation, so an untrained
model predicts rates close to zero and the first solves stay near the initial state.
You can do the same in `BatchReactionModule.__init__`, after building the MLP:

```python
# Start with near-zero rates: shrink the output layer, zero its bias.
last = self.mlp.layers[-1]
self.mlp = eqx.tree_at(
    lambda m: (m.layers[-1].weight, m.layers[-1].bias),
    self.mlp,
    (0.01 * last.weight, jnp.zeros_like(last.bias)),
)
```

On this dataset it narrows the spread of the unscaled runs, but some seeds still fit
product less well than with scaling. It helps, but it does not replace scaling.
:::

Here is one of the scaled runs (seed 0) against the data. `run.py` makes this plot with
`hybrax forward --config forward-config.json`, which points at its `run_scaled_s0` run.
To plot your own `run_scaled`, which also uses seed 0, set `"models"` in
`forward-config.json` to `["run_scaled"]`.

```{code-cell} ipython3
:tags: [remove-input]

hxt_cli("forward", "--config", "forward-config.json",
         "--output-dir", "run_scaled_s0/forward", "--overwrite")
from IPython.display import Image
Image(filename=str(WORK / "run_scaled_s0/forward/plots/run_1.png"))
```

The plot shows process `run_1`. The left column holds the concentrations and the right
column the specific rates, both in physical units, so the rates are per hour and not
scaled. The early biomass rate of about 0.45 per hour, for example, is about 3 times its
scale of 0.15. After glucose runs out, the predicted glucose dips slightly below zero, and
the biomass and product rates turn slightly negative. Nothing in this network prevents
negative concentrations or rates. The bottom row shows the reactor volume. This batch
has no feeds or samples, so the `volume_changes` panel is empty and the volume stays at
1 L. A constant trace has no variation, so its R² is undefined.

## What you learned

- `custom.py` is a plain Python file. hybrax finds hooks in it by name and uses the
  default for any hook it does not find.
- The ODE is solved in SCL, and a reaction module always returns SCL rates.
- `trainable_field()` marks a field as trainable. Everything else is frozen.
- `hybrax train --dry-run` shows the hooks found, the trainable fields, the array
  layout and the scales, without training.
- Without `estimate_all_scales`, every scale is 1 and nothing warns you. Rate scales
  keep the network's outputs of order 1, which here made every seed fit the smallest
  rate. Concentration scales give small targets a fair share of the loss.
- Compare a scaled and an unscaled run by R² in physical units, not by loss, and over
  several seeds.
- The config's `custom` section reaches every hook as `config.custom`.

## What's next

You can run the full tutorial at `examples/tutorial_04_your_first_custom_py/run.py`.

- **[Tutorial 5](05_predict.md)**: use the trained model.
- Real kinetics instead of a bare MLP:
  [Gallery: mechanistic models](../gallery/mechanistic_rates.md).
- Every hook, with signatures: [Customization](../train/hooks_cheatsheet.md).
- More on scales: [Scaling](../train/scaling.md).
