# The Python API

> Every other stage runs from the command line. This one runs from a script: loading a
> trained model, predicting with it, and reading its provenance, all in Python. Only the
> trainable parameters are saved; everything else is rebuilt, which is what makes run
> directories portable, and what makes one loading function dangerous.

## What is on disk

`save_model` writes **only the trainable partition** to `params.eqx`. The static half (the controls store, the assembled `RhsOde`, the index tables, every `SCALE_*`) is
**always rebuilt** at load time from the `prepared.json.gz` and (if the run configured
one) the `custom.py` bundled alongside.

Three consequences worth knowing:

- Checkpoints are small.
- A change in the controls store cannot cause a shape mismatch on load.
- **The `custom.py` is part of the model.** Reconstruction runs your hooks again, so a run
  that configured `custom_py` cannot be loaded without it.

Every `train` run, and by default every checkpoint directory, is self-contained. A
[LOO fold directory](loo.md#what-it-produces) is not: it reads the LOO root's prepared
data.

A `train` run directory:

```
run/
├── config.json          exactly what was run
├── custom.py            your hooks, frozen, if custom_py is configured
├── prepared.json.gz     the data, frozen
├── metrics.csv          per-step loss and timing
├── losses.csv           final per-process, per-target loss
├── predictions.csv      dense trajectories, if output.predictions selects any
├── loss_curve.png       drawn at the end; hybrax plot redraws both
├── grad_norm_curve.png  drawn at the end
├── model/
│   ├── params.eqx       trainable parameters only
│   └── opt_state.eqx    optimizer state, for your own restoration code
└── checkpoints/
    ├── step_NNNNN/
    │   ├── config.json
    │   ├── params.eqx
    │   ├── opt_state.eqx
    │   ├── train_state.json
    │   ├── custom.py                if custom_py is configured
    │   ├── prepared.json.gz         if checkpoint.bundle_prepared (default true)
    │   └── holdout_predictions.csv  if the holdout includes original processes
    ├── latest           points to the newest written checkpoint (copy if no symlinks)
    └── retention.json   best checkpoint ranking, when retention is enabled
```

If drawing a PNG fails, training logs the error and skips it.

You can copy a run directory to another machine and load it, provided Hybrax is
installed.

## Loading

```python
import hybrax.train as hxt

wrapper, config = hxt.model_load("run")
```

`model_load` rebuilds everything from the directory's own bundled data. It is the one you
want, essentially always.

:::{admonition} `model_reload` keeps the static half you hand it
:class: danger

There is a second entry point, `model_reload(path, wrapper)`, which only replaces the
trained weights and keeps the static half from the wrapper you pass it. Pass it a wrapper
from a different run, or one built on a different dataset, and it will load the trained
weights into a **different scaled space**: the model was fitted with one set of `SCALE_*`
values and is now evaluated under another.

There is no exception, no shape error and no `NaN`. The predictions are simply wrong, and
they look plausible. Use `model_load`, and keep `model_reload` for swapping in another
checkpoint of the same run.
:::

## Predicting

```python
import hybrax.format as hxf

collection = hxf.serialization.load_process_collection("data.json")

predictions = hxt.model_predict(wrapper, config, collection, grid_n=200)
export = predictions["run_1"]
export.t, export.prediction_valid, export.c_species, export.q_rates
export.v_real, export.auxiliary
```

`prediction_valid` marks the rows reached by that solve. Canonical floating arrays
contain `NaN` on invalid rows. Auxiliary arrays retain their native dtype and must
be ignored wherever `prediction_valid` is false.

**Neither `model_predict` nor the CLI `forward` path re-estimates scales against your
evaluation data.** Both use exactly the scales the model was trained under. What differs
is whether `custom.py` is needed at all: see
[Forward](forward.md) and [Silent failures](../troubleshooting/silent_failures.md).

## Resuming training

To start a new phase from fitted weights, use `hybrax train --init-from PATH`
with a phase config and a separate output directory. Default optimizer state and
LR schedule counters start fresh; saved `opt_state.eqx` is not loaded. See
[Start a new phase](train.md#start-a-new-phase-from-checkpoint-weights) for the
CLI and Python APIs and the model/data compatibility contract.

`opt_state.eqx` remains available for custom optimizer-state restoration.
Restoring it automatically is outside the new-phase workflow. Checkpoint frequency:

```json
{ "checkpoint": { "every": 100 } }
```

To limit stored checkpoints, set `checkpoint.keep_best`. `null` keeps all,
`0` writes only the final checkpoint without a metric, and positive N keeps
best N plus the final checkpoint using `checkpoint.select_by`. See [Checkpoints and retention](train.md#checkpoints-and-retention)
for score timing, the ranked manifest, and output-directory requirements.
Default run loading still uses the final model; load a best checkpoint by its
explicit path from `checkpoints/retention.json`.

Because each checkpoint is self-contained by default, it re-exports predictions and
copies the bundled data. On a fast run that can dominate the wall clock: set `every`
coarse enough that checkpointing is not the bottleneck. To omit `prepared.json.gz` from
checkpoints, set `"bundle_prepared": false`; those checkpoints cannot be loaded or
reconstructed independently and require the run's prepared data.

For LOO, resuming is a first-class command: `hybrax loo --resume RUN_DIR` re-runs only
the folds that never finished. See [Cross-Validation](loo.md).

## Provenance

Runs record content hashes and environment versions alongside the config. Given a result,
you can tell which data and which code produced it: worth checking before you conclude
that two runs disagree, because most of the time they were not run on the same thing.

## Inspection

```python
hxt.print_trainable_structure(wrapper)   # what is optimized, what is frozen
hxt.print_reaction_schema(wrapper)       # which array index is which species
hxt.print_scale_values(wrapper)          # the RAW <-> SCL scale of every entry
```

Run the first before any long training: an untagged field is silently frozen and will
never move. Run the second whenever you are about to index into a state or rate vector.
To get a wrapper before training, use
`hxt.build_untrained_wrapper("train-config.json")`, or run
`hybrax train --config train-config.json --dry-run` to print all three tables.

## Gotchas

- **A run that configured `custom_py` cannot be loaded without its `custom.py`.**
  Reconstruction needs it.
- **Checkpoint directories work anywhere a run directory does**: including as `models`
  entries for `forward`.
- **Loading resolves paths in a fixed order**, preferring the directory's own bundled
  data. That is what makes a copied directory work.
- **`params.eqx` alone is not a model.** It is the trainable half; the rest is rebuilt.

## See also

- [Tutorial 5](../tutorials/05_predict.md): the walkthrough.
- [Forward](forward.md): the CLI path.
- [Silent failures](../troubleshooting/silent_failures.md): the `model_reload` hazard in
  context.
- [Design rationale](../under_the_hood/design_rationale.md): why only the trainable
  partition is saved.
