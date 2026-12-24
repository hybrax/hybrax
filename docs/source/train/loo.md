# Cross-Validation (LOO)

> Train one model per fold with some processes held out, then aggregate how well each
> held-out run was predicted.

```bash
hybrax loo --config loo-config.json [--output-dir DIR] [--overwrite]
hybrax loo --resume RUN_DIR
```

## Why it matters here more than usual

Bioprocess datasets are small (often fewer than ten runs) and the measurements within
one run are strongly correlated. A model can fit every run it was shown and be useless on
the next one, and a train-set loss will not tell you. Leave-one-process-out is the
smallest honest answer available.

The unit of holdout is a **process**, not a timepoint. Holding out individual measurements
from a run the model otherwise saw tests interpolation, not generalisation.

## Configuration

The config is a train config plus an optional `loo` section:

```json
{
  "data": { "prepared": "prepared" },
  "custom_py": "custom.py",
  "train": { "epochs": 2000, "seed": 0 },
  "parallel": { "runs": 2, "workers_per_run": 2 }
}
```

With no `per_fold_holdout_sets`, you get classic leave-one-out: one fold per process.
To hold out groups instead: replicates of one condition, say, each entry is a
`HoldoutSet` object, not a bare list of names:

```json
{
  "loo": {
    "per_fold_holdout_sets": [
      {"test": ["run_1", "run_2"]},
      {"test": ["run_3", "run_4"]}
    ]
  }
}
```

`test` is required and is the held-out set for that fold. `name` (optional) labels the
fold's output directory and summary row; without it, the directory is derived from the
test process names. `train` (optional) pins the exact training set; omitted, it means
every process not in `test`. See [Cross-validation, worked](../gallery/loo.md) for a
full run of this.

Every fold trains with `train.seed`, so the folds differ only in their data.

Do not set `train.holdout_processes` in a LOO config: the folds define their own
holdouts. [Checkpoint retention](train.md#checkpoints-and-retention) applies
independently to each fold. Selecting a best checkpoint by `holdout_loss` uses
the fold's test data; reported LOO results still use the final model.

## What it produces

```
loo_run/
├── config.json              run status and provenance, updated when the run ends
├── loo-config.json          bundled config with relative paths: what --resume reads
├── custom.py                if custom_py is configured
├── prepared.json.gz
├── runtime-artifact/        shared runtime state every fold worker reads
├── folds/
│   └── <slug>/              one per fold
│       ├── config.json
│       ├── custom.py        if custom_py is configured
│       ├── trained_wrapper.eqx
│       ├── trained_wrapper.meta.json
│       ├── metrics.csv
│       ├── losses.csv
│       ├── predictions.csv  if output.predictions selects any
│       ├── loss_curve.png
│       ├── grad_norm_curve.png
│       └── checkpoints/
├── loo_summary.csv          one row per fold, plus a mean row
├── loo_aggregate.json       mean, std and median of the held-out losses
└── loo_loss_curves.png      every fold's loss curves in one figure
```

`<slug>` names the fold. In every case below, characters other than letters, digits,
`+`, `-`, `_` and `.` become `_`, and `NNN` is the fold's zero-based index:

- **Classic leave-one-out:** the held-out parent process's name. Its augmented
  children are held out in the same fold.
- **`per_fold_holdout_sets` with a `name`:** that name, with runs of `_` collapsed and
  leading or trailing `_` removed. A name left empty falls back to `fold_NNN`.
- **`per_fold_holdout_sets` without a `name`:** the `test` process names joined with
  `+`, or `fold_NNN` if that is longer than 80 characters.

A fold is a training run without `model/` and without its own copy of the prepared
data. Its final weights are `trained_wrapper.eqx`, and its last checkpoint holds the
same weights. `forward`, `model_load` and `hybrax plot` take a fold directory like any
run directory; `forward` and `model_load` load the weights of `checkpoints/latest`.
`forward` also takes `trained_wrapper.eqx` itself, `model_load` does not.

A fold's `config.json` records the absolute path of the LOO root's `prepared.json.gz`
(also for a seed sweep), so the fold directory loads only while that file stays where it
was. To take one fold's model
elsewhere, copy one of its numbered checkpoints, `checkpoints/step_NNNNN/`: with the
default `checkpoint.bundle_prepared`, it holds its own copy of the prepared data.

`loo_aggregate.json` holds the mean, standard deviation and median of the held-out loss
across folds, in total and per target. For R², NMAE, MAE and RMSE on the held-out
processes, call `hybrax.train.loo_metrics.compute_loo_metrics(loo_run, prepared)`, where
`prepared` is the path of the prepared data or the loaded collection. It scores each
fold's `predictions.csv` against the measurements, so the run needs
`output.predictions` set to `"parents"` (scores the original held-out processes) or
`"all"` (also scores augmented ones). It writes `loo_metrics.csv` and
`loo_metrics_aggregate.json` into `loo_run/`. For a seed sweep, call it once per
`seed_<s>/` directory.

Read the **spread across folds**, not just the mean: one fold much worse than the others
usually means that run is different in a way your model does not capture, which is more
informative than the average.

## Parallelism

Folds are independent, and each runs in its own subprocess. The
[`parallel` section](config.md#parallel-execution) sets how many folds train at once
and how many worker processes each uses:

```json
{ "parallel": { "runs": 2, "workers_per_run": 2 } }
```

`workers_per_run` is capped at each fold's batch size. The orchestrator reduces
concurrent folds to keep `runs * workers_per_run <= n_cpu`, counting the capped
worker count.

:::{admonition} Do not also fan out at the shell level
:class: warning
`parallel.runs` already runs multiple JAX processes. Launching several `hybrax loo`
commands alongside each other oversubscribes the machine and, on constrained systems,
gets processes OOM-killed.
:::

To use [microbatching](train.md#the-knobs-that-matter), keep one worker process per
fold:

```json
{ "train": { "microbatch_size": 1 }, "parallel": { "workers_per_run": 1 } }
```

Microbatching preserves each fold's logical batch and optimizer update count.
Larger execution widths are capped by that fold's batch size. A
`workers_per_run` above one is a config validation error.

## Repeat the cross-validation with several seeds

A fold's result depends on its seed as well as on its data. To see how much, give
`train.seed` a list:

```json
{ "train": { "seed": [0, 1, 2] }, "parallel": { "runs": 6 } }
```

This **seed sweep** runs the whole cross-validation once per seed. Every fold of seed
`s` trains with `s`, and each seed gets its own fold results and summary:

```
loo_sweep/
├── config.json          sweep status and provenance; each seed's aggregate
├── loo-config.json      bundled config (seed list included): what --resume reads
├── custom.py            if custom_py is configured
├── prepared.json.gz
├── runtime-artifact/    shared by all seeds
├── seed_0/
│   ├── folds/<slug>/    one directory per fold, as above
│   ├── loo_summary.csv
│   ├── loo_aggregate.json
│   └── loo_loss_curves.png
├── seed_1/
└── …
```

All folds of all seeds share one pool of `parallel.runs` computer processes, so three
seeds of four folds with `"runs": 6` keep six folds training until all twelve are
done. A one-element list is a sweep as well. Hybrax writes no statistics across seeds:
compare the `loo_aggregate.json` files of the seeds, or average the fold models of every
seed with [`forward`](forward.md).

The scales are estimated once per fold and shared by all seeds, so
[`estimate_all_scales`](scaling.md#the-hook) must not depend on `train.seed`.

## Resuming

```bash
hybrax loo --resume loo_run
```

Reloads the bundled `loo-config.json` verbatim (**no overrides**) and re-runs every
fold that did not complete, from the start; for a seed sweep, every unfinished fold of
every seed. That is what the self-contained run directory buys you:
an interrupted twelve-hour cross-validation picks up where it stopped. A run whose
bundled config still sets a removed key (`loo.parallel_folds`, `loo.devices_per_fold`,
`loo.workers_per_fold`, `loo.cpus_per_fold`, `train.devices` or `train.workers`) fails
validation and cannot be resumed.

`--resume` and `--config` are mutually exclusive.

## Augmented data

If the dataset was augmented during prepare, synthetic children carry a `parent_process`
reference and LOO is **group-aware**: a parent and all of its children land in the same
fold.

This is not a nicety. Without it, a synthetic sibling of the held-out run sits in the
training set, and your cross-validation score is measuring memorisation. If you use
augmentation, use `hybrax.train`'s LOO rather than rolling your own splits.

## Holdout without cross-validation

For a quick check without N full trainings, set `train.holdout_processes` in a
`hybrax train` config, or `holdout_processes` on the Python API's
`TrainHarnessConfig`. See [ordinary training holdouts](train.md#hold-out-processes-in-ordinary-training)
for split selection and augmentation-group exclusion. Final `losses.csv` from
the CLI labels each process `train` or `holdout`.

## Gotchas

- **N folds means N trainings.** Get a single run converging first; LOO multiplies
  everything, including your mistakes.
- **The hidden `--fold` and `--seed` flags are internal** worker dispatch. Do not use
  them.
- **Fold directories are named by slug.** See [What it produces](#what-it-produces)
  for the rules.
- **`--resume` ignores config changes.** If you edited the config, you want a fresh run,
  not a resume.
- **`--overwrite` is required** to reuse an output directory, and deletes everything
  already there, regardless of what put it there, before writing fresh output.

## See also

- [Training](train.md): get one fold right first.
- [Forward](forward.md): ensembles, which pair naturally with folds.
- [Prepare](prepare.md): augmentation and why grouping matters.
