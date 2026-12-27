# CLI, Config & Hooks

Source: [`src/hybrax/train/cli.py`](../../src/hybrax/train/cli.py),
[`src/hybrax/train/run_config.py`](../../src/hybrax/train/run_config.py),
[`src/hybrax/train/utils.py`](../../src/hybrax/train/utils.py),
[`src/hybrax/train/defaults.py`](../../src/hybrax/train/defaults.py)

## Purpose

Everything you touch from the outside: the `hybrax` subcommands, the JSON run
config that drives them, and the `custom.py` hooks that let you swap in your own
reaction/loss modules, scales, and optimizer. The
[`custom.py` hooks reference](#custompy-hooks-reference) is the single, complete
list of every hook with its signature.

## The pipeline

```
raw hybrax.format collection
   │  hybrax prepare   (transform + validate + persist)
   ▼
prepare dir (prepared.json, prepare_config.json, prepare_diagnostics/)
   │  hybrax train     (fit reaction + loss modules → run directory)
   ▼
run directory (config.json, custom.py, metrics.csv, checkpoints/, model/)
   │  hybrax forward   (re-simulate, optionally export predictions and plots)
   │  hybrax loo       (leave-one-process-out cross-validation)
   ▼
optional predictions.csv / prediction plots / loss curves / losses.csv / loo summary
```

All subcommands except `plot` are config-driven (`--config run.json`), with
documented CLI options for selected overrides. See
[03_data_preparation.md](03_data_preparation.md) for prepare and
[05_train_forward_loo.md](05_train_forward_loo.md) for train/forward/loo
internals.

## Subcommands

### `hybrax prepare`

Transform a raw hybrax.format process collection into a prepared artifact.

| Flag | Required | Meaning |
|---|---|---|
| `--config` | yes | Path to a prepare run config JSON (needs a `prepare` section). |
| `--output-dir` | yes | Output directory; prepare writes `prepared.json`, `prepare_config.json`, `prepare_diagnostics/`, and — when augmentation produced children — `augmented-data.png` into it. |
| `--overwrite` | no | Overwrite an existing `prepared.json` in `--output-dir` (rewrites only prepare's own files; leaves any train/forward artifacts in the dir untouched). |

### `hybrax train`

Train one or more processes from a prepared artifact into a FAIR run directory.

| Flag | Default | Meaning |
|---|---|---|
| `--config` | — | Train run config JSON (required unless `--resume`). |
| `--output-dir` | config's `output.dir` | Override the run directory. |
| `--overwrite` | off | Allow re-running into a completed run dir. |
| `--epochs` | config's `train.epochs` | Override the epoch count. |
| `--init-from` | — | Start from checkpoint weights with a fresh optimizer state. |
| `--dry-run` | off | Build the model, print its tables, train and write nothing. |
| `--resume` | — | Continue an interrupted seed sweep from its directory (no other options except `--log-level`). |
| `--log-level` | `INFO` | `DEBUG`/`INFO`/`WARNING`/`ERROR`. |

Console numeric formatting is config-only. `metrics.csv` records every optimizer
update.

**Seed sweep.** A list `train.seed` trains one ordinary run per seed into
`<output.dir>/seed_<s>/`, each in its own `hybrax train --seed <s>` subprocess
(hidden flag), `parallel.runs` at once. The sweep directory holds its record
`config.json` and, as a LOO run directory does, a bundled `train-config.json`
with copies of `custom.py`, the prepared data and the `--init-from` checkpoint
(`init-checkpoint/`: `params.eqx`, source `config.json` and `train_state.json`); paths are relative,
`output.dir: "."`. Input edits mid-sweep or before `--resume` do not reach later
seeds. A fresh sweep claims a new directory (`--overwrite` replaces an existing
one). `--epochs` is written into `train-config.json`; `--init-from` is validated
and loaded against the first seed before anything is deleted; `--dry-run` builds
the first seed. The record holds `inputs.bundle_hashes`; `--resume` refuses to
run when they changed, reloads `train-config.json`, and reruns every seed whose
`config.json` is not `complete`, from scratch. `custom` is resolved
(`get_custom_config`) separately for each seed, with that seed in
`config.train.seed`.

### `hybrax forward`

Load one or more trained models and run one forward ODE pass per selected
process (no training); exports configured predictions and plots and prints a loss
table.

**Fully config-driven** — everything that used to be a flag (`--model`,
`--input`, `--process`, `--loss-csv`, `--timeseries-csv`) now lives in the
`forward-config.json`.

| Flag | Meaning |
|---|---|
| `--config` | Required. Path to a `forward-config.json` (schema below). |
| `--output-dir` | Override `output.dir`; default `<first model>/forward`. |
| `--overwrite` | Delete everything already in `<output.dir>`, regardless of what put it there, before writing fresh output. |
| `--log-level` | `DEBUG`/`INFO`/`WARNING`/`ERROR`. |

The `forward-config.json`:

```jsonc
{
  // One or more self-contained run/checkpoint dirs. len 1 = single model,
  // >1 = ensemble. Bare path strings and {"name": ..., "path": ...} objects
  // are interchangeable; `name` defaults to the bundle's output.dir basename.
  "models": ["output_all"],

  // Optional. Forward on data other than each model's bundled prepared.json.
  "data": {
    "prepared": "prepared",        // prepared.json[.gz] or a prepare output dir
    "processes": ["run_1"]         // subset; omit for all
  },

  // Optional. predictions defaults to "none"; also accepts "parents" or "all".
  // plots defaults to false and requires predictions to be "parents" or "all".
  "output": { "dir": null, "predictions": "none", "plots": false }
}
```

An ensemble (more than one model after expansion) **requires** `data.prepared`, so
every model predicts on the same collection and the per-model outputs can be aligned.

An entry pointing at a LOO run dir (`loo-config.json`), a seed sweep dir (list
`train.seed` in its `config.json`) or one `seed_<s>/` of a LOO sweep **must** set
`checkpoint`, and only such an entry may: `"latest"` (`checkpoints/latest/params.eqx`)
or `"best"` (first `best` entry of `checkpoints/retention.json`; error if none or its
weights are missing). The folds are those listed in each run's `loo_summary.csv`. The
entry expands
([`expand_model_dir`](../../src/hybrax/train/serialization.py)) into one member per
fold, per seed, or per seed and fold, named `<name or dir name>_[seed_<s>_][<fold>]`,
and requires the LOO run/sweep to be `complete`. Every member predicts every selected
process. The default output dir of such an entry is `<path>/forward`.

Outputs written directly under `--output-dir`:

```
predictions.csv          # selected-process mean; omitted for "none"
predictions_std.csv      # ensemble std; omitted for "none" or one model
plots/<process>.png      # optional aggregate prediction figures
losses.csv               # loss table; single model only
models/<name>/           # per model: losses.csv + optional predictions.csv
```

An ensemble (more than one model) writes no top-level `losses.csv`: no single
train/holdout split describes it. The command rejects an existing `losses.csv` or
`models/` in `--output-dir` unless `--overwrite` is passed. `--overwrite` deletes everything already in
`--output-dir`, regardless of what put it there, before writing fresh output.

### `hybrax loo`

Leave-one/some-process-out cross-validation.
Config-driven: the run config is the same as `train` plus an optional `loo` section.
Each fold trains as its own subprocess; you choose how many run at once and how many worker processes each fold uses. A short-lived producer loads the
prepared collection, resolves folds, estimates scales, and writes a strict,
collection-free `runtime-artifact/`; it exits before fold workers start. Workers
load only that artifact, never the prepared collection.

| Flag | Meaning |
|---|---|
| `--config` | Run config JSON (train schema + a `loo` section). Required unless `--resume`. |
| `--resume` | Continue an interrupted run from its output dir; reloads the bundled `loo-config.json` verbatim and re-runs only folds (of every seed, for a seed sweep) without a matching completed-fold record. Mutually exclusive with `--config`. |
| `--output-dir` | Override `output.dir` (the LOO run directory). |
| `--overwrite` | Replace an existing LOO output directory. |

The `loo` config section:

| Key | Meaning |
|---|---|
| `per_fold_holdout_sets` | List of `{"name"?: ..., "test": [...], "train"?: [...]}` folds. `train` omitted → every process not in `test`; `name` (optional) labels the `folds/<slug>/` dir. Omit the whole key → classic leave-one-out (one fold per process). Holding out any member of an augmentation group excludes the whole group (parent + children) from `train`. |

Fold concurrency and workers come from the `parallel` section (see
[Parallel execution](#parallel-execution)).

Each fold's holdout loss is evaluated at every checkpoint boundary, including the final step.

A fresh LOO run requires the exact output directory not to exist. Use
`--overwrite` to replace an existing directory or `--resume` to continue it.

Every fold trains with `train.seed`.

Outputs: the self-contained run dir (`loo-config.json`, `custom.py`, prepared
artifact, `config.json`), strict `runtime-artifact/`, per-fold
`folds/<slug>/`, and top-level `loo_summary.csv`, `loo_aggregate.json`, and
`loo_loss_curves.png`.

**Seed sweep.** A list `train.seed` repeats the LOO run once per seed. The
bundle, prepared copy, `custom.py`, producer run and `runtime-artifact/` exist
once, at the top level; the producer estimates scales with the first seed, so
`estimate_all_scales` must not depend on `train.seed`. Each seed gets
`seed_<s>/` with `folds/<slug>/`, `loo_summary.csv`, `loo_aggregate.json` and
`loo_loss_curves.png`. All (seed, fold) pairs run in one pool; workers get the
hidden `--seed` flag. The top-level `config.json` records each seed's aggregate
under `aggregates.seed_<s>` instead of `aggregate`.
Top-level `config.json` anchors the expected artifact identity; the artifact
manifest is authoritative for runtime inputs and folds. Per-fold completion
records bind to that identity and fold ID. Missing or incomplete records are
rerun, while present malformed or mismatched identity records fail loudly.

### `hybrax plot`

Draw a run's training plots from its `metrics.csv`, also while training is
still running. Training itself draws them only after the final update.

| Argument | Meaning |
|---|---|
| `RUN` | A run directory, or the path to a `metrics.csv`. The plots are written next to `metrics.csv`. |
| `--kind` | `loss` (`loss_curve.png`) or `grad-norm` (`grad_norm_curve.png`); repeatable. Default: all kinds. |

Training and the command share the writers in `postprocessing.TRAINING_PLOTS`;
new kinds are added there. A last row without its closing newline is skipped.
A file without the training columns, or without complete step rows, exits 1.

## Run directory layout

A `train` run writes a self-contained FAIR directory at `output.dir`:

```
<output.dir>/
  config.json            # the resolved RunConfig (provenance)
  custom.py              # copied custom hooks (provenance)
  metrics.csv            # per-update loss, epoch, sample, and grad-norm history
  loss_curve.png         # training/holdout loss history, drawn after the final update
  grad_norm_curve.png    # global gradient-norm history, drawn after the final update
  predictions.csv        # selected processes; omitted for "none"
  model/                 # final trained bundle
  checkpoints/
    latest/  step_00100/ …
        params.eqx          # trainable partition only
        opt_state.eqx       # optimizer state
        train_state.json    # step counter etc.
        config.json         # resolved config
        prepared.json.gz    # bundled data → self-contained
        custom.py           # bundled hooks
```

## `custom.py` hooks reference

A run can supply a `custom.py` module via `custom_py` in the config. (`forward`
finds it from the model bundle instead: the path recorded in the run's
`config.json` if it still exists on this machine, otherwise the `custom.py`
copied into the run dir.) Hooks are looked up by name with
[`get_hook(custom_module, "<name>", <default>)`](../../src/hybrax/train/utils.py); a missing
hook falls back to its default (or to a no-op for the `None`-default hooks). The
module is imported with `load_custom_module`. A custom typed config object is
produced by an optional `get_custom_config(raw_custom, config)` and reaches every
hook as `config.custom`.

There are **10 `get_hook` hooks**. The optional `get_custom_config` setup adapter
is invoked separately before them. Stage = when a hook fires (`prepare` vs
`train`).

| Hook | Stage | Default |
|---|---|---|
| [`transform_process_collection`](#transform_process_collection) | prepare | `default_transform_process_collection` |
| [`augment_state_values`](#augment_state_values) | prepare | none |
| [`transform_augmented_child`](#transform_augmented_child) | prepare | none |
| `transform_augmented_process_collection` | prepare | none |
| [`estimate_all_scales`](#estimate_all_scales) | train | none (no scaling) |
| [`build_reaction_module`](#build_reaction_module) | train | `default_build_reaction_module` |
| [`build_loss_module`](#build_loss_module) | train | `default_build_loss_module` |
| [`build_learning_rate`](#build_learning_rate) | train | none |
| [`build_optimizer`](#build_optimizer) | train | none |
| `build_solver` | train, prediction | `diffrax.Tsit5()` |

### `transform_process_collection`

```python
def transform_process_collection(collection, config: RunConfig) -> collection
```
Mutate/replace the collection before scales and controls are built — e.g. swap a
fixed `reaction_ode` derivative for an `r_<pv>` rate so the reaction module
learns it. `prepare.process_rename_map` is applied before this hook, so it sees
the renamed processes. Default returns the collection unchanged.

### `augment_state_values`

```python
def augment_state_values(
    *,
    parent_name,
    child_name,
    state_name,
    times,
    base_values,
    augmented_values,
    config,
):
    return augmented_values
```

Optionally replace one state's generated child values. The hook runs once per
child for every state whose values augmentation sets, including those without
noise, after noise, initial-value handling, and built-in reactor-medium
nonnegative clipping. It must return a finite, one-dimensional array with the
same shape as `times`; its result is final and may intentionally override those
built-in constraints. `base_values` contains the parent spline on the child
grid, or its measurements with `points: "measurements"`, while
`augmented_values` contains the fully processed built-in values. The hook runs
only when defined in `custom.py`.

For example, preserve exact-zero parent traces while retaining built-in behavior
for every other trace:

```python
import numpy as np


def augment_state_values(*, base_values, augmented_values, **_):
    if np.all(base_values == 0):
        return base_values
    return augmented_values
```

### `transform_augmented_child`

```python
def transform_augmented_child(*, child, parent, config):
    return child
```

Optionally adjust one generated augmented child. The hook runs once per child —
full-run, window and `points: "measurements"` children alike — after every state
value of that child is set, including any `augment_state_values` result, and
before the child enters the collection. `parent` is the process the child came
from, for reading only: it is not copied per child, so a change to it reaches
every later child of that parent. The hook must return an `AugmentedBioProcess`
whose `parent_process` and `metadata.name` are the ones augmentation gave the
child; anything else raises. The hook runs only when defined in `custom.py`.

Its purpose is a value that depends on where the child starts, which
`crop_process` otherwise copies unchanged from the parent — a constant such as
the generations completed before the window. When children really start after
their parent and no such hook is defined, augmentation logs one `INFO` line per
prepare run naming the constants they inherit.

### `estimate_all_scales`

```python
def estimate_all_scales(
    runtime_data: RuntimeDataContext,
    target_names: list[str],
    config,
) -> EstimatedScales
```
Return the `SCALE_*` axes (as an [`EstimatedScales`](../../src/hybrax/train/model_api.py))
used to normalize state/rate/control vectors. Bare arrays are promoted to
`LinearScaler` (`SCL = RAW / scale`, the default). Opt into affine scaling for
one value axis by returning `AffineScaler(scale, offset)` for that field:

```python
from hybrax.train import AffineScaler, EstimatedScales

return EstimatedScales(
    ...,
    SCALE_controlled_PVs=AffineScaler(pv_scale, pv_offset),
)
```

Rate axes (`SCALE_controlled_Inflows_rates`,
`SCALE_controlled_Outflows_rates`, `SCALE_modeled_ReactionOde_rates`,
`SCALE_modeled_Inflows_rates`, and `SCALE_modeled_Outflows_rates`) reject
non-zero offsets. This runs once at train setup; the scalers are baked into the
reaction module. No default hook — when absent, every axis is a unit
`LinearScaler` (no
scaling). See [03_data_preparation.md](03_data_preparation.md#scale-estimation).

The result must not depend on `train.seed`: a LOO seed sweep estimates each
fold's scales once, with its first seed, for every seed.

`runtime_data` is a collection-free
[`RuntimeDataContext`](../../src/hybrax/train/runtime_context.py). Its `training_data`,
`controls_store`, `rhs_ode`, `process_order`, and typed trace accessors expose
the numeric inputs used by scale hooks without rebuilding or retaining a
`BioProcessCollection`.

### `build_reaction_module`

```python
def build_reaction_module(*, target_names, process_names, config, seed,
                          training_parent_collection,
                          **scale_kwargs) -> RateModule
```
Construct the reaction module. `process_names` is the exact selected training
process list, including augmented children.
`training_parent_collection` contains only the ordered unique original parents
those processes represent; augmented children and held-out parents are excluded. `scale_kwargs` carries the promoted `SCALE_*`
scaler instances from
`estimate_all_scales`; pass them unchanged to `super().__init__(**scale_kwargs)`.
Default is `DefaultReactionModule` (a 2-layer MLP). See
[04_reaction_and_loss.md](04_reaction_and_loss.md#the-reaction-module).

### `build_loss_module`

```python
def build_loss_module(*, target_names, process_names, config, seed,
                      training_parent_collection) -> UserLossModule
```
Construct the loss module. `training_parent_collection` is the same filtered
parent collection passed to the reaction-module hook. Default is
`DefaultLossModule` (per-target MSE). See
[04_reaction_and_loss.md](04_reaction_and_loss.md#the-loss-module).

### `build_learning_rate`

```python
def build_learning_rate(custom_cfg, train_cfg, total_updates) -> float | optax.Schedule
```
Override the learning rate (e.g. a decay schedule). No default — `train.learning_rate`
is used as-is.

### `build_optimizer`

```python
def build_optimizer(custom_cfg, train_cfg) -> optax.GradientTransformation
```
Replace the whole optimizer chain — use `optax.masked` / `optax.multi_transform`
for per-leaf control (e.g. freezing some MLP layers). No default — the standard
`adam`/`sgd` + `clip_by_global_norm` chain is built from `train_cfg`.

## `run_config.json` schema

Top-level keys (unknown keys are rejected):
`data`, `custom_py`, `train`, `solver`, `checkpoint`, `output`, `logging`,
`prepare`, `custom`, `loo`, `parallel`. `prepare` needs the `prepare` section; `train`
needs the `data` section. All paths resolve relative to the config file's
directory.

**`data`** — [`DataConfig`](../../src/hybrax/train/run_config.py)

| Field | Type / default | Meaning |
|---|---|---|
| `prepared` | path (required) | The prepared collection to train on: a `prepared.json[.gz]` file or a prepare `--output-dir` (resolves `prepared.json` inside). |
| `processes` | tuple\|null = null | Subset of process names; null = all. |
| `targets` | tuple\|null = null | Explicit target names; null = derived. |
| `target_source` | `auto` | `auto`/`process_variables`/`reactor_components`/`combined`. |

**`train`** — [`TrainConfig`](../../src/hybrax/train/run_config.py)

| Field | Default | Meaning |
|---|---|---|
| `epochs` | 5 (>0) | Full shuffled traversals of selected processes, dropping each epoch's incomplete final batch. |
| `seed` | 0 (≥0) | Seed for parameter init (build hooks) and batch shuffling. A non-empty list of unique seeds ≥0 makes a seed sweep (see `hybrax train`/`hybrax loo`). Saved runs with a negative seed still load. |
| `optimizer` | `adam` | `adam`/`sgd`. |
| `learning_rate` | 1e-3 (>0) | Base LR. |
| `grad_clip_norm` | 1000.0 (≥0) | `clip_by_global_norm` threshold. |
| `batch_size` | null | Processes per update; null = all. Values larger than the selected process count are invalid. |
| `shuffle` | true | Independently shuffle each epoch. |
| `allow_stateful_models` | false | Allow reaction modules with latent state (`n_latent > 0`); otherwise they fail fast. |

**`solver`** — [`SolverConfig`](../../src/hybrax/train/run_config.py)

| Field | Default | Meaning |
|---|---|---|
| `max_steps` | 2048 (>0) | Max solver steps per solve. |
| `rtol` | 1e-5 (>0) | Relative tolerance. |
| `atol` | 1e-7 (>0) | Absolute tolerance. |
| `jump_ts` | true | Pass the vector-field discontinuities (the controls' `jump_times` and `kink_times` and `BioProcess.other_discrete_events`) as `jump_ts` hints. |

**`checkpoint`** — [`CheckpointConfig`](../../src/hybrax/train/run_config.py)

| Field | Default | Meaning |
|---|---|---|
| `every` | null | Periodic checkpoint cadence in epochs. Null selects `max(5, ceil(epochs / 20))`, giving at most 20 checkpoints; explicit fractional values are supported, and 0 disables periodic writes but not the mandatory final checkpoint. |

**`output`** — [`OutputConfig`](../../src/hybrax/train/run_config.py): `dir` (default
`output`) and `predictions` (`none` by default; also `parents` or `all`).

**`logging`** — [`LoggingConfig`](../../src/hybrax/train/run_config.py): `decimals` (4).

**`prepare`** — [`PrepareConfig`](../../src/hybrax/train/run_config.py)

| Field | Default | Meaning |
|---|---|---|
| `raw_input` | path (required) | Raw hybrax.format `BioProcessCollection` JSON. |
| `augmentation` | null | Persist deterministic synthetic `AugmentedBioProcess` children; see below. |
| `strict_format_validation` | false | Fail on hybrax.format validation warnings. |
| `required_control_names` | () | Continuous controlled-feed/PV names that must exist (tuple, or per-process dict). |
| `require_consistent_controls` | true | All processes share the same continuous controlled-feed/PV names. |
| `process_rename_map` | {} | Old→new process-name map, applied before `transform_process_collection`. |
| `diagnostics` | true | Write per-process control diagnostic plots into `prepare_diagnostics/`; rendering failures only warn. |

The `prepare.augmentation` object has these fields.

| Field | Default | Meaning |
|---|---|---|
| `seed` | 0 | Deterministic child-grid and value seed. |
| `children` | required, nonempty | Children of each non-augmented parent: a list of `{n, window_fraction}` groups for every parent, or a mapping from parent name to such a list, where `"*"` covers every parent not named. A named parent uses only its own list; an empty list or a missing `"*"` means no children. Names are those after `process_rename_map` and `transform_process_collection`; an unknown one raises. `n` is required (>0). `window_fraction` (default `1.0`) is a number in (0, 1] or a `{min, max}` range drawn uniformly per child. |
| `points` | `spline` | `spline` resamples the parent's splines; `measurements` keeps the parent's measurement times and values in the child's window. |
| `n_time_points` | required (>=2) with `points: "spline"`, else unset | Points on each child grid, including exact endpoints. |
| `min_spacing_fraction` | `0.1` (0 < value <= 1) | Fraction of the nominal interval `(end - start) / (n_time_points - 1)` reserved for each child-grid gap; `1` gives an even grid. Requests within four timestamp-resolution steps fail; stored gaps use a small relative rounding tolerance. |
| `noise_std` | required | `{multiplicative, additive}`, the standard deviation of the Gaussian noise per modeled state: `multiplicative` as a fraction of the value, `additive` in the state's physical units. Each maps state names to levels (finite, >= 0), where `"*"` covers every modeled state not named; a number is short for `{"*": number}`. Every modeled state must be covered in at least one of the two. A state with only `0` levels is not noised. `"*"` in `additive` raises if the states it covers have different units, unless it is `0`. |
| `add_noise_to_initial_state` | `true` | Whether the value at the child's start is noised like its other points. `false` keeps the value `points` gives it there: the parent's spline value, or its measurement with `points: "measurements"`. One boolean for every noised state, or a mapping that covers each of them by name or with `"*"`. |

**`custom_py`** — path to `custom.py`. **`custom`** — free-form object passed to
hooks as `config.custom` (typed via `get_custom_config` or a permissive default).

## JSON comments

Config inputs accept whole lines whose first non-whitespace characters are `//`.
Inline comments, block comments, trailing commas, and other JSON5-only syntax
remain invalid. The stdlib parser and generated files retain its
`NaN`/`Infinity` extensions for non-finite floats.

## Parallel execution

**`parallel`** — [`ParallelConfig`](../../src/hybrax/train/run_config.py), read by
`train` and `loo`:

```json
{ "parallel": { "runs": 4, "workers_per_run": 1, "xla_threads": 1 } }
```

| Key | Default | Meaning |
|---|---|---|
| `runs` | 1 | Training runs executing at once, one subprocess each: LOO folds (times seeds) and the seeds of a train seed sweep. Capped at the run count and reduced until `runs * workers_per_run <= n_cpu` ([`compute_parallel_runs`](../../src/hybrax/train/sweep.py)). A plain train run ignores it. No automatic RAM sizing. Run subprocesses default `JAX_PLATFORMS` to `cpu`. |
| `workers_per_run` | 1 | Worker processes for each update's per-process ODE solves. CPU-only with multiple workers; capped at batch size. Trades memory and a few seconds of startup for faster updates. `train.microbatch_size` requires `workers_per_run: 1`. See [01_design_rationale.md](01_design_rationale.md#9-opt-in-worker-processes). |
| `xla_threads` | 1 | `PJRT_NPROC` for every computer process of the command, set when the config loads, before `custom.py` is imported. Sizes the XLA CPU client thread pools, which otherwise follow the machine's CPU count. `null` keeps the JAX default; an exported `PJRT_NPROC` wins. Not a hard thread cap: XLA's code-generation pool (up to 32 threads) is unaffected. |

Run directories saved before this section existed record `train.devices` or
`train.workers`, and `loo.parallel_folds`/`devices_per_fold`/`workers_per_fold`/
`cpus_per_fold`; loading their `config.json` ignores those keys, and the removed
`train.batch_seed`. New configs that set any of them fail validation.

## Example: `train-config.json`

A minimal training config:

```json
{
  "data": {
    "prepared": "prepared",
    "target_source": "combined"
  },
  "custom_py": "custom.py",
  "train": {
    "epochs": 1,
    "seed": 0
  },
  "parallel": {
    "workers_per_run": 4
  },
  "solver": {
    "max_steps": 4096,
    "rtol": 1e-05,
    "atol": 1e-07
  },
  "checkpoint": {
    "every": 1.0
  }
}
```
A matching forward config:

```json
{
  "models": ["output_all"],
  "output": { "predictions": "parents" }
}
```

Run them with:
```bash
hybrax prepare --config prepare-config.json --output-dir prepared
hybrax train   --config train-config.json
hybrax forward --config forward-config.json
hybrax loo     --config loo-config.json
```
