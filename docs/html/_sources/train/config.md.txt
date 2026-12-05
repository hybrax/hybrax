# Configuration

> JSON files that are strict about typos, relative to themselves, and mostly optional.

## The commands

```bash
hybrax prepare --config prepare-config.json [--output-dir DIR] [--overwrite]
hybrax train   --config train-config.json [--output-dir DIR] [--overwrite]
                 [--epochs N] [--log-level LEVEL]
hybrax train   --resume SWEEP_DIR      # seed sweeps only
hybrax forward --config forward-config.json [--output-dir DIR] [--overwrite]
hybrax loo     --config loo-config.json [--output-dir DIR] [--overwrite]
hybrax loo     --resume RUN_DIR        # mutually exclusive with --config
```

`hybrax` is a console script; `python -m hybrax.train.cli` is equivalent.

Command-line flags override the config file. `--epochs` is there because it is the one
you change constantly while iterating.

## The minimum

Exactly one key is mandatory per command.

```json
// prepare-config.json: the whole file
{ "prepare": { "raw_input": "data.json" } }
```

```json
// train-config.json: the whole file
{ "data": { "prepared": "prepared" } }
```

```json
// forward-config.json: the whole file
{ "models": ["run"] }
```

Everything else (including `custom_py`) has a default. What you get from that minimal
train config: 5 epochs, Adam at 1e-3, gradient clipping at norm 1000, full batch, one
device, the default MLP and MSE modules, **no scaling**, and output in `./output`.

## Three rules

**1. Paths resolve relative to the config file, not your shell.** A config in
`experiments/run3/train.json` naming `"prepared": "prepared"` means
`experiments/run3/prepared`. This is what makes a config directory portable.

**2. Unknown keys are rejected.** Every section forbids extras and the top level is
checked explicitly, so `"epocs": 300` is a hard error rather than a silently ignored
setting. This is the single most useful piece of strictness in the package.

**3. Each command reads only its own sections.** A `prepare` block in a train config is
*ignored*, not rejected, which is what lets you keep one config file for the whole
pipeline if you want to.

## The sections

| Section | Used by | Holds |
|---|---|---|
| `prepare` | prepare | `raw_input`, validation strictness, required controls, `augmentation` |
| `data` | train, loo | `prepared`, `processes`, `targets`, `target_source` |
| `train` | train, loo | `epochs`, `seed`, `optimizer`, `learning_rate`, `grad_clip_norm`, `batch_size`, `microbatch_size`, `shuffle`, `allow_stateful_models`, `flow_integral_relative_tolerance`, `flow_integral_volume_fraction`; `holdout_processes` for train only |
| `solver` | train, forward, loo | `max_steps`, `rtol`, `atol` |
| `checkpoint` | train, loo | `every`, `bundle_prepared`, `keep_best`, `select_by` |
| `output` | all | `dir`, plotting |
| `logging` | all | `decimals`: rounding precision for logged numbers |
| `custom_py` | all | path to your hooks file |
| `custom` | all | free-form, handed to your hooks |
| `loo` | loo | `per_fold_holdout_sets` |
| `parallel` | train, loo | `runs`, `workers_per_run`, `xla_threads` |
| `models` | forward | list of run or checkpoint directories |

The [`build_solver`](train.md#hook-build_solver) hook selects the solver instance;
the `solver` section controls its integration tolerances and step budget.

Exact fields, types and defaults are in the
[API reference](../autoapi/hybrax/train/run_config/index): not repeated here, because they
change and this page would be wrong first.

See [Checkpoints and retention](train.md#checkpoints-and-retention) for the
retention policies and [ordinary training holdouts](train.md#hold-out-processes-in-ordinary-training)
for how `train.holdout_processes` interacts with `data.processes`.

## Persistent JAX compilation cache

JAX compile times can be sped up by enabling persistent caching. When enabled,
JAX can reuse compiled programs across train, forward, and LOO processes. You
can enable it by setting two environment variables in your shell before running
Hybrax:

```bash
export JAX_COMPILATION_CACHE_DIR=/absolute/path/to/cache
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0

hybrax loo --config loo-config.json
```

The exported variables also apply to subsequent `train` and `forward` commands in the
same shell. LOO fold subprocesses inherit them from the parent process. Use an absolute,
writable location outside the run directory.

JAX's minimum compile-time threshold defaults to one second. Setting it to zero
also caches shorter compilations, which can create more files and filesystem
traffic but leads to larger compile time improvements. Cache reuse requires
compatible JAX/XLA versions, devices, and program signatures. A shared cache can
help or hurt depending on the filesystem and workload.

## A realistic config

```json
{
  // whole-line comments like this are allowed
  "data": {
    "prepared": "prepared",
    "target_source": "combined"
  },
  "custom_py": "custom.py",
  "train": {
    "epochs": 2000,
    "seed": 0,
    "learning_rate": 3e-4,
    "grad_clip_norm": 10.0
  },
  "parallel": { "workers_per_run": 1 },
  "solver": { "max_steps": 4096, "rtol": 1e-5, "atol": 1e-7 },
  "checkpoint": { "every": 100 },
  "custom": { "hidden_width": 32 }
}
```

Only **whole-line** `//` comments are stripped. A trailing comment after data is still a
JSON error, and so are trailing commas.

## `target_source`

Which measurements the loss is computed against.

| Value | Targets |
|---|---|
| `reactor_components` | Reactor medium components only. |
| `process_variables` | Process variables only. |
| `combined` | Both. |
| `auto` (default) | Decide from what the dataset actually has. |

Set it explicitly as soon as you have modeled process variables: `auto` is a
convenience, not a decision you want made implicitly on a dataset you care about.

## The `custom` block

Anything under `custom` is passed through to your hooks. By default it is wrapped in a
permissive container that accepts any fields:

```json
{ "custom": { "hidden_width": 32, "n_layers": 3, "smoothing": 0.1 } }
```

```python
def build_reaction_module(*, config, seed, **kwargs):
    width = config.custom.hidden_width
    ...
```

If you want it validated instead of permissive, define `get_custom_config` in your
`custom.py`. It runs **before** every other hook, and whatever it returns becomes
`config.custom` everywhere:

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class MyConfig:
    hidden_width: int = 32
    n_layers: int = 2

def get_custom_config(raw_custom, config):
    return MyConfig(**raw_custom)
```

Now a typo in the `custom` block is a `TypeError` at startup rather than an
`AttributeError` three minutes into training.

There is also a module-level fallback: a `CONFIG` dict or a `get_config()` function in
`custom.py` is merged into the config, with `get_config()` winning if both exist. Useful
for defaults you do not want to repeat in every config file.

## Gotchas

- **`--overwrite` is required to reuse an output directory in some cases.** `train`
  refuses a completed run (and an incomplete one with checkpoints when retention is
  enabled), `forward` refuses existing forward results, `prepare` refuses an existing
  `prepared.json`, `loo` refuses any existing output directory unless you pass
  `--resume`, and so does a `train` seed sweep. You will meet this on your
  second run. It is deliberate.
- **`--overwrite` deletes everything already in `--output-dir`**, regardless of what put it
  there, before writing fresh output, on every one of `prepare`/`train`/`forward`/`loo`.
  There is no partial or selective overwrite.
- **`--resume` takes no `--config`** on `loo` and `train`; on `train` it continues seed
  sweeps only.
- **`prepare` fails rather than clobbering** an existing `prepared.json` without
  `--overwrite`.
- **A missing `custom_py` path is a `FileNotFoundError`**, but a missing *hook inside* a
  present file is silent. Different failure modes, and only one of them is loud.
- **`hybrax loo` has hidden `--fold` and `--seed` flags, `hybrax train` a hidden
  `--seed` flag.** They are internal dispatch. Do not use them.

## Parallel execution

The `parallel` section sets how a `train` or `loo` command uses computer
processes and threads:

```json
{ "parallel": { "runs": 4, "workers_per_run": 2, "xla_threads": 1 } }
```

- `runs` (default 1) is how many training runs execute at once, each in its own
  computer process. Every LOO fold is one run, and so is every seed of a
  [seed sweep](train.md#repeat-a-run-with-several-seeds). It is capped at the number
  of runs and lowered until `runs * workers_per_run` fits the CPU count. A plain
  `train` run ignores it.
  Each run holds its own data and compiled model, so choose it from what your RAM
  holds.
- `workers_per_run` (default 1) spreads the per-process solves of each training
  update over that many worker processes, capped at the batch size. One worker
  solves the batch in the training process itself. Multiple workers are CPU-only
  and require `train.microbatch_size` to be unset.
- `xla_threads` (default 1) sets the `PJRT_NPROC` environment variable for every
  computer process of the command, before `custom.py` is imported. Without it, XLA
  sizes its CPU thread pools from all CPUs of the machine. On a many-core machine
  each process then starts hundreds of threads, and their synchronization slows
  training. `null` keeps the JAX default. A `PJRT_NPROC` value already set in the
  environment wins. XLA still starts up to 32 code-generation threads per process,
  so this is not a hard thread limit.

## See also

- [Customization](hooks_cheatsheet.md): every hook in one table.
- [Prepare](prepare.md) · [Training](train.md) · [Forward](forward.md): per-stage detail.
- [Errors](../troubleshooting/errors.md): config errors and their fixes.
