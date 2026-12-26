# Training

> The loop, the optimizer, the two hooks that shape it, and how to use more than one
> core.

```bash
hybrax train --config train-config.json [--overwrite] [--epochs N] [--init-from PATH]
hybrax train --config train-config.json --dry-run
hybrax train --resume SWEEP_DIR
```

## Setup, in order

Before the first step, training resolves six hooks from `custom.py`:
`build_learning_rate` → `build_optimizer` → `estimate_all_scales` →
`build_reaction_module` → `build_loss_module`, plus `build_solver`.
Four more, `transform_process_collection`, `augment_state_values`,
`transform_augmented_child` and `transform_augmented_process_collection`, already ran
during `prepare`. See
[Customization](hooks_cheatsheet.md) for the full table, with every signature.

This page covers `build_learning_rate`, `build_optimizer`, and `build_solver`.
The other three training hooks have their own pages:
[The Reaction Module](reaction_module.md), [The Loss Module](loss_module.md),
[Scaling](scaling.md).

Before training warmup, Hybrax checks each selected process's prescribed continuous
inflows and outflows. One Tsit5 solve integrates all of the process's runtime
controls together over the measurement span, in the form training uses them: the
flow rates and the process-variable values. The flow rates are scaled by the
reaction module's volume scaler (`SCALE_V_in_cumulative`) and the
process-variable values by `SCALE_controlled_PVs`. It uses the configured solver
tolerances, step budget, and jump times. Because every control is integrated,
any of them can shorten the steps. In training, a control shortens the steps
only if the model uses it. The check therefore assumes every control matters: if
neither the reaction module nor the mechanistic equations use a fast-changing
process variable, the preflight can resolve a flow pulse that training's steps
would miss. Each flow's integral is converted back to raw units and must then
match its cumulative endpoint difference within the larger of two allowances:

- `train.flow_integral_relative_tolerance * abs(expected_increment)`.
  The default relative tolerance is `1e-2` (1%).
- `train.flow_integral_volume_fraction * V_scale`. The default volume fraction
  is `1e-5`, and the resulting floor applies even to zero increments.
  `V_scale` is the process's initial volume plus the largest net controlled
  continuous-flow increment from the first measurement to any measurement time.
  Outflows count with their stored negative sign. The scale excludes modeled
  flows, boluses, samples, and peaks between measurement times.

Both settings must be finite and positive and are independent of solver
tolerances. A pulse at or below the floor can pass even if the solver misses
it entirely. For trace or concentrated feeds, lower the volume fraction and
make the solver stop at the pulse boundaries, with `solver.jump_ts` enabled: fit
the cumulative feed with kinks there.
Process variables only shape the steps. A mismatch or solver failure stops
training with the process and flow names.
Passing does not certify the coupled model's integration accuracy, because that
solve also adapts its steps to the state dynamics.

The jump times (`solver.jump_ts`, on by default) are the times where a control
steps or bends, so the solver stops exactly there instead of stepping across
them. Hybrax takes them from the controls' `jump_times` and `kink_times` and
from `other_discrete_events`. A kink in a cumulative feed is a step in its rate,
so it counts. Ordinary spline knots do not. A control stored as raw samples adds
only the times it declares, not its samples, although linear interpolation can
change its rate at every sample: fit such a control, or declare its critical times as
`kink_times` of a cumulative feed (which must have no `jump_times`) or as
`jump_times`/`kink_times` of a process variable.
`hxf.discrete_events(process)` lists every discrete time of a process with its
kind and source. The jump times are its `jump`, `kink` and `other` entries;
boluses and samples are not jump times, since the solve already restarts there.
`hxf.print_process_events(process)` prints a summary by source and kind (up to
five times each), and `hxf.print_process_structure(process, verbosity=3)` shows it too.
`hxf.mechanistic.solver_stops(process)` returns just the jump times.

### Check the setup without training

`--dry-run` runs everything above except the flow check, prints the tables training
shows at startup, and exits without training or writing to the output directory:
the detected hooks, the trainable structure of the reaction and loss modules (with
element counts), the reaction schema, and the estimated scale values. It also works
when the output directory already holds a completed run, so you can check an edited
`custom.py` before re-running. It cannot be combined with `--overwrite` or
`--init-from`. In Python, `hxt.build_untrained_wrapper("train-config.json")` returns
the same untrained wrapper.

## What one step does

For each process in the batch:

1. Solve the ODE **once**, from `t_start` to `t_end`, in SCL space with a bounded
   physical state and discrete jumps applied at event times.
2. Save states and rates at the measurement times (and on a dense grid, if the loss module
   asked for one).
3. Hand those to the loss module; take the **mean** of its named losses.

Then average those process losses, differentiate with respect to the trainable
parameters, clip the **raw batch gradient** by global norm, and apply the optimizer
once. This includes gradients through solver steps, event jumps, and spline evaluations.

One solve per sample serves both the reaction module (which runs *inside* it) and the
loss module (which reads its saved outputs *after*). Adding dense save points costs extra
interpolant evaluations, not extra solver steps.

## The knobs that matter

```json
{
  "train": {
    "epochs": 2000,
    "learning_rate": 3e-4,
    "grad_clip_norm": 10.0,
    "batch_size": 8,
    "shuffle": true,
    "seed": 0,
    "optimizer": "adam"
  },
  "solver": { "max_steps": 4096, "rtol": 1e-5, "atol": 1e-7 }
}
```

**`grad_clip_norm`** defaults to 1000, which is effectively off. Once your scales are
right, a real value (1 to 10) is usually what stabilises a stiff run. Check
`grad_norm_curve.png` to pick it: clip somewhere around the bulk of the distribution, not
below it.

**`solver.max_steps`** is the first thing to raise when solves start failing. During
full-model solves, failures are not fatal (points after the bail are masked out of
the loss) but a run where most samples bail is fitting almost nothing.
If raising it does not help, the problem is
usually stiffness caused by bad scaling, not the solver.

**`batch_size`** must not exceed the number of selected processes. It is not clamped;
you get a `ValueError`.

**`microbatch_size`** optionally limits how many process solves execute together.
It preserves the logical batch, its process mean, and one optimizer update:

```json
{ "train": { "batch_size": null, "microbatch_size": 1 } }
```

For twelve processes, this evaluates twelve one-process groups at unchanged
parameters, then applies one update. Setting `batch_size=1` instead applies twelve
updates per epoch. Omit `microbatch_size` to keep full-width execution. A width at
least as large as the logical batch also uses full width.

Microbatching requires `parallel.workers_per_run=1`.
Smaller groups can improve throughput, but can also lose parallelism.
Numerical results can change with execution width. Compare losses, gradients, and
short training trajectories on your workload before choosing a width.

## Hook: `build_solver`

Hybrax uses `diffrax.Tsit5()` by default. To select another solver, return a
Diffrax solver instance from `custom.py`:

```python
import diffrax

def build_solver(config):
    return diffrax.Kvaerno5()
```

The hook receives the resolved run config and may read `config.custom` for
solver constructor options. Training, checkpoint evaluation, and prediction
use this solver. Saved-model prediction rebuilds it from the bundled `custom.py`.
Tolerances, `max_steps`, and `jump_ts` remain in the JSON `solver` section.
Choose a solver compatible with Hybrax's single ODE term and adaptive PID
controller. The independent feed-integration preflight continues to use Tsit5.

Implicit solvers such as Kvaerno5 cost much more per step than Tsit5, so use
one only when the model is stiff. Typical causes are rates that switch off
within a tiny concentration range, such as Monod uptake with a very small
half-saturation constant, a hard uptake cap, or a steep sigmoid. With an
explicit solver, such a model forces very small steps near the switch, and
training gradients can explode or turn NaN.

## Hook: `build_learning_rate`

**Fires:** first, at setup.
**Signature:** `(custom_cfg, train_cfg, total_updates) -> float | optax.Schedule`
**Default:** the constant `train.learning_rate`.

```python
import optax

def build_learning_rate(custom_cfg, train_cfg, total_updates):
    warmup = max(1, total_updates // 20)
    return optax.join_schedules(
        [
            optax.linear_schedule(0.0, train_cfg.learning_rate, warmup),
            optax.cosine_decay_schedule(train_cfg.learning_rate,
                                        total_updates - warmup, alpha=0.05),
        ],
        boundaries=[warmup],
    )
```

`total_updates` is precomputed for you, so schedules can be defined in terms of the whole
run rather than guessed at.

## Hook: `build_optimizer`

**Fires:** second, at setup.
**Signature:** `(custom_cfg, train_cfg) -> optax.GradientTransformation`
**Default:** `clip_by_global_norm(train.grad_clip_norm)` then `adam` or `sgd`.

Replace it to change the optimizer itself (a different `optax` transform, extra
gradient transforms in the chain). For **"train this part, freeze that part"**, do not
reach for this hook: split the module into separate fields and tag them with
`trainable_field()` / `frozen_field()` instead. That is a single-path mechanism that
works for any module, is checked before training with `print_trainable_structure`, and
needs no `optax` plumbing. See [Freezing parameters](../gallery/freezing.md) for a full
worked example.

:::{admonition} Order of operations
:class: note
The clip is applied to the **raw** gradient, before Adam. That is what makes the
mean-not-sum loss aggregation matter, and it is why a clip value tuned once stays valid
as you add loss terms. If you replace the optimizer, keep the clip first unless you know
why you are moving it.
:::

Note that `build_learning_rate` and `build_optimizer` are independent: if you build the
optimizer yourself, wire the schedule in yourself too.

## Running on more than one core

By default one computer process solves the whole batch.
[`parallel.workers_per_run`](config.md#parallel-execution) spreads the per-process
solves of each update over that many worker processes, while the training process
keeps the optimizer, checkpoints and holdout evaluation:

```json
{ "parallel": { "workers_per_run": 4 } }
```

Workers trade memory and start-up time for faster updates. Each worker compiles
and holds its own copy of the solve, so memory grows with the worker count, and
the workers need a few extra seconds to start. On the 12-process
[OptFed example](../gallery/optfed.md) with an implicit solver, 50 updates took
87 s with one worker, 67 s with two and 59 s with four, at a peak of 1.0, 1.6 and
2.8 GiB. Short runs of cheap models can end up slower: time a few updates before
committing to a long run.

Things to know:

- Workers are CPU-only, and the count is capped at the batch size.
- `microbatch_size` requires `workers_per_run: 1`.
- Results differ slightly from `workers_per_run: 1` (and from `microbatch_size`), while
  each setting on its own reproduces exactly. With an explicit solver such as
  `Tsit5`, one update differs only by rounding, but training amplifies such
  differences: on the [HEK293 example](../gallery/hek293_lstm.md), parameters
  differed by about 1e-15 relative after one update, 1e-9 after 30, and the
  losses by about 1e-5 relative after 2000 updates. With an implicit solver
  such as `Kvaerno5`, a single update can already differ within the solver
  tolerances, because solving a batch together and solving its processes one
  at a time take slightly different solver steps.
- Models are sent to the workers once, at start-up. Their classes must come
  from `custom.py` or another importable module: classes defined in a script
  run as `__main__`, in a notebook or inside a function raise an error.

## Repeat a run with several seeds

`train.seed` seeds both the initial parameters (it is handed to
`build_reaction_module` and `build_loss_module`) and the batch order. Neural ODE fits on
sparse bioprocess data often depend on it, so it pays to train the same config under a
few seeds and compare. Give `train.seed` a list to do that in one command:

```json
{ "train": { "seed": [0, 1, 2, 3] }, "parallel": { "runs": 4 } }
```

This is a **seed sweep**: `hybrax train` trains one ordinary run per seed, each into
its own directory, `parallel.runs` of them at once:

```
sweep/                   output.dir
├── config.json          sweep status and provenance
├── train-config.json    bundled config (seed list included): what --resume reads
├── custom.py            copy of your hooks, if custom_py is configured
├── prepared.json.gz     copy of the data; every seed trains on these copies
├── init-checkpoint/     starting weights and source config from --init-from, if given
├── seed_0/              a complete training run, trained with train.seed = 0
├── seed_1/
└── …
```

Each `seed_<s>/` is a normal run directory, so `forward`, `model_load` and plotting work
on it as on any other run. A one-element list is a sweep as well; a plain number is a
single run. The flags apply to every seed: `--epochs` sets the epochs of each run,
`--init-from` starts every run from the same trainable weights (so the seeds then
differ only in the batch order and in anything else your hooks derive from the seed),
`--output-dir` names the sweep directory, and `--dry-run` builds and prints the first
seed's model. A sweep needs a new output directory; `--overwrite` replaces an existing
one.

Every seed trains in its own computer process. These processes use the CPU unless the
`JAX_PLATFORMS` environment variable says otherwise, because several of them on one
accelerator would compete for its memory. `parallel.runs` is lowered until
`runs * workers_per_run` fits the CPU count.

If a sweep is interrupted, continue it with

```bash
hybrax train --resume sweep
```

This reloads `train-config.json` and the bundled inputs verbatim (**no overrides**, and
edits to your original `custom.py`, prepared data or checkpoint have no effect) and
trains every seed whose run did not complete again, from the start. It refuses to run
if the bundled copies in the sweep directory changed. `--resume` works only on seed
sweeps and takes no other options except `--log-level`.

## Checkpoints and retention

```json
{
  "train": { "holdout_processes": ["Br7"] },
  "checkpoint": {
    "every": 10,
    "keep_best": 3,
    "select_by": "holdout_loss"
  }
}
```

`every` is measured in epochs and controls both checkpoint writes and holdout
checks. Omit it or use `null` for an automatic cadence of at least five epochs
and at most 20 checkpoints. Use `0` to disable periodic writes. The final step
always writes a checkpoint, even when it is also a periodic boundary.

Each checkpoint directory is self-contained: parameters, optimizer state,
config, `custom.py` (if configured), and prepared data. Set `bundle_prepared: false`
to omit prepared data from checkpoints. Checkpoints also contain measurement-grid
holdout predictions when original holdout processes are available. Use `forward`
for additional predictions or plots.

### Limit disk use

`keep_best` controls retention:

- Omitted or `null`: retain every checkpoint, the default. Omit `select_by`.
- `0`: write only the final checkpoint. Omit `select_by`; no ranking metric is
  needed.
- Positive N: retain the best N scored checkpoints plus the final one. Set
  `select_by`. When the final checkpoint is also among the best N, it is stored
  only once.

With retention, every boundary is still evaluated and its scores are logged,
but a checkpoint is written only when it enters the best N or is the final
step. Boundaries that would be pruned right away write nothing. For example,
`{ "every": 10, "keep_best": 0 }` evaluates the holdout every 10 epochs and
writes one checkpoint at the end. With `keep_best: 3`, at most four `step_*`
directories remain once pruning completes. A new checkpoint is fully written
and `latest` updated before the checkpoint it displaces is deleted, so allow
space for one temporary extra checkpoint. On filesystems without symlinks,
`latest` is a separate copy and uses another checkpoint's worth of space.

Loss history retains scores for every boundary, including those never written.
`checkpoints/retention.json` lists surviving best checkpoints in ascending
score order and identifies latest. Each checkpoint's `train_state.json` records
its selection metric and score. Equal scores retain the older checkpoint.
Nonfinite scores produce a warning and cannot enter the best N; such a
boundary is written only if it is the final step.

`latest` identifies the newest written checkpoint. With retention enabled,
this can lag behind the newest evaluated boundary during training; after
training it is the final checkpoint. The completed run's `model/` and default
loading from the run directory use the final model, even if another checkpoint
scores better. To load a best checkpoint, use its directory from
`retention.json`; an explicit path to a pruned checkpoint no longer exists.

With retention enabled, an output directory containing old `step_*` checkpoints
is rejected before training. Choose a fresh output directory to preserve the
previous attempt, or pass `--overwrite` to clear it and start fresh. This also
applies to failed runs; restarting training does not resume old optimizer state
or combine checkpoint rankings. An incomplete output directory with no
checkpoints can be reused.

### Start a new phase from checkpoint weights

Use a new phase config and a separate output directory:

```bash
hybrax train --config phase2.json \
  --init-from run/checkpoints/step_00500 \
  --output-dir run_phase2
```

`--init-from` accepts a checkpoint directory, a completed run directory, or its
`params.eqx` file. The phase loads both reaction-module and trainable loss-module
parameters. It uses normal phase preparation and optimizer initialization;
saved `opt_state.eqx` is not loaded. Default Adam moments and schedule counters
start at zero. A custom optimizer hook remains responsible for its own `init`.

`train.epochs` means additional epochs. The phase LR hook receives the additional
update budget, and phase-local steps also restart step-dependent custom losses.
Choose a new base LR or edit only the LR hook to change the schedule.

Keep the same prepared data, targets, target source, and ordered training
selection. These inputs are checked against source metadata. Keep model,
scaling, and loss definitions and their model-affecting settings unchanged;
parameter shape checks cannot verify arbitrary Python-code equivalence. Source
holdout runs without a recorded resolved training selection are rejected.

The new run records its source under `inputs.init_checkpoint`. Metrics,
checkpoint numbering, and retention belong to the new phase. Output directories
containing source weights are rejected before writes, including `--overwrite`.
Prepared data is read once; there is no second source-model reconstruction.

For Python callers, pass `init_from` to `train_from_collection()` or
`train_from_prepared_json()`. The collection API keeps its ordinary return and
output behavior. Its `checkpoint_dir` must not contain source weights.

Remove manual checkpoint-loading hooks before adopting this path. In particular,
a custom optimizer `init` that deserializes `opt_state.eqx` still restores old
optimizer state. Use normal fresh initialization for the new phase.

### Choose a selection metric

All supported metrics minimize loss and reuse existing results. They add no
extra prediction passes over training data:

- `holdout_loss`: evaluates the updated model saved in the checkpoint, using
  the same loss module as training. Requires holdout processes.
- `train_loss`: the last batch's logged loss before its optimizer update.
  It lags the saved parameters by one update and can be noisy with minibatches.
- `epoch_mean_loss`: averages logged batch losses over the epoch as parameters
  change. Every checkpoint boundary must land at an epoch end. A fractional
  `every` that produces a mid-epoch boundary is rejected; no stale score is used.

Other metric names are rejected. Custom selection hooks are not supported.

### Hold out processes in ordinary training

`train.holdout_processes` selects processes from the prepared data for evaluation
at checkpoint boundaries. If `data.processes` is omitted, training uses all
remaining processes, excluding each holdout's entire augmentation group, its
parent and children. An explicit `data.processes` selection that overlaps those
groups raises an error. Holdout groups are excluded before estimating scales
and constructing modules from training parents.

Holdout names must exist in the prepared dataset and be unique; the holdout list
must not be empty. Only the named holdouts are evaluated, even though their whole
augmentation groups are excluded from training.

For the example above, you can explicitly set
`data.processes` to `["Br1", "Br2", "Br3", "Br4", "Br9"]` and leave Br7 in the
prepared dataset. Final results include training and holdout losses for the
final model. The saved config records the resolved training selection so loading
rebuilds scales and modules from the same training parents. No additional custom
scoring hook is needed.

`train.holdout_processes` is for `train` only. LOO folds define their own holdouts
and reject this setting. Retention works separately within each fold. Using
`holdout_loss` to select a fold's best checkpoint uses that fold's test data;
LOO's reported results continue to use the final model.

See [The Python API](save_load_predict.md).

## Reading the output

| File | Use it for |
|---|---|
| `metrics.csv` | Per-step loss and gradient norm, plus the holdout loss per target and per holdout process at each checkpoint boundary. The source of truth. |
| `loss_curve.png` | Is it converging? |
| `grad_norm_curve.png` | Raw gradient norm: is the clip active all the time? |
| `config.json`, `custom.py` | Exactly what was run. |

The two plots are drawn once, when training finishes. To see them during a run, or
for a run that stopped early, draw them from `metrics.csv`:

```bash
hybrax plot run/                 # or the path to a metrics.csv
hybrax plot run/ --kind loss     # only loss_curve.png; also: grad-norm
```

This writes the same files next to `metrics.csv` and does not interrupt training.

With `output.predictions` selecting any processes, `train` writes their dense
trajectories and rates to the run's `predictions.csv`. For per-process figures, or to
evaluate on other data, point [`forward`](forward.md) at the run directory
(`output.predictions` and `output.plots`). **Judge the fit by the rates**, not only the
trajectories, once you have them: a model can match concentrations beautifully with
rates that are physically impossible: growth and death both far too high, or uptake
compensating for a transport error. Compensating errors are invisible in the
concentration plot and obvious in the rate one.

## Gotchas

- **`--overwrite` is required** to reuse a completed run directory, or an
  incomplete one containing checkpoints when retention is enabled. It deletes
  the previous output before starting fresh.
- **`--epochs` overrides the config**, which is what you want while iterating.
- **`batch_size` greater than the process count** raises rather than clamping.
- **Stateful modules need `train.allow_stateful_models: true`.**
- **Stateful modules cannot train on mid-run window children.** Training raises if a
  selected augmented child starts after its parent (see
  [window children](prepare.md#window-children)).
- **x64 is on globally.** Importing `hybrax` enables JAX double precision.

## See also

- [Scaling](scaling.md): fix this before tuning anything here.
- [Forward](forward.md): what to do with the result.
- [Cross-Validation](loo.md), whether it generalises.
- [Errors](../troubleshooting/errors.md).
