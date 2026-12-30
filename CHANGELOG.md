# Changelog

All notable changes to Hybrax are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Before 1.0, minor releases can break the
public API; such entries are marked **Breaking**.

## [Unreleased]

## [0.5.0] - 2026-12-30

### Added

- `fit_smoothing` and `fit_smoothing_spline` accept `nonnegative=True` (default
  `False`) to constrain the fitted spline to stay nonnegative everywhere on
  `[t[0], t[-1]]` (including between observations and across jumps and kinks),
  independently of `monotone` and without post-fit clipping.
- `ReactionInputs.RAW_modeled_V` holds the reactor volume in physical units, next to
  `SCL_modeled_V`, so a reaction module no longer unscales it by hand.
- `hybrax.train.BoundedParameter(value, bounds, log=False)` is a trainable parameter
  that stays between physical bounds: the optimizer updates an unconstrained value and
  `.value` maps it through a sigmoid, between the logarithms of the bounds with
  `log=True`.
- `DefaultLossModule` takes a `penalty`, an elementwise function applied to the scaled
  residuals before the per-target mean: `jnp.square` (default, MSE), `jnp.abs` (MAE) or
  for example a Huber loss. `BoundsViolationLossModule` takes it too, plus a separate
  `bound_penalty` for the bound violations.
- `BoundsViolationLossModule.from_collection(collection, ...)` builds the loss with every
  bound declared in the collection, without a separate call to
  `bound_records_from_collection`.
- Augmentation can add multiplicative noise, with a standard deviation relative to the
  value, alone or combined with additive noise: `prepare.augmentation.noise_std`.
- `hybrax.train.supports_mid_run_latent` marks an `initial_latent` override as able to
  start a stateful solve part-way through a run, which is what training and evaluation
  require for augmented children that start after their parent.
- A `transform_augmented_child(*, child, parent, config)` hook in `custom.py` is called
  once per generated augmented child — full-run, window and `points: "measurements"`
  children alike — after every state value is set and before the child enters the
  collection. It returns the child and reads the parent. Use it for a value that depends
  on where a child starts, such as a constant `crop_process` copied from the parent
  unchanged. Prepare logs one `INFO` line per run when children start after their parent
  and no such hook is defined, naming the constants they inherit.
- `hxf.ProcessVariable.constant(name, value, unit)` builds a constant: a controlled
  process variable holding a single `StaticVariable` value for the whole run, such as an
  inoculum property or a value derived from the run's history before its start.
  `process.constants` lists a process's constants. Constants are ordinary controlled
  process variables — same storage, validation, scaling, serialization and model inputs
  — so a reaction module reads one with `inputs.raw(name)` and the built-in ANN modules
  include it in their default `input_features`. `hxf.crop_process` copies constants
  unchanged.
- Seed sweeps: a list `train.seed` (for example `[0, 1, 2]`) makes `hybrax train`
  and `hybrax loo` run the config once per seed, each run into
  `<output.dir>/seed_<s>/`, `parallel.runs` at once. A train sweep runs one ordinary
  training run per seed; a LOO sweep runs a complete cross-validation per seed and
  shares one runtime artifact and one pool of fold jobs between the seeds.
  `hybrax train --resume <sweep dir>` reruns the seeds that did not complete.
- A `forward` `models` entry can point at a LOO run or seed sweep directory. It expands
  into one model per fold and seed, which forward averages like any ensemble. The entry
  must set `checkpoint: "latest" | "best"` to pick each run's last or best retained
  checkpoint.
- `TimeSeries.kink_times` lists the times where a series' value is continuous but its
  slope steps, next to `jump_times` for value steps. It defaults to empty, is saved
  and loaded with the series, and files without it load with no kinks.
- `fit_smoothing` takes `kink_times`: the fit stays continuous there but its slope can
  step, and adaptive knots are not drawn to them. `fit_smoothing_spline` fits the input
  series' `kink_times` and keeps them on the result.
- `hxf.discrete_events(process)` lists every discrete time of a process (boluses,
  samples, control jumps and kinks, and `other_discrete_events`) as `DiscreteEvent`
  entries with a time, a kind (`bolus`, `sample`, `jump`, `kink` or `other`), a source
  and an optional label.
- `hxf.mechanistic.solver_stops(process)` returns a process's solver stop times: the
  times of its `jump`, `kink` and `other` discrete events.
- `hxf.print_process_events(process)` prints a summary of a process's discrete events
  by source, and `print_process_structure` shows it at verbosity 3.
- `hybrax.format.time_series.spline_ops.break_tolerances` and `classify_breaks` give
  the value and slope tolerances of a spline's roundoff checks and flag the value and
  slope steps at its breaks.
- `hxf.crop_process(process, start, end)` restricts a process to a time window: it cuts
  every time series, restarts cumulative flows at 0, keeps the events in the window and
  sets the initial volume to the volume just before `start`.
- Augmentation window children: `window_fraction` (a fraction or a `{min, max}` range)
  in a `prepare.augmentation.children` group makes its children cover part of their
  parent's run, and `prepare.augmentation.points: "measurements"` keeps the parent's
  measurement times instead of resampling the spline. By default, children still cover
  the whole run on the spline.
- A `transform_augmented_process_collection(collection, config)` hook in `custom.py`
  runs during `hybrax prepare` after augmentation and before validation, also when
  `prepare.augmentation` is unset. It can edit parents and augmented children, for
  example to attach a control that depends on where a window child starts.
- Named input lookups on `ReactionInputs`: `inputs.raw(name)` returns the unclipped
  physical scalar before scaling and `inputs.scaled(name)` returns the scaled scalar
  for any modeled RMC, modeled PV, or controlled PV (including `StaticVariable`),
  resolved at trace time without storing integer indices. Unknown names and flows
  raise `KeyError`. `inputs.raw(name)` reads the raw value directly instead of
  round-tripping through `scale` and `unscale`, which can shift adaptive ODE solves
  at solver-tolerance level compared with manually unscaling `SCL_*`.

### Changed

- **Breaking:** `ReactionInputs` requires `RAW_modeled_V`. Code that builds
  `ReactionInputs` directly, for example in tests, must pass it.
- **Breaking:** `prepare.augmentation.children` replaces `n_children_per_process`. It is
  a list of groups, each with `n` children and an optional `window_fraction`, for every
  parent, or a mapping from parent name to such a list, where `"*"` covers all other
  parents. Migration: `"n_children_per_process": 5` becomes `"children": [{"n": 5}]`,
  which generates the same children apart from the start values described in the next
  entry.
- **Breaking:** `prepare.augmentation.add_noise_to_initial_state` replaces
  `initial_value_source`. It is `true` (default), `false`, or a mapping that covers
  every noised state by name or with `"*"`, and decides whether a child's value at its
  start is noised like its other points. When `false`, the value comes from the
  trajectory `points` selects: the parent's spline, or its measurement with
  `points: "measurements"`. Migration: `"augmented"` becomes `true` and `"spline"` becomes
  `false`. The old default `"measured"` pinned the start to the parent's measurement;
  the start is now noised by default, and a `transform_augmented_child` hook can restore
  the measurement.
- **Breaking:** `prepare.augmentation.noise_std` has a `multiplicative` part (a fraction of
  the value) and an `additive` part (in the state's units) instead of one additive level
  per state. In each, `"*"` covers all modeled states not named, and a plain number is
  short for `"*"`. Every modeled state must be covered; 0 means no noise. Migration:
  `"noise_std": {"biomass": 0.05}` becomes
  `"noise_std": {"additive": {"biomass": 0.05, "*": 0}}`, which adds the same noise. The
  `augment_state_values` hook now also runs for states without noise, so a hook that
  changes every state it receives has to check `state_name`.
- **Breaking:** Direct calls to `TrainingDataStore(...)` now require
  `augmentation_parents`, a tuple in `process_order` with each augmented child's
  parent key and `None` for each original process. `TrainingDataStore.from_collection`
  fills it automatically.
- **Breaking:** `RateModule.initial_latent` takes the solve's start time and the usual
  reaction inputs — `initial_latent(self, t0, inputs) -> RAW latent of shape
  (n_latent,)` — instead of the initial physical state vector. It is called once per
  solve of a stateful module, on the state before any event at `t0`, with controls
  evaluated at `t0` and an empty `inputs.SCL_latent`, and gradients flow through it, so
  a learned encoder can set the latent start. Migration: an override
  `def initial_latent(self, RAW_phys_y0)` becomes
  `def initial_latent(self, t0, inputs)`; a module that ignored its argument only needs
  the new signature, and one that read the physical state reads it from `inputs`
  instead (`inputs.raw(name)`, `inputs.SCL_modeled_RMCs`, …). Modules that never
  overrode it are unaffected.
- **Breaking:** a stateful reaction module is rejected on augmented children that start
  after their parent — during training, holdout evaluation, forward evaluation and
  `model_predict` — unless its `initial_latent` is marked with the new
  `hybrax.train.supports_mid_run_latent` decorator, which declares that it reconstructs
  the history the window child does not carry. The marker is read off the resolved class
  method, so an inherited implementation keeps the support and an unmarked override
  loses it. Training previously rejected such children outright; existing zero-initialized
  models are not opted in automatically.
- **Breaking:** `hybrax prepare` applies `prepare.process_rename_map` before the
  `transform_process_collection` hook, also when `custom.py` defines that hook. Before,
  a custom hook silently skipped the map. Such a hook now sees the renamed process
  names. `default_transform_process_collection` returns the collection unchanged, so a
  hook that calls it does not rename twice.
- `transform_process_collection` raises `TypeError` when it does not return a
  `BioProcessCollection`, instead of failing later with an unrelated error.
- Training and leave-one-out runs use gzip level 5 for new prepared-data
  archives, reducing startup time at a small cost in disk space. Hashing large
  datasets uses less peak memory and preserves existing checkpoint hashes.
- `DefaultLossModule` (and so `BoundsViolationLossModule` and subclasses that override
  only `residual_reduction`) leaves the initial-time row out of each per-target mean.
  That row seeds the initial state and carries no gradient, so it only diluted the
  loss. A target measured n times now reports about n/(n-1) times its former loss.
- Smoothing fits with adaptive knots now drop knots that refinement no longer needs.
  The same `s` gives about 6-21% fewer knots (more at larger `s`), and at equal knot
  counts the fits are mostly as close to the data or closer. A fit takes up to about
  1.5x as long.
- Smoothing fits with many knots build the curvature penalty as a sparse matrix:
  memory now grows linearly with the knot count instead of quadratically (a
  10,000-sample fit with every sample a knot takes 0.04 s instead of 3.5 s and
  4 GB).
- **Breaking:** every LOO fold now trains with `train.seed`. Folds used to train with
  `train.seed + fold index`, so the seeds of two LOO runs with neighbouring base seeds
  overlapped. `loo_summary.csv` drops the `fold_seed` column, `loo_aggregate.json`
  renames `base_seed` to `seed`, and LOO runs started before this change cannot be
  resumed. `hxt.resolve_folds` drops its `base_seed` argument, and `Fold.seed` and
  `FoldResult.fold_seed` are removed.
- A config with a negative `train.seed` now fails when it is loaded instead of when
  training builds its batch order. Saved runs with a negative seed still load.
- **Breaking:** `forward` with more than one model writes no top-level `losses.csv`. It
  used to hold the first model's losses only. Each model's losses stay in
  `models/<name>/losses.csv`.
- **Breaking:** `validate_process` (and so `validate_for_publication` and `prepare`)
  checks every stored spline's breaks (new `validate_breaks`): a `jump_times` entry
  must start a segment, a `kink_times` entry must be a break with a continuous value
  that starts no segment, and every other break must be continuous in value and
  slope. Continuous Inflows and Outflows must have no `jump_times`. Splines with
  undeclared steps or kinks that used to validate now fail. `derived` series,
  raw-sample series and the `pseudobatch_transform` fields are not checked.
- **Breaking:** `validate_process` also checks that continuous Inflows never decrease
  and Outflows never increase (new `validate_cumulative_direction`), which only
  `prepare` checked before. A spline's wrong-sign rate is now tolerated up to
  `1e-9 * span / duration` of its sampled values, instead of `1e-9` of its largest
  rate.
- **Breaking:** `validate_reaction_ode`, and with it `validate_process`,
  `validate_for_publication` and `validate_for_training`, now fail a process that
  uses one name in two of the groups `get_process_ordering` keeps apart, for example
  a reactor-medium component and a process variable both called `glucose`, or a
  continuous feed named like a component (a discrete bolus may share a component's
  name). The report names the clashing key and groups. Before, the validators passed
  such processes, and only building the mechanistic model rejected them. The check
  also runs when `reaction_ode` is `None`.
- **Breaking:** pseudobatch helper traces built by `build_pseudobatch_transform` are
  marked `derived`, including the `volume.total_volume` it fills in when none is
  measured. A collection saved with a pseudobatch transform before this release can
  fail `validate_breaks` on that filled-in total volume: set a previously generated
  `total_volume` (not a measured one) to `None`, then rebuild the transform.
- **Breaking:** `BioProcess.discrete_events` (a `DiscreteEvents`) is now
  `other_discrete_events`, a list of `OtherDiscreteEvent(time, label)` that defaults to
  `[]`. Its JSON goes from `"discrete_events": {"times", "labels", "metadata"}` to
  `"other_discrete_events": [{"time", "label"}]`, which is always written. It is
  only for solver stop times that are neither discrete volume changes (boluses,
  samples) nor control discontinuities (`jump_times`/`kink_times`). Loading a file with
  the old key raises, even when its value is empty, and so does the old object shape
  under the new key: delete the old key, and list under `other_discrete_events` only
  stop times that neither the volume changes nor the controls'
  `jump_times`/`kink_times` give. `DiscreteEvents` is removed, along with its
  `metadata` dict and the check that labels match the times in length.
  `validate_discrete_events` is now `validate_other_discrete_events`, and its check is
  reported as `other_discrete_events`.
- **Breaking:** `hxf.mechanistic.extract_discrete_events` is now
  `extract_volume_events`, and its bolus events have kind `"bolus"` instead of
  `"bolus_feed"`.
- `validate_other_discrete_events` reports a process without events as `PASS` instead
  of `SKIP`.
- **Breaking:** `hybrax prepare` no longer writes the duplicate validation report
  `metadata["hybrax.train"]["format_validation"]`; read `format_validation_prepared`
  instead. The validation reports of newly prepared files no longer enter
  `content_hash`, so a change in a validator's wording no longer changes the hash of
  unchanged data. A file prepared before this release keeps the old key, also when it
  is loaded and saved again.
- **Breaking:** a prepared file from 0.4.0 has a different `content_hash` under this
  release. Loading it adds the new `kink_times` and `other_discrete_events` keys, and
  re-preparing its data also drops the duplicate `format_validation` report.
  `hybrax train --init-from` rejects runs trained with 0.4.0, and runs that record no
  `inputs.prepared_input.raw_hash` can no longer be loaded for `forward` or
  evaluation. Retrain such runs.
- **Breaking:** the solver's jump times (`solver.jump_ts`) and `LossInputs.jump_ts` now
  come from the `jump_times` and `kink_times` of every control plus the
  `other_discrete_events` times, instead of from `other_discrete_events` alone, so
  custom losses that mask dense points near jumps also mask the controls' jumps and
  kinks. Solve results with such controls can change slightly. Padded
  `LossInputs.jump_ts` slots hold `+inf` instead of repeating the last time (or `0`
  for a process without stops). LOO runs started before this change cannot be
  resumed.
- `fit_smoothing` and `fit_smoothing_spline` with `degree=1` list every interior knot
  that is not a jump in `kink_times`.
- `fit_smoothing` raises when, in normalized time `(t - t[0]) / (t[-1] - t[0])`, a
  sample and a jump swap sides, or jumps collide or reach an end of the trace. The
  error for too few samples between jumps now says that the samples do not determine
  the fit and names the undetermined times.
- `fit_timeseries_spline` with `boundaries` lists the interior boundaries, where its
  separately fitted segments meet, in the result's `jump_times`.
- `TimeSeries.deriv()` reports the derivative's own jumps and kinks: the original's
  kinks become jumps (and segment starts) of the derivative, and its `kink_times` are
  the breaks where the derivative is continuous but its slope steps. The derivative's
  values do not change.
- **Breaking:** `TimeSeries.deriv(order)` raises for `order < 1`; `deriv(0)` used to
  return a `derived` copy of the series.
- **Breaking:** `hxt.compute_parallel_folds` is now `hxt.compute_parallel_runs`.
  `LOOResult` replaces `summary_csv_path`, `aggregate_json_path` and `aggregate` with
  `run_dirs`, `seeds`, `n_folds` and `aggregates` (one entry per seed of a seed
  sweep); `fold_dirs` lists the folds of every seed.
- Training with `parallel.workers_per_run > 1` is faster. The gradient is compiled once
  and sent to all workers instead of being compiled in each of them, workers start
  while it compiles, the longest solves of an update go first, and control evaluation
  and run set-up do less work. With 8 workers on 8 cores, the 12-process OptFed example
  with `Kvaerno5` (150 updates) took 42 s instead of 63 s, and a 61-process dataset
  (50 updates) 68 s instead of 115 s. With 32 workers the latter took 54 s instead of
  160 s. Results are unchanged except for rounding differences. Peak memory was about
  9% higher for the OptFed example (4.0 instead of 3.7 GB) and a third lower with 32
  workers.
- Indexing with an array of fixed positions in a reaction module's `__call__`, such as
  `x[index_array]`, `jnp.take` or `x.at[index_array].set(...)`, is replaced by
  equivalent slices, because on CPU it can make the gradient about 2x slower. This
  needs no change to `custom.py`. "Writing a fast `__call__`" in the reaction module
  docs lists the indexing that is left as written.

### Removed

- **Breaking:** `train.batch_seed` and `TrainHarnessConfig.batch_seed`. `train.seed` now
  seeds both parameter initialization and the batch order. Saved runs that record
  `batch_seed` still load.
- **Breaking:** `hybrax.train.simulate_measurement_states`. Forward and export solve
  through `compute_dense_exports`, which passes `jump_ts` and marks failed rows.
- **Breaking:** the `return_fail_time` argument of
  `hybrax.train.physical_solve.solve_physical_states`, which now always returns
  `(states, fail_time)`.
- **Breaking:** `hybrax.format.splines.detect_discrete_state_events`. To segment a fit
  at boluses and samples, pass the times of the `bolus` and `sample` entries of
  `hxf.discrete_events(process)` to `make_segment_boundaries`.

### Fixed

- `prepare.process_rename_map` also renames the `parent_process` of augmented children
  already in the raw input. Renaming such a parent used to fail augmented-parent
  validation, and swapping two parents silently attached their children to the wrong
  parent.
- `rebase_to_breaks` takes each target piece from the source piece under its midpoint,
  not its start, so a spline cut a few ULP before a break no longer extrapolates the
  piece before it.
- Smoothing fits with every sample a knot now use the whole budget `s` when it
  asks for a very smooth curve, up to the straight line. Before, the search for the
  smoothing strength stopped at a fixed cap, and fits on thousands of samples came
  out rougher than `s` allows (on 3,000 samples at four times the noise level, with
  half of `s` unused).
- Monotone smoothing fits with many knots (for example every sample a knot) no
  longer stop early in the conic solver. Before, they returned a rougher fit that
  used only part of `s`.
- An output row at a sample, bolus or end time that is also a solver jump time
  (`jump_ts`) no longer holds the initial state when the solver reaches that time
  in a single step; the row now holds the solved state. A non-finite measurement
  row of a successful solve now raises instead of being replaced by the initial
  state.
- `diffeqsolve_with_callbacks` under `jax.vmap` with a `ContinuousCallback`: when
  another lane has a root event, a lane whose segment ends at a `jump_ts` no longer
  leaves the rows there `inf`, and the row at such a preset no longer holds the
  post-affect state.
- After a failed solve, an unreached output time just past the failure time no
  longer enters the loss or the prediction export with the initial state as its
  prediction.
- `validate_process` reports a volume change with missing sample arrays as a failed
  shape check instead of raising `TypeError`.
- The cumulative-direction check no longer fails a spline flow on the rate of a piece
  that only touches the time axis at an end, when the flow's `continuity_side`
  evaluates the other piece there.
- The `V_real` panel of forward plots at a bolus time. The solve saves the volume
  after any sample and before the bolus there, but the "from volume changes"
  reference counted the bolus as added, so `V_real` seemed to dip by the bolus volume
  and the panel's R² came out too low. R² now compares like with like. Both lines show
  the post-bolus volume at a bolus time, so a sample and a bolus at the same time no
  longer draw a one-point spike; an asterisk marks the saved pre-bolus value there.
- Configs that set the removed `train.devices` or `loo.devices_per_fold` now fail
  validation. Before, the keys were silently ignored and training used one worker
  process. Use `parallel.workers_per_run` instead. Saved run directories that record
  them still load.

## [0.4.0] - 2026-12-01

### Added

- `hybrax.format.smoothing.fit_smoothing` fits a degree 1, 2, or 3 smoothing spline
  with automatically chosen knots, optional monotonicity per segment, and fixed
  jumps in value and derivatives. The fit uses a total sum-of-squared-residuals
  budget `s`. Setting `s = 0` requests interpolation. A budget that cannot be met
  raises an error; for monotone fits, a budget below the isotonic-regression lower
  bound raises before any knot refinement. `pin_endpoints=True` reproduces the first
  and last samples exactly. The fitter runs without JAX.
  `hybrax.format.splines.fit_smoothing_spline` wraps it for `TimeSeries`.
  Both APIs accept `min_samples_for_adaptive_knots` to set the short-trace cutoff,
  defaulting to 30.
- `hybrax train --dry-run` runs the full training setup, prints the model tables and
  exits without training or writing to the output directory.
  `hxt.build_untrained_wrapper(config)` returns the same untrained wrapper in Python.
- `hxt.print_scale_values(wrapper)` / `format_scale_values` list every estimated
  scale (and offset) by species, flow and process variable. Training prints this
  table at startup.
- `print_trainable_structure` ends with the total number of trainable and frozen
  array elements.
- `parallel.xla_threads` (default 1) sets `PJRT_NPROC` for every computer process of
  `train` and `loo`, before `custom.py` is imported. XLA otherwise sizes its CPU
  thread pools from all CPUs of the machine. On a 128-CPU machine this made
  single-worker training 1.04 to 1.8 times faster and LOO 1.3 to 1.6 times faster,
  and it also helped on 8 and 16 CPUs. Results are unchanged. `null` keeps the JAX
  default, and an exported `PJRT_NPROC` wins.

### Changed

- **Breaking:** a new top-level `parallel` section holds the execution settings:
  `parallel.runs` replaces `loo.parallel_folds`, and `parallel.workers_per_run`
  replaces `train.workers` and `loo.workers_per_fold`. Configs with the old keys
  fail validation. Saved run directories that record them still load, but LOO runs
  whose config set them cannot be resumed. `compute_parallel_folds` takes `runs`
  and `workers_per_run` instead of `parallel_folds` and `workers_per_fold`, and
  `LOOResult` and the completion record in a LOO run's `config.json` use the same
  new names.
- Continuous cumulative flows stored as splines pass the direction check if their
  rate has the wrong sign by at most 1e-9 of their largest rate. Before, any
  wrong-sign rate failed, which rejected monotone fits whose flat stretches leave
  roundoff-level negative rates. Sample-only flows keep the exact check.
- The continuous-flow preflight now scales what it integrates: flow rates by
  the volume scaler, process-variable values by the controlled process-variable
  scaler. Before, it integrated raw values and ignored the reaction module's
  scales. Flow integrals are still checked in raw units.
- The continuous-flow preflight accepts an absolute miss up to
  `train.flow_integral_volume_fraction` (default `1e-5`) times the process volume
  scale: the initial volume plus the peak net controlled-flow change. Before, the
  allowance was only 1% of the feed's increment, so a nearly zero feed failed on
  solver noise and stopped training.
- **Breaking:** `TrainHarnessConfig` takes keyword arguments only.
- **Breaking:** `EstimatedScales` takes keyword arguments only. Every field except
  `SCALE_V_in_cumulative` is optional: Hybrax fills an omitted axis with an empty
  array when the dataset has no entries on it, and raises an error that names the
  field when it does.
- **Breaking:** building a `HybridOdeWrapper` now requires `SCALE_V_in_cumulative` to
  be a scalar, as saved runs already did. A one-element array was accepted before.
- A batch that holds one process is now solved without `jax.vmap`. Training
  workers (`train.workers > 1`) solve every process this way. This cut compile
  time by about 28% on the OptFed and HEK293 gallery examples, and solve time by
  about 8% on OptFed with `Kvaerno5`. Explicit solvers such as `Tsit5` ran as fast
  as before.
- `hybrax forward` loads, hashes and builds the data store of a prepared input once
  per run instead of once per model. A 12-model LOO ensemble forward took 62 s
  instead of 280 s. `forward_from_collection` and `reconstruct_training` take an
  optional `PreparedInputCache` to share this work between calls.
- `hybrax forward` imports each distinct `custom.py` once per run instead of once
  per model, so the evaluation compiles once instead of for every model (12-model
  LOO ensemble: 35 s instead of 60 s). Module-level state in `custom.py` is now
  shared between ensemble models whose `custom.py` files have the same content.
- Loading a model (`hybrax forward`, `model_load`, `model_reload`) uses the
  `custom.py` bundled in the run directory instead of the original path recorded in
  its config, and fails if that copy differs from the hash recorded at training
  time. Before, `hybrax forward` preferred the original file, which may have been
  edited since. LOO folds now record this hash too; folds trained before this
  change load unverified.
- Building the training data store, at the start of `prepare`, `train`, `loo` and
  `forward`, is about three times faster (195 processes: 3.7 s instead of 10.6 s).
- Loading a prepared file is about 2.7 s faster the first time in each Python
  process (195 processes: 1.8 s instead of 4.5 s).
- Training runs and LOO folds record `inputs.prepared_input.raw_hash`, a hash of
  the prepared file's bytes. Loading a model checks it before the slower content
  hash, and files with equal bytes, such as a run's bundled `prepared.json.gz` and
  the `prepared.json` it came from, are loaded and hashed once. Together with the
  faster loading above, a 12-model LOO ensemble forward took 26.6 s instead of
  34.7 s (27.8 s for runs trained before this change). `train` stops with an error
  if the prepared file changes while the run starts.
- **Breaking:** loading a `custom.py` raises `ValueError` if one of its `import`
  statements loads a file from its own folder (a helper module, or a package
  installed in editable mode from there). Only `custom.py` is saved with a model,
  so such code did not travel with runs and checkpoints.

### Removed

- **Breaking:** `loo.cpus_per_fold` and the CPU pinning of LOO folds.
  `parallel.xla_threads` gives a similar or larger speedup without reserving CPUs.
- **Breaking:** `hybrax.format.splines.fit_monotone_timeseries_spline` and the
  `hybrax.format.monotone_spline` module. Use `fit_smoothing_spline` with
  `monotone="increasing"` or `"decreasing"` and `pin_endpoints=True` on a
  right-continuous series; an RMS budget `rms_tol` corresponds to
  `s = n * rms_tol**2` for `n` samples.
- **Breaking:** `FeedMediumComponent.is_controlled`. It had no effect on model
  behavior: a feed's composition is always an input, and the format already describes
  a time-varying one as a `TimeSeries` concentration. Loading ignores the key in
  existing files. Content hashes of collections whose feed media list components
  change. A run or checkpoint with such data, recorded before this change, still loads
  only if its record holds a raw file hash that matches its unchanged prepared file;
  otherwise it fails to load. `init_from` always recomputes the content hash, so it
  rejects such checkpoints even with their original prepared file. Retrain these runs.

### Fixed

- Training reports missing loss for batches where every ODE solve fails before any
  target observation after initialization. It aborts if this lasts an entire epoch.

- An `estimate_all_scales` hook that wrote into the control metadata of
  `runtime_data` no longer changes the full training store, and with it later
  LOO folds or ensemble models.
- In `loo`, a hook that edits its `config` in place (for example a dict under
  `custom`) no longer changes the config of later folds: each fold now gets a
  deep copy. A `custom` object that cannot be deep-copied now raises in `loo`.
- `loo` without `per_fold_holdout_sets` now accepts process names with spaces or
  other punctuation, such as `Run 1`. Each fold directory replaces characters other
  than letters, digits and `+-_.` with `_` (`folds/Run_1/`). Names that were already
  valid keep their directory.
- `prepare` (after `process_rename_map`) and `loo` now reject process names that
  cannot be a file name: empty, `.`, `..`, or containing `/`, `\` or a NUL
  character. Before, these failed only later, when writing plots or LOO fold
  metadata, or lost their LOO results.
- LOO metrics over several output directories now match each fold by its held-out
  parent process instead of its directory name. Before, `equal_comparison` dropped
  folds whose directory name differed from the held-out process, such as
  `folds/Run_1/` for `Run 1`.
- LOO loss and metrics readers keep process names such as `NA` or `#NA` as text
  instead of reading them as missing values. A process named like a summary row,
  such as `train (mean)`, keeps its own loss.

## [0.3.0] - 2026-11-15

### Added

- `train.workers` spreads the per-process solves of each training update over
  worker processes; the default of 1 keeps training in one process. More workers
  give faster updates for more memory and a few seconds of start-up. On the
  12-process OptFed example with `Kvaerno5`, 50 updates took 87 s with one worker,
  67 s with two and 59 s with four, at a peak of 1.0, 1.6 and 2.8 GiB. Workers are
  CPU-only. Results differ slightly from `workers: 1`: by rounding per update with
  explicit solvers, within the solver tolerances with implicit ones. Training
  amplifies this (about 1e-5 relative in loss after 2000 HEK293 updates).
- `loo.workers_per_fold` sets the worker count of each fold's training.

### Changed

- The ODE right-hand side is traced once per solve instead of once per place the
  solver calls it. This cut the first-update compile time by 16% on the OptFed
  gallery example and by 40% on the HEK293 LSTM example. Results were
  bit-identical in our tests with explicit solvers. With implicit solvers, they
  change within the solver tolerance and updates can be about 1% slower: on
  OptFed (Kvaerno5, rtol 1e-4) the first loss moved by 4e-5 relative, and a run
  breaks even after about 700 updates.
- **Breaking:** jax is now supported up to 0.12 (`jax>=0.9,<0.13`). jax 0.12 wheels
  need a CPU with AVX2 and FMA; on older CPUs install an earlier jax.
- **Breaking:** LOO folds now train in one process each unless `loo.workers_per_fold`
  says otherwise. Before, a fold used `n_cpu // parallel_folds` CPU devices by
  default, so LOO runs with few parallel folds can be slower than before unless
  `workers_per_fold` is raised. Each extra worker costs memory in every concurrent fold.
- cloudpickle is a new dependency. It sends the prepared model to the workers.
- **Breaking:** training rejects complex-valued trainable parameters with an error
  naming them. Before, they trained without complaint.

### Removed

- **Breaking:** `train.devices`, `loo.devices_per_fold`, the `HYBRAX_TRAIN_DEVICES`
  and `HYBRAX_GSPMD` environment variables, and the `"max"` device count. Training
  no longer shards the batch over several JAX CPU devices. Use `train.workers` and
  `loo.workers_per_fold` instead. Saved run directories that record `devices` still
  load.
- **Breaking:** `hybrax.train.compute_parallel_split` is replaced by
  `compute_parallel_folds`, which returns only the number of concurrent folds.

### Fixed

- Training with an implicit solver such as `Kvaerno5` on more than one core no
  longer fails. This also fixes `hybrax loo` runs that failed with such models
  because folds used several CPU devices by default.

## [0.2.0] - 2026-11-12

### Added

- `metrics.csv` and `metrics.jsonl` now break the holdout loss down by target
  (`holdout_per_target_loss`) and by holdout process (`holdout_per_process_loss`,
  `holdout_process_names`) at every checkpoint boundary, mirroring the training
  columns.
- `hybrax plot RUN_DIR` draws `loss_curve.png` and `grad_norm_curve.png` from a
  run's `metrics.csv`, also while training is still running. `--kind loss` or
  `--kind grad-norm` draws only one of them.
- `BioProcessMetadata.extra` is a free-form dict for recording anything about a
  process, such as induction time or operator. It is saved with the process and has
  no effect on solving or training.
- `loo.cpus_per_fold` gives each parallel LOO worker its own set of CPUs, preferring
  distinct physical cores, so concurrent folds stop competing for the same cores.
  It is off by default. On a 12-fold, 192-process benchmark with 12 parallel folds,
  `cpus_per_fold: 2` cut the run from 166 to 140 s. Results are unchanged.

### Changed

- pandas and sympy are no longer capped at the next minor version, so Hybrax installs
  alongside newer releases of both.
- jax now needs at least 0.9, the oldest version Hybrax is tested with. The upper
  bound (`<0.10.1`) stays.
- jaxlib is no longer a direct dependency; jax installs the matching jaxlib itself.
- Training updates spend far less time outside the compiled step: the batch is
  gathered inside the jitted step, step outputs are fetched in one transfer, and
  `metrics.csv` rows are written to an open file instead of through pandas. On a
  165-process benchmark this cut the host overhead per update from about 40 ms to
  under 1 ms (1.44x faster updates). Results are unchanged.
- `loss_curve.png` and `grad_norm_curve.png` are drawn once, when training
  finishes, instead of being redrawn at checkpoint boundaries. Training waited
  for every redraw, which took up to 15 s with many loss terms and about a fifth
  of a long run's time.
- The ODE right-hand side and save points interpolate the controls once per call
  instead of once per flow, rate and process-variable group, and each sample's
  controls are selected before its solve. On a 165-process benchmark this made
  updates 1.26x faster. Results are equal up to floating-point rounding: they
  were bit-identical in our tests except when spline and linearly interpolated
  controls are mixed and several processes are solved together. There, rounding
  differences grew to about 1e-5 relative in the training loss after 20 updates
  and about 1e-4 relative in the final holdout loss.
- The continuous-flow preflight now integrates all of a process's controls in one
  solve (flow rates, and process-variable values as the training equations use
  them), then checks each flow's integral separately. A feed-only solve could take
  much larger steps than training ever does and reject feeds that training
  integrates accurately.
- The default `train.flow_integral_relative_tolerance` is now `1e-2` (1%), up from
  `1e-3`. Training also adapts its steps to the state dynamics, so it usually takes
  shorter steps and integrates the flows more accurately than the preflight does.
- Checkpoint boundaries are cheaper. `train` and `loo` compress prepared data once
  and every checkpoint copies that file, and holdout evaluation and prediction
  exports no longer compile small kernels for each new batch size. On a 165-process
  benchmark with 47.8 MB of prepared data, each checkpoint write took 0.02 s instead
  of 2.9 s, the first holdout evaluation compiled 2 kernels instead of 29, and a
  4-epoch run took 8.6% less time. Results are unchanged, except that with a
  non-zero `AffineScaler` offset exported states can differ by floating-point
  rounding (about 2e-13 relative in our test).
- **Breaking:** a `loo` run directory now always holds `prepared.json.gz`. Before,
  it held a plain `prepared.json` when the input was plain JSON, which is what
  `hybrax prepare` writes. Only code that opens `prepared.json` in a LOO run
  directory directly breaks; Hybrax itself reads either name, and existing LOO
  run directories keep their plain file and still resume.
- LOO setup is faster: the runtime producer computes control spline derivatives with
  NumPy and checks flow spline signs in batches, instead of compiling small JAX
  kernels for each control grid. On a 192-process benchmark the producer took 52 s
  instead of 169 s (837 compiles instead of 2412), and a 12-fold LOO run took 166 s
  instead of 298 s. Runtime artifacts and fold results are byte-identical.

### Removed

- **Breaking:** the `rebuild_count` column of `metrics.csv` and `metrics.jsonl`,
  and the `train_step_rebuild_count` and `train_step_input_signature` fields of
  `TrainHarnessResult`. The train step's input shapes are fixed, so it was never
  rebuilt and these were always 0 or constant.

## [0.1.0] - 2026-10-29

First release on PyPI.

[Unreleased]: https://github.com/hybrax/hybrax/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/hybrax/hybrax/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/hybrax/hybrax/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/hybrax/hybrax/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/hybrax/hybrax/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/hybrax/hybrax/releases/tag/v0.1.0
