"""Typed, validated run configuration for ``prepare``/``train``/``loo``/``forward``.

``RunConfig`` (via :func:`load_run_config` and its per-command wrappers) is
the config for ``prepare``/``train``/``loo``; ``ForwardRunConfig`` (via
:func:`load_forward_config`) is the separate, simpler config for ``forward``.
Every section is its own pydantic model — see each class's own docstring for
its fields.
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    field_validator,
    model_validator,
)

from hybrax.format.json_io import load_json
from hybrax.train.utils import load_custom_module

from .constants import (
    DEFAULT_FLOW_INTEGRAL_RELATIVE_TOLERANCE,
    DEFAULT_FLOW_INTEGRAL_VOLUME_FRACTION,
)

_FROZEN = ConfigDict(extra="forbid", frozen=True)
_ALLOWED_TOP_LEVEL = {
    "data",
    "custom_py",
    "train",
    "solver",
    "checkpoint",
    "output",
    "logging",
    "prepare",
    "custom",
    "loo",
    "parallel",
}
_TRAIN_SECTIONS = {
    "data",
    "train",
    "solver",
    "checkpoint",
    "output",
    "logging",
    "custom_py",
    "custom",
    "parallel",
}
_COMMAND_SECTIONS = {
    "prepare": {"prepare", "custom_py", "custom", "output"},
    "train": _TRAIN_SECTIONS,
    # loo reuses every train section (each fold is a train run) plus its own
    # `loo` block (holdout sets).
    "loo": _TRAIN_SECTIONS | {"loo"},
}
_Command = Literal["prepare", "train", "loo"]
InitialValueSource = Literal["measured", "spline", "augmented"]
AugmentationPoints = Literal["spline", "measurements"]
PredictionScope = Literal["none", "parents", "all"]
# Key in `prepare.augmentation.children` for every parent it does not name.
ALL_OTHER_PARENTS = "*"


class ConfigBase(BaseModel):
    """Shared pydantic base for every config section.

    ``model_config`` forbids unknown keys (``extra="forbid"``), so a typo like
    ``"epocs": 300`` is a hard validation error rather than being silently
    dropped — the single most useful piece of the config system's strictness.
    It also freezes every instance (``frozen=True``): a config object handed
    to a hook is never mutated out from under the caller, and changing a
    field means ``model_copy(update=...)``. Carries no fields of its own.
    """

    model_config = _FROZEN


class DataConfig(ConfigBase):
    """Where a training/loo run reads its prepared dataset from.

    ``prepared`` (required) points at the prepared-data artifact — either the
    directory ``hybrax prepare`` wrote, or a ``prepared.json``/
    ``prepared.json.gz`` file directly (see :func:`resolve_prepared_path`);
    resolved relative to the config file's directory like every other path
    here. `processes` (optional) selects the training processes for `train`
    and the eligible process pool for `loo`. If omitted, `loo` uses every
    process in the prepared dataset, and `train` uses every process outside
    the `train.holdout_processes` augmentation groups. When holdouts are set
    and `processes` is omitted, the CLI records the resolved training-process
    list in `config.json`. Whenever `train.holdout_processes` is set, the
    final evaluation after `train` also covers the holdout processes.
    `forward` selects what to evaluate with its own `data.processes`; there,
    the model's recorded `processes` only identifies its training processes.
    `targets` (optional) restricts the training targets to this explicit list
    of measured-quantity names, overriding automatic derivation from
    `target_source`. `target_source` decides *which* measurements the loss is
    computed against: `"reactor_components"` (medium components only),
    `"process_variables"` (process variables only), `"combined"` (both), or
    `"auto"` (default; decide from what the dataset actually has). Set it
    explicitly once you have modeled process variables: `"auto"` is a
    convenience, not a decision you want made implicitly on a dataset you
    care about.
    """

    prepared: Path
    processes: tuple[str, ...] | None = None
    targets: tuple[str, ...] | None = None
    target_source: Literal[
        "process_variables",
        "reactor_components",
        "combined",
        "auto",
    ] = "auto"


class TrainConfig(ConfigBase):
    """Optimizer and batching settings for one training run.

    ``epochs`` (default 5) is how many passes over the selected process set
    to run; ``--epochs`` on the CLI overrides this, since it is the one knob
    meant to change constantly while iterating. ``seed`` (default 0) is the
    random seed, handed to the ``build_reaction_module``/
    ``build_loss_module`` hooks for parameter initialization and to the
    batch-shuffling RNG. A list of unique seeds ``>= 0`` (e.g. ``[0, 1, 2]``)
    makes the run a
    seed sweep: ``train`` and ``loo`` run the same config once per seed, each
    into ``<output.dir>/seed_<s>/`` (see :func:`run_seeds`). The list type
    decides, so a one-element list is a sweep too. ``optimizer`` selects the
    optax base transform (``"adam"`` or ``"sgd"``); ``learning_rate`` is its
    base rate (a custom ``build_learning_rate`` hook can turn it into a schedule
    instead of a constant). ``grad_clip_norm`` (default 1000, effectively off) clips the
    raw, pre-optimizer gradient by global norm before every update — check
    ``grad_norm_curve.png``, which plots the pre-clip norm, to pick a real
    value once scales are right. ``batch_size`` (default ``None``) is how
    many processes contribute to one optimizer update; ``None`` means full-batch.
    ``microbatch_size`` optionally limits how many process solves execute
    together, while preserving that batch mean and one optimizer update. It
    requires ``parallel.workers_per_run=1``. A width at least as
    large as the batch uses unsplit execution. ``shuffle``
    (default ``True``) reshuffles the process order every epoch.
    ``allow_stateful_models``
    (default ``False``) is the required opt-in
    for reaction modules with a nonzero latent state: training raises before
    it starts without it, because a latent state changes what the model
    *is*, not just its size.

    ``holdout_processes`` is for ordinary train runs. These processes use the
    training loss module at checkpoint boundaries. Default training excludes
    their parent groups; explicit overlapping training selections raise.
    LOO defines holdouts through folds and rejects this setting.

    ``flow_integral_relative_tolerance`` (default ``1e-2``) sets the relative
    allowance for each prescribed continuous-flow integral. The absolute
    allowance is at least ``flow_integral_volume_fraction`` (default ``1e-5``)
    times the process volume scale. Both are independent of solver tolerances.
    """

    epochs: int = Field(5, gt=0)
    seed: int | tuple[NonNegativeInt, ...] = 0
    optimizer: Literal["adam", "sgd"] = "adam"
    learning_rate: float = Field(1e-3, gt=0)
    grad_clip_norm: float = Field(1000.0, ge=0)
    batch_size: int | None = Field(None, gt=0)
    microbatch_size: int | None = Field(None, gt=0)
    shuffle: bool = True
    allow_stateful_models: bool = False
    flow_integral_relative_tolerance: float = Field(
        DEFAULT_FLOW_INTEGRAL_RELATIVE_TOLERANCE, gt=0, allow_inf_nan=False
    )
    flow_integral_volume_fraction: float = Field(
        DEFAULT_FLOW_INTEGRAL_VOLUME_FRACTION, gt=0, allow_inf_nan=False
    )
    # Ordinary train only; LOO defines holdouts through its folds.
    holdout_processes: tuple[str, ...] | None = Field(None, min_length=1)

    @field_validator("seed")
    @classmethod
    def _valid_seed_list(cls, value: int | tuple[int, ...]):
        if isinstance(value, tuple) and (not value or len(set(value)) != len(value)):
            raise ValueError("a train.seed list must be non-empty and unique")
        return value

    @field_validator("holdout_processes")
    @classmethod
    def _unique_holdouts(cls, value: tuple[str, ...] | None):
        if value is not None and len(set(value)) != len(value):
            raise ValueError("train.holdout_processes must be unique")
        return value


class SolverConfig(ConfigBase):
    """diffrax ODE solver settings for every forward and backward solve.

    The ``build_solver(config)`` hook selects the Diffrax solver; the default
    is Tsit5. The choice also applies to checkpoint evaluation and prediction.

    ``max_steps`` (default 2048) is the step budget for the whole solve — the
    first knob to raise when solves start bailing out (a bail is not fatal;
    points after it are just masked out of the loss, but a run where most
    samples bail is fitting almost nothing). ``rtol``/``atol`` (defaults
    ``1e-5``/``1e-7``) are diffrax's adaptive-step relative/absolute
    tolerances. ``jump_ts`` (default ``True``) tells the step-size
    controller about the process's own known vector-field discontinuity
    times, so it steps onto them instead of discovering them by trial and
    error. These are the controls' ``jump_times`` and ``kink_times`` plus the
    ``BioProcess.other_discrete_events`` times; see
    :func:`hybrax.format.mechanistic.solver_stops`. A control stored as raw
    samples adds only its declared times, not its samples, although its linear
    interpolation can change the rate at every sample: fit it, or declare its
    critical times (``kink_times`` of a cumulative flow or
    ``jump_times``/``kink_times`` of a process variable). Turning ``jump_ts``
    off makes the controller
    behave like a plain ``PIDController(rtol, atol)``. This is independent of
    bolus/sample state jumps, which are always applied through a separate
    event mechanism regardless of this flag.
    """

    max_steps: int = Field(2048, gt=0)
    rtol: float = Field(1e-5, gt=0)
    atol: float = Field(1e-7, gt=0)
    jump_ts: bool = True


class CheckpointConfig(ConfigBase):
    """Checkpoint cadence for ``train`` and ``loo``.

    ``every`` (optional, in epochs) is how often a checkpoint is written.
    ``None`` (default) selects an automatic
    cadence: at least every 5 epochs, at most 20 checkpoints over the whole
    run. ``0`` disables periodic checkpointing, but the final checkpoint at
    the end of training is always written regardless. Must be finite.

    ``bundle_prepared`` (default ``True``) includes prepared data so every
    checkpoint is self-contained; disable it to reduce repeated disk use.
    The run directory always gets one copy of the prepared data.

    ``keep_best=None`` keeps all checkpoints. Zero writes only the final
    checkpoint and requires ``select_by`` to be omitted. Positive N keeps best
    N plus the final checkpoint, ranked by ``select_by``: holdout loss,
    last-batch training loss, or epoch mean training loss. Epoch mean requires
    boundaries at epoch ends. Lower wins; ties keep older checkpoints;
    nonfinite scores cannot enter best N. With retention, every boundary is
    still evaluated and logged, but only boundaries entering the best N and
    the final step are written, so `latest` is the newest written checkpoint.
    ``retention.json`` lists best checkpoints. Retention requires a fresh
    checkpoint directory.

    Every checkpoint boundary evaluates the configured holdouts. Each
    written checkpoint also exports predictions for the selected holdout
    processes and, with `bundle_prepared` and an available prepared-data
    file, bundles that data. On a fast run this can dominate the wall
    clock, so set `every` coarse enough that it is not the bottleneck.
    """

    every: float | None = Field(None, ge=0)
    bundle_prepared: bool = True
    keep_best: int | None = Field(None, ge=0)
    select_by: Literal["holdout_loss", "train_loss", "epoch_mean_loss"] | None = None

    @model_validator(mode="after")
    def _validate_retention(self):
        """Allow three retention policies and their matching metric settings.

        ``keep_best=None`` keeps all checkpoints; omit ``select_by``.
        ``keep_best=0`` writes only the final checkpoint; omit ``select_by``.
        ``keep_best>0`` keeps best N plus the final checkpoint; require ``select_by``.
        """
        if self.keep_best is None and self.select_by is not None:
            raise ValueError("checkpoint.select_by requires checkpoint.keep_best")
        if self.keep_best is not None and self.keep_best > 0 and self.select_by is None:
            raise ValueError("checkpoint.keep_best > 0 requires select_by")
        if self.keep_best == 0 and self.select_by is not None:
            raise ValueError("checkpoint.keep_best=0 needs no select_by; omit it")
        return self

    @field_validator("every")
    @classmethod
    def _validate_every(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("checkpoint.every must be finite")
        return value


class OutputConfig(ConfigBase):
    """Where a ``train``/``loo`` run writes its output, and what it exports.

    ``dir`` (default ``"output"``) is the run directory everything lands in
    — config, logs, checkpoints, ``losses.csv``, and (if requested)
    predictions — resolved relative to the config file's directory unless
    overridden by ``--output-dir``. ``predictions`` (default ``"none"``)
    controls whether a dense ``predictions.csv`` is exported: ``"none"``
    writes nothing, ``"parents"`` writes every evaluated non-augmented
    process, and ``"all"`` also includes synthetic augmentation children.
    """

    dir: Path = Path("output")
    predictions: PredictionScope = "none"


class LoggingConfig(ConfigBase):
    """Console output formatting for ``train`` and ``loo``.

    ``decimals`` (default 4) is the number of decimal places used when
    formatting loss values in console output. It does not affect
    `metrics.csv`, whose loss and gradient-norm values use 10 significant
    digits.
    """

    decimals: int = Field(4, ge=0)


class WindowFractionRange(ConfigBase):
    """A range of augmentation window fractions, drawn uniformly per child.

    Used in ``ChildGroup.window_fraction``: each child gets its own fraction
    ``f ~ Uniform[min, max]``, with ``0 < min <= max <= 1``.
    """

    min: float = Field(gt=0.0, le=1.0, strict=True)
    max: float = Field(gt=0.0, le=1.0, strict=True)

    @model_validator(mode="after")
    def _validate_order(self) -> WindowFractionRange:
        if self.min > self.max:
            raise ValueError(
                f"window_fraction min ({self.min}) must not exceed max ({self.max})"
            )
        return self


WindowFraction = Annotated[float, Field(gt=0.0, le=1.0, strict=True)]
WindowFractionSpec = WindowFraction | WindowFractionRange


def min_window_fraction(spec: WindowFractionSpec) -> float:
    """Return the smallest fraction a ``window_fraction`` can produce."""
    return spec.min if isinstance(spec, WindowFractionRange) else spec


class ChildGroup(ConfigBase):
    """``n`` augmented children of one parent that share a window length.

    ``window_fraction`` (default ``1.0``, the whole run) is the part of the
    parent's run each child covers, as a fraction of its duration: a float in
    ``(0, 1]``, or a ``{min, max}`` range that each child draws its own
    fraction from. See :class:`AugmentationConfig` for how windows are placed.
    """

    n: int = Field(gt=0)
    window_fraction: WindowFractionSpec = 1.0


ChildGroups = tuple[ChildGroup, ...]


class AugmentationConfig(ConfigBase):
    """Synthetic sibling-process generation for ``prepare.augmentation``.

    ``children`` says which synthetic children to generate from each real
    (parent) process, as a list of :class:`ChildGroup`. A plain list applies
    to every parent. A dict gives parents their own lists by name, and its
    ``"*"`` entry applies to every parent it does not name::

        {"*": [{"n": 10, "window_fraction": 0.2}, {"n": 5}],
         "short_run": [{"n": 15}]}

    A named parent uses only its own list. An empty list, or a missing
    ``"*"``, leaves the parents concerned without children. Names are those
    after ``prepare.process_rename_map`` and ``transform_process_collection``;
    one that matches no parent is an error. Children are numbered through
    their parent's groups in order. ``seed`` seeds the augmentation RNG
    independently of ``train.seed``.

    ``points`` (default ``"spline"``) chooses where a child's state values
    come from. ``"spline"`` resamples the parent's fitted splines onto
    ``n_time_points`` (>= 2, required) new, randomly jittered points.
    ``min_spacing_fraction`` (default 0.1, in ``(0, 1]``) sets a floor on
    the spacing between consecutive points in that grid, as a fraction of the
    uniform spacing; the remaining duration is distributed as random jitter
    between the interior points, and ``1.0`` forces exactly uniform spacing.
    ``"measurements"`` keeps the parent's real measurement times instead and
    must leave ``n_time_points`` unset.

    A group's ``window_fraction`` below ``1.0`` makes its children cover only
    a window of their parent's run. Such a child is cut from the parent with
    :func:`hybrax.format.crop_process`, so it keeps absolute time and starts
    from the parent's state at the window start. With
    ``points="spline"``, the window start is drawn uniformly so that the
    window lies inside the parent's time axis. With
    ``points="measurements"``, it is drawn uniformly from the parent's
    measurement times at which every state in ``noise_std`` is measured, up
    to the first one whose window reaches the last measurement. The window
    then keeps the parent's measurement times inside it, or reaches to the
    next one if it would otherwise contain no measurement after its start.
    A parent with window children, or with ``points="measurements"``, needs a
    fitted spline for every modeled state.

    `noise_std` (required, non-empty) maps each modeled state name to the
    standard deviation of the Gaussian noise added to its trajectory. Every
    name must be a modeled (not controlled) state with a fitted spline. Only
    named states receive noise; other modeled states with fitted splines are
    resampled (or, with ``points="measurements"``, cut to the window) without
    noise, and all remaining states are copied unchanged.
    ``initial_value_source`` (default ``"measured"``) decides how each
    noised state's value at the child's start is set: `"measured"` pins it
    to the parent's actual measurement there (raising if there is none),
    `"spline"` pins it to the parent's fitted spline value there, and
    `"augmented"` leaves it noised like every other point; it can be one
    value applied to every state in `noise_std`, or a per-state dict whose
    keys must exactly match `noise_std`'s. ``"measured"`` cannot be combined
    with ``points="spline"`` and any ``window_fraction`` that can be below 1:
    a randomly drawn window start has no measurement.
    """

    seed: int = 0
    children: ChildGroups | dict[str, ChildGroups] = Field(min_length=1)
    points: AugmentationPoints = "spline"
    n_time_points: int | None = Field(None, ge=2)
    min_spacing_fraction: float = Field(0.1, gt=0.0, le=1.0, strict=True)
    noise_std: dict[str, float] = Field(min_length=1)
    initial_value_source: InitialValueSource | dict[str, InitialValueSource] = (
        "measured"
    )

    @field_validator("noise_std")
    @classmethod
    def _validate_noise_std(cls, value: dict[str, float]) -> dict[str, float]:
        invalid = [
            name
            for name, noise_std in value.items()
            if not math.isfinite(noise_std) or noise_std < 0.0
        ]
        if invalid:
            raise ValueError(
                "noise_std values must be finite and nonnegative: " + ", ".join(invalid)
            )
        return value

    @model_validator(mode="after")
    def _validate_initial_value_source(self) -> AugmentationConfig:
        if not isinstance(self.initial_value_source, dict):
            return self
        configured = set(self.noise_std)
        specified = set(self.initial_value_source)
        if configured != specified:
            raise ValueError(
                "initial_value_source keys must match noise_std; "
                f"missing={sorted(configured - specified)}, "
                f"unexpected={sorted(specified - configured)}"
            )
        return self

    @model_validator(mode="after")
    def _validate_windows(self) -> AugmentationConfig:
        if self.points == "spline" and self.n_time_points is None:
            raise ValueError("points='spline' requires n_time_points")
        if self.points == "measurements" and self.n_time_points is not None:
            raise ValueError(
                "points='measurements' keeps the parent's measurement times; "
                "leave n_time_points unset"
            )
        sources = (
            self.initial_value_source.values()
            if isinstance(self.initial_value_source, dict)
            else (self.initial_value_source,)
        )
        group_lists = (
            self.children.values()
            if isinstance(self.children, dict)
            else (self.children,)
        )
        can_draw_below_one = any(
            min_window_fraction(group.window_fraction) < 1.0
            for groups in group_lists
            for group in groups
        )
        if self.points == "spline" and can_draw_below_one and "measured" in sources:
            raise ValueError(
                "initial_value_source='measured' needs a measurement at the "
                "child's start, which a spline window starting at a random time "
                "does not have; use 'spline' or 'augmented', or "
                "points='measurements'"
            )
        return self

    def child_window_fractions(self, parent_name: str) -> list[WindowFractionSpec]:
        """Return the ``window_fraction`` of each child of ``parent_name``."""
        groups = self.children
        if isinstance(groups, dict):
            groups = groups.get(parent_name, groups.get(ALL_OTHER_PARENTS, ()))
        return [group.window_fraction for group in groups for _ in range(group.n)]

    def windows_active(self, parent_name: str) -> bool:
        """Whether any child of ``parent_name`` can differ from a full-run
        spline resample.

        True for ``points="measurements"`` or any ``window_fraction`` other
        than the fixed default ``1.0``.
        """
        return self.points == "measurements" or any(
            spec != 1.0 for spec in self.child_window_fractions(parent_name)
        )


class PrepareConfig(ConfigBase):
    """Dataset-preparation settings: the ``prepare`` command's own config section.

    ``raw_input`` (required) is a ``BioProcessCollection``, as a file or
    directory. ``augmentation`` (optional) generates synthetic sibling
    processes; see :class:`AugmentationConfig`. ``strict_format_validation``
    (default ``False``) decides whether ``hybrax.format`` validation
    failures stop the run or are reported and tolerated — set it ``True``
    for a dataset you intend to publish. ``required_control_names``
    (default empty) fails prepare early if a named control is missing: a
    flat tuple applies the same requirement to every process, a dict maps
    process name to its own required list. ``require_consistent_controls``
    (default ``True``) additionally requires every process to classify its
    controls into the same inflow/outflow/process-variable layout; disable
    it to allow processes with heterogeneous control layouts in the same
    prepare run. ``process_rename_map`` (default empty) renames processes
    by key; prepare applies it before the ``transform_process_collection``
    hook, whether that hook is the default or defined in ``custom.py``.
    ``diagnostics`` (default ``True``) emits per-process control
    diagnostic plots (raw data vs. the stored control spline) into
    ``<output-dir>/prepare_diagnostics/`` at the end of prepare.
    """

    raw_input: Path
    augmentation: AugmentationConfig | None = None
    strict_format_validation: bool = False
    required_control_names: tuple[str, ...] | dict[str, tuple[str, ...]] = ()
    require_consistent_controls: bool = True
    process_rename_map: dict[str, str] = Field(default_factory=dict)
    diagnostics: bool = True


class HoldoutSet(ConfigBase):
    """One LOO fold.

    ``test`` is the held-out process set; ``train`` (optional) pins the exact
    processes to train on. ``train=None`` means "every process not in ``test``"
    (augmentation-corrected: holding out any member of an augmentation group
    excludes the whole group — parent + all children — from train; see
    :func:`hybrax.train.loo.resolve_folds`). ``name`` (optional) labels the fold's
    output directory and summary row; without it the directory is derived from
    the test process names.
    """

    name: str | None = None
    test: tuple[str, ...] = Field(min_length=1)
    train: tuple[str, ...] | None = None


class LooConfig(ConfigBase):
    """Leave-one/some-process-out cross-validation settings.

    ``per_fold_holdout_sets=None`` runs classic leave-one-out: one fold per
    parent process group. Each fold trains in its own subprocess; the
    ``parallel`` section sets how many folds train at once.
    """

    per_fold_holdout_sets: tuple[HoldoutSet, ...] | None = None


class ParallelConfig(ConfigBase):
    """How a ``train`` or ``loo`` command spreads its work over computer processes.

    ``runs`` (default 1) is how many training runs execute at once, each in its
    own subprocess: every LOO fold is one run, and so is every seed of a seed
    sweep (times its folds for a LOO sweep); a plain ``train`` run ignores it.
    It is capped at the number of runs and reduced until ``runs * workers_per_run``
    fits the CPU count. Set it from what your RAM holds: there is no
    automatic RAM sizing.

    ``workers_per_run`` (default 1) counts worker processes computing the
    gradients of one update. One worker solves the whole batch in the training
    process itself. More workers trade memory for speed: each holds its own
    compiled solve. They are CPU-only and capped at the batch size.

    ``xla_threads`` (default 1) sets ``PJRT_NPROC`` for every computer process
    of the command. XLA otherwise sizes its CPU thread pools from all CPUs of
    the machine, and hundreds of threads per process slow training down.
    ``None`` keeps the JAX default. A ``PJRT_NPROC`` already set in the
    environment wins. XLA still starts a code-generation pool of up to 32
    threads, so this is not a hard thread limit.
    """

    runs: int = Field(1, gt=0)
    workers_per_run: int = Field(1, gt=0)
    xla_threads: int | None = Field(1, gt=0)

    @field_validator("runs", "workers_per_run", "xla_threads", mode="before")
    @classmethod
    def _reject_bool(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("parallel counts must be integers, not bool")
        return value


class RunConfig(ConfigBase):
    """Top-level config object: assembles every ``prepare``/``train``/``loo``
    section (``data``, ``custom_py``, ``train``, ``solver``, ``checkpoint``,
    ``output``, ``logging``, ``prepare``, ``custom``, ``loo``, ``parallel``) — see
    each section's own docstring for its fields. A given command only reads and
    validates the sections it actually uses.
    """

    data: DataConfig | None = None
    custom_py: Path | None = None
    train: TrainConfig = Field(default_factory=TrainConfig)
    solver: SolverConfig = Field(default_factory=SolverConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    prepare: PrepareConfig | None = None
    custom: Any | None = None
    loo: LooConfig | None = None
    parallel: ParallelConfig = Field(default_factory=ParallelConfig)

    @model_validator(mode="after")
    def _microbatch_requires_one_worker(self):
        if (
            self.train.microbatch_size is not None
            and self.parallel.workers_per_run != 1
        ):
            raise ValueError("microbatching requires parallel.workers_per_run=1")
        return self


def run_seeds(cfg: RunConfig) -> tuple[int, ...] | None:
    """Return the seeds of a seed sweep, or ``None`` for a single-seed run.

    A list ``train.seed`` makes ``train`` and ``loo`` run the config once per
    seed, each run into :func:`seed_dir` under ``output.dir``.
    """
    seed = cfg.train.seed
    return seed if isinstance(seed, tuple) else None


def sweep_member(
    cfg: RunConfig, seed: int, custom_module: ModuleType | None
) -> RunConfig:
    """Return the single-seed config of one member of the seed sweep ``cfg``.

    ``load_run_config`` leaves a sweep's ``custom`` section raw; this resolves it
    against the member's config, as for a plain run with that seed.
    """
    if seed not in run_seeds(cfg):
        raise ValueError(f"seed {seed} is not one of train.seed {run_seeds(cfg)}")
    member = cfg.model_copy(
        update={"train": cfg.train.model_copy(update={"seed": seed})}
    )
    # Each member gets its own copy: get_custom_config may edit the raw section
    # in place, and a single run hands it a section no one else sees either.
    custom = _resolve_custom(copy.deepcopy(cfg.custom), member, custom_module)
    return member.model_copy(update={"custom": custom})


def seed_dir(root: Path, seed: int) -> Path:
    """The directory of one seed's run inside a seed sweep's output directory."""
    return Path(root) / f"seed_{seed}"


class DefaultCustomConfig(BaseModel):
    """Permissive fallback wrapper for the top-level ``custom`` config block.

    Used automatically when ``custom.py`` does not define
    ``get_custom_config``: every key under ``custom`` in the config JSON is
    accepted as-is (``extra="allow"``) rather than validated against a
    schema, so hook code reads it via attribute access
    (``config.custom.hidden_width``) with no fields declared here. Instances
    are frozen. ``ser_json_inf_nan="constants"`` lets a custom field holding
    ``inf``/``-inf``/``nan`` round-trip through ``config.json`` instead of
    silently becoming ``null``.
    """

    model_config = ConfigDict(extra="allow", frozen=True, ser_json_inf_nan="constants")


# --- forward config: a list of self-contained model dirs + optional data override ---
class ForwardDataConfig(ConfigBase):
    """Where a ``forward`` run reads its dataset from, and how it differs
    from training's ``DataConfig``.

    ``prepared`` (optional, unlike training's required
    ``DataConfig.prepared``) overrides which prepared dataset to evaluate
    against; with a single model, the prepared data bundled inside that
    model's own run/checkpoint directory is used automatically, so this is
    required only when averaging more than one model or predicting on data
    different from what the model was trained on. ``processes`` (optional)
    restricts evaluation to this subset of process names.
    """

    prepared: Path | None = None
    processes: tuple[str, ...] | None = None


class ModelRef(ConfigBase):
    """One ``models`` entry: a self-contained run/checkpoint dir. ``name`` defaults
    to the basename of the bundle's ``config.output.dir`` (resolved later).

    ``path`` may also be a LOO run directory or a seed sweep directory, which
    expands to one model per fold (and seed); see
    :func:`~hybrax.train.serialization.expand_model_dir`. Such an entry must set
    ``checkpoint``, and only such an entry may: ``"latest"`` (each run's last
    checkpoint) or ``"best"`` (each run's best retained checkpoint).
    """

    name: str | None = None
    path: Path
    checkpoint: Literal["latest", "best"] | None = None


class ForwardOutputConfig(ConfigBase):
    """Output settings for ``forward``.

    ``dir`` (optional) is the directory forward writes directly into —
    ``models/``, ``losses.csv`` (single model only), and optionally
    ``predictions.csv`` / ``plots/`` all land there, with no intermediate
    subdirectory; defaults to ``<first model>/forward``. ``predictions``
    (default ``"none"``) mirrors ``OutputConfig.predictions`` and controls
    whether ``predictions.csv`` is written. ``plots`` (default ``False``)
    additionally renders one figure per process into ``plots/<process>.png``,
    best-effort (a rendering failure is logged, not raised); it requires
    ``predictions`` to be ``"parents"`` or ``"all"`` — a validator rejects
    ``plots=True`` with ``predictions="none"``.
    """

    dir: Path | None = None
    predictions: PredictionScope = "none"
    plots: bool = False

    @model_validator(mode="after")
    def _plots_require_predictions(self):
        if self.plots and self.predictions == "none":
            raise ValueError(
                "output.plots requires output.predictions to be parents or all"
            )
        return self


class ForwardRunConfig(ConfigBase):
    """Top-level config for ``forward``: the models to evaluate, an optional
    data override, and output settings.

    ``models`` (required, non-empty) is the list of self-contained run or
    checkpoint directories to evaluate — more than one turns the run into
    an ensemble (mean predictions plus a standard-deviation export); see
    :class:`ModelRef`. A bare path string in the list is coerced into
    ``{"path": ...}`` before validation, so the minimal
    ``{"models": ["run"]}`` works directly. ``data`` (optional); see
    :class:`ForwardDataConfig`. ``output`` defaults to every field at its
    own default; see :class:`ForwardOutputConfig`.
    """

    models: tuple[ModelRef, ...] = Field(min_length=1)
    data: ForwardDataConfig | None = None
    output: ForwardOutputConfig = Field(default_factory=ForwardOutputConfig)

    @field_validator("models", mode="before")
    @classmethod
    def _coerce_models(cls, value: Any) -> Any:
        # accept bare path strings or {name, path} objects, interchangeably
        if not isinstance(value, (list, tuple)):
            return value
        return [{"path": m} if isinstance(m, (str, Path)) else m for m in value]


def load_forward_config(config_path: str | Path) -> ForwardRunConfig:
    """Load + validate a forward_config.json, resolving model paths and the
    optional ``data.prepared`` relative to the config file's directory."""
    path = Path(config_path)
    raw = _read_raw_config(path)
    base_dir = path.parent.resolve()
    cfg = ForwardRunConfig.model_validate(raw)
    updates: dict[str, Any] = {
        "models": tuple(
            m.model_copy(update={"path": _resolve_path(m.path, base_dir=base_dir)})
            for m in cfg.models
        )
    }
    if cfg.data is not None and cfg.data.prepared is not None:
        updates["data"] = cfg.data.model_copy(
            update={
                "prepared": resolve_prepared_path(
                    _resolve_path(cfg.data.prepared, base_dir=base_dir)
                )
            }
        )
    output_updates: dict[str, Any] = {}
    if cfg.output.dir is not None:
        output_updates["dir"] = _resolve_path(cfg.output.dir, base_dir=base_dir)
    if output_updates:
        updates["output"] = cfg.output.model_copy(update=output_updates)
    return cfg.model_copy(update=updates)


@dataclass(frozen=True)
class LoadedRunConfig:
    """A validated :class:`RunConfig` plus its loaded ``custom.py`` (if any)."""

    config: RunConfig
    custom_module: ModuleType | None
    custom_py_sha256: str | None


def load_prepare_config(config_path: str | Path) -> LoadedRunConfig:
    """Load and validate a config for the ``prepare`` command; see
    :func:`load_run_config`.
    """
    return load_run_config(config_path, command="prepare")


def load_train_config(config_path: str | Path) -> LoadedRunConfig:
    """Load and validate a config for the ``train`` command; see
    :func:`load_run_config`.
    """
    return load_run_config(config_path, command="train")


def load_loo_config(config_path: str | Path) -> LoadedRunConfig:
    """Load and validate a config for the ``loo`` command; see
    :func:`load_run_config`.
    """
    return load_run_config(config_path, command="loo")


def load_run_config(config_path: str | Path, *, command: _Command) -> LoadedRunConfig:
    """Load, validate, and resolve a run config JSON for one command.

    Restricts the raw JSON to the sections ``command`` actually uses, validates
    it against :class:`RunConfig`, resolves every path (``custom_py``,
    ``data.prepared``, ``prepare.raw_input``, ``output.dir``) relative to the
    config file's directory, loads ``custom_py`` if set, and resolves the
    ``custom`` section through its hook (or :class:`DefaultCustomConfig`).
    For ``train`` and ``loo`` it first applies ``parallel.xla_threads`` to the
    environment (see :func:`apply_xla_threads`), before ``custom_py`` can
    start JAX.

    Args:
        config_path: Path to the run config JSON file.
        command: Which command is loading the config; determines which
            top-level sections are read and which are required.

    Returns:
        The resolved config, loaded custom module (if any), and its SHA-256.

    Raises:
        ValueError: If a config section fails validation, the JSON has an
            unknown top-level key, a section required by `command` is
            missing, or `command` is `"loo"` and `train.holdout_processes`
            is set.
        TypeError: If the top-level JSON is not an object, or `custom` is
            neither an object nor null.
    """
    path = Path(config_path)
    raw = _read_raw_config(path)
    raw_custom = raw.get("custom")
    _validate_top_level(raw)
    _validate_raw_custom(raw_custom)

    base_dir = path.parent.resolve()
    view = _command_view(raw, command=command)
    config = RunConfig.model_validate(view)
    if command == "loo" and config.train.holdout_processes is not None:
        raise ValueError(
            "train.holdout_processes is train-only; LOO folds define holdouts"
        )
    _validate_required_sections(config, command=command)
    if command != "prepare":
        apply_xla_threads(config.parallel)
    config = _resolve_config_paths(
        config,
        base_dir=base_dir,
        resolve_output_symlinks=command != "loo",
    )

    # Saved runs may hold a negative seed (it worked with the removed
    # `batch_seed`), so only fresh configs reject one.
    seed = config.train.seed
    if command != "prepare" and isinstance(seed, int) and seed < 0:
        raise ValueError("train.seed must be zero or positive")
    custom_module, custom_py_sha256 = _load_custom_module_and_hash(config.custom_py)
    if run_seeds(config) is None:
        resolved_custom = _resolve_custom(raw_custom, config, custom_module)
        config = config.model_copy(update={"custom": resolved_custom})
    else:
        # A sweep's `custom` stays raw: sweep_member resolves it for each seed,
        # so get_custom_config sees the seed the member trains with. Resolve it
        # for every seed here too, so a bad section fails before any output is
        # written or overwritten, as it does for a single run.
        config = config.model_copy(update={"custom": raw_custom})
        for seed in run_seeds(config):
            sweep_member(config, seed, custom_module)
    return LoadedRunConfig(
        config=config,
        custom_module=custom_module,
        custom_py_sha256=custom_py_sha256,
    )


def apply_xla_threads(parallel: ParallelConfig) -> None:
    """Set ``PJRT_NPROC`` from ``parallel.xla_threads`` unless already set.

    XLA reads the variable once, when the JAX backend starts, so this only
    affects the current process if JAX has not run a computation yet. Child
    processes (LOO folds, gradient workers) inherit it either way.
    """
    if parallel.xla_threads is not None:
        os.environ.setdefault("PJRT_NPROC", str(parallel.xla_threads))


def _read_raw_config(path: Path) -> dict[str, Any]:
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise TypeError("run config must be a JSON object")
    return raw


def _validate_top_level(raw: dict[str, Any]) -> None:
    unknown = sorted(set(raw) - _ALLOWED_TOP_LEVEL)
    if unknown:
        keys = ", ".join(unknown)
        raise ValueError(f"unknown top-level config key(s): {keys}")


def _validate_raw_custom(raw_custom: Any) -> None:
    if raw_custom is not None and not isinstance(raw_custom, dict):
        raise TypeError("config custom section must be a JSON object or null")


def _command_view(
    raw: dict[str, Any],
    *,
    command: _Command,
) -> dict[str, Any]:
    sections = _COMMAND_SECTIONS[command]
    view = {key: value for key, value in raw.items() if key in sections}
    view["custom"] = None
    return view


def _resolve_config_paths(
    config: RunConfig,
    *,
    base_dir: Path,
    resolve_output_symlinks: bool,
) -> RunConfig:
    updates: dict[str, Any] = {}
    if config.custom_py is not None:
        updates["custom_py"] = _resolve_path(config.custom_py, base_dir=base_dir)
    if config.data is not None:
        updates["data"] = config.data.model_copy(
            update={
                "prepared": resolve_prepared_path(
                    _resolve_path(config.data.prepared, base_dir=base_dir)
                )
            }
        )
    if config.prepare is not None:
        updates["prepare"] = config.prepare.model_copy(
            update={
                "raw_input": _resolve_path(
                    config.prepare.raw_input,
                    base_dir=base_dir,
                )
            }
        )
    if resolve_output_symlinks:
        output_dir = _resolve_path(config.output.dir, base_dir=base_dir)
    else:
        output_dir = config.output.dir
        if not output_dir.is_absolute():
            output_dir = base_dir / output_dir
        output_dir = Path(os.path.abspath(output_dir))
    updates["output"] = config.output.model_copy(update={"dir": output_dir})
    if not updates:
        return config
    return config.model_copy(update=updates)


def _resolve_path(path: Path, *, base_dir: Path) -> Path:
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def resolve_prepared_path(path: Path) -> Path:
    """Resolve a prepared-data reference to the prepared.json file.

    ``hybrax prepare`` writes its output into a directory
    (``<dir>/prepared.json``). Accept either that directory (resolve the bundled
    ``prepared.json[.gz]`` inside) or a plain prepared.json file, so ``train`` /
    ``forward`` / ``loo`` can point at the prepare output-dir directly.
    """
    path = Path(path)
    if path.is_dir():
        gz = path / "prepared.json.gz"
        return gz if gz.is_file() else path / "prepared.json"
    return path


def _validate_required_sections(config: RunConfig, *, command: _Command) -> None:
    if command == "prepare" and config.prepare is None:
        raise ValueError("prepare command requires a prepare config section")
    if command in ("train", "loo") and config.data is None:
        raise ValueError(f"{command} command requires a data config section")


def _load_custom_module_and_hash(
    custom_py: Path | None,
) -> tuple[ModuleType | None, str | None]:
    if custom_py is None:
        return None, None
    custom_bytes = custom_py.read_bytes()
    custom_module = load_custom_module(custom_py)
    return custom_module, hashlib.sha256(custom_bytes).hexdigest()


def _resolve_custom(
    raw_custom: dict[str, Any] | None,
    config: RunConfig,
    custom_module: ModuleType | None,
) -> Any | None:
    if custom_module is not None and hasattr(custom_module, "get_custom_config"):
        return custom_module.get_custom_config(raw_custom, config)
    if raw_custom is None:
        return None
    return DefaultCustomConfig.model_validate(raw_custom)


def reresolve_custom(config: RunConfig, custom_module: ModuleType | None) -> RunConfig:
    """Re-resolve ``config.custom`` (a raw dict loaded from a run's config.json)
    into the typed object the custom hooks expect.

    A fresh run wraps the raw ``custom`` section via ``get_custom_config`` (or
    ``DefaultCustomConfig``) so hooks can use attribute access
    (``config.custom.target_loss_weights``). When a run is reconstructed from
    config.json (model_load / forward), `custom` comes back as a plain
    dict; this restores the same typed wrapper so reconstruction matches a fresh
    run. No-op if ``custom`` is already resolved (not a dict) or absent.
    """
    if not isinstance(config.custom, dict):
        return config
    resolved = _resolve_custom(config.custom, config, custom_module)
    return config.model_copy(update={"custom": resolved})
