"""Synthetic sibling-process generation from
:class:`~hybrax.train.run_config.AugmentationConfig`.

Resamples each real (parent) process's fitted state splines onto a new,
randomly jittered time grid, or keeps its real measurement times, optionally
adds Gaussian noise, and stores the result as new
:class:`~hybrax.format.dataclasses.AugmentedBioProcess` entries in the
collection. A child can cover only a window of its parent's run; it is then
cut from the parent with :func:`hybrax.format.crop_process`. See
``AugmentationConfig`` for the full parameter semantics (seed, points,
windows, grid spacing, noise, initial-state handling).
"""

from __future__ import annotations

import logging
import warnings
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from typing import Any

import numpy as np

from hybrax.format.crop import crop_process
from hybrax.format.dataclasses import (
    AugmentedBioProcess,
    BioProcess,
    BioProcessCollection,
    Bounds,
    Outflow,
    StaticVariable,
    TimeSeries,
)
from hybrax.format.mechanistic import get_process_ordering

from .run_config import (
    ALL_OTHERS,
    AugmentationConfig,
    NoiseStd,
    RunConfig,
    WindowFractionRange,
    WindowFractionSpec,
)

logger = logging.getLogger(__name__)

_TIME_ATOL = 1e-9
_SPLINE_ROOT_IMAG_ATOL = 1e-12
_MOSTLY_NONNEGATIVE_FRACTION = 0.5
# Grid-coordinate roundoff grows with the requested spacing, so gap validation
# needs relative slack. The requested minimum must still clear the coarsest
# timestamp step by several ULP, or the grid cannot meaningfully honor it.
_MIN_SPACING_REL_TOL = 1e-6
_MIN_SPACING_MIN_ULPS = 4
# Matches hybrax.format.validate_measurement_sampling_alignment's default.
_SAMPLING_NEAR_MISS_REL_THRESHOLD = 1e-4
_MAX_GRID_ATTEMPTS = 100
# Relative slack (of the parent's measurement span) when comparing a
# measurement-window end with measurement times, so a full-length window
# (`window_fraction` 1.0) starts at the first and reaches the last one.
_WINDOW_TIME_RTOL = 1e-9


def starts_after(child_start: float, parent_start: float) -> bool:
    """Whether a child really starts later than its parent's run.

    The single definition of a mid-run child, shared by this module's INFO
    notice and the training/evaluation guard in ``harness.py``: a start within
    ``_TIME_ATOL`` of the parent's is the parent's start, not a window into the
    run. Measurement timestamps a few ULP off a process's ``time_axis.start``
    are ordinary, and a child cut at one of them has no history to miss.
    """
    return bool(child_start - parent_start > _TIME_ATOL)


def _rng(seed: int, *identity: object) -> np.random.Generator:
    text = "\0".join([str(seed), *(str(part) for part in identity)])
    stable_seed = int.from_bytes(sha256(text.encode()).digest()[:8], "little")
    return np.random.default_rng(stable_seed)


def _child_name(parent_name: str, child_index: int) -> str:
    return f"{parent_name}__aug_{child_index:03d}"


def _draw_window_fraction(spec: WindowFractionSpec, rng: np.random.Generator) -> float:
    """Return a child's window fraction, drawn from ``rng`` for a range."""
    if isinstance(spec, WindowFractionRange):
        return rng.uniform(spec.min, spec.max)
    return spec


def _child_grid(
    augmentation: AugmentationConfig,
    parent_name: str,
    child_index: int,
    window_fraction: WindowFractionSpec,
    t0: float,
    t_end: float,
    sampling_times: tuple[float, ...] = (),
) -> np.ndarray:
    """Draw a child's spline-resampling grid (``points="spline"``).

    Without a window (``window_fraction`` is the fixed 1.0) the
    grid spans ``[t0, t_end]``. Otherwise each attempt draws the window
    (fraction and start) and then the grid on it, so a sampling-event
    near-miss moves the whole window. A full-run grid with no random interior
    points cannot change between attempts and fails on the first near-miss.
    """
    windowed = window_fraction != 1.0
    deterministic = not windowed and (
        augmentation.min_spacing_fraction == 1.0 or augmentation.n_time_points == 2
    )
    samples = np.asarray(sampling_times, dtype=float)
    for attempt in range(_MAX_GRID_ATTEMPTS):
        retry = () if attempt == 0 else (attempt,)
        start, end = t0, t_end
        if windowed:
            rng = _rng(augmentation.seed, parent_name, child_index, "window", *retry)
            frac = _draw_window_fraction(window_fraction, rng)
            if frac < 1.0:
                length = frac * (t_end - t0)
                start = rng.uniform(t0, max(t0, t_end - length))
                end = min(start + length, t_end)
        grid = _grid_on_window(
            augmentation, parent_name, child_index, start, end, retry
        )
        window_samples = samples[(samples >= start) & (samples <= end)]
        deltas = grid[:, None] - window_samples[None, :]
        threshold = _SAMPLING_NEAR_MISS_REL_THRESHOLD * (end - start)
        if not np.any((deltas > 0.0) & (deltas <= threshold)):
            return grid
        if deterministic:
            raise ValueError(
                f"{_child_name(parent_name, child_index)}: could not sample a "
                "child grid away from sampling-event near-misses: a full-run "
                "grid with min_spacing_fraction 1.0 or n_time_points 2 is the "
                "same on every attempt; use min_spacing_fraction < 1.0, another "
                "n_time_points, or points: measurements"
            )

    raise ValueError(
        f"{_child_name(parent_name, child_index)}: could not sample a child grid "
        "away from sampling-event near-misses"
    )


def _grid_on_window(
    augmentation: AugmentationConfig,
    parent_name: str,
    child_index: int,
    start: float,
    end: float,
    retry: tuple[int, ...],
) -> np.ndarray:
    """Draw ``n_time_points`` jittered points on ``[start, end]``."""
    n_intervals = augmentation.n_time_points - 1
    duration = end - start
    min_spacing = augmentation.min_spacing_fraction * duration / n_intervals
    remaining_duration = duration * (1.0 - augmentation.min_spacing_fraction)
    resolution = np.spacing(max(abs(start), abs(end)))
    if min_spacing <= _MIN_SPACING_MIN_ULPS * resolution:
        raise ValueError(
            f"{_child_name(parent_name, child_index)}: cannot represent the "
            "requested minimum child-grid spacing"
        )
    cuts = np.sort(
        _rng(augmentation.seed, parent_name, child_index, "grid", *retry).uniform(
            0.0,
            remaining_duration,
            augmentation.n_time_points - 2,
        )
    )
    interior = start + np.arange(1, n_intervals) * min_spacing + cuts
    grid = np.concatenate(([start], interior, [end]))
    diffs = np.diff(grid)
    if np.any(diffs <= 0.0) or np.any(
        diffs < min_spacing * (1.0 - _MIN_SPACING_REL_TOL)
    ):
        raise ValueError(
            f"{_child_name(parent_name, child_index)}: cannot represent the "
            "requested minimum child-grid spacing"
        )
    return grid


def _sample_times(series: TimeSeries, t0: float, t_end: float) -> np.ndarray:
    if series.times is None:
        return np.zeros(0)
    return np.clip(np.asarray(series.times, dtype=float), t0, t_end)


def _reachable_starts(
    rows: np.ndarray, eligible: np.ndarray, length: float
) -> np.ndarray:
    """Return the ``eligible`` starts up to the first whose window of ``length``
    reaches the last row."""
    tolerance = _WINDOW_TIME_RTOL * (rows[-1] - rows[0])
    first_full = np.searchsorted(eligible, rows[-1] - length - tolerance, side="left")
    return eligible[: first_full + 1]


def _measurement_grid(
    parent_name: str,
    parent: BioProcess,
    state_names: tuple[str, ...],
    augmentation: AugmentationConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rows, eligible_starts)`` for ``points="measurements"``.

    Raises if a child can start where a state has neither a measurement nor a
    spline to take its value from.
    """
    t0 = float(parent.time_axis.start)
    t_end = float(parent.time_axis.end)
    sample_times = {
        name: _sample_times(_state_series(parent, name), t0, t_end)
        for name in state_names
    }
    rows = np.unique(np.concatenate(list(sample_times.values())))
    if rows.size < 2:
        raise ValueError(
            f"{parent_name}: points='measurements' needs at least two measurement times"
        )
    t_last = rows[-1]
    tolerance = _WINDOW_TIME_RTOL * (t_last - rows[0])
    noised_times = [
        times
        for name, times in sample_times.items()
        if augmentation.noise_std.is_noised(name)
    ]
    eligible = rows[
        (rows + tolerance < t_last)
        & np.all([np.isin(rows, times) for times in noised_times], axis=0)
    ]
    if eligible.size == 0:
        raise ValueError(
            f"{parent_name}: no measurement time before the last one has every "
            f"noised state measured, so no measurement window can start"
        )
    shortest = min(
        spec.min if isinstance(spec, WindowFractionRange) else spec
        for spec in augmentation.child_window_fractions(parent_name)
    )
    starts = _reachable_starts(rows, eligible, shortest * (t_last - rows[0]))
    for name, times in sample_times.items():
        unmeasured = starts[~np.isin(starts, times)]
        if unmeasured.size > 0 and _state_series(parent, name).breaks is None:
            raise ValueError(
                f"{parent_name}: modeled state {name!r} has no spline and no "
                f"measurement at t={unmeasured[0]:.6g}, where a child can start; fit "
                "a spline to it"
            )
    return rows, eligible


def _measurement_window(
    augmentation: AugmentationConfig,
    parent_name: str,
    child_index: int,
    window_fraction: WindowFractionSpec,
    rows: np.ndarray,
    eligible: np.ndarray,
) -> tuple[float, float]:
    """Draw a child's window ``(t_s, t_e)`` on the parent's measurement rows.

    The start is drawn uniformly from ``eligible`` up to the first row whose
    window reaches the last row. The end is the last row in the window, or the
    next row after the start if the window holds none.
    """
    span = rows[-1] - rows[0]
    tolerance = _WINDOW_TIME_RTOL * span
    rng = _rng(augmentation.seed, parent_name, child_index, "window")
    length = _draw_window_fraction(window_fraction, rng) * span
    starts = _reachable_starts(rows, eligible, length)
    t_s = float(starts[rng.integers(starts.size)])
    in_window = rows[(rows > t_s + tolerance) & (rows <= t_s + length + tolerance)]
    if in_window.size == 0:
        end = float(rows[np.searchsorted(rows, t_s + tolerance, side="right")])
    else:
        end = float(in_window[-1])
    end = float(rows[rows <= end + tolerance][-1])
    return t_s, end


def _window_rows(
    series: TimeSeries,
    t_s: float,
    t_e: float,
    t0: float,
    t_end: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a state's measured rows in ``[t_s, t_e]``, starting at ``t_s``.

    The values of the rows are the measurements. Without a measurement at
    ``t_s``, the state gets its pre-event spline value there.
    """
    times = _sample_times(series, t0, t_end)
    values = (
        np.zeros(0) if series.values is None else np.asarray(series.values, dtype=float)
    )
    keep = (times >= t_s) & (times <= t_e)
    times, values = times[keep], values[keep]
    if times.size == 0 or times[0] != t_s:
        start_val = float(series.evaluate(t_s, side="left"))
        times = np.concatenate(([t_s], times))
        values = np.concatenate(([start_val], values))
    return times, values


def _clip_array_to_bounds(values: np.ndarray, bounds: Bounds) -> np.ndarray:
    if bounds is None:
        return values
    lo, hi = bounds
    if lo is None and hi is None:
        return values
    return np.clip(values, lo, hi)


def _state_series(process, state_name: str) -> TimeSeries | StaticVariable:
    if state_name in process.reactor_medium.components:
        return process.reactor_medium.components[state_name].concentration
    return process.process_variables[state_name].values


def state_unit(process, state_name: str) -> str:
    if state_name in process.reactor_medium.components:
        return str(process.reactor_medium.components[state_name].unit)
    return str(process.process_variables[state_name].unit)


def _state_bounds(process, state_name: str) -> Bounds:
    if state_name in process.reactor_medium.components:
        return process.reactor_medium.components[state_name].bounds
    return process.process_variables[state_name].bounds


def _parent_processes(
    collection: BioProcessCollection,
) -> list[tuple[str, BioProcess]]:
    return [
        (name, process)
        for name, process in collection.processes.items()
        if not isinstance(process, AugmentedBioProcess)
    ]


def _sampling_times(process) -> tuple[float, ...]:
    return tuple(
        float(t)
        for change in process.volume.volume_changes.values()
        if isinstance(change, Outflow) and not change.is_continuous
        for t in change.values.times
    )


def _set_state_series(process, state_name: str, series: TimeSeries) -> None:
    if state_name in process.reactor_medium.components:
        process.reactor_medium.components[state_name].concentration = series
    else:
        process.process_variables[state_name].values = series


def _spline_dips_below_zero(series: TimeSeries, t0: float, t_end: float) -> bool:
    breaks = np.asarray(series.breaks, dtype=float)
    coeffs = np.asarray(series.coeffs, dtype=float)
    last_piece = len(coeffs) - 1

    for index, (a, b, c, d) in enumerate(coeffs):
        left = t0 if index == 0 else max(t0, breaks[index])
        right = t_end if index == last_piece else min(t_end, breaks[index + 1])
        if left > right:
            continue

        local_left = left - breaks[index]
        local_right = right - breaks[index]
        candidates = [local_left, local_right]
        for root in np.roots([3.0 * d, 2.0 * c, b]):
            if (
                abs(root.imag) <= _SPLINE_ROOT_IMAG_ATOL
                and local_left <= root.real <= local_right
            ):
                candidates.append(float(root.real))
        values = [a + x * (b + x * (c + x * d)) for x in candidates]
        if min(values) < 0.0:
            return True

    return False


def modeled_state_names(process) -> tuple[str, ...]:
    """Return the process's modeled states, which are the ones noise can cover."""
    ordering = get_process_ordering(process)
    return tuple(ordering.name_modeled_RMCs + ordering.name_modeled_PVs)


def noise_sigma(noise_std: NoiseStd, state_name: str, values: np.ndarray) -> np.ndarray:
    """Return the standard deviation of a state's noise at each of its ``values``."""
    multiplicative, additive = noise_std.levels(state_name)
    return np.hypot(multiplicative * values, additive)


def _validate_noise_settings(
    parent_name: str,
    parent: BioProcess,
    modeled_names: tuple[str, ...],
    augmentation: AugmentationConfig,
) -> None:
    """Check the names, coverage and units of the noise settings."""
    noise_std = augmentation.noise_std
    initial_noise = augmentation.add_noise_to_initial_state
    if not isinstance(initial_noise, dict):
        initial_noise = {ALL_OTHERS: initial_noise}
    for setting, names in (
        ("noise_std.multiplicative", noise_std.multiplicative),
        ("noise_std.additive", noise_std.additive),
        ("add_noise_to_initial_state", initial_noise),
    ):
        unknown = set(names) - {*modeled_names, ALL_OTHERS}
        if unknown:
            raise ValueError(
                f"{parent_name}: {setting} names {sorted(unknown)}, which are not "
                f"modeled states; the modeled states are {list(modeled_names)}"
            )

    covered = {*noise_std.multiplicative, *noise_std.additive}
    uncovered = [name for name in modeled_names if name not in covered]
    if uncovered and ALL_OTHERS not in covered:
        raise ValueError(
            f"{parent_name}: noise_std does not cover the modeled states {uncovered}; "
            "name them or add '*' (0 for no noise)"
        )
    uncovered = [
        name
        for name in modeled_names
        if noise_std.is_noised(name) and name not in initial_noise
    ]
    if uncovered and ALL_OTHERS not in initial_noise:
        raise ValueError(
            f"{parent_name}: add_noise_to_initial_state does not cover the noised "
            f"states {uncovered}; name them or add '*'"
        )

    if noise_std.additive.get(ALL_OTHERS):
        units = {
            name: state_unit(parent, name)
            for name in modeled_names
            if name not in noise_std.additive
        }
        if len(set(units.values())) > 1:
            raise ValueError(
                f"{parent_name}: '*' in noise_std.additive covers states with "
                f"different units: {units}; name them instead"
            )


def _augmented_state_names(
    parent_name: str,
    parent: BioProcess,
    modeled_names: tuple[str, ...],
    augmentation: AugmentationConfig,
) -> tuple[str, ...]:
    """Return the modeled states whose values augmentation sets on children.

    These are the states with a trajectory for ``points``: a fitted spline or,
    with ``points="measurements"``, any time series. The others are copied from
    the parent, which cannot work if they are noised or if a child can start
    where they have no value.
    """
    names = []
    for name in modeled_names:
        series = _state_series(parent, name)
        is_noised = augmentation.noise_std.is_noised(name)
        if isinstance(series, StaticVariable):
            if is_noised:
                raise ValueError(
                    f"{parent_name}: modeled state {name!r} is constant and cannot "
                    "be noised; set its noise_std to 0"
                )
        elif series.breaks is not None or augmentation.points == "measurements":
            names.append(name)
        elif is_noised:
            raise ValueError(
                f"{parent_name}: modeled state {name!r} requires a spline to be "
                "noised with points='spline'; fit one, set its noise_std to 0 or "
                "use points='measurements'"
            )
        elif augmentation.windows_active(parent_name):
            raise ValueError(
                f"{parent_name}: modeled state {name!r} has no spline, so "
                "augmentation windows cannot give it a value at their start; fit a "
                "spline to it"
            )
    return tuple(names)


def _child_rows(
    augmentation: AugmentationConfig,
    parent_name: str,
    child_index: int,
    window_fraction: WindowFractionSpec,
    parent: BioProcess,
    state_names: tuple[str, ...],
    measurement_grid: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[tuple[float, float] | None, dict[str, tuple[np.ndarray, np.ndarray | None]]]:
    """Return a child's window and, per augmented state, its times and values.

    The window is ``None`` for a full-run child resampled on the spline. The
    values are the parent's measurements with ``points="measurements"`` and
    ``None`` (evaluate the spline) with ``points="spline"``.
    """
    t0 = float(parent.time_axis.start)
    t_end = float(parent.time_axis.end)
    if augmentation.points == "measurements":
        assert measurement_grid is not None
        rows, eligible = measurement_grid
        window = _measurement_window(
            augmentation, parent_name, child_index, window_fraction, rows, eligible
        )
        return window, {
            name: _window_rows(_state_series(parent, name), *window, t0, t_end)
            for name in state_names
        }
    grid = _child_grid(
        augmentation,
        parent_name,
        child_index,
        window_fraction,
        t0,
        t_end,
        _sampling_times(parent),
    )
    window = None
    if window_fraction != 1.0:
        window = (float(grid[0]), float(grid[-1]))
    return window, {name: (grid, None) for name in state_names}


def _run_child_hook(
    transform_augmented_child: Any,
    *,
    child: AugmentedBioProcess,
    parent: BioProcess,
    parent_name: str,
    child_name: str,
    run_config: RunConfig,
) -> AugmentedBioProcess:
    """Call ``transform_augmented_child`` and check what it returns.

    ``parent`` is passed as-is (no copy per child); the hook is documented as
    read-only on it. The returned child keeps the key and parent link
    augmentation gave it, so a hook cannot reattach a child to another parent.
    """
    result = transform_augmented_child(child=child, parent=parent, config=run_config)
    if not isinstance(result, AugmentedBioProcess):
        raise TypeError(
            "transform_augmented_child must return an AugmentedBioProcess, got "
            f"{type(result).__name__}"
        )
    if result.parent_process != parent_name:
        raise ValueError(
            f"{child_name}: transform_augmented_child changed parent_process to "
            f"{result.parent_process!r}; expected {parent_name!r}"
        )
    if result.metadata is not None and result.metadata.name != child_name:
        raise ValueError(
            f"{child_name}: transform_augmented_child renamed the child to "
            f"{result.metadata.name!r}; it is stored under the name augmentation "
            "gave it"
        )
    return result


def _log_inherited_constants(n_children: int, constant_names: set[str]) -> None:
    """Point at ``transform_augmented_child`` for start-dependent constants.

    Children cut from a window start later than their parent but inherit every
    constant of it, because :func:`crop_process` copies static process
    variables unchanged. That is right for a setpoint and wrong for a value
    that describes the run up to the child's start, so say which constants are
    involved once per prepare run.
    """
    if not constant_names:
        return
    logger.info(
        "augmentation: %d augmented child(ren) start after their parent and "
        "inherit its constants unchanged: %s. A constant whose value depends on "
        "where the child starts (e.g. the generations a culture had completed "
        "by then) has to be recomputed per child: define "
        "transform_augmented_child(*, child, parent, config) in custom.py and "
        "set it there.",
        n_children,
        ", ".join(sorted(constant_names)),
    )


def augment_process_collection(
    collection: BioProcessCollection,
    run_config: RunConfig,
    augment_state_values: Any = None,
    transform_augmented_child: Any = None,
) -> BioProcessCollection:
    """Generate augmented children for every parent process and add them to
    ``collection``.

    No-op (returns ``collection`` unchanged) when ``run_config.prepare.augmentation``
    is unset. Otherwise, for each real (non-augmented) process, generates the
    synthetic children ``augmentation.children`` sets for it. With
    ``points="spline"``, each child gets its own randomly jittered time grid,
    and every modeled state with a fitted spline is resampled from it onto
    that grid. With ``points="measurements"``, each child keeps the parent's
    measurements in its window. These values get Gaussian noise with the levels
    of ``augmentation.noise_std``; the remaining modeled states are copied from
    the parent unchanged. A child with a window shorter than the parent's run is
    cut from the parent with :func:`hybrax.format.crop_process` before its state
    values are set. Reactor-medium values are clipped to be non-negative before
    the optional custom hook, whose results are not clipped again.
    Mutates `collection.processes` in place with the new children and also
    returns ``collection``.

    Args:
        collection: Parent process collection to augment; every non-augmented
            process in it is a candidate parent.
        run_config: Run configuration; only ``run_config.prepare.augmentation``
            is read.
        augment_state_values: Optional ``augment_state_values`` custom hook.
            When given, called once per child for every state whose values
            augmentation sets, also those without noise, to override the values
            before they are stored; must return an array of the same shape with
            only finite values.
        transform_augmented_child: Optional ``transform_augmented_child`` custom
            hook. When given, called once per generated child — full-run,
            window and measurement children alike — after every state value is
            set and before the child enters the collection; must return the
            child (an ``AugmentedBioProcess`` with the same ``parent_process``).

    Returns:
        ``collection``, with the generated children added.

    Raises:
        ValueError: If ``augmentation.children`` names a process that is not a
            parent, a generated child name collides with an existing
            process, the noise settings name a state that is not modeled, do
            not cover every state or apply one additive level to different
            units, a noised state is constant or lacks a spline it needs, a
            modeled state has no value where a child can start, the
            degenerate case ``t0 == t_end``, the
            requested grid spacing cannot be represented, no acceptable
            child grid is found within the attempt limit, no measurement
            window can start (``points="measurements"``), a custom
            ``augment_state_values`` hook returns a mismatched shape or
            non-finite values, or a custom ``transform_augmented_child`` hook
            returns a child of another parent.
        TypeError: If a custom ``transform_augmented_child`` hook does not
            return an ``AugmentedBioProcess``.
    """
    prepare = run_config.prepare
    if prepare is None or prepare.augmentation is None:
        return collection
    augmentation = prepare.augmentation
    parents = _parent_processes(collection)
    if isinstance(augmentation.children, dict):
        unknown = set(augmentation.children) - {name for name, _ in parents}
        unknown.discard(ALL_OTHERS)
        if unknown:
            raise ValueError(
                "prepare.augmentation.children names processes that are not "
                f"parents in the collection: {sorted(unknown)}"
            )
    window_fractions = {
        name: augmentation.child_window_fractions(name) for name, _ in parents
    }
    # A parent without children needs no splines or measurements for them.
    parents = [(name, parent) for name, parent in parents if window_fractions[name]]

    child_names = [
        _child_name(parent_name, child_index)
        for parent_name, _ in parents
        for child_index in range(len(window_fractions[parent_name]))
    ]
    collisions = [name for name in child_names if name in collection.processes]
    if collisions:
        raise ValueError(f"generated augmented process already exists: {collisions[0]}")

    validated_parents = []
    for parent_name, parent in parents:
        modeled_names = modeled_state_names(parent)
        _validate_noise_settings(parent_name, parent, modeled_names, augmentation)
        state_names = _augmented_state_names(
            parent_name, parent, modeled_names, augmentation
        )
        t0 = float(parent.time_axis.start)
        t_end = float(parent.time_axis.end)
        if t0 == t_end:
            raise ValueError(f"{parent_name}: cannot augment a degenerate time range")
        measurement_grid = (
            _measurement_grid(parent_name, parent, state_names, augmentation)
            if augmentation.points == "measurements"
            else None
        )
        validated_parents.append(
            (
                parent_name,
                parent,
                state_names,
                t0,
                t_end,
                measurement_grid,
            )
        )

    children = {}
    # Children that really start later than their parent: their count and the
    # constants they inherit, for the notice when no per-child hook runs.
    n_mid_run_children = 0
    inherited_constant_names: set[str] = set()

    for (
        parent_name,
        parent,
        state_names,
        t0,
        t_end,
        measurement_grid,
    ) in validated_parents:
        # The earliest time a child of this parent can start.
        earliest_start = t0 if measurement_grid is None else measurement_grid[1][0]
        for state_name in state_names:
            series = _state_series(parent, state_name)
            if series.times is not None:
                first_observation = float(np.asarray(series.times)[0])
                if starts_after(first_observation, earliest_start):
                    warnings.warn(
                        f"{parent_name}: spline for {state_name!r} is extrapolated "
                        f"before its first observation to construct the augmented "
                        f"initial value at t={earliest_start:.6g}",
                        stacklevel=2,
                    )
            if series.breaks is None:
                continue
            is_rmc = state_name in parent.reactor_medium.components
            mostly_nonnegative = series.values is not None and (
                np.mean(np.asarray(series.values) >= 0.0) > _MOSTLY_NONNEGATIVE_FRACTION
            )
            if _spline_dips_below_zero(series, t0, t_end) and (
                is_rmc or mostly_nonnegative
            ):
                state_kind = (
                    "reactor-medium component" if is_rmc else "process variable"
                )
                warnings.warn(
                    f"{parent_name}: spline for {state_kind} {state_name!r} "
                    "evaluated below zero during augmentation",
                    stacklevel=2,
                )

        for child_index, window_fraction in enumerate(window_fractions[parent_name]):
            child_name = _child_name(parent_name, child_index)
            window, rows = _child_rows(
                augmentation,
                parent_name,
                child_index,
                window_fraction,
                parent,
                state_names,
                measurement_grid,
            )
            source_process = (
                deepcopy(parent) if window is None else crop_process(parent, *window)
            )
            child = AugmentedBioProcess(
                **vars(source_process),
                parent_process=parent_name,
            )
            if child.metadata is not None:
                child.metadata.name = child_name
                # Children are new processes, not renames of their parent.
                if hasattr(child.metadata, "_pre_transform_key"):
                    del child.metadata._pre_transform_key

            for state_name in state_names:
                times, measured = rows[state_name]
                is_rmc = state_name in child.reactor_medium.components
                parent_series = _state_series(parent, state_name)
                bounds = _state_bounds(parent, state_name)
                if measured is None:
                    base_values = np.array(
                        parent_series.evaluate_many(times),
                        dtype=float,
                        copy=True,
                    )
                    if window is not None:
                        base_values[0] = float(
                            parent_series.evaluate(times[0], side="left")
                        )
                else:
                    base_values = measured
                if augmentation.noise_std.is_noised(state_name):
                    standard_normal = _rng(
                        augmentation.seed,
                        parent_name,
                        child_index,
                        state_name,
                        "values",
                    ).standard_normal(times.shape)
                    sigma = noise_sigma(augmentation.noise_std, state_name, base_values)
                    values = base_values + sigma * standard_normal
                    if not augmentation.adds_noise_to_initial_state(state_name):
                        values[0] = base_values[0]
                else:
                    values = base_values
                if is_rmc:
                    values = np.clip(values, 0.0, None)
                if window is not None:
                    values = _clip_array_to_bounds(values, bounds)
                if augment_state_values is not None:
                    custom_values = np.asarray(
                        augment_state_values(
                            parent_name=parent_name,
                            child_name=child_name,
                            state_name=state_name,
                            times=times.copy(),
                            base_values=base_values.copy(),
                            augmented_values=values.copy(),
                            config=run_config,
                        ),
                        dtype=float,
                    )
                    if custom_values.shape != values.shape:
                        raise ValueError(
                            f"{child_name}: augment_state_values returned shape "
                            f"{custom_values.shape} for {state_name!r}; expected "
                            f"{values.shape}"
                        )
                    if not np.all(np.isfinite(custom_values)):
                        raise ValueError(
                            f"{child_name}: augment_state_values returned non-finite "
                            f"values for {state_name!r}"
                        )
                    values = custom_values
                _set_state_series(
                    child,
                    state_name,
                    replace(
                        _state_series(child, state_name),
                        times=times,
                        values=values,
                        breaks=None,
                        coeffs=None,
                        segment_start_piece_idx=None,
                    ),
                )

            if transform_augmented_child is not None:
                child = _run_child_hook(
                    transform_augmented_child,
                    child=child,
                    parent=parent,
                    parent_name=parent_name,
                    child_name=child_name,
                    run_config=run_config,
                )
            elif window is not None and starts_after(window[0], t0) and child.constants:
                n_mid_run_children += 1
                inherited_constant_names.update(child.constants)

            children[child_name] = child

    _log_inherited_constants(n_mid_run_children, inherited_constant_names)
    collection.processes.update(children)
    return collection
