"""Synthetic sibling-process generation from
:class:`~hybrax.train.run_config.AugmentationConfig`.

Resamples each real (parent) process's fitted state splines onto a new,
randomly jittered time grid, or keeps its real measurement times, optionally
adds Gaussian noise, and stores the result as new
:class:`~hybrax.format.dataclasses.AugmentedBioProcess` entries in the
collection. A child can cover only a window of its parent's run; it is then
cut from the parent with :func:`hybrax.format.crop_process`. See
``AugmentationConfig`` for the full parameter semantics (seed, points,
windows, grid spacing, noise, initial-value handling).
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
    ALL_OTHER_PARENTS,
    AugmentationConfig,
    InitialValueSource,
    RunConfig,
    WindowFractionRange,
    WindowFractionSpec,
    min_window_fraction,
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


def _times_match(left, right):
    return np.isclose(left, right, atol=_TIME_ATOL, rtol=0.0)


def starts_after(child_start: float, parent_start: float) -> bool:
    """Whether a child really starts later than its parent's run.

    The single definition of a mid-run child, shared by this module's INFO
    notice and the training/evaluation guard in ``harness.py``: a start within
    ``_TIME_ATOL`` of the parent's is the parent's start, not a window into the
    run. Measurement timestamps a few ULP off a process's ``time_axis.start``
    are ordinary, and a child cut at one of them has no history to miss.
    """
    return bool(child_start > parent_start) and not _times_match(
        child_start, parent_start
    )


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
    deterministic = min_window_fraction(window_fraction) == 1.0 and (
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


def _measurement_grid(
    parent_name: str,
    parent: BioProcess,
    spline_names: tuple[str, ...],
    augmentation: AugmentationConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rows, eligible_starts)`` for ``points="measurements"``."""
    t0 = float(parent.time_axis.start)
    t_end = float(parent.time_axis.end)
    rows = np.unique(
        np.concatenate(
            [
                _sample_times(_state_series(parent, name), t0, t_end)
                for name in spline_names
            ]
        )
    )
    if rows.size < 2:
        raise ValueError(
            f"{parent_name}: points='measurements' needs at least two measurement times"
        )
    t_last = rows[-1]
    tolerance = _WINDOW_TIME_RTOL * (t_last - rows[0])
    noised_times = [
        _sample_times(_state_series(parent, name), t0, t_end)
        for name in augmentation.noise_std
    ]
    eligible = rows[
        (rows + tolerance < t_last)
        & np.all([np.isin(rows, times) for times in noised_times], axis=0)
    ]
    if eligible.size == 0:
        raise ValueError(
            f"{parent_name}: no measurement time before the last one has every "
            f"state in noise_std measured, so no measurement window can start"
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
    t_last = rows[-1]
    span = t_last - rows[0]
    tolerance = _WINDOW_TIME_RTOL * span
    rng = _rng(augmentation.seed, parent_name, child_index, "window")
    length = _draw_window_fraction(window_fraction, rng) * span
    last_start = min(
        int(np.searchsorted(eligible, t_last - length - tolerance, side="left")),
        eligible.size - 1,
    )
    t_s = float(eligible[rng.integers(last_start + 1)])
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


def _initial_value_source(
    augmentation: AugmentationConfig,
    state_name: str,
) -> InitialValueSource:
    source = augmentation.initial_value_source
    return source[state_name] if isinstance(source, dict) else source


def _measured_initial_value(
    parent_name: str,
    state_name: str,
    series: TimeSeries,
    t0: float,
) -> float:
    times = np.asarray(series.times, dtype=float)
    matches = np.flatnonzero(_times_match(times, t0))
    if matches.size == 0:
        raise ValueError(
            f"{parent_name}: initial_value_source='measured' for {state_name!r} "
            f"requires an observation at process start t={t0:.6g}"
        )
    return float(np.asarray(series.values, dtype=float)[matches[0]])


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


def _validate_requested_states(
    parent_name: str,
    process,
    augmentation: AugmentationConfig,
) -> tuple[str, ...]:
    ordering = get_process_ordering(process)
    modeled_names = ordering.name_modeled_RMCs + ordering.name_modeled_PVs
    windows_active = augmentation.windows_active(parent_name)
    spline_names: list[str] = []
    for state_name in modeled_names:
        series = _state_series(process, state_name)
        has_spline = isinstance(series, TimeSeries) and series.breaks is not None
        if has_spline:
            spline_names.append(state_name)
        elif windows_active and state_name not in augmentation.noise_std:
            raise ValueError(
                f"{parent_name}: modeled state {state_name!r} has no spline, "
                "so augmentation windows cannot give it a value at their "
                "start; fit a spline to it"
            )
    spline_set = set(spline_names)
    for state_name in augmentation.noise_std:
        if state_name in ordering.name_controlled_PVs:
            raise ValueError(
                f"{parent_name}: controlled process variable {state_name!r} "
                "cannot be augmented"
            )
        if state_name not in modeled_names:
            raise ValueError(f"{parent_name}: {state_name!r} is not a modeled state")
        if state_name not in spline_set:
            raise ValueError(
                f"{parent_name}: modeled state {state_name!r} requires a spline"
            )
    return tuple(spline_names)


def _child_rows(
    augmentation: AugmentationConfig,
    parent_name: str,
    child_index: int,
    window_fraction: WindowFractionSpec,
    parent: BioProcess,
    spline_names: tuple[str, ...],
    measurement_grid: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[tuple[float, float] | None, dict[str, tuple[np.ndarray, np.ndarray | None]]]:
    """Return a child's window and, per spline state, its times and values.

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
            for name in spline_names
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
    return window, {name: (grid, None) for name in spline_names}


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
    measurements in its window. Every modeled state named in
    ``augmentation.noise_std`` gets Gaussian noise added; other modeled states
    with fitted splines get none, and other states are copied from the parent
    unchanged. A child with a window shorter than the parent's run is cut from
    the parent with :func:`hybrax.format.crop_process` before its state values
    are set. Resampled reactor-medium values are clipped to be non-negative
    before the optional custom hook, whose results are not clipped again.
    Mutates `collection.processes` in place with the new children and also
    returns ``collection``.

    Args:
        collection: Parent process collection to augment; every non-augmented
            process in it is a candidate parent.
        run_config: Run configuration; only ``run_config.prepare.augmentation``
            is read.
        augment_state_values: Optional ``augment_state_values`` custom hook.
            When given, called once per augmented state per child to override
            the noised values before they are stored; must return an array of
            the same shape with only finite values.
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
            process, a requested state cannot be augmented (controlled PV,
            unmodeled, or spline-less), a modeled state has no spline while
            windows are active, the degenerate case ``t0 == t_end``, the
            requested grid spacing cannot be represented, no acceptable
            child grid is found within the attempt limit, a `measured` initial
            value has no observation at the process start, no measurement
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
        unknown.discard(ALL_OTHER_PARENTS)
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
        spline_names = _validate_requested_states(parent_name, parent, augmentation)
        t0 = float(parent.time_axis.start)
        t_end = float(parent.time_axis.end)
        if t0 == t_end:
            raise ValueError(f"{parent_name}: cannot augment a degenerate time range")
        # A measurement window starts at a row where every noised state is
        # measured, so only full-run spline children need the value at t0.
        measured_initial_values = {
            state_name: _measured_initial_value(
                parent_name,
                state_name,
                _state_series(parent, state_name),
                t0,
            )
            for state_name in augmentation.noise_std
            if augmentation.points == "spline"
            and _initial_value_source(augmentation, state_name) == "measured"
        }
        measurement_grid = (
            _measurement_grid(parent_name, parent, spline_names, augmentation)
            if augmentation.points == "measurements"
            else None
        )
        validated_parents.append(
            (
                parent_name,
                parent,
                spline_names,
                t0,
                t_end,
                measured_initial_values,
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
        spline_names,
        t0,
        t_end,
        measured_initial_values,
        measurement_grid,
    ) in validated_parents:
        for state_name in spline_names:
            series = _state_series(parent, state_name)
            source = (
                _initial_value_source(augmentation, state_name)
                if state_name in augmentation.noise_std
                else "spline"
            )
            if source != "measured" and series.times is not None:
                first_observation = float(np.asarray(series.times)[0])
                extrapolates_to_t0 = first_observation > t0 and not _times_match(
                    first_observation, t0
                )
                if extrapolates_to_t0:
                    warnings.warn(
                        f"{parent_name}: spline for {state_name!r} is extrapolated "
                        f"before its first observation to construct the augmented "
                        f"initial value at t={t0:.6g}",
                        stacklevel=2,
                    )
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
                spline_names,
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

            for state_name in spline_names:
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
                if state_name in augmentation.noise_std:
                    noise_std = augmentation.noise_std[state_name]
                    if noise_std == 0.0:
                        values = base_values.copy()
                    else:
                        standard_normal = _rng(
                            augmentation.seed,
                            parent_name,
                            child_index,
                            state_name,
                            "values",
                        ).standard_normal(times.shape)
                        values = base_values + noise_std * standard_normal
                    source = _initial_value_source(augmentation, state_name)
                    if source == "measured":
                        values[0] = (
                            measured_initial_values[state_name]
                            if measured is None
                            else measured[0]
                        )
                    elif source == "spline":
                        if measured is None:
                            values[0] = base_values[0]
                        else:
                            values[0] = float(
                                parent_series.evaluate(times[0], side="left")
                            )
                else:
                    values = base_values
                if is_rmc:
                    values = np.clip(values, 0.0, None)
                if window is not None:
                    values = _clip_array_to_bounds(values, bounds)
                if (
                    state_name in augmentation.noise_std
                    and augment_state_values is not None
                ):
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
