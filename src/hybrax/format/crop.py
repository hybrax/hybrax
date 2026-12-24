"""Restrict a process to a time window."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np

from .dataclasses import BioProcess, Bounds, Inflow, TimeSeries
from .time_series.spline_ops import break_tolerances, rebase_to_breaks
from .validate import _timestamp_bounds_tolerance

# Spline breaks and declared jump/kink times this close to a window endpoint
# (relative to the largest endpoint magnitude, at least 1) count as at the
# endpoint. Keeping them would leave pieces only a few ULP wide.
_ENDPOINT_SNAP_RTOL = 1e-12


def crop_process(process: BioProcess, start: float, end: float) -> BioProcess:
    """Return a copy of `process` restricted to the time window `[start, end]`.

    The copy keeps absolute time: its `time_axis` runs from `start` to `end`.
    Solving the copy from the original's true pre-event state at `start`
    reproduces the original process on the window (when controls are
    spline-backed and dynamics do not depend on cumulative-flow offsets, since
    cumulative flows restart at 0). Use it to build shorter training processes
    (for example window children in `hybrax.train` augmentation) or to look at
    part of a run.

    - Every `TimeSeries` of the reactor components, process variables, volume
      changes and measured total volume is cut to the window. A spline keeps
      its pieces between `start` and `end`, starting with the piece right of a
      jump at `start` and ending with the piece left of a jump at `end`. Jump
      and kink times at the endpoints are dropped, as they are no longer
      interior. Samples outside the window are dropped, and a series with
      samples gets a sample at `start` and at `end` if it has none there,
      evaluated from its spline or, without a spline, by linear interpolation.
    - Continuous volume changes are cumulative, so they are rebased to exactly
      0 at `start`: the first sample and the spline's value at `start`. For
      spline-backed continuous flows, noisy raw samples that dip to the wrong
      side of 0 after rebasing are clipped to 0.
    - When a synthesized boundary sample comes from a spline or interpolation
      on a bounded component, process variable, or total volume, it is clipped
      to those bounds.
    - Discrete volume changes keep their events in `[start, end)`. Samples
      (discrete Outflows) also keep events at `end`, and boluses (discrete
      Inflows) at `end` are dropped. `other_discrete_events` keeps the events
      in `[start, end]`.
    - `volume.initial_volume` becomes the volume just before any event at
      `start`: the original initial volume, plus the continuous volume changes
      between the original start and `start`, plus the discrete changes before
      `start`. An event at `start` stays in the copy and applies there.
    - `pseudobatch_concentration` and `pseudobatch_transform` become `None`.
      They depend on the feeds since the original start; rebuild them on the
      copy if needed.
    - Static process variables, feed media, retention, `reaction_ode` and
      `metadata` are copied unchanged.

    Raises:
        ValueError: If `[start, end]` is not a non-empty window inside the
            process's time axis (within timestamp bounds tolerance), or if
            `[start, end]` extends outside a controlled variable or controlled
            continuous volume change's support.
    """
    raw_start = float(start)
    raw_end = float(end)
    axis = process.time_axis
    axis_tol = _timestamp_bounds_tolerance(axis.start, axis.end)
    if (
        raw_start < axis.start - axis_tol
        or raw_end > axis.end + axis_tol
        or not raw_start < raw_end
    ):
        raise ValueError(
            f"crop window [{raw_start}, {raw_end}] must be non-empty and inside the "
            f"time axis [{axis.start}, {axis.end}]"
        )
    start = max(raw_start, float(axis.start))
    end = min(raw_end, float(axis.end))
    if not start < end:
        raise ValueError(
            f"crop window [{raw_start}, {raw_end}] must be non-empty and inside the "
            f"time axis [{axis.start}, {axis.end}]"
        )
    # Keep discrete event selection and pre-event volume accounting aligned
    # when a start/end timestamp sits within roundoff of the parent's axis ends.
    event_start = (
        float(axis.start) - axis_tol if raw_start <= float(axis.start) else raw_start
    )
    event_end = float(axis.end) + axis_tol if raw_end >= float(axis.end) else raw_end

    for name, variable in process.process_variables.items():
        if variable.is_controlled and isinstance(variable.values, TimeSeries):
            _require_support(
                f"controlled process variable {name!r}",
                variable.values,
                start,
                end,
                axis_tol,
            )
    for name, change in process.volume.volume_changes.items():
        if change.is_continuous and change.is_controlled:
            _require_support(
                f"continuous volume change {name!r}",
                change.values,
                start,
                end,
                axis_tol,
            )

    cropped = deepcopy(process)
    cropped.time_axis.start = start
    cropped.time_axis.end = end
    cropped.volume.initial_volume = _volume_before(process, start, event_start)
    cropped.pseudobatch_transform = None
    cropped.other_discrete_events = [
        event
        for event in cropped.other_discrete_events
        if event_start <= event.time <= event_end
    ]

    for component in cropped.reactor_medium.components.values():
        component.pseudobatch_concentration = None
        if isinstance(component.concentration, TimeSeries):
            component.concentration = _crop_series(
                component.concentration,
                start,
                end,
                bounds=component.bounds,
                pre_event_start=True,
            )
    for variable in cropped.process_variables.values():
        if isinstance(variable.values, TimeSeries):
            variable.values = _crop_series(
                variable.values,
                start,
                end,
                bounds=variable.bounds,
                pre_event_start=not variable.is_controlled,
            )
    if cropped.volume.total_volume is not None:
        cropped.volume.total_volume = _crop_series(
            cropped.volume.total_volume, start, end, bounds=cropped.volume.bounds
        )
    for name, change in cropped.volume.volume_changes.items():
        if change.is_continuous:
            parent_series = process.volume.volume_changes[name].values
            flat_tol = (
                break_tolerances(
                    parent_series.breaks, parent_series.coeffs, parent_series.values
                )[0]
                if parent_series.breaks is not None
                else 0.0
            )
            change.values = _rebase_to_zero(
                _crop_series(
                    change.values,
                    start,
                    end,
                    raw_boundaries=not change.is_controlled,
                    clamp_out_of_support=True,
                ),
                is_inflow=isinstance(change, Inflow),
                flat_tol=flat_tol,
            )
        else:
            times = np.asarray(change.values.times, dtype=np.float64)
            # Boluses at `end` are always dropped (runtime_artifact rejects end
            # boluses); samples within axis_tol of `end` are kept and snapped.
            before_end = (
                times < end if isinstance(change, Inflow) else times <= event_end
            )
            keep = (times >= event_start) & before_end
            change.values = replace(
                change.values,
                times=np.clip(times[keep], start, end),
                values=np.asarray(change.values.values, dtype=np.float64)[keep],
            )
    return cropped


def _require_support(
    label: str,
    series: TimeSeries,
    start: float,
    end: float,
    tolerance: float,
) -> None:
    """Reject a crop window that extends beyond a series's own support."""
    if series.breaks is not None:
        grid = np.asarray(series.breaks, dtype=np.float64)
    elif series.times is not None and len(series.times) > 0:
        grid = np.asarray(series.times, dtype=np.float64)
    else:
        return
    sup_start = float(grid[0])
    sup_end = float(grid[-1])
    if start < sup_start - tolerance or end > sup_end + tolerance:
        raise ValueError(
            f"crop window [{start}, {end}] extends outside {label} support "
            f"[{sup_start}, {sup_end}]"
        )


def _value_at(
    series: TimeSeries,
    t: float,
    *,
    side: str | None = None,
    use_spline: bool = True,
) -> float:
    """Evaluate a series: spline (when enabled and present), else linear."""
    if use_spline and series.breaks is not None:
        return float(series.evaluate(t, side=side))
    return float(np.interp(t, series.times, series.values))


def _volume_before(process: BioProcess, t: float, event_cutoff: float) -> float:
    """Return the reactor volume just before any discrete event at `event_cutoff`.

    The same balance as the solver: initial volume, plus each continuous
    volume change's cumulative change since the time-axis start, plus the
    discrete volume changes before `event_cutoff` (including those at the
    start, which the solver applies there). Modeled continuous flows with raw
    samples use linear interpolation, matching how `TrainingDataStore` reads
    their targets.
    """
    t0 = float(process.time_axis.start)
    volume = float(process.volume.initial_volume)
    for change in process.volume.volume_changes.values():
        if change.is_continuous:
            use_spline = change.is_controlled or change.values.times is None
            volume += _value_at(change.values, t, use_spline=use_spline) - _value_at(
                change.values, t0, use_spline=use_spline
            )
        else:
            times = np.asarray(change.values.times, dtype=np.float64)
            deltas = np.asarray(change.values.values, dtype=np.float64)
            volume += float(np.sum(deltas[times < event_cutoff]))
    return volume


def _clip_to_bounds(value: float, bounds: Bounds) -> float:
    if bounds is None:
        return value
    lo, hi = bounds
    if lo is not None and value < lo:
        value = float(lo)
    if hi is not None and value > hi:
        value = float(hi)
    return value


def _crop_series(
    series: TimeSeries,
    start: float,
    end: float,
    *,
    bounds: Bounds = None,
    pre_event_start: bool = False,
    raw_boundaries: bool = False,
    clamp_out_of_support: bool = False,
) -> TimeSeries:
    """Cut a series to `[start, end]`; see `crop_process`."""
    tolerance = _ENDPOINT_SNAP_RTOL * max(1.0, abs(start), abs(end))

    def interior(times) -> np.ndarray:
        times = np.asarray(times, dtype=np.float64)
        return times[(times > start + tolerance) & (times < end - tolerance)]

    jumps = interior(series.jump_times)
    kinks = interior(series.kink_times)
    cropped = replace(series, jump_times=jumps, kink_times=kinks)
    if series.breaks is not None:
        breaks = np.asarray(series.breaks, dtype=np.float64)
        new_breaks = np.concatenate(([start], interior(breaks), [end]))
        coeffs = np.array(
            rebase_to_breaks(breaks, series.coeffs, new_breaks), dtype=np.float64
        )
        segment_starts = breaks[np.asarray(series.segment_start_piece_idx)[1:]]
        seg_idx = np.concatenate(
            ([0], 1 + np.flatnonzero(np.isin(new_breaks[1:-1], segment_starts)))
        )
        if clamp_out_of_support:
            b0, b1 = float(breaks[0]), float(breaks[-1])
            left_out = new_breaks[1:] <= b0 + tolerance
            right_out = new_breaks[:-1] >= b1 - tolerance
            if np.any(left_out):
                coeffs[left_out] = [float(series.evaluate(b0, side="right")), 0, 0, 0]
            if np.any(right_out):
                coeffs[right_out] = [float(series.evaluate(b1, side="left")), 0, 0, 0]
            added = [
                t
                for t in (b0, b1)
                if start + tolerance < t < end - tolerance
                and not bool(np.any(kinks == t))
                and not bool(np.any(jumps == t))
            ]
            if added:
                kinks = np.sort(np.concatenate((kinks, added)))
        cropped = replace(
            cropped,
            breaks=new_breaks,
            coeffs=coeffs,
            segment_start_piece_idx=seg_idx,
            kink_times=kinks,
        )
    if series.times is None:
        return cropped

    times = np.asarray(series.times, dtype=np.float64)
    values = np.asarray(series.values, dtype=np.float64)
    keep = (times >= start) & (times <= end)
    times, values = times[keep], values[keep]
    if times.size == 0 or times[0] != start:
        # State initial conditions at an event time (e.g. a bolus) are pre-event,
        # so evaluate the parent's left limit instead of the cropped right limit.
        # Modeled continuous flows interpolate raw samples to match training targets.
        if raw_boundaries:
            raw_start = _value_at(series, start, use_spline=False)
        elif pre_event_start:
            raw_start = _value_at(series, start, side="left")
        else:
            raw_start = _value_at(cropped, start)
        start_val = _clip_to_bounds(raw_start, bounds)
        times = np.concatenate(([start], times))
        values = np.concatenate(([start_val], values))
    if times[-1] != end:
        raw_end = (
            _value_at(series, end, use_spline=False)
            if raw_boundaries
            else _value_at(cropped, end)
        )
        end_val = _clip_to_bounds(raw_end, bounds)
        times = np.concatenate((times, [end]))
        values = np.concatenate((values, [end_val]))
    return replace(cropped, times=times, values=values)


def _rebase_to_zero(
    series: TimeSeries, *, is_inflow: bool, flat_tol: float = 0.0
) -> TimeSeries:
    """Shift a cropped cumulative series to exactly 0 at its start.

    For spline-backed flows, noisy raw samples near ``start`` can sit on the
    wrong side of the smoothed spline value at ``start``; clip them to 0 so
    rebased Inflow samples stay >= 0 and Outflow samples stay <= 0. When the
    entire cropped spline stays within ``flat_tol`` (the parent's own value
    roundoff tolerance) of 0 with no interior discontinuities, collapse it to
    a single exact-zero piece so subtraction roundoff on a flat stretch cannot
    trip break continuity checks.
    """
    rebased = series
    if series.breaks is not None:
        coeffs = np.array(series.coeffs, dtype=np.float64)
        offset = coeffs[0, 0]
        coeffs[:, 0] -= offset
        rebased = replace(rebased, coeffs=coeffs)
        breaks = np.asarray(series.breaks, dtype=np.float64)
        end_val = float(rebased.evaluate(float(breaks[-1]), side="left"))
        if (
            flat_tol > 0.0
            and len(series.jump_times) == 0
            and len(series.kink_times) == 0
            and abs(end_val) <= flat_tol
            and float(np.max(np.abs(coeffs[:, 0]))) <= flat_tol
        ):
            rebased = replace(
                rebased,
                breaks=np.asarray([breaks[0], breaks[-1]], dtype=np.float64),
                coeffs=np.zeros((1, 4), dtype=np.float64),
                segment_start_piece_idx=np.asarray([0], dtype=np.int32),
            )
    if series.times is not None:
        values = np.asarray(series.values, dtype=np.float64) - float(series.values[0])
        if series.breaks is not None:
            values = np.maximum(values, 0.0) if is_inflow else np.minimum(values, 0.0)
        rebased = replace(rebased, values=values)
    return rebased
