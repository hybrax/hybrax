"""
Pseudobatch normalization utilities and spline storage for bioprocess data.

This module provides:
- Pseudobatch transform computation (pseudobatch concentration, ADF, feed
  correction)
- Conversion of pseudobatch results to TimeSeries carriers for minimal storage
- Reconstruction of backtransformed concentrations from stored TimeSeries
- Core spline infrastructure (fitting, evaluation, segmentation)

Design goals:
- Always compute pseudobatch transform (pseudobatch concentration) and
  correction terms from physical event semantics.
- Avoid dense-grid pseudo-events from interpolation artifacts.
- Fit:
    - pseudobatch concentration: smoothing TimeSeries spline where possible
    - ADF: exact TimeSeries pieces with left-continuous jumps
    - feed_correction: exact TimeSeries pieces with left-continuous jumps

Scope: pseudobatch normalization only supports Inflow and discrete Outflow
(sampling) volume changes. Its exact closed-form ADF construction assumes
reactor volume only grows from Inflows; a continuous Outflow (perfusion,
continuous harvest/bleed, retention or not) makes the required ADF
growth-rate ODE non-polynomial (it needs 1/V(t) where V(t) is a genuine
cubic once volume can also shrink continuously), so it cannot be represented
exactly. ``build_pseudobatch_transform``/``build_pseudobatch_inputs`` raise
``NotImplementedError`` for any process containing a continuous Outflow
rather than silently producing wrong numbers.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy import interpolate

from .dataclasses import (
    BioProcess,
    DiscreteEvents,
    Inflow,
    Outflow,
    PseudobatchTransform,
    StaticVariable,
    TimeSeries,
)
from .smoothing import (
    _DEFAULT_MIN_SAMPLES_FOR_ADAPTIVE_KNOTS,
    Monotone,
    fit_smoothing,
)
from .time_series import PPoly, spline_ops

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_CONSTANT_SPLINE_DT = 1e-6
_IS_CONSTANT_ABS_TOL = 1e-8
_IS_CONSTANT_REL_TOL = 1e-4
_JUMP_VALUE_ABS_TOL = 1e-12
_FLOAT_EQ_ATOL = 1e-12
_FLOAT32_TOL_MULTIPLIER = 64.0
_ADF_MIN_FOR_DIVISION = 1e-12
_MIN_REACTOR_VOLUME = 1e-10
_MIN_SMOOTHING_BSPLINE_SAMPLES = 4


# ===========================================================================
# Core spline infrastructure (fitting, evaluation, segmentation)
# ===========================================================================


def _has_spline_state(ts: TimeSeries) -> bool:
    """Return True when a TimeSeries contains spline coefficients."""
    return (
        getattr(ts, "breaks", None) is not None
        and getattr(ts, "coeffs", None) is not None
    )


def _has_discrete_samples(ts: TimeSeries) -> bool:
    """Return True when a TimeSeries contains sample grids."""
    return (
        getattr(ts, "times", None) is not None
        and getattr(ts, "values", None) is not None
    )


def _series_reference_times(ts: TimeSeries) -> jnp.ndarray:
    """Return a representative grid for a TimeSeries."""
    if _has_discrete_samples(ts):
        return jnp.asarray(ts.times, dtype=float)
    if _has_spline_state(ts):
        return jnp.asarray(ts.breaks, dtype=float)
    raise ValueError("TimeSeries must provide discrete samples or spline state")


def _evaluate_timeseries_on_grid(ts: TimeSeries, grid: jnp.ndarray) -> jnp.ndarray:
    """Evaluate a TimeSeries on a target grid with spline-first semantics."""
    t_grid = jnp.asarray(grid, dtype=float)
    if _has_spline_state(ts) and hasattr(ts, "evaluate_many"):
        return jnp.asarray(ts.evaluate_many(t_grid), dtype=float)
    if _has_discrete_samples(ts):
        base_t = jnp.asarray(ts.times, dtype=float)
        base_v = jnp.asarray(ts.values, dtype=float)
        return jnp.interp(t_grid, base_t, base_v, left=base_v[0], right=base_v[-1])
    raise ValueError(
        "TimeSeries cannot be evaluated without spline or discrete samples"
    )


def _adf_for_division(adf: jnp.ndarray) -> jnp.ndarray:
    """Fail fast when ADF is too close to zero before division."""
    adf_arr = jnp.asarray(adf)
    return eqx.error_if(
        adf_arr,
        jnp.any(jnp.abs(adf_arr) <= _ADF_MIN_FOR_DIVISION),
        "Pseudobatch ADF reached zero or near-zero; reactor volume/sample "
        "compensation is physically invalid.",
    )


def _forward_pseudobatch_concentration(
    real_concentration: jnp.ndarray,
    adf: jnp.ndarray,
    feed_correction: jnp.ndarray,
) -> jnp.ndarray:
    """Canonical forward pseudobatch transform: `c* = c * ADF - fc`."""
    return jnp.asarray(real_concentration) * jnp.asarray(adf) - jnp.asarray(
        feed_correction
    )


def _inverse_pseudobatch_concentration(
    c_star: jnp.ndarray,
    adf: jnp.ndarray,
    feed_correction: jnp.ndarray,
) -> jnp.ndarray:
    """Canonical inverse pseudobatch transform: `c = (c* + fc) / ADF`."""
    adf_safe = _adf_for_division(adf)
    return (jnp.asarray(c_star) + jnp.asarray(feed_correction)) / adf_safe


def _inverse_pseudobatch_derivative(
    c_star: jnp.ndarray,
    feed_correction: jnp.ndarray,
    dc_star_dt: jnp.ndarray,
    dfc_dt: jnp.ndarray,
    adf: jnp.ndarray,
    dadf_dt: jnp.ndarray,
) -> jnp.ndarray:
    """Canonical smooth-segment derivative of the inverse pseudobatch transform."""
    adf_safe = _adf_for_division(adf)
    c_real = (jnp.asarray(c_star) + jnp.asarray(feed_correction)) / adf_safe
    return (
        jnp.asarray(dc_star_dt) + jnp.asarray(dfc_dt) - c_real * jnp.asarray(dadf_dt)
    ) / adf_safe


def _require_reactor_volume_scalar(volume: float, *, context: str) -> float:
    """Python-side reactor-volume invariant check."""
    volume_float = float(volume)
    if volume_float <= _MIN_REACTOR_VOLUME:
        raise ValueError(f"{context} reached zero or near-zero reactor volume.")
    return volume_float


def _require_volume_piece_above_threshold(
    coeff_row: np.ndarray,
    width: float,
    *,
    context: str,
) -> None:
    """Fail if a local cubic reactor-volume piece crosses the volume floor."""
    a, b, c, d = np.asarray(coeff_row, dtype=np.float64)
    candidates = [0.0, float(width)]
    derivative_roots = np.roots(np.asarray([3.0 * d, 2.0 * c, b], dtype=np.float64))
    for root in derivative_roots:
        if abs(root.imag) <= _FLOAT_EQ_ATOL:
            t = float(root.real)
            if 0.0 <= t <= width:
                candidates.append(t)
    values = [a + b * t + c * (t**2) + d * (t**3) for t in candidates]
    if min(values) <= _MIN_REACTOR_VOLUME:
        raise ValueError(f"{context} reached zero or near-zero reactor volume.")


def _timeseries_interp_mode(series: TimeSeries, default: str) -> str:
    """Return the interpolation mode encoded on a transform TimeSeries."""
    metadata = series.metadata if isinstance(series.metadata, dict) else {}
    return str(metadata.get("interp", default))


def _timeseries_jump_values(series: TimeSeries) -> jnp.ndarray:
    """Return jump magnitudes encoded on a transform TimeSeries."""
    metadata = series.metadata if isinstance(series.metadata, dict) else {}
    jump_values = metadata.get("jump_values", [])
    jump_values = jnp.asarray(jump_values, dtype=float)
    jump_times = jnp.asarray(series.jump_times, dtype=float)
    if jump_values.shape[0] != jump_times.shape[0]:
        raise ValueError(
            "Transform TimeSeries jump_values metadata must align with jump_times."
        )
    return jump_values


def detect_discrete_state_events(process: BioProcess) -> DiscreteEvents:
    """Detect discrete event times from non-continuous VolumeChanges.

    Args:
        process: A BioProcess whose ``volume.volume_changes`` may contain
            discrete (``is_continuous=False``) entries.

    Returns:
        Sorted, unique event times and optional labels.
    """
    times: list = []
    labels: list = []
    for vc_name, vc in process.volume.volume_changes.items():
        if not vc.is_continuous:
            tp = jnp.asarray(vc.values.times).tolist()
            times.extend(tp)
            labels.extend([vc_name] * len(tp))

    if not times:
        return DiscreteEvents(times=jnp.zeros(0))

    order = jnp.argsort(jnp.array(times))
    sorted_times = jnp.array(times)[order]
    sorted_labels = [labels[int(i)] for i in order]
    unique_times, unique_idx = jnp.unique(sorted_times, return_index=True)
    unique_labels = [sorted_labels[int(i)] for i in unique_idx]

    return DiscreteEvents(
        times=jnp.array(unique_times),
        labels=unique_labels,
    )


def make_segment_boundaries(
    t_min: float, t_max: float, event_times: jnp.ndarray
) -> jnp.ndarray:
    """Return segment boundaries ``[t_min, ...events..., t_max]``.

    Only events strictly inside ``(t_min, t_max)`` are included.
    The result is a strictly-increasing array.
    """
    ev = jnp.asarray(event_times, dtype=float)
    interior = ev[(ev > t_min) & (ev < t_max)]
    boundaries = jnp.unique(
        jnp.concatenate([jnp.array([t_min]), interior, jnp.array([t_max])])
    )
    return boundaries


def split_timeseries(ts: TimeSeries, boundaries: jnp.ndarray) -> list[TimeSeries]:
    """Split *ts* into segments defined by *boundaries*.

    Points that fall exactly on a boundary belong to both adjacent segments
    (duplicated at split point) to ensure each segment covers its endpoints.
    """
    t = jnp.asarray(ts.times)
    v = jnp.asarray(ts.values)
    order = jnp.argsort(t)
    t = t[order]
    v = v[order]

    segments: list[TimeSeries] = []
    for i in range(len(boundaries) - 1):
        lo, hi = boundaries[i], boundaries[i + 1]
        mask = (t >= lo) & (t <= hi)
        seg_t = t[mask]
        seg_v = v[mask]
        _, idx = jnp.unique(seg_t, return_index=True)
        seg_t = seg_t[idx]
        seg_v = seg_v[idx]
        segments.append(
            TimeSeries(
                times=jnp.array(seg_t),
                values=jnp.array(seg_v),
            )
        )
    return segments


def _fit_smoothing_segment(
    x: jnp.ndarray,
    y: jnp.ndarray,
    *,
    s: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Fit a SciPy smoothing B-spline and return power-basis arrays."""

    if len(x) < _MIN_SMOOTHING_BSPLINE_SAMPLES:
        return _fit_interp_segment(x, y)

    degree = 3
    bspline = interpolate.make_splrep(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        s=s,
        k=degree,
    )
    poly = PPoly.from_scipy_ppoly(interpolate.PPoly.from_spline(bspline))
    return jnp.asarray(poly.breaks, dtype=float), jnp.asarray(poly.coeffs, dtype=float)


def _fit_interp_segment(
    x: jnp.ndarray, y: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Fit an interpolating natural cubic segment in power-basis form."""
    x_unique, y_unique = _prepare_knots(x, y)
    ppoly = interpolate.CubicSpline(
        np.asarray(x_unique, dtype=np.float64),
        np.asarray(y_unique, dtype=np.float64),
        bc_type="natural",
        extrapolate=True,
    )
    poly = PPoly.from_scipy_ppoly(ppoly)
    return jnp.asarray(poly.breaks, dtype=float), jnp.asarray(poly.coeffs, dtype=float)


def _combine_segment_splines(
    segment_splines: list[tuple[jnp.ndarray, jnp.ndarray]],
    boundaries: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Flatten per-segment power-basis splines into TimeSeries arrays."""
    all_breaks: list[np.ndarray] = []
    all_coeffs: list[np.ndarray] = []
    segment_starts: list[int] = []
    piece_cursor = 0

    boundary_arr = jnp.asarray(boundaries, dtype=float)

    for seg_idx, (seg_breaks, seg_coeffs) in enumerate(segment_splines):
        if seg_coeffs.shape[0] == 0:
            continue

        seg_start = float(boundary_arr[seg_idx])
        seg_end = float(boundary_arr[seg_idx + 1])
        interior_breaks = [
            float(b)
            for b in np.asarray(seg_breaks[1:-1], dtype=np.float64)
            if seg_start < float(b) < seg_end
        ]
        target_breaks = jnp.asarray(
            [seg_start, *interior_breaks, seg_end],
            dtype=float,
        )
        target_coeffs = spline_ops.rebase_to_breaks(
            jnp.asarray(seg_breaks, dtype=float),
            jnp.asarray(seg_coeffs, dtype=float),
            target_breaks,
        )

        segment_starts.append(piece_cursor)
        piece_cursor += int(target_coeffs.shape[0])
        if not all_breaks:
            all_breaks.append(np.asarray(target_breaks, dtype=np.float64))
        else:
            if np.isclose(all_breaks[-1][-1], float(target_breaks[0])):
                all_breaks.append(np.asarray(target_breaks[1:], dtype=np.float64))
            else:
                all_breaks.append(np.asarray(target_breaks, dtype=np.float64))
        all_coeffs.append(np.asarray(target_coeffs, dtype=np.float64))

    if not all_coeffs:
        raise ValueError("No valid spline pieces found while fitting TimeSeries")

    return (
        jnp.asarray(np.concatenate(all_breaks, axis=0), dtype=float),
        jnp.asarray(np.concatenate(all_coeffs, axis=0), dtype=float),
        jnp.asarray(segment_starts, dtype=jnp.int32),
    )


def fit_timeseries_spline(
    ts: TimeSeries,
    *,
    boundaries: jnp.ndarray | None = None,
    smoothing_s: float = 0.0,
) -> TimeSeries:
    """Fit segmented spline state onto a TimeSeries.

    Segments with at least four points use SciPy's cubic smoothing B-spline
    path. ``smoothing_s=0`` makes that path exact/interpolating. Shorter
    segments fall back to an interpolating natural CubicSpline because cubic
    smoothing B-splines require at least four samples.

    Each segment is fitted on its own, so the value can step at the interior
    ``boundaries``; the result lists them as ``jump_times``. The input's
    ``jump_times`` and ``kink_times`` are not used.
    """
    t_arr = jnp.asarray(ts.times)
    v_arr = jnp.asarray(ts.values)

    order = jnp.argsort(t_arr)
    t_arr = t_arr[order]
    v_arr = v_arr[order]
    _, uidx = jnp.unique(t_arr, return_index=True)
    t_arr = t_arr[uidx]
    v_arr = v_arr[uidx]

    if boundaries is None:
        boundaries = jnp.array([t_arr[0], t_arr[-1]])

    segments = split_timeseries(
        TimeSeries(times=jnp.array(t_arr), values=jnp.array(v_arr)),
        boundaries,
    )
    actual_n_segments = len(segments)

    segment_splines: list[tuple[jnp.ndarray, jnp.ndarray]] = []
    segment_fit_strategies: list[str] = []

    for seg in segments:
        seg_t = jnp.asarray(seg.times)
        seg_v = jnp.asarray(seg.values)
        n_pts = len(seg_t)

        if n_pts == 0:
            raise ValueError("Spline segment has no samples; adjust boundaries.")
        if n_pts == 1:
            seg_t = jnp.array([seg_t[0], seg_t[0] + _CONSTANT_SPLINE_DT])
            seg_v = jnp.array([seg_v[0], seg_v[0]])
            segment_splines.append(_fit_interp_segment(seg_t, seg_v))
            segment_fit_strategies.append("cubic_interp")
            continue

        if n_pts >= _MIN_SMOOTHING_BSPLINE_SAMPLES:
            segment_spline = _fit_smoothing_segment(seg_t, seg_v, s=smoothing_s)
            segment_fit_strategies.append("smoothing_bspline")
        else:
            segment_spline = _fit_interp_segment(seg_t, seg_v)
            segment_fit_strategies.append("cubic_interp")

        segment_splines.append(segment_spline)

    breaks, coeffs, segment_start_piece_idx = _combine_segment_splines(
        segment_splines, boundaries
    )

    unique_strategies = set(segment_fit_strategies)
    fit_strategy = segment_fit_strategies[0] if len(unique_strategies) == 1 else "mixed"
    used_smoothing_fit = "smoothing_bspline" in unique_strategies
    metadata = {
        "smoothing_s": float(smoothing_s),
        "actual_segments": int(actual_n_segments),
        "fit_strategy": fit_strategy,
        "fit_strategies": segment_fit_strategies,
        "segment_boundaries": np.asarray(boundaries, dtype=float).tolist(),
    }
    if used_smoothing_fit:
        metadata["smoothing_storage"] = "direct_power_basis"
        metadata["smoothing_bc_type"] = "not-a-knot"
        metadata["interp_segment_bc_type"] = "natural"

    return TimeSeries(
        times=jnp.asarray(t_arr, dtype=float),
        values=jnp.asarray(v_arr, dtype=float),
        jump_times=breaks[segment_start_piece_idx[1:]],
        breaks=breaks,
        coeffs=coeffs,
        segment_start_piece_idx=segment_start_piece_idx,
        continuity_side="right",
        metadata=metadata,
    )


def fit_smoothing_spline(
    ts: TimeSeries,
    *,
    s: float,
    degree: int = 3,
    monotone: Monotone | Sequence[Monotone | None] | None = None,
    max_knots: int | None = None,
    min_samples_for_adaptive_knots: int = _DEFAULT_MIN_SAMPLES_FOR_ADAPTIVE_KNOTS,
    pin_endpoints: bool = False,
) -> TimeSeries:
    """Fit a smoothing spline with fixed jumps and kinks to a series' samples.

    Thin `TimeSeries` wrapper around `hybrax.format.smoothing.fit_smoothing`,
    which documents the model, the arguments and the knot selection. The samples
    are `ts.times`/`ts.values`, the jumps are `ts.jump_times` (value and
    derivatives jump there) and the kinks are `ts.kink_times` (value continuous,
    slope steps there). To fit with other jumps or kinks, set them on the input
    series. A degree-1 fit lists every interior knot that is not a jump as a
    kink too, so refitting its result keeps all those corners: to change the
    budget, refit the original series (or clear `kink_times`). `s` is the
    total sum of squared residuals over all samples, about `n * sigma**2` for
    noise standard deviation `sigma`.

    Example::

        fitted = fit_smoothing_spline(volume, s=len(volume.times) * 0.5**2)
        rate = fitted.deriv()

    Returns:
        A new TimeSeries with the same samples, jumps and `derived` flag, the
        fit's kinks (`SmoothingFit.kink_times`), the fitted spline (continuity
        side `"right"`, one segment per jump) and the fit details under the
        `"smoothing_fit"` metadata key: `s`, `ssr`, `interior_knots`,
        `degree`, `monotone` and `pin_endpoints`. Input metadata is discarded.

    Raises:
        ValueError: For invalid input, a monotone budget below the isotonic
            lower bound (see `fit_smoothing`), or if `ts.continuity_side` is
            not `"right"`, since samples at a jump time belong to the right
            side.
        RuntimeError: If the fit cannot meet `s` on its final knots, or if a
            Clarabel solve fails (see `fit_smoothing`).
    """
    if ts.continuity_side != "right":
        raise ValueError("fit_smoothing_spline requires continuity_side 'right'.")
    fit = fit_smoothing(
        np.asarray(ts.times),
        np.asarray(ts.values),
        s=s,
        jump_times=np.asarray(ts.jump_times),
        kink_times=np.asarray(ts.kink_times),
        degree=degree,
        monotone=monotone,
        max_knots=max_knots,
        min_samples_for_adaptive_knots=min_samples_for_adaptive_knots,
        pin_endpoints=pin_endpoints,
    )
    return TimeSeries(
        times=ts.times,
        values=ts.values,
        derived=ts.derived,
        jump_times=ts.jump_times,
        kink_times=fit.kink_times,
        breaks=jnp.asarray(fit.breaks, dtype=jnp.float64),
        coeffs=jnp.asarray(fit.coeffs, dtype=jnp.float64),
        segment_start_piece_idx=jnp.asarray(
            fit.segment_start_piece_idx, dtype=jnp.int32
        ),
        continuity_side="right",
        metadata={
            "smoothing_fit": {
                "s": fit.s,
                "ssr": fit.ssr,
                "interior_knots": fit.interior_knots,
                "degree": fit.degree,
                "monotone": (
                    monotone
                    if monotone is None or isinstance(monotone, str)
                    else list(monotone)
                ),
                "pin_endpoints": pin_endpoints,
            }
        },
    )


def _ppoly_from_spline_state(rep: TimeSeries) -> PPoly:
    """Return stored TimeSeries power-basis spline state as owned PPoly."""
    if not _has_spline_state(rep):
        raise ValueError("spline representation required")
    poly = rep.poly
    if poly is None:
        raise ValueError("spline representation required")
    return poly


def make_constant_spline(
    value: float,
    t_min: float,
    t_max: float,
) -> TimeSeries:
    """Create a constant spline-backed TimeSeries over [t_min, t_max]."""
    series = fit_timeseries_spline(
        TimeSeries(
            times=jnp.asarray([t_min, t_max], dtype=float),
            values=jnp.asarray([value, value], dtype=float),
        )
    )
    metadata = dict(series.metadata or {})
    metadata["is_constant"] = True
    metadata["constant_value"] = float(value)
    return TimeSeries(
        times=series.times,
        values=series.values,
        jump_times=series.jump_times,
        derived=series.derived,
        continuity_side=series.continuity_side,
        breaks=series.breaks,
        coeffs=series.coeffs,
        segment_start_piece_idx=series.segment_start_piece_idx,
        metadata=metadata,
    )


def _is_near_constant(values: jnp.ndarray) -> bool:
    """Return True when the series is effectively constant."""
    values = jnp.asarray(values, dtype=float)
    span = float(jnp.max(values) - jnp.min(values))
    scale = max(1.0, float(jnp.max(jnp.abs(values))))
    return span <= max(_IS_CONSTANT_ABS_TOL, _IS_CONSTANT_REL_TOL * scale)


_evaluate_piece_batched = jax.jit(jax.vmap(spline_ops.evaluate_piece))


def _break_values_from_coeffs(
    breaks: jnp.ndarray,
    coeffs: jnp.ndarray,
    *,
    continuity_side: str,
) -> jnp.ndarray:
    """Return representative values at breaks for metadata/sample payloads."""
    breaks_j = jnp.asarray(breaks, dtype=float)
    coeffs_j = jnp.asarray(coeffs, dtype=float)
    if continuity_side == "left":
        widths = breaks_j[1:] - breaks_j[:-1]
        evaluated = _evaluate_piece_batched(coeffs_j, widths)
        return jnp.concatenate([coeffs_j[:1, 0], evaluated])
    width = breaks_j[-1:] - breaks_j[-2:-1]
    last = _evaluate_piece_batched(coeffs_j[-1:], width)
    return jnp.concatenate([coeffs_j[:, 0], last])


def _piecewise_polynomial_timeseries(
    breaks: jnp.ndarray,
    coeffs: jnp.ndarray,
    *,
    continuity_side: str = "left",
    times: jnp.ndarray | None = None,
    values: jnp.ndarray | None = None,
    jump_times: jnp.ndarray | None = None,
    metadata: dict | None = None,
) -> TimeSeries:
    """Build a spline-backed TimeSeries with exact local polynomial coeffs.

    The result is marked `derived`: these pseudobatch helper traces have one
    segment and may step at their `jump_times` and elsewhere, so the format
    validators' break check must skip them.
    """
    breaks = jnp.asarray(breaks, dtype=float)
    coeffs = jnp.asarray(coeffs, dtype=float)
    if times is None:
        times = breaks
    if values is None:
        values = _break_values_from_coeffs(
            breaks, coeffs, continuity_side=continuity_side
        )
    if jump_times is None:
        jump_times = jnp.zeros(0, dtype=float)
    return TimeSeries(
        times=jnp.asarray(times, dtype=float),
        values=jnp.asarray(values, dtype=float),
        jump_times=jnp.asarray(jump_times, dtype=float),
        derived=True,
        breaks=breaks,
        coeffs=coeffs,
        segment_start_piece_idx=jnp.asarray([0], dtype=jnp.int32),
        continuity_side=continuity_side,
        metadata=dict(metadata or {}),
    )


def _constant_timeseries(
    value: float,
    t_start: float,
    t_end: float,
    *,
    continuity_side: str = "left",
    metadata: dict | None = None,
) -> TimeSeries:
    """Build an exact constant TimeSeries over ``[t_start, t_end]``."""
    end = float(t_end)
    if end <= float(t_start):
        end = float(t_start) + _CONSTANT_SPLINE_DT
    breaks = jnp.asarray([float(t_start), end], dtype=float)
    coeffs = jnp.asarray([[float(value), 0.0, 0.0, 0.0]], dtype=float)
    ts_metadata = dict(metadata or {})
    ts_metadata.setdefault("interp", "constant")
    return _piecewise_polynomial_timeseries(
        breaks,
        coeffs,
        continuity_side=continuity_side,
        metadata=ts_metadata,
    )


def _piecewise_constant_from_intervals(
    breaks: jnp.ndarray,
    interval_values: jnp.ndarray,
    *,
    continuity_side: str = "left",
    jump_times: jnp.ndarray | None = None,
    metadata: dict | None = None,
) -> TimeSeries:
    """Build an exact piecewise-constant TimeSeries from interval values."""
    values = jnp.asarray(interval_values, dtype=float)
    zeros = jnp.zeros_like(values)
    coeffs = jnp.stack([values, zeros, zeros, zeros], axis=1)
    ts_metadata = dict(metadata or {})
    ts_metadata.setdefault("interp", "piecewise_constant")
    return _piecewise_polynomial_timeseries(
        breaks,
        coeffs,
        continuity_side=continuity_side,
        jump_times=jump_times,
        metadata=ts_metadata,
    )


def _linear_coeffs_from_samples_on_breaks(
    series: TimeSeries,
    breaks: jnp.ndarray,
) -> jnp.ndarray:
    """Represent a sample-only TimeSeries as linear pieces on ``breaks``."""
    if series.times is None or series.values is None:
        raise ValueError("sample-based linear TimeSeries requires times and values")
    base_t, base_v = _prepare_knots(series.times, series.values)
    y = jnp.interp(breaks, base_t, base_v, left=base_v[0], right=base_v[-1])
    dx = jnp.diff(breaks)
    slope = jnp.diff(y) / jnp.maximum(dx, _CONSTANT_SPLINE_DT)
    zeros = jnp.zeros_like(slope)
    return jnp.stack([y[:-1], slope, zeros, zeros], axis=1)


def _series_coeffs_on_breaks(series: TimeSeries, breaks: jnp.ndarray) -> jnp.ndarray:
    """Express ``series`` exactly or linearly on a canonical break grid."""
    if _has_spline_state(series):
        return spline_ops.rebase_to_breaks(series.breaks, series.coeffs, breaks)
    if _has_discrete_samples(series):
        return _linear_coeffs_from_samples_on_breaks(series, breaks)
    raise ValueError("TimeSeries must provide spline state or discrete samples")


def _feed_concentration_for_species(
    vc: Inflow,
    species_name: str,
) -> float:
    """Return static feed concentration for ``species_name`` or fail fast."""
    if vc.feed_medium is None or species_name not in vc.feed_medium.components:
        return 0.0
    concentration = vc.feed_medium.components[species_name].concentration
    if not isinstance(concentration, StaticVariable):
        raise NotImplementedError(
            "Pseudobatch feed correction currently requires static feed "
            f"concentration for species {species_name!r} in feed {vc.name!r}."
        )
    return float(concentration.value)


def _canonical_pseudobatch_breaks(
    process: BioProcess,
    meas_times: jnp.ndarray,
) -> jnp.ndarray:
    """Collect exact process, measurement, feed, and event breakpoints."""
    t_start = float(process.time_axis.start)
    t_end = float(process.time_axis.end)
    points: list[float] = [t_start, t_end]
    points.extend(float(t) for t in np.asarray(meas_times, dtype=float))
    for vc in process.volume.volume_changes.values():
        values = vc.values
        if _has_spline_state(values):
            points.extend(float(t) for t in np.asarray(values.breaks, dtype=float))
        if _has_discrete_samples(values):
            points.extend(float(t) for t in np.asarray(values.times, dtype=float))
    in_domain = [t for t in points if t_start <= t <= t_end]
    breaks = np.asarray(sorted(set(in_domain)), dtype=np.float64)
    if breaks.size < 2:
        breaks = np.asarray([t_start, t_start + _CONSTANT_SPLINE_DT], dtype=np.float64)
    return jnp.asarray(breaks, dtype=float)


def _discrete_volume_events(process: BioProcess, species_name: str) -> dict:
    """Aggregate exact sample and bolus deltas by event timestamp."""
    events: dict[float, dict[str, list]] = {}
    for vc_name, vc in process.volume.volume_changes.items():
        if vc.is_continuous:
            continue
        if vc.values.times is None or vc.values.values is None:
            raise ValueError(f"Discrete volume change {vc_name!r} needs samples")
        for t_ev, delta_v in zip(vc.values.times, vc.values.values):
            t_key = float(t_ev)
            record = events.setdefault(t_key, {"samples": [], "boluses": []})
            if isinstance(vc, Outflow):
                record["samples"].append((vc_name, float(delta_v)))
            elif isinstance(vc, Inflow):
                record["boluses"].append(
                    (
                        vc_name,
                        float(delta_v),
                        _feed_concentration_for_species(vc, species_name),
                    )
                )
    return events


def _jump_values_from_series(series: TimeSeries) -> jnp.ndarray:
    """Compute jump magnitudes from right-minus-left side evaluation."""
    jump_times = jnp.asarray(series.jump_times, dtype=float)
    if jump_times.size == 0:
        return jnp.zeros(0, dtype=float)
    right = series.evaluate_many(jump_times, side="right")
    left = series.evaluate_many(jump_times, side="left")
    return jnp.asarray(right - left, dtype=float)


def _timeseries_base_values_without_jumps(series: TimeSeries) -> jnp.ndarray:
    """Return sample values with left-continuous jump offsets removed."""
    if series.times is None or series.values is None:
        return jnp.zeros(0, dtype=float)
    values = jnp.asarray(series.values, dtype=float)
    jump_times = jnp.asarray(series.jump_times, dtype=float)
    if jump_times.size == 0:
        return values
    jump_values = _timeseries_jump_values(series)
    jump_cumsum = jnp.concatenate(
        [jnp.asarray([0.0], dtype=float), jnp.cumsum(jump_values)]
    )
    idx = jnp.searchsorted(
        jump_times, jnp.asarray(series.times, dtype=float), side="left"
    )
    return values - jump_cumsum[idx]


def _series_jump_times_and_values(
    series: TimeSeries,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return jump metadata, adding exact-start boundary jump when needed."""
    jump_times = jnp.asarray(series.jump_times, dtype=float)
    jump_values = _timeseries_jump_values(series)
    metadata = series.metadata if isinstance(series.metadata, dict) else {}
    if (
        "boundary_start_value" in metadata
        and series.breaks is not None
        and series.coeffs is not None
    ):
        start = jnp.asarray(series.breaks[0], dtype=float)
        pre = jnp.asarray(float(metadata["boundary_start_value"]), dtype=float)
        post = series.evaluate(start, side="right")
        delta = post - pre
        has_start = bool(jnp.any(jump_times == start)) if jump_times.size > 0 else False
        if (not has_start) and abs(float(delta)) > _JUMP_VALUE_ABS_TOL:
            jump_times = jnp.concatenate([jnp.asarray([start]), jump_times])
            jump_values = jnp.concatenate([jnp.asarray([delta]), jump_values])
    if jump_times.size == 0:
        return jump_times, jump_values
    order = jnp.argsort(jump_times)
    jump_times = jump_times[order]
    jump_values = jump_values[order]
    unique_times, inverse = jnp.unique(jump_times, return_inverse=True)
    aggregated = jnp.zeros(unique_times.shape[0], dtype=jump_values.dtype)
    aggregated = aggregated.at[inverse].add(jump_values)
    return unique_times, aggregated


def _evaluate_many_with_boundary_start(
    series: TimeSeries,
    times: jnp.ndarray,
    *,
    side: str = "left",
) -> jnp.ndarray:
    """Evaluate a TimeSeries, honoring optional exact-start pre-event metadata."""
    times_arr = jnp.asarray(times, dtype=float)
    values = series.evaluate_many(times_arr, side=side)
    metadata = series.metadata if isinstance(series.metadata, dict) else {}
    if "boundary_start_value" not in metadata or series.breaks is None:
        return values
    start = jnp.asarray(series.breaks[0], dtype=times_arr.dtype)
    mask = times_arr == start
    boundary = jnp.asarray(float(metadata["boundary_start_value"]), dtype=values.dtype)
    return jnp.where(mask, boundary, values)


def _evaluate_with_boundary_start(
    series: TimeSeries,
    t: jnp.ndarray,
    *,
    side: str = "left",
) -> jnp.ndarray:
    """Evaluate one point, honoring optional exact-start pre-event metadata."""
    value = series.evaluate(t, side=side)
    metadata = series.metadata if isinstance(series.metadata, dict) else {}
    if "boundary_start_value" not in metadata or series.breaks is None:
        return value
    boundary = jnp.asarray(float(metadata["boundary_start_value"]), dtype=value.dtype)
    return jnp.where(t == series.breaks[0], boundary, value)


def _build_direct_pseudobatch_series(
    process: BioProcess,
    species_name: str,
    meas_times: jnp.ndarray,
) -> dict[str, Any]:
    """Build physical pseudobatch transform quantities as exact TimeSeries."""
    breaks = _canonical_pseudobatch_breaks(process, meas_times)
    breaks_np = np.asarray(breaks, dtype=np.float64)
    n_pieces = breaks_np.size - 1
    V_init = float(process.volume.initial_volume)
    _require_reactor_volume_scalar(V_init, context="initial reactor volume")

    continuous_feed_coeffs: dict[str, jnp.ndarray] = {}
    feed_concentrations: dict[str, float] = {}
    feed_stream_names: list[str] = []
    continuous_volume_coeffs = jnp.zeros((n_pieces, 4), dtype=float)

    for vc_name, vc in process.volume.volume_changes.items():
        if not isinstance(vc, Inflow):
            continue
        feed_stream_names.append(vc_name)
        feed_concentrations[vc_name] = _feed_concentration_for_species(vc, species_name)
        if vc.is_continuous:
            coeffs = _series_coeffs_on_breaks(vc.values, breaks)
            continuous_feed_coeffs[vc_name] = coeffs
            continuous_volume_coeffs = continuous_volume_coeffs + coeffs

    events = _discrete_volume_events(process, species_name)
    discrete_feed_names = [
        name
        for name, vc in process.volume.volume_changes.items()
        if isinstance(vc, Inflow) and not vc.is_continuous
    ]
    discrete_feed_current = {name: 0.0 for name in discrete_feed_names}
    discrete_feed_interval_values = {
        name: np.zeros(n_pieces, dtype=np.float64) for name in discrete_feed_names
    }

    reactor_coeffs = np.array(continuous_volume_coeffs, dtype=np.float64, copy=True)
    sample_comp_values = np.zeros(n_pieces, dtype=np.float64)
    adf_coeffs = np.zeros((n_pieces, 4), dtype=np.float64)
    feed_corr_coeffs = np.zeros((n_pieces, 4), dtype=np.float64)

    discrete_volume_delta = 0.0
    sample_compensation = 1.0
    feed_corr_current = 0.0
    feed_corr_jump_times: list[float] = []
    feed_corr_jump_values: list[float] = []

    boundary_volume = V_init
    if n_pieces > 0:
        boundary_volume += float(continuous_volume_coeffs[0, 0])
    _require_reactor_volume_scalar(
        boundary_volume,
        context="pseudobatch boundary reactor volume",
    )
    boundary_sample_comp = sample_compensation
    boundary_adf = boundary_volume * boundary_sample_comp / V_init
    boundary_feed_corr = feed_corr_current

    for i, t_i in enumerate(breaks_np[:-1]):
        event = events.get(float(t_i))
        continuous_at_break = float(continuous_volume_coeffs[i, 0])
        if event is not None:
            sample_delta = sum(delta for _, delta in event["samples"])
            if sample_delta != 0.0:
                v_before_sample = V_init + continuous_at_break + discrete_volume_delta
                v_after_sample = v_before_sample + sample_delta
                _require_reactor_volume_scalar(
                    v_before_sample,
                    context="pre-sampling reactor volume",
                )
                _require_reactor_volume_scalar(
                    v_after_sample,
                    context="post-sampling reactor volume",
                )
                sample_compensation *= v_before_sample / v_after_sample
                discrete_volume_delta += sample_delta

            for vc_name, delta_v, c_feed in event["boluses"]:
                v_after_bolus = (
                    V_init + continuous_at_break + discrete_volume_delta + delta_v
                )
                _require_reactor_volume_scalar(
                    v_after_bolus,
                    context="post-bolus reactor volume",
                )
                delta_fc = sample_compensation * delta_v * c_feed / V_init
                if delta_fc != 0.0:
                    feed_corr_jump_times.append(float(t_i))
                    feed_corr_jump_values.append(delta_fc)
                feed_corr_current += delta_fc
                discrete_volume_delta += delta_v
                if vc_name in discrete_feed_current:
                    discrete_feed_current[vc_name] += delta_v

        vol_coeff = np.asarray(continuous_volume_coeffs[i], dtype=np.float64).copy()
        vol_coeff[0] += V_init + discrete_volume_delta
        _require_volume_piece_above_threshold(
            vol_coeff,
            breaks_np[i + 1] - breaks_np[i],
            context="pseudobatch reactor volume spline",
        )
        reactor_coeffs[i] = vol_coeff
        sample_comp_values[i] = sample_compensation
        adf_coeffs[i] = vol_coeff * (sample_compensation / V_init)

        fc_coeff = np.asarray([feed_corr_current, 0.0, 0.0, 0.0], dtype=np.float64)
        for vc_name, coeffs in continuous_feed_coeffs.items():
            scale = sample_compensation * feed_concentrations[vc_name] / V_init
            fc_coeff[1:] += scale * np.asarray(coeffs[i], dtype=np.float64)[1:]
        feed_corr_coeffs[i] = fc_coeff

        width = breaks_np[i + 1] - breaks_np[i]
        a_fc, b_fc, c_fc, d_fc = fc_coeff
        feed_corr_current = float(a_fc + width * (b_fc + width * (c_fc + width * d_fc)))
        for vc_name in discrete_feed_names:
            discrete_feed_interval_values[vc_name][i] = discrete_feed_current[vc_name]

    event_times = np.asarray(sorted(events), dtype=np.float64)
    interior_event_times = event_times[
        (event_times > breaks_np[0]) & (event_times < breaks_np[-1])
    ]
    feed_corr_jump_times_arr = jnp.asarray(feed_corr_jump_times, dtype=float)

    reactor_volume_ts = _piecewise_polynomial_timeseries(
        breaks,
        jnp.asarray(reactor_coeffs, dtype=float),
        continuity_side="left",
        jump_times=jnp.asarray(interior_event_times, dtype=float),
        metadata={
            "interp": "piecewise_polynomial",
            "boundary_start_value": boundary_volume,
        },
    )
    sample_compensation_ts = _piecewise_constant_from_intervals(
        breaks,
        jnp.asarray(sample_comp_values, dtype=float),
        continuity_side="left",
        jump_times=jnp.asarray(interior_event_times, dtype=float),
        metadata={
            "interp": "piecewise_constant",
            "boundary_start_value": boundary_sample_comp,
        },
    )

    adf_ts = _piecewise_polynomial_timeseries(
        breaks,
        jnp.asarray(adf_coeffs, dtype=float),
        continuity_side="left",
        jump_times=jnp.asarray(interior_event_times, dtype=float),
        metadata={
            "interp": "piecewise_polynomial",
            "boundary_start_value": boundary_adf,
        },
    )
    adf_jump_values = _jump_values_from_series(adf_ts)
    adf_metadata = dict(adf_ts.metadata or {})
    adf_metadata["jump_values"] = np.asarray(adf_jump_values, dtype=float).tolist()
    adf_ts = _piecewise_polynomial_timeseries(
        adf_ts.breaks,
        adf_ts.coeffs,
        continuity_side="left",
        jump_times=adf_ts.jump_times,
        metadata=adf_metadata,
    )

    fc_metadata = {
        "interp": "piecewise_polynomial",
        "boundary_start_value": boundary_feed_corr,
        "jump_values": np.asarray(feed_corr_jump_values, dtype=float).tolist(),
    }
    feed_corr_ts = _piecewise_polynomial_timeseries(
        breaks,
        jnp.asarray(feed_corr_coeffs, dtype=float),
        continuity_side="left",
        jump_times=feed_corr_jump_times_arr,
        metadata=fc_metadata,
    )

    accumulated_feed_ts: dict[str, TimeSeries] = {}
    for vc_name in feed_stream_names:
        vc = process.volume.volume_changes[vc_name]
        if vc.is_continuous:
            coeffs = continuous_feed_coeffs[vc_name]
            accumulated_feed_ts[vc_name] = _piecewise_polynomial_timeseries(
                breaks,
                coeffs,
                continuity_side="left",
                metadata={"interp": "piecewise_polynomial"},
            )
        else:
            accumulated_feed_ts[vc_name] = _piecewise_constant_from_intervals(
                breaks,
                jnp.asarray(discrete_feed_interval_values[vc_name], dtype=float),
                continuity_side="left",
                jump_times=jnp.asarray(
                    [
                        t
                        for t, record in events.items()
                        if any(name == vc_name for name, _, _ in record["boluses"])
                    ],
                    dtype=float,
                ),
                metadata={"interp": "piecewise_constant"},
            )

    dense_times = breaks
    reactor_volume_dense = _evaluate_many_with_boundary_start(
        reactor_volume_ts, dense_times
    )
    sample_compensation_dense = _evaluate_many_with_boundary_start(
        sample_compensation_ts, dense_times
    )
    adf_dense = _evaluate_many_with_boundary_start(adf_ts, dense_times)
    feed_corr_dense = _evaluate_many_with_boundary_start(feed_corr_ts, dense_times)

    sample_volume_dense_np = np.zeros(breaks_np.shape[0], dtype=np.float64)
    for t_ev, record in events.items():
        sample_delta = sum(delta for _, delta in record["samples"])
        if sample_delta == 0.0:
            continue
        idx = np.where(breaks_np == float(t_ev))[0]
        if idx.size > 0:
            sample_volume_dense_np[int(idx[0])] += abs(sample_delta)

    accumulated_feed_dense_list = [
        _evaluate_many_with_boundary_start(accumulated_feed_ts[name], dense_times)
        for name in feed_stream_names
    ]
    if len(accumulated_feed_dense_list) == 0:
        accumulated_feed_dense = jnp.zeros_like(dense_times)
        concentration_in_feed = 0.0
    elif len(accumulated_feed_dense_list) == 1:
        accumulated_feed_dense = accumulated_feed_dense_list[0]
        concentration_in_feed = feed_concentrations[feed_stream_names[0]]
    else:
        accumulated_feed_dense = jnp.column_stack(accumulated_feed_dense_list)
        concentration_in_feed = jnp.asarray(
            [feed_concentrations[name] for name in feed_stream_names],
            dtype=float,
        )

    meas_np = np.asarray(meas_times, dtype=np.float64)
    meas_indices_np = np.asarray(
        [int(np.argmin(np.abs(breaks_np - float(mt)))) for mt in meas_np],
        dtype=np.int64,
    )
    meas_indices = jnp.asarray(meas_indices_np, dtype=int)
    has_discrete_feed = any(
        isinstance(vc, Inflow) and not vc.is_continuous
        for vc in process.volume.volume_changes.values()
    )

    return {
        "dense_times": dense_times,
        "meas_indices": meas_indices,
        "reactor_volume_ts": reactor_volume_ts,
        "sample_compensation_ts": sample_compensation_ts,
        "accumulated_feed_ts": accumulated_feed_ts,
        "adf_ts": adf_ts,
        "feed_corr_ts": feed_corr_ts,
        "reactor_volume_dense": reactor_volume_dense,
        "sample_volume_dense": jnp.asarray(sample_volume_dense_np, dtype=float),
        "accumulated_feed_dense": accumulated_feed_dense,
        "concentration_in_feed": concentration_in_feed,
        "adf_dense": adf_dense,
        "feed_corr_dense": feed_corr_dense,
        "sample_compensation_dense": sample_compensation_dense,
        "has_discrete_feed": has_discrete_feed,
    }


# ===========================================================================
# Pseudobatch transform pipeline
# ===========================================================================


def _prepare_knots(t: jnp.ndarray, y: jnp.ndarray):
    """Sort and deduplicate knots. Returns (t, y) with at least 2 points."""
    t = jnp.asarray(t, dtype=float)
    y = jnp.asarray(y, dtype=float)
    order = jnp.argsort(t)
    t, y = t[order], y[order]
    _, idx = jnp.unique(t, return_index=True)
    t, y = t[idx], y[idx]
    if len(t) < 2:
        t = jnp.array([t[0], t[0] + _CONSTANT_SPLINE_DT])
        y = jnp.array([y[0], y[0]])
    return jnp.asarray(t), jnp.asarray(y)


def make_cubic_ppoly(t: jnp.ndarray, y: jnp.ndarray, bc_type: str = "natural") -> PPoly:
    """Build a robust cubic PPoly from arrays. Ensures unique, sorted knots."""
    t, y = _prepare_knots(t, y)
    scipy_ppoly = interpolate.CubicSpline(
        np.asarray(t, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        bc_type=bc_type,
        extrapolate=True,
    )
    return PPoly.from_scipy_ppoly(scipy_ppoly)


def _reject_continuous_outflow(process: BioProcess) -> None:
    """Raise ``NotImplementedError`` if the process has a continuous Outflow.

    Pseudobatch's ADF is only exact when reactor volume grows from Inflows
    alone; a continuous Outflow (retention or not) breaks that assumption.
    See this module's docstring for why.
    """
    for vc_name, vc in process.volume.volume_changes.items():
        if isinstance(vc, Outflow) and vc.is_continuous:
            raise NotImplementedError(
                f"Pseudobatch normalization does not support continuous Outflows "
                f"(found {vc_name!r}, retention={vc.retention!r}). Its exact "
                "closed-form ADF construction assumes reactor volume only grows "
                "from Inflows; a continuous Outflow (perfusion, continuous "
                "harvest/bleed) would silently corrupt the transform regardless "
                "of retention. Only Inflow and discrete Outflow (sampling) "
                "volume changes are supported."
            )


def build_pseudobatch_inputs(process: BioProcess, species_name: str) -> dict[str, Any]:
    """
    Build canonical inputs for pseudobatch normalization.

    Returned dict contains:
      - meas_times, meas_conc, c_star (arrays at measurement times)
      - dense_times, meas_indices
      - reactor_volume_dense, sample_volume_dense, accumulated_feed_dense,
        concentration_in_feed
      - adf_at_meas, feed_corr_at_meas
      - reactor_volume_ts, sample_compensation_ts, adf_ts, feed_corr_ts: exact
        `TimeSeries`
      - accumulated_feed_ts: mapping of feed names to exact `TimeSeries`
      - adf_dense, feed_corr_dense, sample_compensation_dense: arrays on the
        canonical break grid
      - has_discrete_feed (bool)

    Notes
    -----
    ADF and feed_correction are built as exact piecewise-polynomial `TimeSeries`
    on the canonical break grid; `adf_at_meas` and `feed_corr_at_meas` are
    evaluations of those series.
    Discrete bolus events are treated as left-continuous in this transform:
    at exactly ``t_b`` values are pre-event, and the jump appears for ``t > t_b``.
    """
    _reject_continuous_outflow(process)

    # --- measurements
    comp = process.reactor_medium.components[species_name]
    ts = comp.concentration
    assert isinstance(ts, TimeSeries), f"{species_name} must be a TimeSeries"
    meas_times = _series_reference_times(ts)
    meas_conc = _evaluate_timeseries_on_grid(ts, meas_times)

    series_inputs = _build_direct_pseudobatch_series(
        process,
        species_name,
        meas_times,
    )
    adf_at_meas = _evaluate_many_with_boundary_start(
        series_inputs["adf_ts"], meas_times
    )
    feed_corr_at_meas = _evaluate_many_with_boundary_start(
        series_inputs["feed_corr_ts"], meas_times
    )
    c_star = _forward_pseudobatch_concentration(
        meas_conc,
        adf_at_meas,
        feed_corr_at_meas,
    )

    return {
        "meas_times": meas_times,
        "meas_conc": meas_conc,
        "c_star": jnp.asarray(c_star),
        "dense_times": series_inputs["dense_times"],
        "meas_indices": series_inputs["meas_indices"],
        "reactor_volume_dense": series_inputs["reactor_volume_dense"],
        "sample_volume_dense": series_inputs["sample_volume_dense"],
        "accumulated_feed_dense": series_inputs["accumulated_feed_dense"],
        "concentration_in_feed": series_inputs["concentration_in_feed"],
        "reactor_volume_ts": series_inputs["reactor_volume_ts"],
        "sample_compensation_ts": series_inputs["sample_compensation_ts"],
        "accumulated_feed_ts": series_inputs["accumulated_feed_ts"],
        "adf_ts": series_inputs["adf_ts"],
        "feed_corr_ts": series_inputs["feed_corr_ts"],
        "adf_dense": series_inputs["adf_dense"],
        "adf_at_meas": jnp.asarray(adf_at_meas),
        "feed_corr_at_meas": jnp.asarray(feed_corr_at_meas),
        "feed_corr_dense": series_inputs["feed_corr_dense"],
        "sample_compensation_dense": series_inputs["sample_compensation_dense"],
        "has_discrete_feed": series_inputs["has_discrete_feed"],
    }


def build_splines(
    inputs: dict[str, Any],
    process: BioProcess | None = None,
    species_name: str | None = None,
    *,
    cstar_smoothing_s: float = 0.0,
) -> dict[str, Any]:
    """
    Build the runtime pseudobatch spline payload from
    ``build_pseudobatch_inputs``.

    The feed-correction and ADF trajectories are represented by canonical
    ``TimeSeries`` payloads built directly from physical volume/feed events.
    No epsilon-offset dense event grid is used.

    Returns a runtime payload dict consumed by `evaluate_real_concentration`.
    """
    c_star_ts = fit_timeseries_spline(
        TimeSeries(times=inputs["meas_times"], values=inputs["c_star"]),
        smoothing_s=cstar_smoothing_s,
    )
    spline_cstar = _ppoly_from_spline_state(c_star_ts)

    meas_times = jnp.array(inputs["meas_times"])
    adf_at_meas = jnp.array(inputs["adf_at_meas"])
    fc_at_meas = jnp.array(inputs["feed_corr_at_meas"])

    has_discrete_feed = bool(inputs.get("has_discrete_feed", False))
    spline_feed_corr = None
    if not has_discrete_feed:
        spline_feed_corr = make_cubic_ppoly(
            inputs["meas_times"], inputs["feed_corr_at_meas"]
        )

    if "adf_ts" in inputs and "feed_corr_ts" in inputs:
        adf_ts = inputs["adf_ts"]
        feed_corr_ts = inputs["feed_corr_ts"]
        adf_jump_values = _jump_values_from_series(adf_ts)
        feed_corr_jump_values = _jump_values_from_series(feed_corr_ts)
        return {
            "spline_cstar": spline_cstar,
            "spline_feed_corr": spline_feed_corr,
            "meas_times": meas_times,
            "adf_at_meas": adf_at_meas,
            "feed_corr_at_meas": fc_at_meas,
            "adf_ts": adf_ts,
            "feed_corr_ts": feed_corr_ts,
            "feed_corr_base_times": jnp.asarray(feed_corr_ts.times, dtype=float),
            "feed_corr_base_values": jnp.asarray(feed_corr_ts.values, dtype=float),
            "feed_corr_jump_times": jnp.asarray(feed_corr_ts.jump_times, dtype=float),
            "feed_corr_jump_values": feed_corr_jump_values,
            "adf_base_times": jnp.asarray(adf_ts.times, dtype=float),
            "adf_base_values": jnp.asarray(adf_ts.values, dtype=float),
            "adf_jump_times": jnp.asarray(adf_ts.jump_times, dtype=float),
            "adf_jump_values": adf_jump_values,
            # Compatibility arrays are now evaluations of the canonical
            # TimeSeries on the canonical no-epsilon break grid.
            "adf_times": jnp.asarray(inputs["dense_times"], dtype=float),
            "adf_values": jnp.asarray(inputs["adf_dense"], dtype=float),
            "dense_times": inputs["dense_times"],
            "adf_dense": inputs["adf_dense"],
        }

    raise ValueError(
        "build_splines requires TimeSeries-first pseudobatch inputs. "
        "Regenerate inputs with build_pseudobatch_inputs."
    )


def _cstar_metadata(
    species_name: str,
    *,
    is_constant: bool,
    constant_value: float | None,
) -> dict:
    """Build lightweight pseudobatch provenance metadata for c* carriers."""
    return {
        "transform": {
            "name": "pseudo_batch",
            "component": species_name,
            "is_constant": bool(is_constant),
            "constant_value": constant_value,
        }
    }


def _build_cstar_timeseries(
    meas_times: jnp.ndarray,
    c_star: jnp.ndarray,
    *,
    species_name: str,
    is_constant: bool,
    constant_value: float | None,
    smoothing_s: float = 0.0,
) -> TimeSeries:
    """Fit the transformed concentration carrier as a TimeSeries spline."""
    fitted = fit_timeseries_spline(
        TimeSeries(times=meas_times, values=c_star),
        smoothing_s=smoothing_s,
    )
    return dataclasses.replace(
        fitted,
        metadata={
            **(fitted.metadata or {}),
            **_cstar_metadata(
                species_name,
                is_constant=is_constant,
                constant_value=constant_value,
            ),
        },
    )


def _assert_same_timeseries(
    left: TimeSeries,
    right: TimeSeries,
    *,
    name: str,
    species_name: str,
) -> None:
    """Fail if two shared process-level TimeSeries differ materially."""

    def _allclose_for_dtype(left_value, right_value) -> bool:
        left_arr = np.asarray(left_value)
        right_arr = np.asarray(right_value)
        if left_arr.shape != right_arr.shape:
            return False
        dtype = np.result_type(left_arr.dtype, right_arr.dtype)
        if np.issubdtype(dtype, np.floating):
            tol = max(
                _FLOAT_EQ_ATOL,
                _FLOAT32_TOL_MULTIPLIER * float(np.finfo(dtype).eps),
            )
            left_arr = left_arr.astype(dtype, copy=False)
            right_arr = right_arr.astype(dtype, copy=False)
        else:
            tol = _FLOAT_EQ_ATOL
        return bool(np.allclose(left_arr, right_arr, rtol=tol, atol=tol))

    for attr in ("breaks", "coeffs", "jump_times", "kink_times"):
        left_arr = getattr(left, attr, None)
        right_arr = getattr(right, attr, None)
        if left_arr is None and right_arr is None:
            continue
        if left_arr is None or right_arr is None:
            raise ValueError(
                f"Shared {name} TimeSeries mismatch for species {species_name!r}."
            )
        if not _allclose_for_dtype(left_arr, right_arr):
            raise ValueError(
                f"Shared {name} TimeSeries mismatch for species {species_name!r}."
            )

    left_meta = left.metadata if isinstance(left.metadata, dict) else {}
    right_meta = right.metadata if isinstance(right.metadata, dict) else {}
    left_jumps = np.asarray(left_meta.get("jump_values", []), dtype=float)
    right_jumps = np.asarray(right_meta.get("jump_values", []), dtype=float)
    if left_jumps.shape != right_jumps.shape or not _allclose_for_dtype(
        left_jumps, right_jumps
    ):
        raise ValueError(
            f"Shared {name} jump metadata mismatch for species {species_name!r}."
        )


def _assert_same_shared_series(
    reference: dict[str, Any],
    current: dict[str, Any],
    *,
    species_name: str,
) -> None:
    """Verify species-independent pseudobatch series stayed shared."""
    for key in ("adf_ts", "reactor_volume_ts", "sample_compensation_ts"):
        _assert_same_timeseries(
            reference[key],
            current[key],
            name=key,
            species_name=species_name,
        )

    ref_feed = reference["accumulated_feed_ts"]
    cur_feed = current["accumulated_feed_ts"]
    if set(ref_feed) != set(cur_feed):
        raise ValueError(
            f"Shared accumulated feed streams mismatch for species {species_name!r}."
        )
    for feed_name in ref_feed:
        _assert_same_timeseries(
            ref_feed[feed_name],
            cur_feed[feed_name],
            name=f"accumulated_feed_ts[{feed_name!r}]",
            species_name=species_name,
        )


def _selected_pseudobatch_species(
    process: BioProcess,
    species_names: list[str] | None,
) -> list[str]:
    """Return reactor-medium species with TimeSeries concentrations."""

    def _assert_raw_concentration(name: str, ts: TimeSeries) -> None:
        metadata = ts.metadata if isinstance(ts.metadata, dict) else {}
        transform = metadata.get("transform")
        if isinstance(transform, dict) and transform.get("name") == "pseudo_batch":
            raise ValueError(
                f"Species {name!r} concentration already carries pseudobatch "
                "c* metadata. build_pseudobatch_transform expects real measured "
                "concentrations; use the existing process.pseudobatch_transform "
                "or restore raw concentrations before rebuilding."
            )

    if species_names is None:
        selected = []
        for name, component in process.reactor_medium.components.items():
            if isinstance(component.concentration, TimeSeries):
                _assert_raw_concentration(name, component.concentration)
                selected.append(name)
        return selected

    selected = list(species_names)
    for name in selected:
        if name not in process.reactor_medium.components:
            raise KeyError(name)
        concentration = process.reactor_medium.components[name].concentration
        if not isinstance(concentration, TimeSeries):
            raise TypeError(f"{name} must have a TimeSeries concentration")
        _assert_raw_concentration(name, concentration)
    return selected


def build_pseudobatch_transform(
    process: BioProcess,
    species_names: list[str] | None = None,
    *,
    cstar_smoothing_s: float = 0.0,
) -> PseudobatchTransform:
    """Build a shared process-level pseudobatch transform bundle."""
    _reject_continuous_outflow(process)
    selected_species = _selected_pseudobatch_species(process, species_names)
    if not selected_species:
        raise ValueError("No TimeSeries reactor-medium species selected.")

    species_times: dict[str, jnp.ndarray] = {}
    shared_times: list[float] = []
    for name in selected_species:
        ts = process.reactor_medium.components[name].concentration
        if not isinstance(ts, TimeSeries):
            raise TypeError(f"{name} must have a TimeSeries concentration")
        meas_times = _series_reference_times(ts)
        species_times[name] = meas_times
        shared_times.extend(float(t) for t in np.asarray(meas_times, dtype=float))
    shared_meas_times = jnp.asarray(sorted(set(shared_times)), dtype=float)

    reference_inputs = None
    feed_corrections: dict[str, TimeSeries] = {}
    for name in selected_species:
        component = process.reactor_medium.components[name]
        ts = component.concentration
        if not isinstance(ts, TimeSeries):
            raise TypeError(f"{name} must have a TimeSeries concentration")

        meas_times = species_times[name]
        meas_conc = _evaluate_timeseries_on_grid(ts, meas_times)
        series_inputs = _build_direct_pseudobatch_series(
            process,
            name,
            shared_meas_times,
        )
        if reference_inputs is None:
            reference_inputs = series_inputs
        else:
            _assert_same_shared_series(
                reference_inputs,
                series_inputs,
                species_name=name,
            )

        adf_at_meas = _evaluate_many_with_boundary_start(
            series_inputs["adf_ts"], meas_times
        )
        feed_corr_at_meas = _evaluate_many_with_boundary_start(
            series_inputs["feed_corr_ts"], meas_times
        )
        c_star = _forward_pseudobatch_concentration(
            meas_conc,
            adf_at_meas,
            feed_corr_at_meas,
        )
        is_constant = _is_near_constant(meas_conc) and not bool(
            series_inputs["has_discrete_feed"]
        )
        constant_value = float(jnp.mean(meas_conc)) if is_constant else None
        c_star_ts = _build_cstar_timeseries(
            meas_times,
            c_star,
            species_name=name,
            is_constant=is_constant,
            constant_value=constant_value,
            smoothing_s=cstar_smoothing_s,
        )
        component.pseudobatch_concentration = c_star_ts
        feed_corrections[name] = series_inputs["feed_corr_ts"]

    assert reference_inputs is not None
    if process.volume.total_volume is None:
        process.volume.total_volume = reference_inputs["reactor_volume_ts"]
    return PseudobatchTransform(
        adf=reference_inputs["adf_ts"],
        feed_corrections=feed_corrections,
        sample_compensation=reference_inputs["sample_compensation_ts"],
        accumulated_feeds=reference_inputs["accumulated_feed_ts"],
    )


def evaluate_real_concentration(
    t_eval: jnp.ndarray, splines: dict[str, Any]
) -> jnp.ndarray:
    """
    Backtransform c*(t) -> c(t) at arbitrary evaluation times t_eval.

    Uses:
      - c*(t) via the fitted owned PPoly spline
      - ADF via canonical ``TimeSeries.evaluate``
      - feed_correction via canonical ``TimeSeries.evaluate``

    Returns:
      array of backtransformed concentrations evaluated at t_eval
    """
    t_eval = jnp.asarray(t_eval, dtype=float)
    cs = jnp.asarray(splines["spline_cstar"](jnp.asarray(t_eval)))

    if "adf_ts" not in splines or "feed_corr_ts" not in splines:
        raise ValueError(
            "Pseudobatch backtransform requires canonical TimeSeries transform "
            "entries 'adf_ts' and 'feed_corr_ts'."
        )

    adf_ts = splines["adf_ts"]
    if t_eval.ndim == 0:
        adf = _evaluate_with_boundary_start(adf_ts, t_eval, side="left")
    else:
        adf = _evaluate_many_with_boundary_start(adf_ts, t_eval)

    feed_corr_ts = splines["feed_corr_ts"]
    if t_eval.ndim == 0:
        fc = _evaluate_with_boundary_start(feed_corr_ts, t_eval, side="left")
    else:
        fc = _evaluate_many_with_boundary_start(feed_corr_ts, t_eval)

    return _inverse_pseudobatch_concentration(cs, adf, fc)


def _resolve_component(process: BioProcess, component: Any):
    """Return a reactor-medium component from a component object or name."""
    if isinstance(component, str):
        return process.reactor_medium.components[component]
    return component


def _evaluate_pseudobatch_concentration(value: Any, t_eval: jnp.ndarray) -> jnp.ndarray:
    """Evaluate a component-level c* carrier at scalar or vector times."""
    if isinstance(value, StaticVariable):
        return jnp.asarray(value.value, dtype=float) + jnp.zeros_like(t_eval)
    if not isinstance(value, TimeSeries):
        raise TypeError(
            "Pseudobatch evaluation requires component.pseudobatch_concentration "
            "to be a TimeSeries or StaticVariable."
        )
    if not _has_spline_state(value):
        raise ValueError(
            "Pseudobatch evaluation requires component.pseudobatch_concentration "
            "to carry stored spline state; regenerate the pseudobatch transform."
        )
    if t_eval.ndim == 0:
        return value.evaluate(t_eval)
    return value.evaluate_many(t_eval)


def _require_pseudobatch_transform_spline_state(value: TimeSeries, name: str) -> None:
    """Fail fast when a pseudobatch helper lacks stored spline state."""
    if not _has_spline_state(value):
        raise ValueError(
            f"Pseudobatch evaluation requires {name} to carry stored spline "
            "state; regenerate the pseudobatch transform."
        )


def evaluate_pseudobatch_transform(
    process: BioProcess,
    component: Any,
    times: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate stored pseudobatch c* as real concentration.

    Implements only the c* -> real concentration direction:
    ``c(t) = (c*(t) + feed_correction(t)) / ADF(t)``.
    """
    transform = getattr(process, "pseudobatch_transform", None)
    if transform is None:
        raise ValueError("process.pseudobatch_transform is required.")

    comp = _resolve_component(process, component)
    c_star = getattr(comp, "pseudobatch_concentration", None)
    if c_star is None:
        raise ValueError(
            f"Component {comp.name!r} has no "
            "pseudobatch_concentration to backtransform."
        )
    if comp.name not in transform.feed_corrections:
        raise KeyError(comp.name)
    _require_pseudobatch_transform_spline_state(transform.adf, "transform.adf")
    _require_pseudobatch_transform_spline_state(
        transform.feed_corrections[comp.name],
        f"transform.feed_corrections[{comp.name!r}]",
    )

    t_eval = jnp.asarray(times, dtype=float)
    cs = _evaluate_pseudobatch_concentration(c_star, t_eval)
    if t_eval.ndim == 0:
        adf = _evaluate_with_boundary_start(transform.adf, t_eval, side="left")
        fc = _evaluate_with_boundary_start(
            transform.feed_corrections[comp.name], t_eval, side="left"
        )
    else:
        adf = _evaluate_many_with_boundary_start(transform.adf, t_eval)
        fc = _evaluate_many_with_boundary_start(
            transform.feed_corrections[comp.name], t_eval
        )
    return _inverse_pseudobatch_concentration(cs, adf, fc)


# ===========================================================================
# TimeSeries conversion and evaluation
# ===========================================================================


def to_timeseries(
    inputs: dict[str, Any],
    splines: dict[str, Any],
    species_name: str,
    *,
    cstar_smoothing_s: float = 0.0,
) -> TimeSeries:
    """Convert pseudobatch pipeline outputs to a TimeSeries-first carrier."""
    meas_conc = jnp.asarray(inputs["meas_conc"], dtype=float)
    has_discrete = bool(inputs.get("has_discrete_feed", False))
    is_constant = _is_near_constant(meas_conc) and not has_discrete
    return _build_cstar_timeseries(
        inputs["meas_times"],
        inputs["c_star"],
        species_name=species_name,
        is_constant=is_constant,
        constant_value=float(jnp.mean(meas_conc)) if is_constant else None,
        smoothing_s=cstar_smoothing_s,
    )


class BacktransformSpline(eqx.Module):
    """JIT-compatible evaluation of backtransformed pseudobatch splines.

    Reconstructs the real concentration via the inverse pseudobatch transform:
        ``c(t) = (c*(t) + feed_corr(t)) / ADF(t)``

    For species with constant (or near-constant) measured concentrations,
    the backtransform is bypassed and the stored constant value is returned
    directly (avoiding cubic spline oscillation artifacts).

    All fields are JAX arrays or ``eqx.Module`` instances, so this object
    can be passed through ``eqx.filter_jit`` and used inside JIT-compiled
    functions (e.g. ODE right-hand sides).

    Build with :func:`build_backtransform_spline` from a stored transformed
    :class:`TimeSeries`.
    """

    c_star_spline: PPoly
    adf_ts: TimeSeries
    feed_corr_ts: TimeSeries
    dadf_ts: TimeSeries
    dfc_ts: TimeSeries
    adf_times: jnp.ndarray
    adf_values: jnp.ndarray
    adf_jump_times: jnp.ndarray
    adf_jump_values: jnp.ndarray
    fc_times: jnp.ndarray
    fc_values: jnp.ndarray
    fc_jump_times: jnp.ndarray
    fc_jump_values: jnp.ndarray
    is_constant: bool = eqx.field(static=True)
    constant_value: jnp.ndarray

    def __call__(self, t: jnp.ndarray) -> jnp.ndarray:
        """Evaluate backtransformed concentration at time(s) *t*."""
        if self.is_constant:
            return self.constant_value + t * 0.0  # keep JAX tracing happy
        cs = self.c_star_spline(t)
        adf = _evaluate_with_boundary_start(self.adf_ts, t, side="left")
        fc = _evaluate_with_boundary_start(self.feed_corr_ts, t, side="left")
        return _inverse_pseudobatch_concentration(cs, adf, fc)

    def derivative(self):
        """Return a callable evaluating dc/dt at time *t*.

        With ``c(t) = (c*(t) + fc(t)) / ADF(t)``, the quotient rule gives

        .. math::
            \\frac{dc}{dt} =
                \\frac{dc^*/dt + dfc/dt}{\\text{ADF}}
                \\;-\\; \\frac{(c^* + fc)}{\\text{ADF}^2}\\,\\frac{d\\text{ADF}}{dt}
              = \\frac{dc^*/dt + dfc/dt - c\\cdot d\\text{ADF}/dt}{\\text{ADF}}

        The ``-c · dADF/dt / ADF`` term is non-zero whenever continuous feed
        (or the sample-compensation factor) makes ADF vary smoothly between
        events, so it MUST be included to avoid a systematic dc/dt bias in
        the mechanistic q-inversion.

        ``dc^*/dt`` uses the analytical c* spline derivative.
        ``dfc/dt`` and ``d(ADF)/dt`` use the derivative TimeSeries, ignoring
        instantaneous jump impulses.
        """
        dc_star = self.c_star_spline.derivative()

        def _deriv(t):
            if self.is_constant:
                return t * 0.0
            adf = _evaluate_with_boundary_start(self.adf_ts, t, side="left")
            dadf_dt = self.dadf_ts.evaluate(t, side="left")
            dc_star_dt = dc_star(t)
            dfc_dt = self.dfc_ts.evaluate(t, side="left")
            fc = _evaluate_with_boundary_start(self.feed_corr_ts, t, side="left")
            cs = self.c_star_spline(t)
            return _inverse_pseudobatch_derivative(
                cs,
                fc,
                dc_star_dt,
                dfc_dt,
                adf,
                dadf_dt,
            )

        return _deriv


def build_backtransform_spline(
    process: BioProcess,
    species_name: str,
) -> BacktransformSpline:
    """Build a JIT-compatible c* -> real concentration backtransform.

    The process supplies the shared pseudobatch transform bundle; the component
    supplies the stored ``pseudobatch_concentration`` carrier.
    """
    transform = getattr(process, "pseudobatch_transform", None)
    if transform is None:
        raise ValueError("process.pseudobatch_transform is required.")
    if species_name not in process.reactor_medium.components:
        raise KeyError(species_name)
    if species_name not in transform.feed_corrections:
        raise KeyError(species_name)

    component = process.reactor_medium.components[species_name]
    rep = component.pseudobatch_concentration
    if rep is None:
        raise ValueError(
            f"Pseudobatch species {species_name!r} has no pseudobatch_concentration; "
            "regenerate the pseudobatch transform."
        )

    adf_ts = transform.adf
    feed_corr_ts = transform.feed_corrections[species_name]
    t_start = (
        float(adf_ts.breaks[0]) if adf_ts.breaks is not None else float(adf_ts.times[0])
    )
    t_end = (
        float(adf_ts.breaks[-1])
        if adf_ts.breaks is not None
        else float(adf_ts.times[-1])
    )

    if isinstance(rep, StaticVariable):
        c_star_ts = _constant_timeseries(rep.value, t_start, t_end)
        # A static c* is not necessarily a static real concentration; still
        # apply ADF/feed-correction rather than using the measured-concentration
        # constant bypass reserved for near-constant raw measurements.
        is_constant = False
        constant_value = jnp.asarray(0.0)
    elif isinstance(rep, TimeSeries):
        if not _has_spline_state(rep):
            raise ValueError(
                "Pseudobatch pseudobatch_concentration must carry stored spline state; "
                "regenerate the pseudobatch transform."
            )
        c_star_ts = rep
        metadata = rep.metadata if isinstance(rep.metadata, dict) else {}
        transform_meta = metadata.get("transform")
        if isinstance(transform_meta, dict):
            is_constant = bool(transform_meta.get("is_constant", False))
            constant_value = jnp.asarray(transform_meta.get("constant_value") or 0.0)
        else:
            is_constant = False
            constant_value = jnp.asarray(0.0)
    else:
        raise TypeError(
            "component.pseudobatch_concentration must be a "
            "TimeSeries or StaticVariable."
        )

    xi_source = c_star_ts.times if c_star_ts.times is not None else c_star_ts.breaks
    xi = jnp.asarray(xi_source, dtype=float)
    c_star_spline = _ppoly_from_spline_state(c_star_ts)

    adf_times = jnp.asarray(adf_ts.times, dtype=float)
    adf_values = _timeseries_base_values_without_jumps(adf_ts)
    adf_jump_times, adf_jump_values = _series_jump_times_and_values(adf_ts)

    fc_interp = _timeseries_interp_mode(
        feed_corr_ts,
        "piecewise_polynomial",
    )
    fc_times = jnp.asarray(feed_corr_ts.times, dtype=float)
    fc_values = _timeseries_base_values_without_jumps(feed_corr_ts)
    if fc_interp in {"piecewise_polynomial", "piecewise_constant", "constant"}:
        fc_jump_times, fc_jump_values = _series_jump_times_and_values(feed_corr_ts)
    elif fc_interp == "cubic":
        fc_jump_times = jnp.zeros(0, dtype=float)
        fc_jump_values = jnp.zeros(0, dtype=float)
    elif fc_interp in {"linear", "linear_plus_step"}:
        raise ValueError(
            f"Legacy feed_corr_interp={fc_interp!r} unsupported for "
            "pseudobatch backtransform; regenerate transformed TimeSeries "
            "payloads."
        )
    else:
        raise ValueError(
            f"Unknown feed_corr_interp={fc_interp!r}; expected 'cubic', "
            "'piecewise_polynomial', 'piecewise_constant', or 'constant'."
        )
    dadf_ts = (
        adf_ts.deriv()
        if _has_spline_state(adf_ts)
        else _constant_timeseries(0.0, float(xi[0]), float(xi[-1]))
    )
    dfc_ts = (
        feed_corr_ts.deriv()
        if _has_spline_state(feed_corr_ts)
        else _constant_timeseries(0.0, float(xi[0]), float(xi[-1]))
    )

    return BacktransformSpline(
        c_star_spline=c_star_spline,
        adf_ts=adf_ts,
        feed_corr_ts=feed_corr_ts,
        dadf_ts=dadf_ts,
        dfc_ts=dfc_ts,
        adf_times=adf_times,
        adf_values=adf_values,
        adf_jump_times=adf_jump_times,
        adf_jump_values=adf_jump_values,
        fc_times=fc_times,
        fc_values=fc_values,
        fc_jump_times=fc_jump_times,
        fc_jump_values=fc_jump_values,
        is_constant=is_constant,
        constant_value=constant_value,
    )
