"""Spline evaluation helpers for piecewise cubic power-basis splines."""

from __future__ import annotations

import itertools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

VALID_SIDES = ("left", "right")

# Relative tolerance of the break checks and the floor of the span they scale
# with, relative to max|value|; see `break_tolerances`.
BREAK_RTOL = 1e-9
BREAK_SPAN_FLOOR = 1e-4


def validate_side(side: str, *, name: str = "side") -> None:
    """Raise ``ValueError`` unless ``side`` is ``'left'`` or ``'right'``."""
    if side not in VALID_SIDES:
        raise ValueError(f"{name} must be 'left' or 'right'")


def piece_index(t: Any, breaks: jnp.ndarray, side: str) -> jnp.ndarray:
    """Return the piece index for time t with continuity-side semantics."""
    validate_side(side)
    raw = jnp.searchsorted(breaks, t, side=side) - 1
    return jnp.clip(raw, 0, breaks.shape[0] - 2)


def evaluate_piece(coeff_row: jnp.ndarray, dt: jnp.ndarray) -> jnp.ndarray:
    """Evaluate one cubic piece in Horner form."""
    a, b, c, d = coeff_row
    return a + dt * (b + dt * (c + dt * d))


def evaluate_scalar(
    t: Any,
    breaks: jnp.ndarray,
    coeffs: jnp.ndarray,
    side: str,
) -> jnp.ndarray:
    """Evaluate a piecewise cubic spline at one time."""
    idx = piece_index(t, breaks, side)
    dt = jnp.asarray(t, dtype=breaks.dtype) - breaks[idx]
    return evaluate_piece(coeffs[idx], dt)


def evaluate_many(
    ts: Any,
    breaks: jnp.ndarray,
    coeffs: jnp.ndarray,
    side: str,
) -> jnp.ndarray:
    """Evaluate a piecewise cubic spline at many time points."""
    ts_arr = jnp.asarray(ts, dtype=breaks.dtype)
    if ts_arr.ndim != 1:
        raise ValueError("ts must be a 1D array")
    return jax.vmap(lambda t: evaluate_scalar(t, breaks, coeffs, side))(ts_arr)


def rebase_piece(coeff_row: np.ndarray, shift: float) -> np.ndarray:
    """Rebase cubic coeffs [a,b,c,d] from x0 to x0+shift."""
    a, b, c, d = coeff_row
    s = shift
    return np.asarray(
        [
            a + b * s + c * s * s + d * s * s * s,
            b + 2.0 * c * s + 3.0 * d * s * s,
            c + 3.0 * d * s,
            d,
        ],
        dtype=np.float64,
    )


def rebase_to_breaks(
    breaks: jnp.ndarray,
    coeffs: jnp.ndarray,
    target_breaks: jnp.ndarray,
) -> jnp.ndarray:
    """Express spline coeffs on a refined breakpoint grid.

    Each target piece starts at a target break ``u``; it takes the source piece
    containing the target piece's midpoint (clamped to the first/last piece
    outside the source range) and shifts that piece's origin to ``u``, as
    :func:`rebase_piece` does for one piece. All pieces are rebased at once.

    Matching on the midpoint rather than on ``u`` picks the source piece that
    covers most of the target piece. The two agree on a refinement of the
    source breaks. They differ when a target piece starts a little before a
    source break it does not keep, for example a crop starting a few ULP before
    a jump: the target piece then continues the piece after the break instead
    of extrapolating the one before it.
    """
    src_b = np.asarray(breaks, dtype=np.float64)
    src_c = np.asarray(coeffs, dtype=np.float64)
    target = np.asarray(target_breaks, dtype=np.float64)
    starts = target[:-1]
    ends = target[1:]
    # Clamp strictly below each piece's right endpoint so a 1-ULP piece
    # `[a, nextafter(a, inf)]` does not round its midpoint onto a jump at `b`.
    midpoints = np.minimum(0.5 * (starts + ends), np.nextafter(ends, starts))
    src_idx = np.searchsorted(src_b, midpoints, side="right") - 1
    src_idx = np.clip(src_idx, 0, src_c.shape[0] - 1)
    s = starts - src_b[src_idx]
    a, b, c, d = src_c[src_idx].T
    out = np.stack(
        [
            a + b * s + c * s * s + d * s * s * s,
            b + 2.0 * c * s + 3.0 * d * s * s,
            c + 3.0 * d * s,
            d,
        ],
        axis=1,
    )
    return jnp.asarray(out, dtype=jnp.float64)


def merge_breaks(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """Return the sorted union of two breakpoint arrays, deduplicated."""
    merged = np.unique(np.concatenate([np.asarray(a), np.asarray(b)]))
    return jnp.asarray(merged, dtype=jnp.float64)


def _piece_has_near_zero(coeff_row: np.ndarray, width: float, threshold: float) -> bool:
    a, b, c, d = coeff_row

    # p(t) = a + b t + c t^2 + d t^3 on [0, width]
    candidates = [0.0, width]
    poly_coeffs = np.asarray([d, c, b, a], dtype=np.float64)
    poly_roots = np.roots(poly_coeffs)
    for root in poly_roots:
        if abs(root.imag) <= 1e-12:
            t = float(root.real)
            if 0.0 <= t <= width:
                candidates.append(t)

    deriv_coeffs = np.asarray([3.0 * d, 2.0 * c, b], dtype=np.float64)
    deriv_roots = np.roots(deriv_coeffs)
    for root in deriv_roots:
        if abs(root.imag) <= 1e-12:
            t = float(root.real)
            if 0.0 <= t <= width:
                candidates.append(t)

    for t in candidates:
        val = a + b * t + c * t * t + d * t * t * t
        if abs(val) <= threshold:
            return True
    return False


def has_near_zero_piece_value(
    breaks: jnp.ndarray,
    coeffs: jnp.ndarray,
    threshold: float,
) -> bool:
    """Return True if any piece gets within threshold of zero."""
    br = np.asarray(breaks, dtype=np.float64)
    cf = np.asarray(coeffs, dtype=np.float64)
    thr = float(abs(threshold))
    for i in range(cf.shape[0]):
        width = float(br[i + 1] - br[i])
        if _piece_has_near_zero(cf[i], width, thr):
            return True
    return False


def derivative_coeffs(coeffs: jnp.ndarray, order: int = 1) -> jnp.ndarray:
    """Return power-basis coeffs for the derivative of the given order."""
    if order < 0:
        raise ValueError("order must be >= 0")
    out = np.asarray(coeffs, dtype=np.float64)
    for _ in range(order):
        a = out[:, 0]
        b = out[:, 1]
        c = out[:, 2]
        d = out[:, 3]
        out = np.stack([b, 2.0 * c, 3.0 * d, np.zeros_like(a)], axis=1)
    return jnp.asarray(out, dtype=jnp.float64)


def piece_rate_candidates(
    breaks: Any, coeffs: Any, lower: float, upper: float, side: str
) -> np.ndarray:
    """Return first-derivative values where its extrema over [lower, upper] occur.

    The rate is the one that evaluation with continuity `side` gives
    (`piece_index`): at a break, the rate of the piece `side` selects. The
    interval is first clipped to the breaks. Each piece that overlaps it on a
    positive width contributes its rate at the clipped piece ends and at real
    interior roots of its second derivative; at a break inside the interval
    these are the rate's one-sided limits. The rates at `lower` and `upper`
    come from the pieces `side` selects there, which may touch the interval
    only at that point. The minimum and maximum of the result are the exact
    infimum and supremum of the rate.
    """
    breaks = np.asarray(breaks, dtype=np.float64)
    coeffs = np.asarray(coeffs, dtype=np.float64)
    lower = max(float(lower), float(breaks[0]))
    upper = min(float(upper), float(breaks[-1]))
    if lower > upper:
        return np.zeros(0, dtype=np.float64)
    rates: list[float] = []
    for t in (lower, upper):
        # `piece_index` in NumPy: the jnp version compiles per grid size.
        index = int(
            np.clip(np.searchsorted(breaks, t, side=side) - 1, 0, breaks.size - 2)
        )
        rate_coeffs = np.polynomial.polynomial.polyder(coeffs[index])
        rates.append(np.polynomial.polynomial.polyval(t - breaks[index], rate_coeffs))
    for index, (left, right) in enumerate(itertools.pairwise(breaks)):
        clipped_left = max(float(left), lower)
        clipped_right = min(float(right), upper)
        if clipped_left >= clipped_right:
            continue
        rate_coeffs = np.polynomial.polynomial.polyder(coeffs[index])
        candidates = [clipped_left - left, clipped_right - left]
        acceleration_coeffs = np.polynomial.polynomial.polyder(rate_coeffs)
        for root in np.polynomial.polynomial.polyroots(acceleration_coeffs):
            if np.isreal(root):
                root = float(np.real(root))
                if candidates[0] <= root <= candidates[1]:
                    candidates.append(root)
        rates.extend(np.polynomial.polynomial.polyval(candidates, rate_coeffs))
    return np.asarray(rates, dtype=np.float64)


def integrate_definite(
    breaks: jnp.ndarray,
    coeffs: jnp.ndarray,
    a: float,
    b: float,
) -> float:
    """Integrate a piecewise cubic spline from ``a`` to ``b``, clipped to
    its support.
    """
    if a == b:
        return 0.0
    sign = 1.0
    lo = float(a)
    hi = float(b)
    if lo > hi:
        sign = -1.0
        lo, hi = hi, lo

    br = np.asarray(breaks, dtype=np.float64)
    cf = np.asarray(coeffs, dtype=np.float64)

    total = 0.0
    left = max(lo, float(br[0]))
    right = min(hi, float(br[-1]))
    if right <= left:
        return 0.0

    start_idx = int(np.searchsorted(br, left, side="right") - 1)
    end_idx = int(np.searchsorted(br, right, side="left"))
    start_idx = int(np.clip(start_idx, 0, cf.shape[0] - 1))
    end_idx = int(np.clip(end_idx, 1, cf.shape[0]))

    for i in range(start_idx, end_idx):
        seg_l = max(left, float(br[i]))
        seg_r = min(right, float(br[i + 1]))
        if seg_r <= seg_l:
            continue
        a0, b0, c0, d0 = cf[i]
        dl = seg_l - float(br[i])
        dr = seg_r - float(br[i])
        total += (
            a0 * (dr - dl)
            + 0.5 * b0 * (dr * dr - dl * dl)
            + (1.0 / 3.0) * c0 * (dr**3 - dl**3)
            + 0.25 * d0 * (dr**4 - dl**4)
        )

    return sign * float(total)


def merge_segment_starts(
    breaks_a: jnp.ndarray,
    starts_a: jnp.ndarray,
    breaks_b: jnp.ndarray,
    starts_b: jnp.ndarray,
    merged_breaks: jnp.ndarray,
) -> jnp.ndarray:
    """Remap two operands' segment-start piece indices onto their merged breaks."""
    start_times = [float(np.asarray(breaks_a)[int(i)]) for i in np.asarray(starts_a)]
    start_times.extend(
        [float(np.asarray(breaks_b)[int(i)]) for i in np.asarray(starts_b)]
    )
    start_times.append(float(np.asarray(merged_breaks)[0]))
    idxs: set[int] = set()
    merged = np.asarray(merged_breaks)
    n_pieces = merged.shape[0] - 1
    for t in start_times:
        idx = int(np.searchsorted(merged, t, side="left"))
        idx = min(max(idx, 0), n_pieces - 1)
        idxs.add(idx)
    out = np.asarray(sorted(idxs), dtype=np.int32)
    if out[0] != 0:
        out = np.concatenate([np.asarray([0], dtype=np.int32), out], axis=0)
    return jnp.asarray(np.unique(out), dtype=jnp.int32)


def _piece_right_ends(
    breaks: np.ndarray, coeffs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return each piece's value and slope at its right end."""
    h = np.diff(breaks)
    a, b, c, d = coeffs.T
    value = a + h * (b + h * (c + h * d))
    slope = b + h * (2.0 * c + h * 3.0 * d)
    return value, slope


def break_tolerances(
    breaks: Any, coeffs: Any, values: Any | None = None
) -> tuple[float, float]:
    """Return the `(value_tol, slope_tol)` for break checks on one spline.

    Use these for every roundoff check of a stored spline's value or slope
    (break checks, cumulative direction), so the same quantity is compared
    with the same tolerance everywhere:

    - `value_tol = BREAK_RTOL * span`
    - `slope_tol = BREAK_RTOL * span / duration`

    `span = max(ptp(v), BREAK_SPAN_FLOOR * max|v|)`, or 1 if that is 0, where
    `v` are the sampled `values` if given and non-empty, else the spline's
    values at the breaks (both sides). The floor keeps a near-constant trace
    with a large offset from getting a tolerance below its evaluation
    roundoff, which scales with `|v|`. `duration` is `breaks[-1] - breaks[0]`.

    Raises:
        ValueError: If `breaks`, `values` or `coeffs`, or the pieces' values
            and slopes at their right ends, are not finite. The piece ends can
            overflow for finite coefficients; the break checks evaluate them.
    """
    breaks = np.asarray(breaks, dtype=np.float64)
    coeffs = np.asarray(coeffs, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        right_value, right_slope = _piece_right_ends(breaks, coeffs)
    if values is None or np.size(values) == 0:
        values = np.concatenate([coeffs[:, 0], right_value])
    values = np.asarray(values, dtype=np.float64)
    arrays = (breaks, values, coeffs, right_value, right_slope)
    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise ValueError(
            "break_tolerances needs finite breaks, values, coeffs and piece ends."
        )
    span = max(float(np.ptp(values)), BREAK_SPAN_FLOOR * float(np.max(np.abs(values))))
    span = span or 1.0
    duration = float(breaks[-1] - breaks[0])
    return BREAK_RTOL * span, BREAK_RTOL * span / duration


def classify_breaks(
    breaks: Any, coeffs: Any, value_tol: float, slope_tol: float
) -> tuple[np.ndarray, np.ndarray]:
    """Flag the value and slope steps at a spline's interior breaks.

    Compares each piece's value and first derivative at its right end with the
    next piece's value and slope at its left end, i.e. its constant and linear
    power-basis coefficients (`coeffs[:, 0]`, `coeffs[:, 1]`). Plain numpy, so
    call it outside `jax.jit`; get the tolerances from `break_tolerances`.

    Returns:
        Boolean arrays `(value_step, slope_step)`, one entry per interior break
        `breaks[1:-1]`. An entry is True where the step exceeds the tolerance.
        The two are independent: a jump usually flags both.
    """
    breaks = np.asarray(breaks, dtype=np.float64)
    coeffs = np.asarray(coeffs, dtype=np.float64)
    right_value, right_slope = _piece_right_ends(breaks, coeffs)
    value_step = np.abs(coeffs[1:, 0] - right_value[:-1]) > value_tol
    slope_step = np.abs(coeffs[1:, 1] - right_slope[:-1]) > slope_tol
    return value_step, slope_step
