"""Smoothing spline with fixed jumps and kinks, a total SSR budget and few knots.

`fit_smoothing` fits one B-spline `f` of degree 1, 2 or 3 over `[t[0], t[-1]]`
per trace. It minimizes the integrated squared second derivative of `f` subject
to `SSR <= s`, with `s` the total sum of squared residuals in data units (FITPACK
meaning, `s ~ n sigma**2` for noise standard deviation `sigma`). For degree 1,
where `f''` vanishes between knots, the penalty is instead the sum of squared
slope changes at the knots, each divided by the mean width of its two intervals
(the discrete analogue). Either way, at very large `s` each segment between jumps
becomes a straight line, with corners at the kinks.

At a jump, value and all derivatives are free: the jump time is an interior knot
with multiplicity `degree + 1`, so no basis function spans it, and the penalty
has nothing that crosses it. The segments between jumps are therefore fitted
independently, coupled only by the shared budget `s` (and so a shared smoothing
parameter). Samples exactly at a jump time belong to the right side (continuity
side `"right"`), as in `TimeSeries`.

At a kink, the value is continuous and the slope is free: the kink time is an
interior knot with multiplicity `degree` (for degree 1 a simple knot). The
penalty does not see the slope step there: for degrees 2 and 3 it integrates
`f''**2` over the knot intervals only, and for degree 1 the slope change at a
kink is left out of the sum.

Key ideas:

- Everything runs in normalized coordinates `x = (t - t0) / T` and
  `z = (y - min y) / ptp(y)`.
- Knots: with fewer than `min_samples_for_adaptive_knots` samples, or with
  `s = 0`, every interior sample is a knot (except at jumps and kinks, which
  already are, or a few ulps off them), which gives the exact smoothing spline
  (or the interpolating spline). Otherwise knots are added where the squared
  residuals of the least-squares fit concentrate, at locations suggested by an
  unconstrained pilot per piece between jumps and kinks, until the
  least-squares SSR meets `s` or the knot cap is reached. New knots keep away
  from jumps and kinks, which bound the intervals they split. The last
  inserted batch is then bisected to the shortest prefix (in score order) that
  still meets `s`. Finally, knots are pruned in halving batches, least
  significant first (jump of the `degree`-th derivative times the local knot
  width to that power), while the least-squares SSR stays at most 0.95 `s`.
- Smoothing (unconstrained): solve the banded system `(B'B + lam G) c = B'z`
  (bandwidth at most 3) and root-find `log lam` so that the SSR hits the budget
  (Reinsch). Every solve is O(n). On dense layouts a large `s` needs a `lam`
  where these normal equations lose accuracy; the root-find then continues
  with the equivalent sparse augmented least-squares system, which is far
  better conditioned.
- Smoothing (monotone): Clarabel QP with ordered B-spline coefficients within
  each segment between jumps. Before any spline solve, isotonic regression per
  monotone segment gives the least SSR of any monotone curve; a budget below it
  raises at once instead of refining to the knot cap.
- Smoothing (nonnegative): exact polynomial nonnegativity on `[t[0], t[-1]]`
  (necessary and sufficient for degrees 1, 2 and 3). Degree 1 constrains the
  B-spline coefficients directly (`c >= 0` in data units); degrees 2 and 3
  express each piece's Bernstein coefficients as convex combinations of its
  active B-spline coefficients and impose the Markov-Lukacs sum-of-squares
  characterization via 3D second-order cones in Clarabel. On segments that are
  also monotone, a single linear lower bound on the minimum-value end is
  already exact. Before any spline solve, negative samples (combined with
  isotonic regression on monotone segments) give an exact sequence SSR lower
  bound.
- Endpoint pinning: a clamped B-spline takes its first and last coefficients as
  end values, so pinning fixes those two coefficients.

This module depends on numpy, scipy and clarabel only. It deliberately does not
import JAX, so interactive callers can refit and evaluate without JAX start-up or
compilation. `hybrax.format.splines.fit_smoothing_spline` wraps it for
`TimeSeries`.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import clarabel
import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline, generate_knots, make_lsq_spline, make_splrep
from scipy.linalg import null_space, solveh_banded
from scipy.optimize import brentq, isotonic_regression
from scipy.sparse.linalg import spsolve

Monotone = Literal["increasing", "decreasing"]

_MONOTONE_SIGNS = {None: 0, "increasing": 1, "decreasing": -1}
_DEGREES = (1, 2, 3)
# Band storage bandwidth: covers B'B (bandwidth = degree) and every penalty.
_BAND = 3
# Below this sample count every interior sample is a knot (no refinement).
_DEFAULT_MIN_SAMPLES_FOR_ADAPTIVE_KNOTS = 30
# Default knot cap: max(_MIN_DEFAULT_KNOTS, n // _DEFAULT_KNOT_DIVISOR).
_MIN_DEFAULT_KNOTS = 64
_DEFAULT_KNOT_DIVISOR = 10
# Interior-knot target of the per-segment pilot that guides knot locations.
_PILOT_KNOTS = 32
_MIN_PILOT_SAMPLES = 4
# Knots go into every interval whose residual score is at least this fraction of
# the worst interval's score.
_BATCH_FRACTION = 0.1
# New knots keep this fraction of their interval away from either end.
_SPLIT_GUARD = 0.25
# Pruning keeps the least-squares SSR at most this fraction of s, leaving the
# smoothing step some slack. Pruning to s itself left almost none on measured
# feed traces at their noise-level s: the rate curves followed the
# least-squares fit, and the median error of model predictions driven by them
# doubled.
_PRUNE_FRACTION = 0.95
_MIN_KNOT_GAP = 1e-7
# Sample knots this close to a jump or kink (normalized time, a few ulps) are
# dropped: they are the cut up to roundoff. Larger gaps would cost exactness
# at s = 0 for samples just off a cut.
_CUT_SNAP = 8 * np.finfo(float).eps
# Null-space weight above which a hat function's value counts as undetermined.
_NULL_WEIGHT = 1e-8
# Use the midpoint without guide mass when at most two interior samples remain.
_MEDIAN_SAMPLE_THRESHOLD = 2
# ptp(y) at or below this fraction of max|y| counts as a constant trace.
_SCALE_FLOOR = 1e-12
# Normalized SSR floor per sample: s = 0 is met up to roundoff.
_S_FLOOR = 1e-12
# Relative SSR allowance on s for roundoff and Clarabel tolerance, so a budget
# that a fit meets exactly is not rejected.
_S_RTOL = 1e-6
# Ridge relative to mean(diag(B'B)); covers knot intervals without samples.
_RIDGE = 1e-12
# The smoothing step aims this far (relative) inside the budget, or at half the
# remaining slack if that is smaller, so solver tolerance cannot overshoot s.
_SMOOTHING_MARGIN = 1e-3
# Root-find range of log10(lam) with the banded normal equations. Their
# condition number grows like lam (the penalty is scaled to the data term),
# while the lam that a very smooth fit needs grows like the knot count to the
# fourth. Above 1e10 they lose accuracy (1e16 on 1000 knots: SSR off by a
# third), and on 10,000 knots already at 1e10 (SSR off by up to 1e-3).
_LOG_LAM_MIN = -12.0
_LOG_LAM_MAX = 10.0
# Upper end of the root-find with the augmented system. There the fit is the
# penalty's null space (per segment between jumps, one line with corners at
# the kinks) to about 1e-9 in SSR on 10,000 knots.
_LOG_LAM_LIMIT = 24.0
_LOG_LAM_XTOL = 1e-6
# Clarabel duality-gap tolerances (absolute and relative) of the least-energy
# solve. The relative gap is divided by max(1, |objective|), so with the
# defaults (1e-8) both act as an absolute 1e-8. The normalized energy objective
# shrinks with the cube of the knot spacing (about 1e-10 at 1500 knots), so the
# defaults stop far from the optimum on dense layouts; 1e-14 is out of reach.
_CONIC_GAP_TOL = 1e-12
# Narrow-miss thresholds (relative + additive on sqrt(SSR)) for retrying a
# nonnegative least-SSR solve with tighter Clarabel gap and feasibility
# tolerances.
_LEAST_SSR_RETRY_RTOL = 0.05
_LEAST_SSR_RETRY_ATOL = 1e-6
# Doubling cap and floor when lifting unpinned coefficients to remove Clarabel
# tolerance violations near pinned ends.
_LIFT_MAX_STEPS = 60
_LIFT_MIN_STEP = 1e-15


@dataclass(frozen=True)
class SmoothingFit:
    """Result of `fit_smoothing`: a piecewise cubic in local power basis.

    Lower-degree fits have zero higher coefficients.

    Piece `i` covers `[breaks[i], breaks[i + 1])` and evaluates to
    `a + b dt + c dt**2 + d dt**3` with `(a, b, c, d) = coeffs[i]` and
    `dt = t - breaks[i]`. Breaks include every jump and kink time exactly, and
    `segment_start_piece_idx` holds the index of the piece starting at `t[0]` and
    at each jump, so `breaks[segment_start_piece_idx[1:]] == jump_times`. These are
    the `TimeSeries` spline arrays with continuity side `"right"`.

    Attributes:
        breaks: Ascending piece boundaries from `t[0]` to `t[-1]`.
        coeffs: Local ascending power coefficients, shape `(n_pieces, 4)`.
        segment_start_piece_idx: Piece index starting each segment.
        jump_times: Jump times as passed in.
        kink_times: Kink times as passed in. For degree 1 also every other
            interior break that is not a jump: the slope is free at every knot
            of a degree-1 spline, so each knot is a kink.
        degree: Spline degree of the fit.
        s: Requested SSR budget.
        ssr: Achieved sum of squared residuals at the samples, at most `s` (up
            to the relative allowance and roundoff floor of `s`).
        interior_knots: Number of simple interior knots (input jump and kink
            knots excluded). Degree-1 simple knots are counted, although
            `kink_times` lists them too.
    """

    breaks: np.ndarray
    coeffs: np.ndarray
    segment_start_piece_idx: np.ndarray
    jump_times: np.ndarray
    kink_times: np.ndarray
    degree: int
    s: float
    ssr: float
    interior_knots: int

    def evaluate(self, t, nu: int = 0, side: str = "right") -> np.ndarray:
        """Evaluate the `nu`-th derivative at times `t` with plain numpy.

        At a break (jump or knot) `side="right"` uses the piece starting there,
        `side="left"` the piece ending there, so at a jump time it returns the
        left limit. Outside `[t[0], t[-1]]` the end pieces extrapolate.
        """
        if side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'.")
        t = np.asarray(t, dtype=np.float64)
        index = np.clip(
            np.searchsorted(self.breaks, t, side=side) - 1, 0, len(self.coeffs) - 1
        )
        dt = t - self.breaks[index]
        coeffs = self.coeffs
        for _ in range(nu):
            coeffs = coeffs[:, 1:] * np.arange(1, coeffs.shape[1])
        out = np.zeros_like(dt)
        for k in reversed(range(coeffs.shape[1])):
            out = out * dt + coeffs[index, k]
        return out


def fit_smoothing(
    t,
    y,
    *,
    s: float,
    jump_times=(),
    kink_times=(),
    degree: int = 3,
    monotone: Monotone | Sequence[Monotone | None] | None = None,
    nonnegative: bool = False,
    max_knots: int | None = None,
    min_samples_for_adaptive_knots: int = _DEFAULT_MIN_SAMPLES_FOR_ADAPTIVE_KNOTS,
    pin_endpoints: bool = False,
) -> SmoothingFit:
    """Fit the smoothest spline with fixed jumps and kinks whose SSR is at most `s`.

    Smoothest means least integrated squared second derivative (see the module
    docstring for the model, the degree-1 penalty and the kinks). Larger `s`
    gives a smoother curve; at very large `s` each segment between jumps
    becomes a straight line with corners at the kinks. A good `s` is about
    `n * sigma**2` for noise standard deviation `sigma`; changing `s` by about
    10% already visibly changes the fit.

    Knots are chosen automatically (see the module docstring). With at least
    `min_samples_for_adaptive_knots` samples and `s > 0` the fit uses at most
    `max_knots` interior knots, not counting jump and kink knots. A budget that
    cannot be met raises.

    Args:
        t: Sample times, finite and strictly increasing, at least two.
        y: Finite sample values, same length as `t`.
        s: Total SSR budget in units of `y**2`, `>= 0`, met up to a relative
            allowance of 1e-6 and a roundoff floor of `1e-12 * n * ptp(y)**2`
            (`1e-12 * n` for traces with `ptp(y) <= 1e-12 * max|y|`). `s = 0`
            puts a knot at every sample and requests interpolation, which
            monotone or nonnegative constraints can make impossible.
        jump_times: Sorted, unique jump times strictly inside `(t[0], t[-1])`.
            Value and all derivatives are free there.
        kink_times: Sorted, unique kink times strictly inside `(t[0], t[-1])`
            and not on a jump. The value is continuous there and the slope is
            free. Kinks do not split the segments that `monotone` refers to.
        degree: Spline degree, 1, 2 or 3.
        monotone: `None` for an unconstrained fit, `"increasing"` or
            `"decreasing"` for all segments, or a sequence with one entry
            (possibly `None`) per segment between consecutive jumps.
            Monotonicity is not imposed across jumps but holds across kinks.
            The constraint orders the B-spline coefficients that act on a
            segment, which is sufficient for monotonicity (also with the
            repeated kink knots), not necessary.
        nonnegative: If `True`, constrain the fitted spline to stay `>= 0`
            everywhere on `[t[0], t[-1]]` (including between observations and
            on both sides of jumps), up to floating-point roundoff in the
            power-basis conversion. Independent of `monotone`: the curve may
            rise and fall freely. The constraint is exact (necessary and
            sufficient for piecewise polynomials of degree 1, 2 or 3), so an
            already nonnegative fit is returned unchanged (except for monotone
            fits with nonunique zero-curvature solutions, where
            `nonnegative=True` returns the closest feasible line instead of an
            arbitrary one). Extrapolation outside `[t[0], t[-1]]` is not
            constrained.
        max_knots: Interior-knot cap for adaptive refinement. Defaults to
            `max(64, n // 10)`. Ignored when using all sample knots.
        min_samples_for_adaptive_knots: With fewer samples, every interior
            sample location is a knot. Defaults to 30. Set to zero to use
            adaptive knots for every positive budget. A zero budget always uses
            sample knots.
        pin_endpoints: Reproduce `y[0]` and `y[-1]` exactly (up to roundoff),
            for example so that the derivative of a cumulative signal integrates
            to the measured net change. Only the ends of the whole trace are
            pinned, not the segment ends at jumps.

    Returns:
        The fit as a piecewise cubic, with the achieved `ssr`.

    Raises:
        ValueError: For invalid input: see the argument descriptions. The
            samples must determine the penalty's null space: per segment
            between jumps, a line with corners at the kinks. This needs at
            least two samples per segment, and enough samples around the kinks
            that every corner value is fixed; a piece without samples between
            two kinks is fine if its neighbours fix both ends. Jumps and kinks
            must stay distinct and inside the trace in normalized time
            `(t - t[0]) / (t[-1] - t[0])`, and every sample must stay on its
            side of each jump there. Pinned endpoints of a trace without
            jumps must agree with its direction, and with `nonnegative=True`
            both pinned endpoints must be `>= 0`. Also raised, before any
            spline solve, if even the closest feasible sequence at the samples
            (isotonic regression and/or nonnegative clipping, respecting pinned
            endpoints) misses `s`.
        RuntimeError: If the least-squares SSR on the final knots still
            exceeds `s` (adaptive knot cap reached, no interval left to split,
            or sample knots too few for the constraints), if a Clarabel solve
            fails, if a nonnegative smoothing solve overshoots `s` despite
            slack, or if nonnegative tolerance projection fails.
    """
    t, y, jumps, kinks, signs, s = _validate(
        t, y, s, jump_times, kink_times, monotone, nonnegative, pin_endpoints
    )
    if degree not in _DEGREES:
        raise ValueError(f"degree must be one of {_DEGREES}.")
    n = len(t)
    if max_knots is None:
        max_knots = max(_MIN_DEFAULT_KNOTS, n // _DEFAULT_KNOT_DIVISOR)
    if max_knots < 0:
        raise ValueError("max_knots must be nonnegative.")

    if min_samples_for_adaptive_knots < 0:
        raise ValueError("min_samples_for_adaptive_knots must be nonnegative.")

    t0, span = t[0], t[-1] - t[0]
    y0 = y.min()
    scale = np.ptp(y)
    if scale <= _SCALE_FLOOR * np.max(np.abs(y)):
        scale = 1.0
    x, z = (t - t0) / span, (y - y0) / scale
    u, v = (jumps - t0) / span, (kinks - t0) / span
    # Jumps and kinks split the pilot, and new knots keep away from both.
    cuts = np.sort(np.r_[u, v])
    _check_cuts(t, jumps, kinks, x, u, v, cuts)
    s_norm = max(s / scale**2 * (1 + _S_RTOL), _S_FLOOR * n)
    edges = np.r_[0.0, u, 1.0]
    pins = (z[0], z[-1]) if pin_endpoints else None
    z_floor = -y0 / scale if nonnegative else None

    if signs is not None or z_floor is not None:
        floor = _constraint_floor(z, x, u, signs, z_floor, pin_endpoints)
        if floor > s_norm:
            floor_data = floor * scale**2
            if signs is not None and z_floor is not None:
                raise ValueError(
                    f"Monotone nonnegative fit cannot meet s={s:.6g}: even the "
                    f"closest monotone nonnegative sequence has SSR "
                    f"{floor_data:.6g}. Increase s to at least that, or check "
                    "the requested directions and pinned endpoints."
                )
            if signs is not None:
                raise ValueError(
                    f"Monotone fit cannot meet s={s:.6g}: even the closest "
                    f"monotone sequence has SSR {floor_data:.6g}. Increase s "
                    "to at least that, or check the requested directions and "
                    "pinned endpoints."
                )
            raise ValueError(
                f"Nonnegative fit cannot meet s={s:.6g}: negative samples alone "
                f"give SSR {floor_data:.6g}. Increase s to at least that."
            )

    adaptive = n >= min_samples_for_adaptive_knots and s > 0

    def run_fit(floor_z: float | None) -> tuple[np.ndarray, _Solution]:
        def least_squares(interior: np.ndarray) -> _Solution:
            system = _System(x, z, _knot_vector(interior, u, v, degree), degree, pins)
            free = system.solution(system.solve())
            if _feasible(free, edges, signs, floor_z):
                return free
            return _conic(system, s_norm, edges, signs, floor_z, target=None)

        if not adaptive:
            # Knots at every interior sample: the exact smoothing spline among
            # all splines of this degree (per segment), so no refinement is
            # needed. Samples at jumps and kinks already sit on their knot; one
            # more knot there would raise its multiplicity and turn a kink into
            # a jump. A sample a few ulps off a cut (e.g. 0.35 vs
            # 0.35000000000000003) would give a second break there with an
            # undeclared slope step, so it gets no knot either. The samples
            # themselves stay in the fit.
            interior = x[1:-1]
            if len(cuts):
                # Distance to the nearest cut, via the cuts on either side.
                right = np.searchsorted(cuts, interior).clip(max=len(cuts) - 1)
                left = (right - 1).clip(min=0)
                gap = np.minimum(
                    np.abs(interior - cuts[left]), np.abs(interior - cuts[right])
                )
                interior = interior[gap > _CUT_SNAP]
            best = least_squares(interior)
            batches = []
        else:
            interior, best, batches = _refine(
                x, least_squares, s_norm, cuts, v, max_knots
            )
        if best.ssr > s_norm:
            capped = adaptive and len(interior) >= max_knots
            raise RuntimeError(
                f"Cannot meet s={s:.6g} with {len(interior)} interior knots (least "
                f"SSR {best.ssr * scale**2:.6g}). Increase s"
                + (" or max_knots." if capped else ".")
            )
        if batches:
            interior, best = _bisect_last_batch(
                interior, batches[-1], least_squares, s_norm, best
            )
        if adaptive:
            interior, best = _prune(interior, least_squares, s_norm, degree, best)
        solution = _smoothest(
            best, s_norm, edges, signs, floor_z, u, v, use_null_shortcut=nonnegative
        )
        if solution.ssr > s_norm:
            if floor_z is not None and best.ssr < (1.0 - _SMOOTHING_MARGIN) * s_norm:
                raise RuntimeError(
                    f"Nonnegative smoothing solve overshot s={s:.6g} "
                    f"(SSR {solution.ssr * scale**2:.6g}) despite slack "
                    f"(least SSR {best.ssr * scale**2:.6g})."
                )
            # Solver tolerance overshot s at almost zero slack; the least-squares
            # curve meets s and is the only feasible one.
            solution = best
        return interior, solution

    # Try without the nonnegative bound first so an already nonnegative fit is
    # returned unchanged (same adaptive knots, no inactive huge z_floor in
    # Clarabel on high-offset monotone traces).
    interior, solution = run_fit(None)
    if z_floor is not None and not _nonnegative(solution, z_floor):
        interior, solution = run_fit(z_floor)

    breaks, coeffs, starts = _to_power_basis(
        solution, u, v, t, jumps, kinks, t0, span, y0, scale
    )
    if degree == 1:
        kinks = np.setdiff1d(breaks[1:-1], jumps)
    return SmoothingFit(
        breaks=breaks,
        coeffs=coeffs,
        segment_start_piece_idx=starts,
        jump_times=jumps,
        kink_times=kinks,
        degree=degree,
        s=float(s),
        ssr=float(solution.ssr * scale**2),
        interior_knots=len(interior),
    )


def _validate(t, y, s, jump_times, kink_times, monotone, nonnegative, pin_endpoints):
    """Return checked float arrays and the per-segment signs."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    jumps = np.atleast_1d(np.asarray(jump_times, dtype=np.float64))
    kinks = np.atleast_1d(np.asarray(kink_times, dtype=np.float64))
    if t.ndim != 1 or y.shape != t.shape or jumps.ndim != 1 or kinks.ndim != 1:
        raise ValueError(
            "t, y, jump_times and kink_times must be 1D; t and y of equal length."
        )
    if len(t) < 2:
        raise ValueError("At least two samples are required.")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
        raise ValueError("t and y must be finite.")
    if np.any(np.diff(t) <= 0):
        raise ValueError("t must be strictly increasing.")
    if not (np.isfinite(s) and s >= 0):
        raise ValueError("s must be finite and nonnegative.")
    for name, times in (("jump_times", jumps), ("kink_times", kinks)):
        if not np.all(np.isfinite(times)):
            raise ValueError(f"{name} must be finite.")
        if np.any(np.diff(times) <= 0):
            raise ValueError(f"{name} must be sorted and unique.")
        if len(times) and not (times[0] > t[0] and times[-1] < t[-1]):
            raise ValueError(f"{name} must lie strictly inside (t[0], t[-1]).")
    if np.isin(kinks, jumps).any():
        raise ValueError(
            f"kink_times {np.intersect1d(kinks, jumps).tolist()} are also jumps."
        )

    n_pieces = len(jumps) + 1
    if monotone is None:
        signs = None
    else:
        entries = (
            (monotone,) * n_pieces if isinstance(monotone, str) else tuple(monotone)
        )
        if len(entries) != n_pieces:
            raise ValueError(
                f"monotone has {len(entries)} entries for {n_pieces} segments."
            )
        if not all(entry in _MONOTONE_SIGNS for entry in entries):
            raise ValueError(
                "monotone entries must be None, 'increasing' or 'decreasing'."
            )
        signs = tuple(_MONOTONE_SIGNS[entry] for entry in entries)
        if not any(signs):
            signs = None
    # Without jumps both pins act on one segment, so they must follow its
    # direction. With jumps, the free jump in between absorbs any mismatch.
    if (
        pin_endpoints
        and signs is not None
        and not len(jumps)
        and signs[0] * (y[-1] - y[0]) < 0
    ):
        raise ValueError(
            f"Pinned endpoints {y[0]} and {y[-1]} contradict monotone={monotone!r}."
        )
    if pin_endpoints and nonnegative and (y[0] < 0 or y[-1] < 0):
        raise ValueError(
            f"Pinned endpoints {y[0]} and {y[-1]} contradict nonnegative=True."
        )
    return t, y, jumps, kinks, signs, float(s)


def _check_cuts(t, jumps, kinks, x, u, v, cuts):
    """Raise unless the samples determine the penalty's null space.

    `x`, `u`, `v` and `cuts` (sorted `u` and `v`) are the samples, jumps and
    kinks in normalized time. Normalization must keep the cuts distinct and
    strictly inside (0, 1), or a jump and a kink would share a knot, and keep
    every sample on its side of each jump. A sample that crosses a kink or
    lands on it does no harm, as the value is continuous there.

    The null space (per segment between jumps, a line with corners at the
    kinks) is the degree-1 spline without interior knots. The samples
    determine it if its design matrix has full column rank (columns: 2 + 2 per
    jump + 1 per kink); a piece without samples between two kinks is fine if
    its neighbours fix both ends. Within a piece between cuts all rows lie in
    the span of the two hat functions at its ends, so the first and last
    sample of each piece give the same rank as all samples.
    """
    if np.any(np.diff(np.r_[0.0, cuts, 1.0]) <= 0):
        raise ValueError(
            "jump_times and kink_times must stay distinct and strictly inside "
            "(t[0], t[-1]) in normalized time (t - t[0]) / (t[-1] - t[0])."
        )
    side = np.searchsorted(jumps, t, side="right")
    moved = np.flatnonzero(side != np.searchsorted(u, x, side="right"))
    if len(moved):
        i = moved[0]
        raise ValueError(
            f"Sample time {t[i]} and jump time {jumps[min(side[i], len(jumps) - 1)]} "
            "swap sides in normalized time (t - t[0]) / (t[-1] - t[0]). Set the "
            "jump exactly to the sample time, or move it clearly apart."
        )
    piece = np.searchsorted(cuts, x, side="right")
    first = np.r_[True, piece[1:] != piece[:-1]]
    keep = first | np.r_[first[1:], True]
    knots = _knot_vector(np.empty(0), u, v, 1)
    null = null_space(BSpline.design_matrix(x[keep], knots, 1).toarray())
    if null.shape[1]:
        # Column j is the hat function at knots[j + 1]; these are the same
        # times in input units, in the same order.
        times = np.sort(np.r_[t[0], jumps, jumps, kinks, t[-1]])
        free = times[np.any(np.abs(null) > _NULL_WEIGHT, axis=1)]
        raise ValueError(
            "The samples do not determine the fit around the jumps and kinks: "
            f"the values at t = {np.unique(free).tolist()} are undetermined. "
            "Each segment between jumps needs two samples, and each line piece "
            "between kinks needs enough samples on it or next to it."
        )


def _knot_vector(interior, u, v, k) -> np.ndarray:
    """Clamped degree-`k` knots on [0, 1].

    Jumps `u` are repeated `k + 1` times, kinks `v` `k` times.
    """
    ends = [0.0] * (k + 1), [1.0] * (k + 1)
    return np.sort(
        np.r_[ends[0], np.repeat(u, k + 1), np.repeat(v, k), interior, ends[1]]
    )


@dataclass(frozen=True)
class _Solution:
    """B-spline coefficients `c` for one knot layout and their SSR."""

    system: _System
    c: np.ndarray
    ssr: float


class _System:
    """Banded normal equations of the degree-`k` B-spline design `B`.

    `pins` is `None` or the fixed end values `(c[0], c[-1])`.
    """

    def __init__(self, x, z, knots, k, pins):
        self.x, self.z, self.knots, self.k, self.pins = x, z, knots, k, pins
        self.design = BSpline.design_matrix(x, knots, k).tocsr()
        self.normal_band = _to_band(self.design.T @ self.design)
        self.ridge = _RIDGE * self.normal_band[_BAND].mean()
        self.Btz = self.design.T @ z

    def solve(self, penalty_band: np.ndarray | float = 0.0) -> np.ndarray:
        """Minimize `||Bc - z||**2 + c'Pc` with `P` given in banded form."""
        band = self.normal_band + penalty_band
        band[_BAND] += self.ridge
        if self.pins is None:
            return solveh_banded(band, self.Btz)
        # Move the pinned end coefficients to the right-hand side and solve for
        # the others. Dropping the first and last band columns gives the
        # reduced matrix in the same storage.
        c = np.zeros(len(self.Btz))
        c[0], c[-1] = self.pins
        rhs = self.Btz - _band_matvec(band, c)
        if len(c) > 2:
            c[1:-1] = solveh_banded(band[:, 1:-1], rhs[1:-1])
        return c

    def solve_augmented(self, root) -> np.ndarray:
        """Minimize `||Bc - z||**2 + ||Rc||**2` via the augmented system.

        Same minimizer as `solve` with the penalty `R'R` (and the same ridge
        and pins), but the sparse system `[[I, A], [A', 0]]` with
        `A = [B; R; ridge]` is conditioned like `A`, not like the normal
        equations `A'A`. That keeps very stiff penalties accurate, at one to
        two orders of magnitude the cost of a banded solve.
        """
        m = self.design.shape[1]
        ridge = np.sqrt(self.ridge) * sparse.eye(m)
        A = sparse.vstack([self.design, root, ridge], format="csc")
        rhs = np.r_[self.z, np.zeros(A.shape[0] - len(self.z))]
        c = np.zeros(m)
        free = np.arange(m)
        if self.pins is not None:
            c[0], c[-1] = self.pins
            rhs -= A @ c
            free = free[1:-1]
            A = A[:, free]
        rows = A.shape[0]
        K = sparse.bmat([[sparse.eye(rows), A], [A.T, None]], format="csc")
        c[free] = spsolve(K, np.r_[rhs, np.zeros(len(free))])[rows:]
        return c

    def residual(self, c: np.ndarray) -> np.ndarray:
        return self.design @ c - self.z

    def solution(self, c: np.ndarray) -> _Solution:
        r = self.residual(c)
        return _Solution(self, c, float(r @ r))


def _refine(x, least_squares, s_norm, cuts, kinks, max_knots):
    """Add knot batches until the least-squares SSR meets `s_norm` or the cap.

    `cuts` are the jump and kink times: they split the pilot and bound the
    intervals that new knots split; `kinks` are the kink times alone. Returns
    the interior knots, the least-squares solution on them and the list of
    inserted batches, each in score order (worst interval first).
    """
    interior = np.empty(0)
    batches: list[list[float]] = []
    guide = None
    while True:
        best = least_squares(interior)
        limit = max_knots - len(interior)
        if best.ssr <= s_norm or limit <= 0:
            return interior, best, batches
        if guide is None:
            with warnings.catch_warnings():
                # FITPACK warns when a short piece misses the pilot's smoothing
                # target; the pilot only guides knot placement.
                warnings.simplefilter("ignore", RuntimeWarning)
                guide = _pilot_guide(x, best.system.z, cuts, s_norm / len(x))
        residual = best.system.residual(best.c)
        inner_edges = np.sort(np.r_[cuts, interior])
        new = _choose_knots(x, residual, inner_edges, kinks, limit, guide)
        if not new:
            return interior, best, batches
        batches.append(new)
        interior = np.sort(np.r_[interior, new])


def _bisect_last_batch(interior, last, least_squares, s_norm, best):
    """Keep the shortest prefix of the last batch that still meets `s_norm`.

    Refinement adds whole batches, so the last one usually overshoots. The
    batch is in score order, so a prefix keeps the knots where residuals were
    largest. Costs about log2(len(last)) extra least-squares solves.
    """
    previous = np.setdiff1d(interior, last)
    lo, hi = 0, len(last)  # the prefix of length lo misses s, hi meets it
    while hi - lo > 1:
        mid = (lo + hi) // 2
        trial = np.sort(np.r_[previous, last[:mid]])
        candidate = least_squares(trial)
        if candidate.ssr <= s_norm:
            hi, best, interior = mid, candidate, trial
        else:
            lo = mid
    return interior, best


def _prune(interior, least_squares, s_norm, k, best):
    """Remove knots, least significant first, while least squares keeps slack.

    Refinement adds knots in batches, so later knots can make earlier ones
    unnecessary. Each step ranks the knots by `_significance` on the current
    least-squares fit and tries to remove a batch of the least significant
    ones; a removal stands if the least-squares SSR on the rest stays at most
    `_PRUNE_FRACTION * s_norm`. The batch starts at half the knots and halves
    after each rejection, so this costs about log2(len(interior)) solves plus
    one per accepted batch.
    """
    batch = (len(interior) + 1) // 2
    while batch:
        order = np.argsort(_significance(best, interior, k))
        trial = np.delete(interior, order[:batch])
        candidate = least_squares(trial)
        if candidate.ssr <= _PRUNE_FRACTION * s_norm:
            interior, best = trial, candidate
            batch = min(batch, (len(interior) + 1) // 2)
        else:
            batch //= 2
    return interior, best


def _significance(best: _Solution, interior, k) -> np.ndarray:
    """Jump of the `k`-th derivative at each interior knot, times width**k.

    The width is the mean of the knot's two intervals. The product estimates
    how much the curve changes near the knot if the knot is removed (the
    standard knot-removal measure).
    """
    spline = BSpline(best.system.knots, best.c, k)
    breaks = np.unique(spline.t)
    i = np.searchsorted(breaks, interior)
    left = (breaks[i - 1] + breaks[i]) / 2
    right = (breaks[i] + breaks[i + 1]) / 2
    jump = spline(right, nu=k) - spline(left, nu=k)
    return np.abs(jump) * (right - left) ** k


def _smoothest(
    best: _Solution,
    s_norm,
    edges,
    signs,
    z_floor,
    jumps,
    kinks,
    *,
    use_null_shortcut: bool,
) -> _Solution:
    """Least `f''` energy curve on `best`'s knots with SSR at the target.

    Constrained fits first try the unconstrained curve (banded root-find): if
    it already satisfies the active constraints, it is also the constrained
    optimum and Clarabel is skipped. When `use_null_shortcut` is set (for
    `nonnegative=True` fits), if the closest feasible curve in the penalty's
    null space (piecewise linear with corners at kinks) meets `s_norm`, it is
    returned directly rather than letting Clarabel pick an arbitrary
    zero-curvature solution inside the SSR ball.
    """
    system = best.system

    def null_solution() -> _Solution | None:
        null_system = _System(
            system.x,
            system.z,
            _knot_vector(np.empty(0), jumps, kinks, 1),
            1,
            system.pins,
        )
        null_free = null_system.solution(null_system.solve())
        if null_free.ssr > s_norm:
            return None
        null_sol = (
            null_free
            if _feasible(null_free, edges, signs, z_floor)
            else _conic(
                null_system, min(s_norm, 1.0), edges, signs, z_floor, target=None
            )
        )
        if null_sol.ssr <= s_norm:
            return _embed_linear(null_sol, system, edges, kinks)
        return None

    if best.ssr * (1 + 2 * _S_RTOL) >= s_norm:
        # Only the roundoff allowance is left as slack, so the QP would fail;
        # still prefer a feasible zero-curvature curve over an arbitrary
        # least-squares curve when nonunique between samples.
        return (null_solution() if use_null_shortcut else None) or best
    target = s_norm * (1.0 - min(_SMOOTHING_MARGIN, (1.0 - best.ssr / s_norm) / 2))
    root = _curvature_root(system.knots, system.k, kinks)
    if not root.count_nonzero():
        # Degree 1 without interior knots: lines with corners at kinks.
        return (null_solution() if use_null_shortcut else None) or best
    gram = (root.T @ root).tocsr()
    free = _penalized(best, target, gram, root)
    if _feasible(free, edges, signs, z_floor):
        return free
    if use_null_shortcut:
        null_sol = null_solution()
        if null_sol is not None:
            return null_sol
    return _conic(system, s_norm, edges, signs, z_floor, target=target, gram=gram)


def _embed_linear(null_sol: _Solution, system: _System, edges, kinks) -> _Solution:
    """Represent a degree-1 null-space spline in `system`'s degree-`k` basis.

    By Marsden's identity, evaluating each segment's piecewise-linear curve at
    the Greville abscissae of `system.knots` reproduces it exactly across
    interior knots and kinks of multiplicity `k`.
    """
    knots = system.knots
    k = system.k
    c = np.zeros(len(knots) - k - 1)
    null_knots = null_sol.system.knots
    for j in range(len(edges) - 1):
        a, b = edges[j], edges[j + 1]
        active = _segment_coeffs(knots, k, a, b)
        xi = np.clip(
            np.mean([knots[active + r] for r in range(1, k + 1)], axis=0), a, b
        )
        n_active = _segment_coeffs(null_knots, 1, a, b)
        xp = np.r_[a, kinks[(kinks > a) & (kinks < b)], b]
        c[active] = np.interp(xi, xp, null_sol.c[n_active])
    return system.solution(c)


def _nonnegative(solution: _Solution, z_floor: float) -> bool:
    """Whether `solution` stays `>= z_floor` everywhere on its domain."""
    if np.min(solution.c) >= z_floor:
        return True
    if solution.system.k == 1:
        return False
    return _piece_min(solution.system.knots, solution.c, solution.system.k) >= z_floor


def _feasible(solution: _Solution, edges, signs, z_floor) -> bool:
    """Whether `solution` satisfies the requested monotone and nonnegative bounds."""
    if signs is not None and not _ordered(solution, edges, signs):
        return False
    return z_floor is None or _nonnegative(solution, z_floor)


def _ordered(solution: _Solution, edges, signs) -> bool:
    """Whether the coefficients satisfy the monotone ordering of `_conic`."""
    index, sign = _monotone_pairs(
        solution.system.knots, solution.system.k, edges, signs
    )
    return bool(np.all(sign * np.diff(solution.c)[index] >= 0))


def _penalized(best: _Solution, target, gram, root) -> _Solution:
    """Unconstrained least-energy curve with SSR at `target` (Reinsch).

    Root-finds the smoothing parameter of the banded penalized least squares
    (penalty `gram = root'root`). If even `lam = 10**_LOG_LAM_MAX` leaves SSR
    below the target, root-finds again with augmented solves only, up to
    `_LOG_LAM_LIMIT`, where the curve is the penalty's null space. Returns
    `best` if even the least penalty misses the target.
    """
    system = best.system
    penalty = _to_band(gram)
    # Scale the penalty to the data term so the log-lam range fits all layouts.
    scale = system.normal_band[_BAND].sum() / penalty[_BAND].sum()
    penalty *= scale

    def solve(log_lam: float) -> _Solution:
        return system.solution(system.solve(10.0**log_lam * penalty))

    def solve_stiff(log_lam: float) -> _Solution:
        weight = np.sqrt(10.0**log_lam * scale)
        return system.solution(system.solve_augmented(weight * root))

    # The SSR increases monotonically with lam, from the least-squares SSR to that
    # of the penalty's null space.
    if solve(_LOG_LAM_MAX).ssr < target:
        smoothest = solve_stiff(_LOG_LAM_LIMIT)
        if smoothest.ssr <= target:
            return smoothest
        # Bracket from the bottom: near the cap the banded and augmented SSRs
        # differ, so the target may lie below the augmented SSR there.
        log_lam = brentq(
            lambda g: solve_stiff(g).ssr - target,
            _LOG_LAM_MIN,
            _LOG_LAM_LIMIT,
            xtol=_LOG_LAM_XTOL,
        )
        return solve_stiff(log_lam)
    if solve(_LOG_LAM_MIN).ssr >= target:
        return best
    log_lam = brentq(
        lambda g: solve(g).ssr - target,
        _LOG_LAM_MIN,
        _LOG_LAM_MAX,
        xtol=_LOG_LAM_XTOL,
    )
    return solve(log_lam)


def _band_matvec(band: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Product of the symmetric matrix in upper band storage with `c`."""
    out = band[_BAND] * c
    for k in range(1, _BAND + 1):
        diagonal = band[_BAND - k, k:]
        out[:-k] += diagonal * c[k:]
        out[k:] += diagonal * c[:-k]
    return out


def _constraint_floor(z, x, u, signs, z_floor, pin_endpoints) -> float:
    """Least SSR of any sequence satisfying the active monotone/nonnegative bounds.

    A constrained spline satisfies these bounds at the samples, so no feasible
    fit gets below this, whatever its knots. Isotonic regression costs O(n) per
    monotone segment. A pinned trace end has zero residual and bounds its
    segment; isotonic regression under constant bounds (pins and/or `z_floor`)
    is the clipped unbounded one. On non-monotone segments with `z_floor`, the
    closest nonnegative sequence simply clips negative samples to `z_floor`.
    """
    # Samples at a jump time belong to the right segment.
    offsets = np.r_[0, np.searchsorted(x, u, side="left"), len(x)]
    n_segs = len(u) + 1
    last = n_segs - 1
    floor = 0.0
    for j in range(n_segs):
        seg = z[offsets[j] : offsets[j + 1]]
        pin_start = pin_endpoints and j == 0
        pin_end = pin_endpoints and j == last
        free = seg[int(pin_start) : len(seg) - int(pin_end)]
        if not len(free):
            continue
        sign = 0 if signs is None else signs[j]
        if sign:
            w = sign * seg  # increasing orientation
            w_free = sign * free
            lo = (
                w[0]
                if pin_start
                else (z_floor if (z_floor is not None and sign > 0) else -np.inf)
            )
            hi = (
                w[-1]
                if pin_end
                else (-z_floor if (z_floor is not None and sign < 0) else np.inf)
            )
            fitted = np.clip(isotonic_regression(w_free).x, lo, hi)
            floor += float(np.sum((fitted - w_free) ** 2))
        elif z_floor is not None:
            floor += float(np.sum(np.minimum(free - z_floor, 0.0) ** 2))
    return floor


def _to_band(matrix) -> np.ndarray:
    """Upper band storage (bandwidth `_BAND`) of a symmetric banded matrix.

    Takes a dense array or a sparse matrix (both have `.diagonal(k)`).
    """
    band = np.zeros((_BAND + 1, matrix.shape[0]))
    for k in range(_BAND + 1):
        band[_BAND - k, k:] = matrix.diagonal(k)
    return band


def _curvature_root(knots: np.ndarray, k: int, kinks: np.ndarray) -> sparse.csr_matrix:
    """Sparse `R` with the penalty Gram matrix `R'R` (bandwidth at most 3).

    `||Rc||**2` is the penalty of coefficients `c`. Degree 2 and 3: rows are
    the basis second derivatives at 2-point Gauss nodes per knot interval,
    times the square roots of the weights, so the Gram is exact. Integrating
    within knot intervals leaves out the slope step at a kink knot. Degree 1:
    rows are the slope changes at each knot between two nonempty intervals,
    weighted so that their squares are divided by the mean width of the two
    intervals, except at the `kinks` (normalized times, equal to their knots).
    Zero-width intervals at jump knots contribute nothing, so the Gram is
    block diagonal across jumps.
    """
    m = len(knots) - k - 1
    if k == 1:
        # Coefficient j is the value at knots[j + 1]; slope j spans width[j],
        # and slopes j and j + 1 meet at knots[j + 2].
        width = np.diff(knots[1:-1])
        bends = (width[:-1] > 0) & (width[1:] > 0) & ~np.isin(knots[2:-2], kinks)
        j = np.flatnonzero(bends)
        left, right = 1 / width[j], 1 / width[j + 1]
        change = sparse.csr_matrix(
            (
                np.c_[left, -left - right, right].ravel(),
                (np.repeat(np.arange(len(j)), 3), (j[:, None] + np.arange(3)).ravel()),
            ),
            shape=(len(j), m),
        )
        weights = 2 / (width[j] + width[j + 1])
        return (sparse.diags(np.sqrt(weights)) @ change).tocsr()
    lo, hi = knots[k : -k - 1], knots[k + 1 : -k]
    keep = hi > lo
    mid, half = (lo[keep] + hi[keep]) / 2, (hi[keep] - lo[keep]) / 2
    offset = half / np.sqrt(3.0)
    nodes = np.r_[mid - offset, mid + offset]
    weights = np.r_[half, half]
    second = _derivative_design(nodes, knots, k, 2)
    return (sparse.diags(np.sqrt(weights)) @ second).tocsr()


def _derivative_design(x, knots, k, nu) -> sparse.csr_matrix:
    """Sparse matrix of the `nu`-th derivatives of the degree-`k` basis at `x`.

    Starts from the degree `k - nu` design matrix and applies the derivative
    recursion `B'_(i,d) = d / (t[i+d] - t[i]) B_(i,d-1) - d / (t[i+d+1] - t[i+1])
    B_(i+1,d-1)` once per degree, with terms of zero-width support dropped
    (repeated knots). At knots `< 1`, `BSpline.design_matrix` evaluates from
    the right, so this returns right-sided derivatives there.
    """
    design = BSpline.design_matrix(x, knots, k - nu).tocsr()
    for d in range(k - nu + 1, k + 1):
        count = len(knots) - d - 1  # degree-d basis functions
        i = np.arange(count)
        with np.errstate(divide="ignore"):
            up = np.where(knots[i + d] > knots[i], d / (knots[i + d] - knots[i]), 0.0)
            down = np.where(
                knots[i + d + 1] > knots[i + 1],
                d / (knots[i + d + 1] - knots[i + 1]),
                0.0,
            )
        step = sparse.csr_matrix(
            (np.r_[up, -down], (np.r_[i, i + 1], np.r_[i, i])), shape=(count + 1, count)
        )
        design = design @ step
    return design.tocsr()


def _segment_coeffs(knots: np.ndarray, k: int, a: float, b: float) -> np.ndarray:
    """Indices of degree-`k` B-spline basis functions supported inside `(a, b)`."""
    m = len(knots) - k - 1
    return np.flatnonzero((knots[:m] < b) & (knots[k + 1 :] > a))


def _nonempty_pieces(knots: np.ndarray, k: int) -> np.ndarray:
    """Knot indices `r` of nonempty intervals `[knots[r], knots[r + 1]]`."""
    m = len(knots) - k - 1
    return np.flatnonzero(knots[k + 1 : m + 1] > knots[k:m]) + k


def _monotone_pairs(knots, k, edges, signs):
    """Return `(i, sign)` arrays meaning `sign * (c[i + 1] - c[i]) >= 0`.

    For each constrained segment, all consecutive B-spline coefficients whose
    basis functions act on that segment must be ordered. No basis function spans
    a jump, so segments are constrained independently.
    """
    index, sign = [], []
    for j, s in enumerate(signs):
        if s:
            active = _segment_coeffs(knots, k, edges[j], edges[j + 1])
            index.append(active[:-1])
            sign.append(np.full(len(active) - 1, float(s)))
    return np.concatenate(index), np.concatenate(sign)


def _project(c, index, sign, pins=None):
    """Clip coefficient increments to the allowed signs and re-accumulate.

    Removes solver-tolerance violations of the monotone constraints, so the
    curve is exactly monotone. With `pins`, the result starts and ends exactly
    at the pinned values: the end mismatch goes onto the last unconstrained
    increment (across a jump or inside an unconstrained segment), or, without
    one, all increments are rescaled. The latter is a single monotone segment,
    whose pins `_validate` checked against its direction.
    """
    lower = np.full(len(c) - 1, -np.inf)
    upper = np.full(len(c) - 1, np.inf)
    lower[index[sign > 0]] = 0.0
    upper[index[sign < 0]] = 0.0
    increments = np.clip(np.diff(c), lower, upper)
    if pins is None:
        return c[0] + np.r_[0.0, np.cumsum(increments)]
    total = pins[1] - pins[0]
    free = np.flatnonzero(np.isinf(lower) & np.isinf(upper))
    if len(free):
        increments[free[-1]] += total - increments.sum()
    elif increments.sum() != 0.0:
        increments *= total / increments.sum()
    else:
        increments[:] = total / len(increments)
    return pins[0] + np.r_[0.0, np.cumsum(increments)]


def _bezier_bases(
    knots: np.ndarray, k: int, piece_indices: np.ndarray
) -> tuple[sparse.csr_matrix, ...]:
    """Linear maps `(E_0, ..., E_k)` from B-spline to local Bernstein coefficients."""
    lo = knots[piece_indices]
    h = knots[piece_indices + 1] - lo
    d0 = BSpline.design_matrix(lo, knots, k).tocsr()
    d1 = sparse.diags(h) @ _derivative_design(lo, knots, k, 1)
    d2 = sparse.diags(h**2 / 2.0) @ _derivative_design(lo, knots, k, 2)
    if k == 2:
        return d0, d0 + d1 / 2.0, d0 + d1 + d2
    d3 = sparse.diags(h**3 / 6.0) @ _derivative_design(lo, knots, k, 3)
    return (
        d0,
        d0 + d1 / 3.0,
        d0 + 2.0 * d1 / 3.0 + d2 / 3.0,
        d0 + d1 + d2 + d3,
    )


def _piece_min(
    knots: np.ndarray, c: np.ndarray, k: int, piece_indices: np.ndarray | None = None
) -> float:
    """Exact global minimum of a degree-2 or 3 B-spline over selected pieces."""
    rs = _nonempty_pieces(knots, k) if piece_indices is None else piece_indices
    lo = knots[rs]
    h = knots[rs + 1] - lo
    spline = BSpline(knots, c, k)
    a0 = spline(lo, nu=0)
    a1 = h * spline(lo, nu=1)
    a2 = 0.5 * h**2 * spline(lo, nu=2)
    a3 = (h**3 / 6.0) * spline(lo, nu=3) if k == 3 else np.zeros_like(a0)
    # Use exact clamped end coefficients so roundoff in Taylor evaluation at a
    # zero-pinned trace end cannot make an unliftable end look negative.
    start = np.where(lo == knots[0], c[0], a0)
    end = np.where(knots[rs + 1] == knots[-1], c[-1], a0 + a1 + a2 + a3)
    best = float(np.min(np.minimum(start, end)))
    qa, qb, qc = 3.0 * a3, 2.0 * a2, a1
    disc = qb**2 - 4.0 * qa * qc
    has = disc >= 0.0
    if not np.any(has):
        return best
    aq, bq, cq = qa[has], qb[has], qc[has]
    # Citardauq's stable quadratic roots avoid cancellation on nearly quadratic
    # cubics and recover the linear root cq / q when aq == 0.
    q = -0.5 * (bq + np.copysign(np.sqrt(disc[has]), bq))
    with np.errstate(divide="ignore", invalid="ignore"):
        roots = (q / aq, cq / q)
    for u in roots:
        ok = (u > 0.0) & (u < 1.0)
        if np.any(ok):
            uo = u[ok]
            val = a0[has][ok] + uo * (
                a1[has][ok] + uo * (a2[has][ok] + uo * a3[has][ok])
            )
            best = min(best, float(np.min(val)))
    return best


def _project_nonnegative(
    c: np.ndarray, knots: np.ndarray, k: int, edges, signs, z_floor: float, pins
) -> np.ndarray:
    """Remove tiny Clarabel solver-tolerance violations of `f >= z_floor`.

    Monotone and degree-1 segments clamp coefficients directly (which preserves
    monotonicity and any pinned endpoint `>= z_floor`). Non-monotone degree-2/3
    segments lift their unpinned coefficients so the exact piecewise polynomial
    minimum is `>= z_floor` while keeping pinned endpoints exact.
    """
    c = c.copy()
    m = len(c)
    n_segs = len(edges) - 1
    seg_signs = (0,) * n_segs if signs is None else signs
    all_rs = _nonempty_pieces(knots, k) if k > 1 else None
    for j, s in enumerate(seg_signs):
        active = _segment_coeffs(knots, k, edges[j], edges[j + 1])
        if s != 0 or k == 1:
            c[active] = np.maximum(c[active], z_floor)
            continue
        seg_rs = all_rs[
            (knots[all_rs] >= edges[j]) & (knots[all_rs + 1] <= edges[j + 1])
        ]
        pin_left = pins is not None and j == 0
        pin_right = pins is not None and j == n_segs - 1
        mn = _piece_min(knots, c, k, seg_rs)
        if mn >= z_floor:
            continue
        free = active
        if pin_left:
            free = free[free != 0]
        if pin_right:
            free = free[free != m - 1]
        step = max(z_floor - mn, _LIFT_MIN_STEP)
        for _ in range(_LIFT_MAX_STEPS):
            c[free] += step
            mn = _piece_min(knots, c, k, seg_rs)
            if mn >= z_floor:
                break
            step = max(z_floor - mn, 2.0 * step)
        else:
            raise RuntimeError(
                "Nonnegative tolerance projection failed to lift pinned segment."
            )
    return c


def _nonnegative_cones(
    knots: np.ndarray,
    k: int,
    soc_rs: np.ndarray,
    z_floor: float,
    m: int,
    size: int,
    extra: int,
):
    """Build exact Markov-Lukacs linear + `SOC_3` rows for degree-2/3 pieces."""
    n_soc = len(soc_rs)
    bases = _bezier_bases(knots, k, soc_rs)
    p_idx = np.arange(n_soc)
    if k == 2:
        # Shifted Bernstein B_j = (E_j c) - z_floor >= 0 on [0, 1] iff exists w
        # with B_1 - w >= 0 and (B_0 + B_2, B_0 - B_2, 2 w) in SOC_3.
        E0, E1, E2 = bases
        lin_A = sparse.hstack(
            [
                -E1,
                sparse.eye(n_soc, format="csc"),
                sparse.csc_matrix((n_soc, extra)),
            ],
            format="csc",
        )
        lin_b = np.full(n_soc, -z_floor)
        Ep, Em = (E0 + E2).tocoo(), (E0 - E2).tocoo()
        r_idx = np.concatenate([3 * Ep.row, 3 * Em.row + 1, 3 * p_idx + 2])
        c_idx = np.concatenate([Ep.col, Em.col, m + p_idx])
        v_dat = np.concatenate([-Ep.data, -Em.data, np.full(n_soc, -2.0)])
        soc_A = sparse.csc_matrix((v_dat, (r_idx, c_idx)), shape=(3 * n_soc, size))
        soc_b = np.zeros(3 * n_soc)
        soc_b[0::3] = -2.0 * z_floor
        return [lin_A], [lin_b], soc_A, soc_b, [clarabel.SecondOrderConeT(3)] * n_soc

    # Degree 3: Markov-Lukacs for cubic Bernstein coeffs B_j = (E_j c) - z_floor:
    # p >= 0 on [0, 1] iff exists (u_1, v_1) with
    #   Q_0 = [[B_0, u_1], [u_1, 3 B_2 - 2 v_1]] >= 0  (SOC_3)
    #   Q_1 = [[3 B_1 - 2 u_1, v_1], [v_1, B_3]] >= 0  (SOC_3).
    E0, E1, E2, E3 = bases
    M1_0, M1_1 = (E0 + 3.0 * E2).tocoo(), (E0 - 3.0 * E2).tocoo()
    M2_0, M2_1 = (3.0 * E1 + E3).tocoo(), (3.0 * E1 - E3).tocoo()
    u1_col, v1_col = m + 2 * p_idx, m + 2 * p_idx + 1
    r_idx = np.concatenate(
        [
            6 * M1_0.row,
            6 * p_idx,
            6 * M1_1.row + 1,
            6 * p_idx + 1,
            6 * p_idx + 2,
            6 * M2_0.row + 3,
            6 * p_idx + 3,
            6 * M2_1.row + 4,
            6 * p_idx + 4,
            6 * p_idx + 5,
        ]
    )
    c_idx = np.concatenate(
        [
            M1_0.col,
            v1_col,
            M1_1.col,
            v1_col,
            u1_col,
            M2_0.col,
            u1_col,
            M2_1.col,
            u1_col,
            v1_col,
        ]
    )
    v_dat = np.concatenate(
        [
            -M1_0.data,
            np.full(n_soc, 2.0),
            -M1_1.data,
            np.full(n_soc, -2.0),
            np.full(n_soc, -2.0),
            -M2_0.data,
            np.full(n_soc, 2.0),
            -M2_1.data,
            np.full(n_soc, 2.0),
            np.full(n_soc, -2.0),
        ]
    )
    soc_A = sparse.csc_matrix((v_dat, (r_idx, c_idx)), shape=(6 * n_soc, size))
    soc_b = np.zeros(6 * n_soc)
    soc_b[0::6] = -4.0 * z_floor
    soc_b[1::6] = 2.0 * z_floor
    soc_b[3::6] = -4.0 * z_floor
    soc_b[4::6] = -2.0 * z_floor
    return [], [], soc_A, soc_b, [clarabel.SecondOrderConeT(3)] * (2 * n_soc)


def _conic(
    system: _System, s_norm, edges, signs, z_floor, *, target, gram=None
) -> _Solution:
    """Monotone and/or exact-nonnegative fits with Clarabel.

    Variables are B-spline coefficients `c`, auxiliary variables for exact
    nonnegativity on non-monotone degree-2/3 pieces (1 per degree-2 piece, 2 per
    degree-3 piece), and `tau` when `target=None`.

    `target=None`: least SSR, `min tau` with `||Bc - z|| <= tau`. With
    `z_floor` active, solves unscaled (`root=1`) first and retries at tighter
    gap and feasibility tolerances (`_CONIC_GAP_TOL`) only on failure or a
    narrow miss of `s_norm`.
    Otherwise: `min c'Gc` with `||Bc - z||**2 <= target`, residuals scaled by
    `sqrt(s_norm)` so the cone tolerance is relative to the budget (retrying
    once at Clarabel's default gap tolerance if a nonnegative solve fails at
    `_CONIC_GAP_TOL`). Pinned end coefficients are equality rows.
    """
    m = system.design.shape[1]
    k = system.k
    extra = 1 if target is None else 0
    n_segs = len(edges) - 1
    seg_signs = (0,) * n_segs if signs is None else signs

    # Monotone segments (and degree 1) need only linear coefficient lower
    # bounds; non-monotone degree-2/3 pieces get exact Markov-Lukacs SOC_3
    # constraints.
    nn_cols: list[int] = []
    free_piece_rs: list[np.ndarray] = []
    if z_floor is not None:
        if k == 1:
            nn_cols = list(range(m))
        else:
            all_rs = _nonempty_pieces(system.knots, k)
            for j, s in enumerate(seg_signs):
                active = _segment_coeffs(system.knots, k, edges[j], edges[j + 1])
                if s != 0:
                    nn_cols.append(int(active[0] if s > 0 else active[-1]))
                else:
                    free_piece_rs.append(
                        all_rs[
                            (system.knots[all_rs] >= edges[j])
                            & (system.knots[all_rs + 1] <= edges[j + 1])
                        ]
                    )
                    # A clamped B-spline pinned to zero at an end must have
                    # nonnegative inward slope there, i.e. adjacent coeff >= floor.
                    if system.pins is not None and j == 0 and system.pins[0] <= z_floor:
                        nn_cols.append(int(active[1]))
                    if (
                        system.pins is not None
                        and j == n_segs - 1
                        and system.pins[1] <= z_floor
                    ):
                        nn_cols.append(int(active[-2]))

    soc_rs = np.concatenate(free_piece_rs) if free_piece_rs else np.empty(0, dtype=int)
    n_soc = len(soc_rs)
    n_aux = n_soc * (k - 1)
    size = m + n_aux + extra

    A_blocks: list[sparse.csc_matrix] = []
    b_blocks: list[np.ndarray] = []
    cones = []

    if system.pins is not None:
        A_blocks.append(
            sparse.csc_matrix(([1.0, 1.0], ([0, 1], [0, m - 1])), shape=(2, size))
        )
        b_blocks.append(np.asarray(system.pins, dtype=float))
        cones.append(clarabel.ZeroConeT(2))

    lin_A: list[sparse.csc_matrix] = []
    lin_b: list[np.ndarray] = []
    index = sign = None
    if signs is not None:
        index, sign = _monotone_pairs(system.knots, k, edges, signs)
        rows = np.arange(len(index))
        lin_A.append(
            sparse.csc_matrix(
                (np.r_[sign, -sign], (np.r_[rows, rows], np.r_[index, index + 1])),
                shape=(len(index), size),
            )
        )
        lin_b.append(np.zeros(len(index)))
    if nn_cols:
        cols_arr = np.unique(np.asarray(nn_cols, dtype=int))
        lin_A.append(
            sparse.csc_matrix(
                (-np.ones(len(cols_arr)), (np.arange(len(cols_arr)), cols_arr)),
                shape=(len(cols_arr), size),
            )
        )
        lin_b.append(np.full(len(cols_arr), -z_floor))

    soc_block = None
    if n_soc:
        cone_lin_A, cone_lin_b, soc_A, soc_b, soc_cones = _nonnegative_cones(
            system.knots, k, soc_rs, z_floor, m, size, extra
        )
        lin_A.extend(cone_lin_A)
        lin_b.extend(cone_lin_b)
        soc_block = (soc_A, soc_b, soc_cones)

    if lin_A:
        A_lin = sparse.vstack(lin_A, format="csc")
        A_blocks.append(A_lin)
        b_blocks.append(np.concatenate(lin_b))
        cones.append(clarabel.NonnegativeConeT(A_lin.shape[0]))
    if soc_block is not None:
        A_blocks.append(soc_block[0])
        b_blocks.append(soc_block[1])
        cones.extend(soc_block[2])

    cone_head = (
        sparse.csc_matrix(([-1.0], ([0], [size - 1])), shape=(1, size))
        if extra
        else sparse.csc_matrix((1, size))
    )
    head = 0.0 if extra else np.sqrt(target / s_norm)
    cones.append(clarabel.SecondOrderConeT(len(system.z) + 1))

    q = np.zeros(size)
    if extra:
        q[-1] = 1.0
        P = sparse.csc_matrix((size, size))
    else:
        P_c = sparse.triu(2.0 * gram / gram.diagonal().mean(), format="csc")
        P = sparse.block_diag([P_c, sparse.csc_matrix((n_aux, n_aux))], format="csc")

    zero_tail = sparse.csc_matrix((len(system.z), n_aux + extra))

    def solve_with(root: float, gap_tol: float | None, *, tight_feas: bool = False):
        model = sparse.hstack([system.design / root, zero_tail], format="csc")
        A = sparse.vstack([*A_blocks, cone_head, model], format="csc")
        b = np.concatenate([*b_blocks, np.array([head]), system.z / root])
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        if gap_tol is not None:
            settings.tol_gap_abs = settings.tol_gap_rel = gap_tol
            if tight_feas:
                settings.tol_feas = gap_tol
        result = clarabel.DefaultSolver(P, q, A, b, cones, settings).solve()
        if result.status not in (
            clarabel.SolverStatus.Solved,
            clarabel.SolverStatus.AlmostSolved,
        ):
            return result.status, None
        c = np.asarray(result.x)[:m]
        if signs is not None:
            c = _project(c, index, sign, system.pins)
            if z_floor is not None and system.pins is not None and signs[-1] == 0:
                c[-1] = system.pins[1]
        elif system.pins is not None:
            c[0], c[-1] = system.pins
        if z_floor is not None:
            c = _project_nonnegative(
                c, system.knots, k, edges, signs, z_floor, system.pins
            )
        return result.status, system.solution(c)

    root_s = float(np.sqrt(s_norm))
    if not extra:
        status, solution = solve_with(root_s, _CONIC_GAP_TOL)
        if solution is None and z_floor is not None:
            status, solution = solve_with(root_s, None)
        if solution is None:
            raise RuntimeError(f"Clarabel failed: {status}.")
        return solution

    if z_floor is None:
        status, solution = solve_with(root_s, None)
        if solution is None:
            raise RuntimeError(f"Clarabel failed: {status}.")
        return solution

    # Nonnegative least-SSR: solve unscaled with default tolerances first
    # (well-conditioned across ordinary budgets); retry with tighter gap and
    # feasibility tolerances only on failure or a narrow miss of `s_norm`.
    status, solution = solve_with(1.0, None)
    if solution is None or (
        solution.ssr > s_norm
        and np.sqrt(solution.ssr)
        <= root_s * (1.0 + _LEAST_SSR_RETRY_RTOL) + _LEAST_SSR_RETRY_ATOL
    ):
        _, candidate = solve_with(1.0, _CONIC_GAP_TOL, tight_feas=True)
        if candidate is not None and (solution is None or candidate.ssr < solution.ssr):
            solution = candidate
    if solution is None:
        raise RuntimeError(f"Clarabel failed: {status}.")
    return solution


def _pilot_guide(x, z, cuts, rms2):
    """Per-piece unconstrained pilot; returns concatenated (edges, density).

    The density is `abs(pilot''')`, constant per pilot interval, whose integral
    is the variation of the pilot's second derivative. One pilot per piece
    between jumps and kinks `cuts` (so steps and corners in the data do not
    attract knots), each at the same per-sample RMS as the budget. Pieces with
    fewer than four samples get zero density. Adjacent pieces share an edge,
    giving zero-width cells.
    """
    edges = np.r_[0.0, cuts, 1.0]
    segment = np.searchsorted(cuts, x, side="right")
    all_edges, all_density = [], []
    for j in range(len(edges) - 1):
        xs, zs = x[segment == j], z[segment == j]
        if len(xs) < _MIN_PILOT_SAMPLES:
            cell_edges, density = np.array([edges[j], edges[j + 1]]), np.zeros(1)
        else:
            weights = np.full_like(xs, 1.0 / np.sqrt(rms2))
            nest = min(_PILOT_KNOTS + 8, len(xs) + 4)
            knots = list(
                generate_knots(xs, zs, w=weights, s=float(len(xs)), nest=nest)
            )[-1]
            pilot = make_lsq_spline(xs, zs, knots, w=weights)
            if np.linalg.norm((pilot(xs) - zs) * weights) <= np.sqrt(len(xs)):
                pilot = make_splrep(xs, zs, w=weights, s=float(len(xs)), t=knots)
            cell_edges = np.unique(pilot.t)
            midpoints = (cell_edges[:-1] + cell_edges[1:]) / 2
            density = np.abs(pilot.derivative(3)(midpoints))
            # The pilot spans [xs[0], xs[-1]]; extend it to the segment edges.
            cell_edges[0], cell_edges[-1] = edges[j], edges[j + 1]
        all_edges.append(cell_edges)
        all_density.append(density)
    density = np.concatenate(
        [np.r_[d, 0.0] for d in all_density[:-1]] + [all_density[-1]]
    )
    return np.concatenate(all_edges), density


def _guide_location(a, b, guide):
    """Bisect the guide mass inside `[a, b]`; None if there is none."""
    edges, density = guide
    lo = np.maximum(edges[:-1], a)
    hi = np.minimum(edges[1:], b)
    cumulative = np.cumsum(np.maximum(hi - lo, 0.0) * density)
    if cumulative[-1] == 0.0:
        return None
    half = cumulative[-1] / 2
    i = int(np.searchsorted(cumulative, half))
    before = cumulative[i - 1] if i else 0.0
    return float(lo[i] + (half - before) / density[i])


def _choose_knots(x, residual, inner_edges, kinks, limit, guide):
    """Return up to `limit` new knots in score order (worst interval first).

    Intervals lie between all distinct knots, jump and kink times and are scored
    by their sum of squared residuals. The split guard keeps new knots away from
    interval ends, jump and kink times included. An interval whose only samples
    sit on kinks is not split: a knot inside it reaches no sample. A sample on
    a kink lies on both adjacent pieces, so it then scores the interval on its
    left instead.
    """
    edges = np.r_[0.0, inner_edges, 1.0]
    n_intervals = len(edges) - 1
    index = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n_intervals - 1)
    on_kink = np.isin(x, kinks)
    others = np.bincount(index[~on_kink], minlength=n_intervals)
    index = np.where(on_kink & (others[index] == 0), index - 1, index)
    score = np.bincount(index, residual**2, minlength=n_intervals)
    score[others == 0] = 0.0
    # Intervals too narrow to split must not set the batch cutoff.
    score[np.diff(edges) <= 2 * _MIN_KNOT_GAP] = 0.0
    new: list[float] = []
    for i in np.argsort(-score):
        if len(new) == limit or score[i] < _BATCH_FRACTION * score.max():
            break
        a, b = edges[i], edges[i + 1]
        knot = _guide_location(a, b, guide)
        if knot is None:
            inside = x[(x > a) & (x < b)]
            knot = (
                float(np.median(inside))
                if len(inside) > _MEDIAN_SAMPLE_THRESHOLD
                else (a + b) / 2
            )
        guard = _SPLIT_GUARD * (b - a)
        knot = float(np.clip(knot, a + guard, b - guard))
        if min(knot - a, b - knot) <= _MIN_KNOT_GAP:
            knot = (a + b) / 2
        if min(knot - a, b - knot) > _MIN_KNOT_GAP:
            new.append(knot)
    return new


def _to_power_basis(solution, u, v, t, jumps, kinks, t0, span, y0, scale):
    """Local ascending power coefficients in data units, one piece per interval.

    Pieces start at every distinct knot, jump and kink time. Each piece's Taylor
    coefficients come from right-sided derivatives of the spline at its start.
    Jump and kink breaks are set to the exact input times, which need not
    survive the round trip through normalized time.
    """
    knots = solution.system.knots
    starts_x = np.unique(np.r_[0.0, knots[(knots > 0) & (knots < 1)], u])
    k = solution.system.k
    spline = BSpline(knots, solution.c, k)
    local = np.zeros((len(starts_x), 4))
    for nu, factorial in enumerate((1, 1, 2, 6)[: k + 1]):
        local[:, nu] = spline(starts_x, nu=nu) / factorial
    coeffs = local * (scale / span ** np.arange(4))
    coeffs[:, 0] += y0
    breaks = np.r_[t0 + span * starts_x, t[-1]]
    breaks[0] = t[0]
    segment_starts = np.r_[0, np.searchsorted(starts_x, u)]
    breaks[segment_starts[1:]] = jumps
    breaks[np.searchsorted(starts_x, v)] = kinks
    return breaks, coeffs, segment_starts
