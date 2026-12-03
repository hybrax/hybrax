"""Tests for the break tolerances and the break classifier in spline_ops."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import CubicSpline, make_interp_spline
from scipy.interpolate import PPoly as SciPyPPoly

from hybrax.format.smoothing import fit_smoothing
from hybrax.format.time_series import PPoly, spline_ops
from hybrax.format.time_series.spline_ops import BREAK_RTOL, BREAK_SPAN_FLOOR


def _c2_cubic() -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 10.0, 11)
    poly = PPoly.from_scipy_ppoly(CubicSpline(t, np.sin(t)))
    return np.asarray(poly.breaks), np.asarray(poly.coeffs)


def _with_step(coeffs, breaks, k, kind, delta):
    """Add a value or slope step of size `delta` at break `k`, nothing else."""
    out = coeffs.copy()
    if kind == "value":
        out[k:, 0] += delta
    else:
        # Add delta * (t - breaks[k]) for t >= breaks[k]: continuous value.
        out[k:, 0] += delta * (breaks[k:-1] - breaks[k])
        out[k:, 1] += delta
    return out


def test_tolerances_from_samples_and_from_break_values() -> None:
    breaks = np.asarray([0.0, 1.0, 4.0])
    coeffs = np.asarray([[1.0, 0.5, 0.0, 0.0], [1.5, 0.5, 0.0, 0.0]])
    # Break values 1.0 .. 3.0: span 2, duration 4.
    assert spline_ops.break_tolerances(breaks, coeffs) == pytest.approx(
        (BREAK_RTOL * 2.0, BREAK_RTOL * 0.5)
    )
    # Samples win over break values.
    assert spline_ops.break_tolerances(breaks, coeffs, [0.0, 8.0]) == pytest.approx(
        (BREAK_RTOL * 8.0, BREAK_RTOL * 2.0)
    )


def test_empty_samples_use_break_values() -> None:
    breaks = np.asarray([0.0, 1.0, 4.0])
    coeffs = np.asarray([[1.0, 0.5, 0.0, 0.0], [1.5, 0.5, 0.0, 0.0]])
    assert spline_ops.break_tolerances(breaks, coeffs, []) == pytest.approx(
        spline_ops.break_tolerances(breaks, coeffs)
    )


@pytest.mark.parametrize("bad", ["breaks", "values", "coeffs"])
def test_tolerances_reject_non_finite_input(bad) -> None:
    breaks = np.asarray([0.0, 1.0, 4.0])
    coeffs = np.asarray([[1.0, 0.5, 0.0, 0.0], [1.5, 0.5, 0.0, 0.0]])
    values = np.asarray([1.0, 2.0, 3.0])
    if bad == "breaks":
        breaks[0] = -np.inf
    elif bad == "values":
        values[1] = np.nan
    else:
        coeffs[1, 2] = np.inf
    with pytest.raises(ValueError, match="finite"):
        spline_ops.break_tolerances(breaks, coeffs, values)


@pytest.mark.parametrize(
    ("level", "scale"), [(-5.0, BREAK_SPAN_FLOOR * 5.0), (0.0, 1.0)]
)
def test_tolerances_of_constant_trace_fall_back(level, scale) -> None:
    breaks = np.asarray([0.0, 1.0, 2.0])
    coeffs = np.zeros((2, 4))
    coeffs[:, 0] = level
    assert spline_ops.break_tolerances(breaks, coeffs) == pytest.approx(
        (BREAK_RTOL * scale, BREAK_RTOL * scale / 2.0)
    )


def test_c2_cubic_has_no_steps() -> None:
    breaks, coeffs = _c2_cubic()
    tols = spline_ops.break_tolerances(breaks, coeffs)
    value_step, slope_step = spline_ops.classify_breaks(breaks, coeffs, *tols)
    assert value_step.shape == slope_step.shape == (breaks.size - 2,)
    assert not value_step.any()
    assert not slope_step.any()


@pytest.mark.parametrize("kind", ["value", "slope"])
@pytest.mark.parametrize(("factor", "flagged"), [(0.5, False), (2.0, True)])
def test_step_is_flagged_only_at_its_break_and_above_tolerance(
    kind, factor, flagged
) -> None:
    breaks, coeffs = _c2_cubic()
    value_tol, slope_tol = spline_ops.break_tolerances(breaks, coeffs)
    k = 4
    tol = value_tol if kind == "value" else slope_tol
    stepped = _with_step(coeffs, breaks, k, kind, factor * tol)

    value_step, slope_step = spline_ops.classify_breaks(
        breaks, stepped, value_tol, slope_tol
    )

    expected = np.zeros(breaks.size - 2, dtype=bool)
    expected[k - 1] = flagged  # interior break k has index k - 1
    other = np.zeros_like(expected)
    np.testing.assert_array_equal(value_step, expected if kind == "value" else other)
    np.testing.assert_array_equal(slope_step, expected if kind == "slope" else other)


def test_piecewise_linear_flags_slope_changes_only() -> None:
    t = np.asarray([0.0, 1.0, 2.0, 3.0, 4.0])
    y = np.asarray([0.0, 1.0, 2.0, 2.5, 4.0])  # collinear through t = 1
    poly = PPoly.from_scipy_ppoly(SciPyPPoly.from_spline(make_interp_spline(t, y, k=1)))
    breaks, coeffs = np.asarray(poly.breaks), np.asarray(poly.coeffs)
    assert coeffs.shape == (4, 4)  # degree 1 padded to cubic

    tols = spline_ops.break_tolerances(breaks, coeffs, y)
    value_step, slope_step = spline_ops.classify_breaks(breaks, coeffs, *tols)

    np.testing.assert_array_equal(value_step, [False, False, False])
    np.testing.assert_array_equal(slope_step, [False, True, True])


def test_near_constant_trace_with_offset_flags_real_steps_only() -> None:
    # 37 + 1e-10 noise: ptp alone gives a value tolerance below one ulp of 37,
    # and this fit's pieces meet only to about 1 ulp, so roundoff would look
    # like steps.
    t = np.linspace(0.0, 10.0, 13)
    y = 37.0 + 1e-10 * np.random.default_rng(0).standard_normal(t.size)
    fit = fit_smoothing(t, y, s=t.size * 1e-21)
    tols = spline_ops.break_tolerances(fit.breaks, fit.coeffs, y)

    value_step, slope_step = spline_ops.classify_breaks(fit.breaks, fit.coeffs, *tols)
    assert not value_step.any()
    assert not slope_step.any()

    k = 5
    stepped = _with_step(fit.coeffs, fit.breaks, k, "value", 1e-10)
    value_step, slope_step = spline_ops.classify_breaks(fit.breaks, stepped, *tols)
    np.testing.assert_array_equal(np.flatnonzero(value_step), [k - 1])
    assert not slope_step.any()
