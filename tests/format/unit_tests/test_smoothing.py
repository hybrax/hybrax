"""Tests for hybrax.format.smoothing and splines.fit_smoothing_spline."""

import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import isotonic_regression

from hybrax.format import TimeSeries, smoothing
from hybrax.format.smoothing import _curvature_gram, _project, fit_smoothing
from hybrax.format.splines import fit_smoothing_spline

JUMPS = np.array([3.0, 6.5])
STEPS = np.array([-0.5, 0.8])
SIGMA = 1e-3


def _smooth(t, nu=0):
    """Continuous part of the test curve and its derivatives."""
    return [
        np.sin(t) + 0.05 * t**2,
        np.cos(t) + 0.1 * t,
        -np.sin(t) + 0.1,
    ][nu]


def _truth(t):
    return _smooth(t) + (t[:, None] >= JUMPS) @ STEPS


def _noisy(n=600, seed=0, start=0.0, end=10.0):
    t = np.linspace(start, end, n)
    y = _truth(t) + SIGMA * np.random.default_rng(seed).normal(size=n)
    return t, y


def _dense(fit, n=4001):
    return np.linspace(fit.breaks[0], fit.breaks[-1], n)


def test_jumps_recover_curve_and_step_sizes():
    t, y = _noisy()
    s = len(t) * SIGMA**2
    fit = fit_smoothing(t, y, s=s, jump_times=JUMPS)

    assert fit.ssr <= s
    # The smoothing step uses (almost) the whole budget.
    assert fit.ssr == pytest.approx(s, rel=2e-3)
    assert fit.ssr == pytest.approx(np.sum((fit.evaluate(t) - y) ** 2))
    grid = _dense(fit)
    assert np.max(np.abs(fit.evaluate(grid) - _truth(grid))) < 4 * SIGMA
    inner = (grid > 0.5) & (grid < 9.5) & np.all(np.abs(grid[:, None] - JUMPS) > 0.5, 1)
    assert np.max(np.abs(fit.evaluate(grid, 1) - _smooth(grid, 1))[inner]) < 0.02
    np.testing.assert_allclose(
        fit.evaluate(JUMPS) - fit.evaluate(JUMPS, side="left"), STEPS, atol=4 * SIGMA
    )


def test_jumps_allow_derivative_discontinuity():
    t = np.linspace(0.0, 10.0, 600)
    slopes = np.array([1.0, -0.5, 0.3])
    segment = np.searchsorted(JUMPS, t, side="right")
    y = slopes[segment] * t + SIGMA * np.random.default_rng(1).normal(size=len(t))
    fit = fit_smoothing(t, y, s=len(t) * SIGMA**2, jump_times=JUMPS)
    np.testing.assert_allclose(
        fit.evaluate(JUMPS, 1, side="left"), slopes[:-1], atol=0.01
    )
    np.testing.assert_allclose(fit.evaluate(JUMPS, 1), slopes[1:], atol=0.01)
    assert fit.interior_knots == 0


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_degree_sets_polynomial_order(degree):
    t, y = _noisy()
    s = len(t) * SIGMA**2
    # Piecewise lines need many more knots than the default cap allows here.
    fit = fit_smoothing(t, y, s=s, jump_times=JUMPS, degree=degree, max_knots=300)
    assert fit.degree == degree
    assert fit.ssr == pytest.approx(s, rel=2e-3)
    assert np.all(fit.coeffs[:, degree + 1 :] == 0)
    assert np.any(fit.coeffs[:, degree] != 0)
    grid = _dense(fit)
    assert np.max(np.abs(fit.evaluate(grid) - _truth(grid))) < 4 * SIGMA
    # Value continuous at interior knots (every break that is not a jump).
    knots = np.setdiff1d(fit.breaks[1:-1], JUMPS)
    np.testing.assert_allclose(
        fit.evaluate(knots, side="left"), fit.evaluate(knots), atol=1e-9
    )


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_huge_budget_gives_straight_lines_for_every_degree(degree):
    t, y = _noisy()
    fit = fit_smoothing(t, y, s=1e6, jump_times=JUMPS, degree=degree)
    # The penalty's null space: the least-squares line of each segment.
    segment = np.searchsorted(JUMPS, t, side="right")
    for j in range(len(JUMPS) + 1):
        tj, yj = t[segment == j], y[segment == j]
        np.testing.assert_allclose(
            fit.evaluate(tj),
            np.polyval(np.polyfit(tj, yj, 1), tj),
            rtol=0,
            atol=1e-5,  # finite lam_max approximates the null space
        )


def test_degree_one_penalty_is_width_weighted_slope_change_within_segments():
    # Knots 0, 1, 3 | jump at 3 | 3, 4: coefficients are the values there.
    knots = np.array([0.0, 0.0, 1.0, 3.0, 3.0, 4.0, 4.0])
    gram = _curvature_gram(knots, 1)
    # Slopes 1 then 0: bend 1 over mean width 1.5. The jump adds nothing.
    c = np.array([0.0, 1.0, 1.0, 5.0, 2.0])
    assert c @ gram @ c == pytest.approx(1 / 1.5)


def test_monotone_degree_one_fit_without_interior_knots():
    t = np.linspace(0.0, 1.0, 40)
    fit = fit_smoothing(t, t, s=1.0, degree=1, monotone="increasing")
    assert fit.interior_knots == 0
    np.testing.assert_allclose(fit.evaluate(t), t, atol=1e-6)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_s_zero_interpolates_long_traces_with_knots_at_all_samples(degree):
    t, y = _noisy(n=300)
    fit = fit_smoothing(t, y, s=0.0, jump_times=JUMPS, degree=degree)
    assert fit.interior_knots == len(t) - 2
    np.testing.assert_allclose(fit.evaluate(t), y, rtol=0, atol=1e-5 * np.ptp(y))


def test_huge_budget_gives_straight_lines():
    t, y = _noisy()
    fit = fit_smoothing(t, y, s=1e6, jump_times=JUMPS)
    assert fit.interior_knots == 0
    assert np.max(np.abs(fit.evaluate(_dense(fit), 2))) < 1e-6


def test_few_samples_use_knots_at_all_samples_and_s_zero_interpolates():
    t = np.linspace(0.0, 10.0, 12)
    y = _truth(t)
    fit = fit_smoothing(t, y, s=0.0, jump_times=JUMPS)
    assert fit.interior_knots == len(t) - 2
    # s = 0 is floored at 1e-12 * n * ptp(y)**2, so errors stay below 1e-5 * ptp.
    np.testing.assert_allclose(fit.evaluate(t), y, rtol=0, atol=1e-5 * np.ptp(y))


@pytest.mark.parametrize(
    ("options", "s", "expected_knots"),
    [
        ({}, 1.0, 10),
        ({"min_samples_for_adaptive_knots": 12}, 1.0, 0),
        ({"min_samples_for_adaptive_knots": 0}, 0.0, 10),
    ],
)
def test_timeseries_smoothing_cutoff(options, s, expected_knots):
    t = np.linspace(0.0, 1.0, 12)
    fitted = fit_smoothing_spline(TimeSeries(times=t, values=t), s=s, **options)
    assert fitted.metadata["smoothing_fit"]["interior_knots"] == expected_knots


def test_knot_count_is_minimal_along_refinement():
    t, y = _noisy(n=800)
    s = len(t) * SIGMA**2
    fit = fit_smoothing(t, y, s=s, jump_times=JUMPS)
    with pytest.raises(RuntimeError, match="Cannot meet s"):
        fit_smoothing(t, y, s=s, jump_times=JUMPS, max_knots=fit.interior_knots - 1)


def test_few_samples_skip_the_knot_at_a_sample_on_a_jump():
    t = np.linspace(0.0, 10.0, 21)  # 5.0 is a sample
    fit = fit_smoothing(t, np.sin(t) + (t >= 5.0), s=1e-3, jump_times=[5.0])
    assert fit.interior_knots == len(t) - 3


def test_budget_below_noise_floor_raises_at_cap():
    t, y = _noisy()
    s = 0.01 * len(t) * SIGMA**2
    with pytest.raises(RuntimeError, match="with 8 interior knots"):
        fit_smoothing(t, y, s=s, jump_times=JUMPS, max_knots=8)
    ts = TimeSeries(times=t, values=y, jump_times=JUMPS)
    with pytest.raises(RuntimeError, match="Cannot meet s"):
        fit_smoothing_spline(ts, s=s, max_knots=8)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_monotone_segments_with_steps_of_either_sign(degree):
    t = np.linspace(0.0, 10.0, 400)
    smooth = t + 0.3 * np.sin(4.0 * t)  # dips below zero slope
    y = smooth + (t[:, None] >= JUMPS) @ STEPS
    y = y + 0.05 * np.random.default_rng(2).normal(size=len(t))
    s = len(t) * 0.1**2
    grid = _dense(fit_smoothing(t, y, s=s, jump_times=JUMPS))
    inner = ~np.isin(grid, JUMPS)

    free = fit_smoothing(t, y, s=s, jump_times=JUMPS, degree=degree)
    assert np.min(free.evaluate(grid, 1)) < 0
    fit = fit_smoothing(
        t, y, s=s, jump_times=JUMPS, degree=degree, monotone="increasing"
    )
    assert fit.ssr <= s
    assert np.min(fit.evaluate(grid[inner], 1)) >= 0
    assert np.min(fit.evaluate(JUMPS, 1, side="left")) >= 0
    # Monotone fits flatten the dips next to the jumps, which biases the step
    # sizes, but the steps keep their signs.
    steps = fit.evaluate(JUMPS) - fit.evaluate(JUMPS, side="left")
    np.testing.assert_array_equal(np.sign(steps), np.sign(STEPS))


def test_monotone_directions_per_segment():
    t = np.linspace(0.0, 10.0, 300)
    segment = np.searchsorted(JUMPS, t, side="right")
    y = np.array([1.0, -1.0, 0.0])[segment] * t + 0.2 * np.sin(5.0 * t)
    s = len(t) * 0.1**2
    fit = fit_smoothing(
        t,
        y,
        s=s,
        jump_times=JUMPS,
        monotone=("increasing", "decreasing", None),
    )
    grid = _dense(fit)
    rate = fit.evaluate(grid, 1)
    which = np.searchsorted(JUMPS, grid, side="right")
    assert np.min(rate[which == 0]) >= 0
    assert np.max(rate[which == 1]) <= 0
    assert np.min(rate[which == 2]) < 0 < np.max(rate[which == 2])


def _forbid_spline_solves(monkeypatch):
    def fail(*args):
        raise AssertionError("spline solve before the isotonic check")

    monkeypatch.setattr(smoothing, "_System", fail)


def test_monotone_budget_below_isotonic_floor_raises_before_spline_solves(
    monkeypatch,
):
    t = np.linspace(0.0, 1.0, 50)
    y = np.sin(3 * t)
    with monkeypatch.context() as patch:
        _forbid_spline_solves(patch)
        with pytest.raises(ValueError, match="closest monotone sequence"):
            fit_smoothing(t, y, s=1e-3, monotone="increasing")
    # Unconstrained, or increasing up to the peak and decreasing after it, is
    # feasible.
    fit_smoothing(t, y, s=1e-3)
    jumps = [np.pi / 6]  # the peak of sin(3 t)
    fit_smoothing(t, y, s=1e-3, jump_times=jumps, monotone=("increasing", "decreasing"))


@pytest.mark.parametrize("end", [0.0, 1.0])
def test_isotonic_floor_respects_pinned_endpoints(monkeypatch, end):
    # Equal pins force the increasing fit to stay constant: least SSR 48. The
    # unpinned isotonic floor pools the violating end sample with the other
    # samples (SSR 48/49). end=0 tests the end pin, end=1 the start pin.
    t, y = np.arange(50.0), np.r_[end, np.full(48, 1.0 - end), end]
    fit_smoothing(t, y, s=1.0, monotone="increasing", degree=1)  # feasible
    _forbid_spline_solves(monkeypatch)
    with pytest.raises(ValueError, match="SSR 48"):
        fit_smoothing(t, y, s=47.9, monotone="increasing", pin_endpoints=True)


def test_budget_met_exactly_is_accepted():
    # The degree-1 spline through [1, 1, 5] is the closest monotone fit, with
    # SSR exactly 2.
    fit = fit_smoothing([0, 1, 2], [2, 0, 5], s=2, degree=1, monotone="increasing")
    assert fit.ssr == pytest.approx(2)


def test_isotonic_budget_leaves_no_slack_for_the_smoothing_solve():
    # A degree-1 fit with sample knots reaches the isotonic SSR exactly, so s at
    # that floor leaves only the roundoff allowance as slack. The smoothing QP
    # then failed in Clarabel on this (random) trace.
    t, y = np.array(
        [
            [0.27559113243068367, 553.584990145736],
            [1.4415961271963373, 551.7555823665231],
            [3.03194829291645, 549.0600262057364],
            [3.1183145201048545, 551.9497945143376],
            [3.297317164990922, 553.411070094581],
            [4.091991363691613, 551.8484015077372],
            [4.233264489725757, 560.4930230264388],
            [4.534978894806515, 558.9105589365422],
            [5.381433132192782, 538.4350504846267],
            [5.495936876730595, 542.9628708569222],
            [7.535131086748066, 552.403706788139],
            [7.884287034284043, 551.0411005085932],
            [8.277025938204417, 554.5428242193806],
            [9.486494471372438, 554.5630852005863],
            [9.504636963259353, 565.0297966543505],
        ]
    ).T
    free = np.clip(isotonic_regression(y[1:-1]).x, y[0], y[-1])
    s = float(np.sum((free - y[1:-1]) ** 2))
    fit = fit_smoothing(t, y, s=s, degree=1, monotone="increasing", pin_endpoints=True)
    assert fit.ssr == pytest.approx(s)


def test_isotonic_floor_assigns_samples_at_jumps_to_the_right():
    # Both segments increase; only the join steps down.
    fit = fit_smoothing(
        [0, 1, 2, 3], [10, 11, 0, 1], s=1e-6, jump_times=[2], monotone="increasing"
    )
    assert fit.ssr <= 1e-6


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("monotone", [None, "increasing"])
def test_pin_endpoints_reproduces_trace_ends(degree, monotone):
    t, y = _noisy(n=300, end=1.5)  # increasing
    y[0] -= 0.05  # outliers that an unpinned fit smooths away
    y[-1] += 0.05
    s = len(t) * (5 * SIGMA) ** 2 + 0.01
    free = fit_smoothing(t, y, s=s, degree=degree, monotone=monotone)
    assert abs(free.evaluate(t[[0, -1]]) - y[[0, -1]]).max() > 1e-3
    fit = fit_smoothing(t, y, s=s, degree=degree, monotone=monotone, pin_endpoints=True)
    np.testing.assert_allclose(fit.evaluate(t[[0, -1]]), y[[0, -1]], rtol=0, atol=1e-12)
    assert fit.ssr <= s
    if monotone:
        grid = _dense(fit)
        assert np.min(fit.evaluate(grid, 1)) >= -1e-12
        # The data rise steeply, so the constraint is inactive and the monotone
        # (conic) fit must match the unconstrained (banded) pinned fit.
        pinned = fit_smoothing(t, y, s=s, degree=degree, pin_endpoints=True)
        np.testing.assert_allclose(
            fit.evaluate(grid), pinned.evaluate(grid), rtol=0, atol=1e-4
        )


def test_pin_endpoints_with_jumps_and_monotone_segments():
    t, y = _noisy()
    fit = fit_smoothing(
        t,
        y,
        s=0.02,  # the last segment dips slightly: SSR floor about 0.009
        jump_times=JUMPS,
        monotone=(None, None, "increasing"),
        pin_endpoints=True,
    )
    np.testing.assert_allclose(fit.evaluate(t[[0, -1]]), y[[0, -1]], rtol=0, atol=1e-12)
    grid = _dense(fit)
    assert np.min(fit.evaluate(grid[grid > JUMPS[-1]], 1)) >= -1e-12


def test_pinned_endpoints_must_follow_the_direction():
    with pytest.raises(ValueError, match="Pinned endpoints"):
        fit_smoothing(T10, -T10, s=1.0, monotone="increasing", pin_endpoints=True)


def test_project_clips_increments_to_constraint_signs():
    c = np.array([0.0, 1.0, 0.5, 0.7, 0.2])
    index, sign = np.array([0, 1, 3]), np.array([1.0, 1.0, -1.0])
    # Increments 1, -0.5, 0.2, -0.5: the second violates its sign and becomes 0,
    # the third has no constraint, the fourth satisfies its sign.
    np.testing.assert_allclose(_project(c, index, sign), [0.0, 1.0, 1.0, 1.2, 0.7])
    # Opposite constraints on one increment force it to zero.
    conflict = _project(c, np.array([0, 0]), np.array([1.0, -1.0]))
    np.testing.assert_allclose(np.diff(conflict)[0], 0.0)


def test_project_with_pins_hits_both_ends():
    c = np.array([0.1, 1.0, 0.9, 2.0, 2.5])
    # Single increasing segment: rescaled increments, all nonnegative.
    single = _project(c, np.arange(4), np.ones(4), pins=(0.0, 3.0))
    assert single[0] == 0.0 and single[-1] == pytest.approx(3.0)
    assert np.all(np.diff(single) >= 0)
    # Increment 1 is free (a jump): it absorbs the mismatch, the others keep
    # their clipped values.
    jump = _project(c, np.array([0, 2, 3]), np.ones(3), pins=(0.0, 3.0))
    np.testing.assert_allclose(np.diff(jump), [0.9, 0.5, 1.1, 0.5])


def test_evaluate_left_side_gives_left_limit_at_jumps():
    t, y = _noisy()
    fit = fit_smoothing(t, y, s=len(t) * SIGMA**2, jump_times=JUMPS)
    eps = 1e-9
    for nu in (0, 1):
        np.testing.assert_allclose(
            fit.evaluate(JUMPS, nu, side="left"),
            fit.evaluate(JUMPS - eps, nu),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            fit.evaluate(JUMPS, nu), fit.evaluate(JUMPS + eps, nu), atol=1e-6
        )
    assert np.all(fit.evaluate(JUMPS) != fit.evaluate(JUMPS, side="left"))


def test_sample_at_jump_time_belongs_to_right_side():
    t = np.linspace(0.0, 10.0, 41)  # 3.0 is not a sample, 5.0 is
    jumps = np.array([5.0])
    y = np.where(t >= 5.0, 1.0, 0.0)
    fit = fit_smoothing(t, y, s=0.0, jump_times=jumps)
    assert fit.evaluate(jumps)[0] == pytest.approx(1.0)
    assert fit.evaluate(jumps, side="left")[0] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("pin", [False, True])
def test_timeseries_wrapper_matches_core_fit(pin):
    # With this time range 3.0 does not survive the round trip through
    # normalized time, so exact jump breaks must be set explicitly.
    t, y = _noisy(start=0.1, end=10.3)
    ts = TimeSeries(times=t, values=y, jump_times=JUMPS)
    s = len(t) * SIGMA**2
    fitted = fit_smoothing_spline(ts, s=s, pin_endpoints=pin)
    fit = fit_smoothing(t, y, s=s, jump_times=JUMPS, pin_endpoints=pin)
    ends = np.asarray(fitted.evaluate_many(jnp.asarray(t[[0, -1]])))
    assert (np.max(np.abs(ends - y[[0, -1]])) <= 1e-12) == pin

    breaks = np.asarray(fitted.breaks)
    starts = np.asarray(fitted.segment_start_piece_idx)
    np.testing.assert_array_equal(breaks[starts[1:]], JUMPS)
    np.testing.assert_array_equal(np.asarray(fitted.jump_times), JUMPS)
    grid = np.r_[t, JUMPS]
    for side in ("left", "right"):
        np.testing.assert_allclose(
            np.asarray(fitted.evaluate_many(jnp.asarray(grid), side=side)),
            fit.evaluate(grid, side=side),
            rtol=0,
            atol=1e-12,
        )
    info = fitted.metadata["smoothing_fit"]
    assert info["s"] == s and info["ssr"] == fit.ssr <= s
    assert info["interior_knots"] == fit.interior_knots
    assert info["degree"] == 3
    assert info["monotone"] is None
    assert info["pin_endpoints"] is pin


def test_timeseries_wrapper_rejects_left_continuity():
    t, y = _noisy(n=50)
    ts = TimeSeries(times=t, values=y, continuity_side="left")
    with pytest.raises(ValueError, match="continuity_side"):
        fit_smoothing_spline(ts, s=1.0)


T10 = np.linspace(0.0, 1.0, 10)


@pytest.mark.parametrize(
    ("t", "kwargs", "match"),
    [
        (T10, {"jump_times": [0.6, 0.3]}, "sorted"),
        (T10, {"jump_times": [0.0]}, "strictly inside"),
        (T10, {"jump_times": [np.nan]}, "finite"),
        (T10, {"jump_times": [[0.5]]}, "1D"),
        (T10[::-1], {}, "strictly increasing"),
        (T10, {"s": -1.0}, "nonnegative"),
        (T10, {"max_knots": -1}, "max_knots"),
        # One sample between two jumps.
        (T10, {"jump_times": [0.5, 0.6]}, "two samples"),
        (T10, {"monotone": ("increasing", None)}, "2 entries"),
        (T10, {"monotone": "up"}, "monotone entries"),
        (T10, {"degree": 4}, "degree"),
    ],
)
def test_invalid_input_raises(t, kwargs, match):
    kwargs = {"s": 1.0} | kwargs
    with pytest.raises(ValueError, match=match):
        fit_smoothing(t, np.sin(T10), **kwargs)


def test_nonfinite_values_raise():
    with pytest.raises(ValueError, match="finite"):
        fit_smoothing(T10, np.r_[np.nan, T10[1:]], s=1.0)


def test_import_does_not_load_jax():
    code = (
        "import sys, hybrax.format.smoothing; "
        "assert 'jax' not in sys.modules and 'equinox' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
