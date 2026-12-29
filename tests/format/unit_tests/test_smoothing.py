"""Tests for hybrax.format.smoothing and splines.fit_smoothing_spline."""

import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import isotonic_regression

from hybrax.format import (
    BioProcess,
    ProcessVariable,
    ReactorMedium,
    TimeAxis,
    TimeSeries,
    Volume,
    smoothing,
    validate_breaks,
)
from hybrax.format.smoothing import _curvature_root, _project, fit_smoothing
from hybrax.format.splines import fit_smoothing_spline
from hybrax.format.time_series import spline_ops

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


@pytest.mark.parametrize("monotone", [None, "increasing"])
def test_dense_fit_smooths_all_the_way_to_the_line(monotone):
    # Every sample a knot: smoothing 1000 knots this far needs a lam at which
    # the banded normal equations lose accuracy.
    t = np.linspace(0.0, 1.0, 1000)
    y = t**2
    line = np.polyval(np.polyfit(t, y, 1), t)
    line_ssr = np.sum((y - line) ** 2)
    options = {"monotone": monotone, "min_samples_for_adaptive_knots": len(t) + 1}

    fit = fit_smoothing(t, y, s=2 * line_ssr, **options)
    np.testing.assert_allclose(fit.evaluate(t), line, rtol=0, atol=1e-6)

    for pin in (False, True):
        fit = fit_smoothing(t, y, s=line_ssr / 2, pin_endpoints=pin, **options)
        assert fit.ssr == pytest.approx(line_ssr / 2, rel=2e-3)
    np.testing.assert_allclose(fit.evaluate(t[[0, -1]]), y[[0, -1]], atol=1e-9)


@pytest.mark.parametrize(("pin", "target"), [(False, 1.30258955), (True, 0.808629)])
def test_dense_fit_with_its_target_at_the_banded_cap(pin, target):
    # These budgets put the smoothing target (s less the 1e-3 margin and the
    # 1e-6 allowance) between the banded and the augmented SSR at the banded
    # cap, lam = 1e10, where a root-find bracketed from the cap had no sign
    # change.
    t = np.linspace(0.0, 1.0, 1000)
    s = target / ((1 + 1e-6) * (1 - 1e-3))
    fit = fit_smoothing(
        t, t**2, s=s, pin_endpoints=pin, min_samples_for_adaptive_knots=len(t) + 1
    )
    assert fit.ssr == pytest.approx(s, rel=2e-3)


def test_degree_one_penalty_is_width_weighted_slope_change_within_segments():
    # Knots 0, 1, 3 | jump at 3 | 3, 4: coefficients are the values there.
    knots = np.array([0.0, 0.0, 1.0, 3.0, 3.0, 4.0, 4.0])
    root = _curvature_root(knots, 1, np.empty(0))
    # Slopes 1 then 0: bend 1 over mean width 1.5. The jump adds nothing.
    c = np.array([0.0, 1.0, 1.0, 5.0, 2.0])
    assert np.sum((root @ c) ** 2) == pytest.approx(1 / 1.5)


def test_monotone_degree_one_fit_without_interior_knots():
    t = np.linspace(0.0, 1.0, 40)
    fit = fit_smoothing(t, t, s=1.0, degree=1, monotone="increasing")
    assert fit.interior_knots == 0
    np.testing.assert_allclose(fit.evaluate(t), t, atol=1e-6)


def test_dense_monotone_fit_matches_inactive_constraint():
    # Every sample is a knot and the data rise steeply, so the constraint is
    # inactive and the monotone fit must equal the unconstrained one.
    t = np.linspace(0.0, 10.0, 1000)
    y = 5 * t + 3 * np.tanh(t - 4) + 0.3 * np.random.default_rng(0).normal(size=len(t))
    s = len(t) * 0.3**2
    options = {"s": s, "min_samples_for_adaptive_knots": len(t) + 1}
    free = fit_smoothing(t, y, **options)
    fit = fit_smoothing(t, y, monotone="increasing", **options)
    assert fit.ssr == pytest.approx(free.ssr, rel=1e-4)
    grid = _dense(fit)
    rate = free.evaluate(grid, 1)
    assert np.max(np.abs(fit.evaluate(grid, 1) - rate)) < 1e-3 * np.ptp(rate)


def test_dense_monotone_fit_with_active_constraint_uses_the_budget():
    # A feed that pauses: the constraint binds, so the conic solve runs on a
    # dense layout, whose normalized energy objective is tiny. Loose solver
    # tolerances stopped short of the budget, leaving a rougher curve.
    t = np.linspace(0.0, 10.0, 1000)
    rate = np.where((t > 3) & (t < 6), 0.0, 1.0)
    y = np.cumsum(rate) * (t[1] - t[0])
    y = y + 1e-3 * np.random.default_rng(0).normal(size=len(t))
    s = len(t) * 1e-3**2
    fit = fit_smoothing(
        t, y, s=s, monotone="increasing", min_samples_for_adaptive_knots=len(t) + 1
    )
    assert fit.ssr >= 0.9985 * s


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


def test_pruning_drops_knots_that_refinement_left_behind(monkeypatch):
    # A raised budget, as when a user smooths for few knots: refinement keeps
    # an early knot that later knots made unnecessary.
    t, y = _noisy()
    s = 16 * len(t) * SIGMA**2
    pruned = fit_smoothing(t, y, s=s, jump_times=JUMPS)
    grid = _dense(pruned)
    with monkeypatch.context() as patch:
        patch.setattr(smoothing, "_prune", lambda interior, *args: (interior, args[-1]))
        unpruned = fit_smoothing(t, y, s=s, jump_times=JUMPS)

    assert pruned.interior_knots < unpruned.interior_knots
    assert pruned.ssr <= s

    def error(fit):
        return np.max(np.abs(fit.evaluate(grid) - _truth(grid)))

    assert error(pruned) < error(unpruned)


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
    assert info["nonnegative"] is False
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
        (T10, {"jump_times": [0.5, 0.6]}, r"values at t = \[0.5, 0.6\] are undet"),
        (T10, {"monotone": ("increasing", None)}, "2 entries"),
        (T10, {"monotone": "up"}, "monotone entries"),
        (T10, {"degree": 4}, "degree"),
        (T10, {"kink_times": [0.6, 0.3]}, "kink_times must be sorted"),
        (T10, {"kink_times": [1.0]}, "kink_times must lie strictly inside"),
        (T10, {"kink_times": [np.nan]}, "kink_times must be finite"),
        (T10, {"jump_times": [0.5], "kink_times": [0.5]}, r"\[0.5\] are also jumps"),
        # No sample between a kink and a jump: the left limit is undetermined.
        (T10, {"kink_times": [0.58], "jump_times": [0.62]}, r"t = \[0.62\] are undet"),
        # Two kinks in the last sample gap: the middle corner is undetermined.
        (T10, {"kink_times": [0.9, 0.95]}, r"t = \[0.95\] are undetermined"),
    ],
)
def test_invalid_input_raises(t, kwargs, match):
    kwargs = {"s": 1.0} | kwargs
    with pytest.raises(ValueError, match=match):
        fit_smoothing(t, np.sin(T10), **kwargs)


def test_jump_and_kink_must_stay_apart_in_normalized_time():
    # Both normalize to 1e-17 / 2 + 0.5 == 0.5, so they would share a knot.
    t = np.array([-1.0, -0.5, 0.0, 5e-18, 1e-17, 0.5, 1.0])
    with pytest.raises(ValueError, match="distinct and strictly inside"):
        fit_smoothing(t, np.sin(t), s=1.0, jump_times=[0.0], kink_times=[1e-17])


def test_sample_must_stay_on_its_side_of_a_jump_in_normalized_time():
    # -5e-18 normalizes onto the jump at 0 and would count on its right side.
    t = np.array([-1.0, -0.8, -0.4, -5e-18, 1.0])
    y = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="Sample time -5e-18 and jump time 0.0 swap"):
        fit_smoothing(t, y, s=1e-9, jump_times=[0.0])


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("direction", [-np.inf, np.inf])
def test_kink_one_ulp_from_a_sample_fits_like_a_kink_on_it(degree, direction):
    # Kinks computed apart from the samples can miss them by roundoff. Above
    # 7.75 the kink normalizes onto the sample, which then changes sides.
    t = np.linspace(0.1, 10.3, 21)
    y = np.sin(t) + np.abs(t - 7.75)
    kink = np.nextafter(7.75, direction)
    # Adaptive knots; with a knot at every sample, the sample knot 1 ulp from
    # the kink would leave a tiny knot interval.
    options = {"s": 2e-5, "degree": degree, "min_samples_for_adaptive_knots": 0}
    fit = fit_smoothing(t, y, kink_times=[kink], **options)
    on_sample = fit_smoothing(t, y, kink_times=[7.75], **options)
    grid = _dense(fit)
    np.testing.assert_allclose(
        fit.evaluate(grid), on_sample.evaluate(grid), rtol=0, atol=1e-9
    )


@pytest.mark.parametrize(
    ("t", "y", "cuts"),
    [
        ([0, 0.5 - 5e-8, 0.5 + 5e-8, 1], [0, 0, 1, 1], {"kink_times": [0.5]}),
        ([0, 0.5 - 8e-8, 0.5 - 4e-8, 0.75, 1], [0, 0, 1, 0, 0], {"jump_times": [0.5]}),
    ],
)
def test_s_zero_interpolates_samples_close_to_a_cut(t, y, cuts):
    # Samples a fraction of a gap from a kink or jump stay knots.
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    fit = fit_smoothing(t, y, s=0.0, degree=1, **cuts)
    np.testing.assert_allclose(fit.evaluate(t), y, rtol=0, atol=1e-5)


def test_undetermined_times_are_reported_as_given():
    # Three kinks in one sample gap leave the middle corner free. 3.0 does not
    # survive the round trip through normalized time on this range.
    t = np.linspace(0.1, 10.3, 11)
    with pytest.raises(ValueError, match=r"t = \[3.0\] are undetermined"):
        fit_smoothing(t, np.sin(t), s=1.0, kink_times=[2.5, 3.0, 3.1])


def test_nonfinite_values_raise():
    with pytest.raises(ValueError, match="finite"):
        fit_smoothing(T10, np.r_[np.nan, T10[1:]], s=1.0)


def test_import_does_not_load_jax():
    code = (
        "import sys, hybrax.format.smoothing; "
        "assert 'jax' not in sys.modules and 'equinox' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


KINKS = np.array([3.0, 6.5])
RATE_STEPS = np.array([-0.5, -0.3])


def _cornered(t, nu=0):
    """`_smooth` plus slope steps `RATE_STEPS` at `KINKS`, value continuous."""
    if nu == 0:
        return _smooth(t) + np.maximum(t[:, None] - KINKS, 0.0) @ RATE_STEPS
    return _smooth(t, 1) + (t[:, None] >= KINKS) @ RATE_STEPS


def _noisy_cornered(n=600, seed=0):
    t = np.linspace(0.0, 10.0, n)
    return t, _cornered(t) + SIGMA * np.random.default_rng(seed).normal(size=n)


def _break_steps(fit, y):
    """Interior breaks with their value- and slope-step flags (spline_ops)."""
    tols = spline_ops.break_tolerances(fit.breaks, fit.coeffs, y)
    value_step, slope_step = spline_ops.classify_breaks(fit.breaks, fit.coeffs, *tols)
    return fit.breaks[1:-1], value_step, slope_step


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_kinks_keep_the_value_and_free_the_slope(degree):
    t, y = _noisy_cornered()
    s = len(t) * SIGMA**2
    fit = fit_smoothing(t, y, s=s, kink_times=KINKS, degree=degree, max_knots=300)

    assert fit.ssr <= s
    breaks, value_step, slope_step = _break_steps(fit, y)
    # Every degree-1 knot is a kink.
    np.testing.assert_array_equal(fit.kink_times, breaks if degree == 1 else KINKS)
    at_kink = np.isin(breaks, KINKS)
    assert at_kink.sum() == len(KINKS)
    assert not value_step.any()
    assert slope_step[at_kink].all()
    if degree > 1:  # a simple knot of degree 1 is a corner too
        assert not slope_step[~at_kink].any()
    steps = fit.evaluate(KINKS, 1) - fit.evaluate(KINKS, 1, side="left")
    np.testing.assert_allclose(steps, RATE_STEPS, atol=0.1 if degree == 1 else 0.05)


@pytest.mark.parametrize("kink_times", [[], [2.5]])
def test_degree_one_fit_lists_every_knot_as_a_kink(kink_times):
    # Sample knots (s = 0), a jump at 3.5: every other interior knot is a
    # corner, so the fit lists it as a kink and passes the break check.
    times = np.arange(6.0)
    series = TimeSeries(
        times=times,
        values=[0.0, 0.0, 1.0, 1.0, 2.0, 2.0],
        jump_times=[3.5],
        kink_times=kink_times,
    )
    fitted = fit_smoothing_spline(series, s=0.0, degree=1)
    np.testing.assert_array_equal(
        fitted.kink_times, np.union1d([1.0, 2.0, 3.0, 4.0], kink_times)
    )
    process = BioProcess(
        metadata=None,
        time_axis=TimeAxis(unit="h", start=0.0, end=5.0, time_reference="start"),
        volume=Volume(initial_volume=1.0, unit="L"),
        reactor_medium=ReactorMedium(name="m", density=1.0, density_unit="kg/L"),
        process_variables={
            "pH": ProcessVariable(
                name="pH", unit="-", is_controlled=True, values=fitted
            )
        },
    )
    ok, msg = validate_breaks(process)
    assert ok, msg


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_huge_budget_gives_lines_with_corners_at_kinks(degree):
    # The penalty's null space is continuous and piecewise linear with corners
    # at the kinks; the degree-1 penalty must leave the kinks out as well.
    t, y = _noisy_cornered()
    fit = fit_smoothing(t, y, s=1e6, kink_times=KINKS, degree=degree)
    assert fit.interior_knots == 0
    basis = np.c_[np.ones_like(t), t, np.maximum(t[:, None] - KINKS, 0.0)]
    lines = basis @ np.linalg.lstsq(basis, y, rcond=None)[0]
    np.testing.assert_allclose(fit.evaluate(t), lines, rtol=0, atol=1e-5)


def test_kinks_fit_corners_with_fewer_knots_and_better_rates():
    t, y = _noisy_cornered()
    s = len(t) * SIGMA**2
    rounded = fit_smoothing(t, y, s=s)
    kinked = fit_smoothing(t, y, s=s, kink_times=KINKS)
    grid = _dense(kinked)

    def rate_error(fit):
        return np.sqrt(np.mean((fit.evaluate(grid, 1) - _cornered(grid, 1)) ** 2))

    assert kinked.interior_knots < rounded.interior_knots / 2
    assert rate_error(kinked) < rate_error(rounded) / 2


def test_adaptive_knots_keep_away_from_kinks():
    # Without the kinks as knot-interval ends and pilot cuts, the corners pull
    # the nearest knots to a quarter of their interval from the kink (the split
    # guard), or right next to it. Degree 1 needs many knots here, so every
    # kink gets knot neighbours on both sides.
    t = np.linspace(0.0, 10.0, 600)
    y = np.exp(0.3 * t) + np.maximum(t[:, None] - KINKS, 0.0) @ [-2.0, -3.0]
    y = y + SIGMA * np.random.default_rng(0).normal(size=len(t))
    fit = fit_smoothing(
        t, y, s=len(t) * SIGMA**2, kink_times=KINKS, degree=1, max_knots=300
    )
    breaks = fit.breaks
    for i in np.searchsorted(breaks, KINKS):
        # Width of the piece touching the kink relative to the next piece out.
        left = (breaks[i] - breaks[i - 1]) / (breaks[i - 1] - breaks[i - 2])
        right = (breaks[i + 1] - breaks[i]) / (breaks[i + 2] - breaks[i + 1])
        assert min(left, right) > 0.75


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("s", [0.0, 1e-3])
def test_sample_knots_skip_a_sample_on_a_kink(degree, s):
    # Few samples: every interior sample is a knot. 5.0 is a sample; another
    # knot there would turn the kink into a jump.
    t = np.linspace(0.0, 10.0, 21)
    kink = np.array([5.0])
    y = np.sin(t) + np.abs(t - kink[0])
    fit = fit_smoothing(t, y, s=s, kink_times=kink, degree=degree)
    assert fit.interior_knots == len(t) - 3
    breaks, value_step, slope_step = _break_steps(fit, y)
    assert not value_step.any()
    assert slope_step[breaks == kink[0]].all()
    assert fit.evaluate(kink, 1) - fit.evaluate(kink, 1, side="left") > 1.0


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_kinks_at_consecutive_samples(degree):
    t = np.linspace(0.0, 10.0, 21)  # 5.0 and 5.5 are neighbouring samples
    kinks = np.array([5.0, 5.5])
    y = 0.1 * t + np.abs(t - 5.0) + 0.3 * np.abs(t - 5.5)
    fit = fit_smoothing(t, y, s=0.0, kink_times=kinks, degree=degree)
    steps = fit.evaluate(kinks, 1) - fit.evaluate(kinks, 1, side="left")
    np.testing.assert_allclose(steps, [2.0, 0.6], atol=1e-4)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_pump_pulse_with_two_kinks_inside_one_sample_gap(degree):
    # The ramp between the kinks has no samples; continuity with the flat
    # neighbours fixes it. (s > 0: at s = 0 a degree-1 fit falls back to the
    # least-squares curve, which leaves the corner values to the ridge.)
    t = np.linspace(0.0, 10.0, 21)  # samples at 5.0 and 5.5
    kinks = np.array([5.1, 5.4])
    y = np.clip(t - 5.1, 0.0, 0.3)
    fit = fit_smoothing(t, y, s=1e-9, kink_times=kinks, degree=degree)
    probe = np.array([5.0, 5.1, 5.25, 5.4, 5.5])
    np.testing.assert_allclose(
        fit.evaluate(probe), np.clip(probe - 5.1, 0.0, 0.3), atol=1e-4
    )
    steps = fit.evaluate(kinks, 1) - fit.evaluate(kinks, 1, side="left")
    np.testing.assert_allclose(steps, [1.0, -1.0], atol=1e-3)


def test_refinement_does_not_split_a_piece_whose_only_sample_is_on_a_kink():
    # The piece between the kinks at 0.5 and 0.6 has no samples, so knots
    # there fit nothing; the spike at 0.5 needs a knot just left of it.
    t = np.r_[np.linspace(0.0, 0.49, 100), 0.5, np.linspace(0.6, 1.0, 100)]
    y = np.where(t == 0.5, 1.0, 0.0)
    fit = fit_smoothing(t, y, s=0.1, kink_times=[0.5, 0.6], degree=1)
    assert fit.ssr <= 0.1
    assert fit.interior_knots < 10
    knots = np.setdiff1d(fit.breaks[1:-1], [0.5, 0.6])
    assert not np.any((knots > 0.5) & (knots < 0.6))


def test_interval_too_narrow_to_split_does_not_block_other_knots():
    # The kink spike at a = 1.5e-7 credits the interval [0, a), too narrow for
    # a knot. If its score set the batch cutoff, no knot would go to the
    # corner at 0.75 and refinement would stop.
    a = 1.5e-7
    t = np.r_[np.linspace(0.0, 0.95 * a, 100), a, np.linspace(0.5, 1.0, 101)]
    y = (t == a) + 0.4 * np.maximum(t - 0.75, 0.0)
    fit = fit_smoothing(t, y, s=0.967, kink_times=[a, 0.5], degree=1)
    assert fit.ssr <= 0.967


def test_refinement_credits_a_kink_sample_to_its_left_interval():
    # The spike's residual sits on the kink at 0.5, whose right interval has no
    # samples. Credited to the left interval, it draws knots next to the spike;
    # otherwise the knots all go to the sine and run out.
    t = np.r_[np.linspace(0.0, 0.49, 100), 0.5, np.linspace(0.6, 1.0, 150)]
    sine = 0.16 * np.sin(2 * np.pi * 50 * (t - 0.6))
    y = np.where(t == 0.5, 1.0, np.where(t >= 0.6, sine, 0.0))
    fit = fit_smoothing(t, y, s=0.45, kink_times=[0.5, 0.6], degree=1)
    assert fit.ssr <= 0.45


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_monotone_fit_with_kinks_and_pinned_ends(degree):
    # A cumulative feed whose rate drops to almost zero at each kink; with the
    # noise, the unconstrained fit has negative rates.
    t = np.linspace(0.0, 10.0, 400)
    kinks = np.array([4.0, 7.0])
    y = (
        np.minimum(t, 4.0)
        + 0.5 * np.clip(t - 4.0, 0.0, 3.0)
        + 0.02 * (t - 7.0) * (t > 7.0)
    )
    y = y + 0.05 * np.random.default_rng(3).normal(size=len(t))
    s = len(t) * 0.05**2
    grid = np.r_[_dense(fit_smoothing(t, y, s=s)), kinks]

    free = fit_smoothing(t, y, s=s, kink_times=kinks, degree=degree)
    assert np.min(free.evaluate(grid, 1)) < 0
    fit = fit_smoothing(
        t,
        y,
        s=s,
        kink_times=kinks,
        degree=degree,
        monotone="increasing",
        pin_endpoints=True,
    )
    assert fit.ssr <= s
    np.testing.assert_allclose(fit.evaluate(t[[0, -1]]), y[[0, -1]], rtol=0, atol=1e-12)
    for side in ("left", "right"):
        assert np.min(fit.evaluate(grid, 1, side=side)) >= -1e-12
    breaks, value_step, slope_step = _break_steps(fit, y)
    assert not value_step.any()
    assert slope_step[np.isin(breaks, kinks)].all()


def test_timeseries_wrapper_fits_the_series_kinks():
    # 3.0 does not survive the round trip through normalized time on this time
    # range, so the kink breaks must be set to the exact kink times.
    t = np.linspace(0.1, 10.3, 600)
    jumps = np.array([8.0])
    y = (
        _cornered(t)
        + (t >= jumps[0])
        + SIGMA * np.random.default_rng(4).normal(size=len(t))
    )
    ts = TimeSeries(times=t, values=y, jump_times=jumps, kink_times=KINKS)
    s = len(t) * SIGMA**2
    fitted = fit_smoothing_spline(ts, s=s)
    fit = fit_smoothing(t, y, s=s, jump_times=jumps, kink_times=KINKS)

    np.testing.assert_array_equal(np.asarray(fitted.kink_times), KINKS)
    np.testing.assert_array_equal(np.asarray(fitted.jump_times), jumps)
    breaks = np.asarray(fitted.breaks)
    assert np.isin(KINKS, breaks).all()
    starts = np.asarray(fitted.segment_start_piece_idx)
    np.testing.assert_array_equal(breaks[starts[1:]], jumps)
    np.testing.assert_array_equal(breaks, fit.breaks)
    np.testing.assert_array_equal(np.asarray(fitted.coeffs), fit.coeffs)


def _exact_spline_min(fit) -> float:
    """Analytic global minimum of a piecewise cubic `SmoothingFit` on its domain."""
    mins = []
    for i, (a, b, c, d) in enumerate(fit.coeffs):
        h = fit.breaks[i + 1] - fit.breaks[i]
        cand = [0.0, h]
        for root in np.roots([3.0 * d, 2.0 * c, b]):
            if abs(root.imag) <= 1e-12 and 0.0 < root.real < h:
                cand.append(float(root.real))
        mins.extend(a + dt * (b + dt * (c + dt * d)) for dt in cand)
    return float(min(mins))


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_nonnegative_prevents_dips_between_samples_while_allowing_rises_and_falls(
    degree,
):
    # All samples are >= 0, yet the unconstrained spline dips negative between
    # samples near the zero valley (degree 2, 3) or when smoothing negative noise.
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0])
    y = np.array([20.0, 8.0, 0.2, 0.0, 0.0, 0.1, 3.5, 1.0, 0.0, 0.0])
    if degree == 1:
        # Degree 1 cannot dip below 0 when all samples >= 0; add a small negative
        # reading so the constraint is active for degree 1 too.
        y = y.copy()
        y[3] = -0.3
    s = 2.0
    free = fit_smoothing(t, y, s=s, degree=degree)
    assert _exact_spline_min(free) < -0.05

    fit = fit_smoothing(t, y, s=s, degree=degree, nonnegative=True)
    assert fit.ssr <= s * (1 + 1e-6)
    assert fit.ssr == pytest.approx(s, rel=5e-3)
    assert _exact_spline_min(fit) >= -1e-12
    grid = _dense(fit)
    rates = fit.evaluate(grid, 1)
    assert np.min(rates) < -1.0 and np.max(rates) > 0.5
    # Smooth C^{k-1} spline: no clipping kinks or value jumps.
    _, value_step, slope_step = _break_steps(fit, y)
    assert not value_step.any()
    if degree > 1:
        assert not slope_step.any()


def test_nonnegative_is_exact_and_does_not_alter_positive_curves(monkeypatch):
    # A parabola touching near zero has negative B-spline control points on 0
    # interior knots, so a coefficient-bound formulation would add knots and
    # invoke Clarabel. Exact nonnegativity matches the unconstrained fit without
    # ever calling Clarabel.
    t = np.linspace(0.0, 1.0, 100)
    y = (t - 0.5) ** 2 + 1e-3
    s = 1e-4
    free = fit_smoothing(t, y, s=s, degree=3)
    # Also check y.min() > 0 where the spline dips strictly between 0 and y.min().
    t_pos = np.array([0.0, 1.0, 2.0, 3.0])
    y_pos = np.array([5.0, 1.0, 1.0, 5.0])
    free_pos = fit_smoothing(t_pos, y_pos, s=0.0, degree=3)
    assert 0.0 < _exact_spline_min(free_pos) < y_pos.min()

    def forbid_conic(*args, **kwargs):
        raise AssertionError("Clarabel called on an already nonnegative curve")

    with monkeypatch.context() as patch:
        patch.setattr(smoothing, "_conic", forbid_conic)
        fit = fit_smoothing(t, y, s=s, degree=3, nonnegative=True)
        fit_pos = fit_smoothing(t_pos, y_pos, s=0.0, degree=3, nonnegative=True)

    assert free.interior_knots == 0 and fit.interior_knots == 0
    grid = _dense(fit)
    np.testing.assert_allclose(fit.evaluate(grid), free.evaluate(grid), atol=1e-12)
    np.testing.assert_allclose(
        fit_pos.evaluate(_dense(fit_pos)),
        free_pos.evaluate(_dense(fit_pos)),
        atol=1e-12,
    )

    # On a sparse depletion-rebound curve at s=0.5, bounding B-spline
    # coefficients c >= 0 is infeasible (least SSR ~0.55), whereas exact
    # nonnegativity succeeds and stays >= 0 everywhere.
    tg = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0])
    yg = np.array([20.0, 8.0, 0.2, 0.0, 0.0, 0.1, 3.5, 1.0, 0.0, 0.0])
    fit_g = fit_smoothing(tg, yg, s=0.5, degree=3, nonnegative=True)
    assert fit_g.ssr <= 0.5 * (1 + 1e-6)
    assert _exact_spline_min(fit_g) >= -1e-12


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_nonnegative_with_jumps_and_kinks(degree):
    t = np.linspace(0.0, 10.0, 25)
    jumps = np.array([5.0])
    kinks = np.array([2.5, 7.5])
    y = np.where(
        t < 5.0,
        np.maximum(0.0, np.abs(t - 2.5) - 0.3),
        np.maximum(0.0, 1.5 - np.abs(t - 7.5)),
    )
    y = y + 0.15 * np.random.default_rng(7).normal(size=len(t))
    s = 2.0
    free = fit_smoothing(t, y, s=s, jump_times=jumps, kink_times=kinks, degree=degree)
    assert _exact_spline_min(free) < 0.0

    fit = fit_smoothing(
        t, y, s=s, jump_times=jumps, kink_times=kinks, degree=degree, nonnegative=True
    )
    assert fit.ssr <= s * (1 + 1e-6)
    assert _exact_spline_min(fit) >= -1e-12
    assert fit.evaluate(jumps, side="left")[0] >= -1e-12
    assert fit.evaluate(jumps, side="right")[0] >= -1e-12
    # Value step only at jump; continuous at kinks.
    breaks, value_step, _ = _break_steps(fit, y)
    assert not value_step[np.isin(breaks, kinks)].any()


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("direction", ["increasing", "decreasing"])
def test_nonnegative_combined_with_monotone(degree, direction):
    t = np.linspace(0.0, 10.0, 25)
    # Deep negative tail so the monotone-only fit is strongly negative, and a
    # tight budget just above the combined floor so post-solve clamping alone
    # cannot meet `s` without the lower bound inside Clarabel.
    y = np.r_[np.full(10, -1.0), np.linspace(0.0, 5.0, 15)]
    if direction == "decreasing":
        y = y[::-1]
    # Combined monotone + nonnegative floor is 10 * (-1)^2 = 10.0; pick s above
    # the floor (and below the straight-line SSR) so the smoothing solve must
    # enforce nonnegativity inside Clarabel to use the budget without clamping.
    s = 11.5
    fit = fit_smoothing(t, y, s=s, degree=degree, monotone=direction, nonnegative=True)
    assert fit.ssr <= s * (1 + 1e-6)
    assert fit.ssr == pytest.approx(s, rel=5e-3)
    assert _exact_spline_min(fit) >= -1e-12
    rates = fit.evaluate(_dense(fit), 1)
    if direction == "increasing":
        assert np.min(rates) >= -1e-12
    else:
        assert np.max(rates) <= 1e-12


def test_nonnegative_with_mixed_monotone_segments():
    t = np.linspace(0.0, 10.0, 60)
    jumps = np.array([3.5, 7.0])
    seg = np.searchsorted(jumps, t, side="right")
    y = np.where(
        seg == 0,
        (t - 1.75) ** 2 - 0.15,
        np.where(
            seg == 1, np.maximum(0.0, t - 4.5) - 0.2, np.maximum(0.0, 8.5 - t) - 0.2
        ),
    )
    s = 5.0
    fit = fit_smoothing(
        t,
        y,
        s=s,
        jump_times=jumps,
        monotone=(None, "increasing", "decreasing"),
        nonnegative=True,
    )
    assert fit.ssr <= s * (1 + 1e-6)
    assert _exact_spline_min(fit) >= -1e-12
    grid = _dense(fit)
    which = np.searchsorted(jumps, grid, side="right")
    rate = fit.evaluate(grid, 1)
    # Segment 0 rises and falls freely.
    assert np.min(rate[which == 0]) < -0.5 and np.max(rate[which == 0]) > 0.5
    assert np.min(rate[which == 1]) >= -1e-12
    assert np.max(rate[which == 2]) <= 1e-12


def test_nonnegative_monotone_high_offset_tiny_budget_stays_well_conditioned(
    monkeypatch,
):
    # A nearly flat positive monotone trace (y >> ptp(y)) with tiny s:
    # z_floor = -y.min() / ptp(y) << -1000. Trying the monotone-only fit first
    # avoids passing a huge inactive z_floor into Clarabel alongside tiny s_norm.
    t = np.linspace(0.0, 12.0, 400)
    y = 0.05 + 3e-5 * np.maximum(0.0, t - 6.0) / 6.0
    s = 1e-20
    mono = fit_smoothing(t, y, s=s, monotone="increasing")

    seen_floors = []
    real_conic = smoothing._conic

    def spy_conic(system, s_norm, edges, signs, z_floor, **kwargs):
        seen_floors.append(z_floor)
        return real_conic(system, s_norm, edges, signs, z_floor, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(smoothing, "_conic", spy_conic)
        both = fit_smoothing(t, y, s=s, monotone="increasing", nonnegative=True)

    assert seen_floors and all(floor is None for floor in seen_floors)
    grid = _dense(mono)
    np.testing.assert_allclose(both.evaluate(grid), mono.evaluate(grid), atol=1e-12)


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("s", [0.05, 0.2])
def test_nonnegative_pinned_zero_end_with_jump_and_mixed_monotone(degree, s):
    # Regression: with monotone + pins + jump, _project's cumsum could leave
    # c[-1] 1e-16 below the zero pin, making _project_nonnegative loop and
    # blow up free coefficients.
    t = np.linspace(0.0, 10.0, 20)
    y = np.where(t < 4.03, 1.0 - t / 5.0, np.maximum(0.0, 1.5 - np.abs(t - 7.0)))
    y[-1] = 0.0
    fit = fit_smoothing(
        t,
        y,
        s=s,
        jump_times=[4.03],
        degree=degree,
        monotone=("decreasing", None),
        nonnegative=True,
        pin_endpoints=True,
    )
    assert fit.ssr <= s * (1 + 1e-6)
    assert fit.ssr == pytest.approx(s, rel=5e-3)
    np.testing.assert_allclose(fit.evaluate(t[[0, -1]]), y[[0, -1]], rtol=0, atol=1e-12)
    assert _exact_spline_min(fit) >= -1e-12
    left_grid = np.linspace(0.0, 4.02, 500)
    assert np.max(fit.evaluate(left_grid, 1)) <= 1e-12


def test_nonnegative_catches_dip_on_nearly_quadratic_cubic():
    # Regression: naive quadratic root-finding for the cubic derivative lost
    # precision when a3 was tiny (~1e-14), causing _piece_min to miss negative
    # dips and skip Clarabel.
    t1 = np.linspace(0.0, 1.0, 47)
    y1 = (t1 - 0.5125223658163447) ** 2 - 3.780262653395378e-7
    fit1 = fit_smoothing(t1, y1, s=1e-12, degree=3, nonnegative=True)
    assert _exact_spline_min(fit1) >= -1e-12

    t2 = np.linspace(0.0, 1.0, 50)
    y2 = (t2 - 0.5) ** 2 - 2e-6 + 1e-14 * t2**3
    fit2 = fit_smoothing(t2, y2, s=1e-10, degree=3, nonnegative=True)
    assert _exact_spline_min(fit2) >= -1e-12


def test_nonnegative_adaptive_knots_leaves_already_positive_fit_unchanged():
    # Even if an intermediate adaptive-refinement fit dips below zero, when the
    # final unconstrained fit is already nonnegative, nonnegative=True must
    # return the exact same knots and curve.
    t = np.linspace(0.0, 10.0, 30)
    y = np.abs(
        np.maximum(0.0, np.sin(t)) + 0.05 * np.random.default_rng(273).normal(size=30)
    )
    s = 30 * 0.05**2 * 1.2
    free = fit_smoothing(t, y, s=s)
    assert _exact_spline_min(free) > 0.0
    fit = fit_smoothing(t, y, s=s, nonnegative=True)
    assert fit.interior_knots == free.interior_knots
    np.testing.assert_array_equal(fit.breaks, free.breaks)
    np.testing.assert_array_equal(fit.coeffs, free.coeffs)


@pytest.mark.parametrize(
    ("seed", "flip", "clip", "s_mult", "degree"),
    [
        (27, False, True, 1.0, 3),
        (1227, False, True, 1.0, 3),
        (1694, False, True, 1.0, 3),
        # Unclipped negative noise makes z_floor != 0, exposing left-end roundoff.
        (29, True, False, 1.5, 3),
        # Protects the zero-pin inward slope rows in _conic (right and left ends).
        (15, False, False, 3.0, 2),
        (17, True, True, 3.0, 2),
        # Protects excluding the left pin from _project_nonnegative's lift.
        (7, False, False, 1.5, 3),
    ],
)
def test_nonnegative_pinned_zero_end_does_not_diverge_on_end_roundoff(
    seed, flip, clip, s_mult, degree
):
    # Regression: Taylor evaluation at a zero-pinned trace end could round
    # ~1e-16 below z_floor, causing _project_nonnegative's lift loop to diverge
    # or fall back to an under-smoothed least-squares curve.
    rng = np.random.default_rng(seed)
    n = int(rng.choice([12, 24, 40]))
    t = np.linspace(0.0, 12.0, n)
    y = 20.0 * np.exp(-t / 2.0) + 0.5 * rng.normal(size=n)
    if clip:
        y = np.maximum(0.0, y)
    y[-1] = 0.0
    if flip:
        y = y[::-1]
    s = n * 0.5**2 * s_mult
    fit = fit_smoothing(t, y, s=s, degree=degree, nonnegative=True, pin_endpoints=True)
    assert fit.ssr <= s * (1 + 1e-6)
    assert fit.ssr == pytest.approx(s, rel=5e-3)
    np.testing.assert_allclose(fit.evaluate(t[[0, -1]]), y[[0, -1]], rtol=0, atol=1e-12)
    assert _exact_spline_min(fit) >= -1e-12


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("monotone", [None, "increasing"])
def test_nonnegative_with_pinned_endpoints_including_zero_pins(degree, monotone):
    t = np.linspace(0.0, 1.0, 15)
    y = t**2 + 0.15 * np.random.default_rng(19).normal(size=len(t))
    y[0] = 0.0
    y[-1] = 1.0
    s = 1.0
    fit = fit_smoothing(
        t,
        y,
        s=s,
        degree=degree,
        monotone=monotone,
        nonnegative=True,
        pin_endpoints=True,
    )
    assert fit.ssr <= s * (1 + 1e-6)
    np.testing.assert_allclose(fit.evaluate(t[[0, -1]]), y[[0, -1]], rtol=0, atol=1e-12)
    assert _exact_spline_min(fit) >= -1e-12
    if monotone is not None:
        assert np.min(fit.evaluate(_dense(fit), 1)) >= -1e-12


@pytest.mark.parametrize("ends", [(-0.1, 1.0), (1.0, -0.1), (-1.0, -0.5)])
def test_nonnegative_rejects_negative_pinned_endpoints(monkeypatch, ends):
    y = np.linspace(0.0, 1.0, 10)
    y[0], y[-1] = ends
    _forbid_spline_solves(monkeypatch)
    with pytest.raises(ValueError, match="Pinned endpoints.*nonnegative"):
        fit_smoothing(T10, y, s=10.0, nonnegative=True, pin_endpoints=True)


def test_nonnegative_floor_raises_before_spline_solves(monkeypatch):
    t = np.array([0.0, 1.0, 2.0])
    # Monotone-only increasing floor is 6.0 ([-1, -1, -1]); nonnegative-only
    # floor is 8.0 ([1, 0, 0]); combined floor is 9.0 ([0, 0, 0]).
    y = np.array([1.0, -2.0, -2.0])
    with monkeypatch.context() as patch:
        _forbid_spline_solves(patch)
        with pytest.raises(ValueError, match="negative samples alone give SSR 8"):
            fit_smoothing(t, y, s=7.9, nonnegative=True)
        with pytest.raises(ValueError, match="monotone nonnegative sequence.*SSR 9"):
            fit_smoothing(t, y, s=8.5, monotone="increasing", nonnegative=True)
    # Each constraint alone is feasible at s = 8.5.
    fit_smoothing(t, y, s=8.5, monotone="increasing", degree=1)
    fit_smoothing(t, y, s=8.5, nonnegative=True, degree=1)
    # Combined is feasible at s = 9.0.
    fit = fit_smoothing(t, y, s=9.0, monotone="increasing", nonnegative=True, degree=1)
    assert fit.ssr == pytest.approx(9.0)
    np.testing.assert_allclose(fit.evaluate(t), 0.0, atol=1e-6)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_nonnegative_huge_budget_gives_closest_nonnegative_line(degree):
    # All-negative constant trace: every constant C >= 0 has zero curvature, so
    # the smoothest fit must return the closest nonnegative constant (0), not an
    # arbitrary positive constant inside the SSR ball.
    t = np.linspace(0.0, 1.0, 10)
    y = np.full(10, -2.0)
    fit = fit_smoothing(t, y, s=50.0, degree=degree, nonnegative=True)
    np.testing.assert_allclose(fit.evaluate(_dense(fit)), 0.0, atol=1e-9)
    assert fit.ssr == pytest.approx(40.0, rel=1e-6)

    # Ramp whose unconstrained least-squares line dips negative at t=0:
    # must hit the exact closest nonnegative line on [0, 1].
    y2 = np.array([0.0, 0.0, 0.0, 1.0, 4.0, 9.0])
    t2 = np.linspace(0.0, 1.0, len(y2))
    fit2 = fit_smoothing(t2, y2, s=1e6, degree=degree, nonnegative=True)
    assert _exact_spline_min(fit2) >= -1e-12
    # Closest nonnegative line on [0, 1] has value 0 at t=0 and slope sum(t*y)/sum(t^2).
    expected_slope = float(np.dot(t2, y2) / np.dot(t2, t2))
    np.testing.assert_allclose(
        fit2.evaluate(_dense(fit2)), expected_slope * _dense(fit2), rtol=1e-3, atol=1e-3
    )

    # Increasing data (both positive and zero-crossing) with monotone="decreasing",
    # nonnegative=True and large s (including s=100, s=1e20, tiny y with s=1,
    # and adaptive n=40 where degree 1 has 0 interior knots): the null-space
    # shortcut must apply in both passes at unit residual scale and return the
    # closest nonnegative constant mean(y).
    for y3 in (np.linspace(-2.0, 4.0, 10), np.linspace(1.0, 10.0, 10)):
        for y_scale, budget in ((1.0, 100.0), (1.0, 1e20), (1e-10, 1.0)):
            fit3 = fit_smoothing(
                t,
                y3 * y_scale,
                s=budget,
                degree=degree,
                monotone="decreasing",
                nonnegative=True,
            )
            np.testing.assert_allclose(
                fit3.evaluate(_dense(fit3)), np.mean(y3) * y_scale, rtol=1e-3, atol=0
            )
    t40 = np.linspace(0.0, 1.0, 40)
    y40 = np.linspace(1.0, 10.0, 40)
    fit40 = fit_smoothing(
        t40, y40, s=1e20, degree=degree, monotone="decreasing", nonnegative=True
    )
    np.testing.assert_allclose(
        fit40.evaluate(_dense(fit40)), np.mean(y40), rtol=1e-5, atol=0
    )

    # Zero-slack and tight-slack null-space checks: when a zero-curvature curve
    # meets the SSR budget `s` (even inside the 0.1% smoothing margin or at zero
    # slack), prefer it over a curved or arbitrarily peaked spline.
    for pin_ends in (False, True):
        fit0 = fit_smoothing(
            np.arange(3.0),
            np.array([0.0, -1.0, 0.0]),
            s=1.0,
            degree=degree,
            nonnegative=True,
            pin_endpoints=pin_ends,
        )
        np.testing.assert_allclose(fit0.evaluate(_dense(fit0)), 0.0, atol=1e-9)
        assert fit0.ssr == pytest.approx(1.0, rel=1e-6)
    fit_tight = fit_smoothing(
        np.arange(4.0),
        np.array([0.0, 1.0, -30.0, 0.0]),
        s=901.0,
        degree=degree,
        nonnegative=True,
        pin_endpoints=True,
    )
    np.testing.assert_allclose(fit_tight.evaluate(_dense(fit_tight)), 0.0, atol=1e-9)
    assert fit_tight.ssr == pytest.approx(901.0, rel=1e-6)


@pytest.mark.parametrize(
    ("degree", "dip", "s", "pin_endpoints"),
    [
        (1, 1e-4, 1e-8, False),
        (2, 1e-4, 1e-8, False),
        (2, 5e-6, 2.5e-11, False),
        (3, 0.01, 1e-4, False),
        (3, 1e-4, 1e-8, True),
        (3, 1e-4, 1.00002e-8, False),
        (3, 1e-5, 1e-10, False),
        (3, 2e-6, 4.0004e-12, False),
        (3, 2e-6, 4e-12, False),
    ],
)
def test_nonnegative_accepts_tight_feasible_budget_near_floor(
    degree, dip, s, pin_endpoints
):
    # Regression: nonnegative least-SSR solves could miss tiny or tight feasible
    # budgets by Clarabel's default gap/feasibility tolerance.
    t = np.arange(3.0)
    y = np.array([1.0, -dip, 1.0])
    fit = fit_smoothing(
        t, y, s=s, degree=degree, nonnegative=True, pin_endpoints=pin_endpoints
    )
    assert fit.ssr <= s * (1 + 1e-6)
    assert _exact_spline_min(fit) >= -1e-12
    if pin_endpoints:
        np.testing.assert_allclose(fit.evaluate(t[[0, -1]]), y[[0, -1]], atol=1e-12)


def test_nonnegative_handles_clarabel_retry_cases(monkeypatch):
    # Regression (degree 2): ordinary-budget least-SSR solves stay unscaled
    # first so Clarabel does not stall with InsufficientProgress.
    t20 = np.linspace(0.0, 12.0, 20)
    y20 = np.array(
        [
            0.0,
            2.825,
            3.231,
            2.222,
            1.843,
            -0.19,
            -0.088,
            -0.639,
            -0.009,
            -1.184,
            -0.996,
            1.831,
            2.785,
            3.551,
            1.388,
            0.999,
            -0.155,
            0.251,
            0.008,
            0.638,
        ]
    )
    fit2 = fit_smoothing(
        t20, y20, s=5.8, degree=2, nonnegative=True, pin_endpoints=True
    )
    assert fit2.ssr <= 5.8 * (1 + 1e-6)
    assert _exact_spline_min(fit2) >= -1e-12

    # Regression (degree 1): energy solve that stalls at _CONIC_GAP_TOL retries
    # at Clarabel's default gap tolerance instead of discarding a feasible fit.
    t40 = np.linspace(0.0, 12.0, 40)
    y40 = np.maximum(0.0, 8.0 - 1.5 * t40) + 0.5 * np.random.default_rng(130).normal(
        size=40
    )
    s40 = 1.5 * float(np.sum(np.minimum(y40, 0.0) ** 2))
    fit1 = fit_smoothing(t40, y40, s=s40, degree=1, nonnegative=True)
    assert fit1.ssr == pytest.approx(s40, rel=5e-3)
    assert _exact_spline_min(fit1) >= -1e-12

    # Regression: when a nonnegative smoothing solve overshoots s while `best`
    # still has substantial slack, raise rather than silently falling back to an
    # unsmoothed least-squares curve. First test the guard deterministically
    # (independent of Clarabel version), then check the real jump repro never
    # returns a silently spiking curve.
    real_smoothest = smoothing._smoothest

    def overshooting_smoothest(best, s_norm, *args, **kwargs):
        if kwargs.get("use_null_shortcut") and args[2] is not None:
            return smoothing._Solution(best.system, best.c, s_norm * 1.05)
        return real_smoothest(best, s_norm, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(smoothing, "_smoothest", overshooting_smoothest)
        with pytest.raises(RuntimeError, match="overshot"):
            fit_smoothing(t40, y40, s=s40, degree=1, nonnegative=True)

    t12 = np.linspace(0.0, 12.0, 12)
    y12 = np.array(
        [
            0.0249,
            2.6736,
            2.422,
            0.01,
            0.0924,
            0.0535,
            0.7583,
            2.9752,
            1.8272,
            0.0506,
            -0.073,
            -0.0517,
        ]
    )
    try:
        fit12 = fit_smoothing(t12, y12, s=0.03, jump_times=[5.013], nonnegative=True)
    except RuntimeError as exc:
        assert "overshot" in str(exc) or "Clarabel failed" in str(exc)
    else:
        assert fit12.ssr <= 0.03 * (1 + 1e-6)
        assert _exact_spline_min(fit12) >= -1e-12
        assert np.max(fit12.evaluate(_dense(fit12))) < 1e3


def test_nonnegative_adaptive_knots_refines_and_prunes():
    t = np.linspace(0.0, 10.0, 300)
    y = np.maximum(0.0, np.sin(t)) + 0.02 * np.random.default_rng(0).normal(size=len(t))
    s = len(t) * 0.025**2
    free = fit_smoothing(t, y, s=s)
    assert _exact_spline_min(free) < -1e-2

    fit = fit_smoothing(t, y, s=s, nonnegative=True)
    assert fit.ssr <= s * (1 + 1e-6)
    assert fit.interior_knots < 30
    assert _exact_spline_min(fit) >= -1e-12


def test_timeseries_wrapper_supports_nonnegative():
    t = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
    y = np.array([0.0, 0.0, 1.5, 20.0, 53.0, 95.0, 141.0])
    ts = TimeSeries(times=t, values=y)
    s = 2.5
    free = fit_smoothing_spline(ts, s=s)
    assert float(np.min(free.evaluate_many(jnp.linspace(0.0, 12.0, 1001)))) < -0.1

    fitted = fit_smoothing_spline(ts, s=s, nonnegative=True)
    fit = fit_smoothing(t, y, s=s, nonnegative=True)
    assert fitted.metadata["smoothing_fit"]["nonnegative"] is True
    grid = np.linspace(0.0, 12.0, 1001)
    np.testing.assert_allclose(
        np.asarray(fitted.evaluate_many(jnp.asarray(grid))),
        fit.evaluate(grid),
        rtol=0,
        atol=1e-12,
    )
    assert _exact_spline_min(fit) >= -1e-12
    process = BioProcess(
        metadata=None,
        time_axis=TimeAxis(unit="h", start=0.0, end=12.0, time_reference="start"),
        volume=Volume(initial_volume=1.0, unit="L"),
        reactor_medium=ReactorMedium(name="m", density=1.0, density_unit="kg/L"),
        process_variables={
            "c": ProcessVariable(
                name="c", unit="g/L", is_controlled=False, values=fitted
            )
        },
    )
    ok, msg = validate_breaks(process)
    assert ok, msg
