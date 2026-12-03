"""Stable API tests for hybrax.format TimeSeries behavior."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

import hybrax.format
from hybrax.format.splines import fit_smoothing_spline
from hybrax.format.time_series import PPoly, TimeSeries


def test_model_requires_representation_and_matching_discrete_fields() -> None:
    with pytest.raises(ValueError, match="Provide discrete samples and/or spline"):
        TimeSeries()

    with pytest.raises(ValueError, match="times and values must either both"):
        TimeSeries(times=[0.0, 1.0])

    with pytest.raises(ValueError, match="times and values must either both"):
        TimeSeries(values=[1.0, 2.0])


def test_model_validates_discrete_and_spline_invariants() -> None:
    with pytest.raises(ValueError, match="times must be strictly increasing"):
        TimeSeries(times=[0.0, 0.0, 1.0], values=[1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match=r"len\(breaks\) must be len\(coeffs\) \+ 1"):
        TimeSeries(
            breaks=[0.0, 1.0, 2.0],
            coeffs=[[1.0, 2.0, 3.0, 4.0]],
            segment_start_piece_idx=[0],
        )


def _const_piece_series() -> TimeSeries:
    return TimeSeries(
        breaks=[0.0, 1.0, 2.0],
        coeffs=[[1.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0]],
        segment_start_piece_idx=[0, 1],
        jump_times=[1.0],
    )


def test_eval_continuity_side_behavior_at_internal_break() -> None:
    ts = _const_piece_series()
    assert float(ts.evaluate(1.0, side="right")) == pytest.approx(10.0)
    assert float(ts.evaluate(1.0, side="left")) == pytest.approx(1.0)


def test_io_round_trip_preserves_canonical_fields() -> None:
    original = TimeSeries(
        times=[0.0, 1.0, 2.0],
        values=[3.0, 4.0, 5.0],
        derived=True,
        jump_times=[1.0],
        kink_times=[0.5, 1.5],
        breaks=[0.0, 1.0, 2.0],
        coeffs=[[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]],
        segment_start_piece_idx=[0],
        continuity_side="left",
        metadata={"source": "api-test"},
    )

    payload = original.to_dict()
    rebuilt = TimeSeries.from_dict(payload)

    np.testing.assert_allclose(np.asarray(rebuilt.times), np.asarray(original.times))
    np.testing.assert_allclose(np.asarray(rebuilt.values), np.asarray(original.values))
    np.testing.assert_allclose(np.asarray(rebuilt.breaks), np.asarray(original.breaks))
    np.testing.assert_allclose(np.asarray(rebuilt.coeffs), np.asarray(original.coeffs))
    np.testing.assert_array_equal(
        np.asarray(rebuilt.segment_start_piece_idx),
        np.asarray(original.segment_start_piece_idx),
    )
    np.testing.assert_array_equal(np.asarray(rebuilt.jump_times), [1.0])
    np.testing.assert_array_equal(np.asarray(rebuilt.kink_times), [0.5, 1.5])
    assert rebuilt.derived is True
    assert rebuilt.continuity_side == "left"
    assert rebuilt.metadata == {"source": "api-test"}


def test_kink_times_default_empty_and_load_from_dict_without_key() -> None:
    payload = TimeSeries(times=[0.0, 1.0], values=[1.0, 2.0]).to_dict()
    del payload["kink_times"]
    loaded = TimeSeries.from_dict(payload)
    assert loaded.kink_times.shape == (0,)
    assert loaded.kink_times.dtype == np.float64


def _kinked_line(kinks: list[float], jump: float | None = None) -> TimeSeries:
    """Linear spline on [0, 4] with breaks at its kinks and optional jump.

    Only the kink and jump metadata matter here, not the trace's shape.
    """
    breaks = sorted({0.0, *kinks, 4.0} | ({jump} if jump is not None else set()))
    n = len(breaks) - 1
    coeffs = np.zeros((n, 4))
    coeffs[:, 0] = 1.0 + np.asarray(breaks[:-1])
    coeffs[:, 1] = 1.0
    return TimeSeries(
        times=[0.0, 2.0, 4.0],
        values=[1.0, 3.0, 5.0],
        breaks=breaks,
        coeffs=coeffs,
        segment_start_piece_idx=[0] if jump is None else [0, breaks.index(jump)],
        jump_times=[] if jump is None else [jump],
        kink_times=kinks,
    )


def _drop_spline(ts: TimeSeries) -> TimeSeries:
    return dataclasses.replace(
        ts, breaks=None, coeffs=None, segment_start_piece_idx=None
    )


@pytest.mark.parametrize("op", ["mul", "div"])
@pytest.mark.parametrize("spline", [True, False])
def test_scalar_op_keeps_kinks(op, spline) -> None:
    ts = _kinked_line([1.0]) if spline else _drop_spline(_kinked_line([1.0]))
    out = ts * 2.0 if op == "mul" else ts / 2.0
    np.testing.assert_array_equal(np.asarray(out.kink_times), [1.0])


@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
@pytest.mark.parametrize("spline", [True, False])
def test_binary_op_unions_kinks_minus_jumps(op, spline) -> None:
    # a: kinks at 0.5 and 1; b: kink at 3, jump at 1.
    # -> result kinks [0.5, 3] (1 is a jump), jumps [1].
    a = _kinked_line([0.5, 1.0])
    b = _kinked_line([3.0], jump=1.0)
    if not spline:
        a, b = _drop_spline(a), _drop_spline(b)
    out = {"add": a + b, "sub": a - b, "mul": a * b, "div": a / b}[op]
    np.testing.assert_array_equal(np.asarray(out.jump_times), [1.0])
    np.testing.assert_array_equal(np.asarray(out.kink_times), [0.5, 3.0])


def _fit(degree: int, jump_times=(), kink_times=()) -> TimeSeries:
    """Smoothing fit on [0, 6] of a wiggly trace with a kink at 2, jump at 4."""
    t = np.linspace(0.0, 6.0, 61)
    y = np.sin(3.0 * t) + np.maximum(t - 2.0, 0.0) + 2.0 * (t >= 4.0)
    ts = TimeSeries(times=t, values=y, jump_times=jump_times, kink_times=kink_times)
    return fit_smoothing_spline(ts, s=1e-4, degree=degree)


def _segment_start_times(ts: TimeSeries) -> np.ndarray:
    return np.asarray(ts.breaks)[np.asarray(ts.segment_start_piece_idx)[1:]]


def test_deriv_turns_kinks_into_jumps_and_keeps_values() -> None:
    fit = _fit(3, jump_times=[4.0], kink_times=[2.0])
    rate = fit.deriv()

    np.testing.assert_array_equal(np.asarray(rate.jump_times), [2.0, 4.0])
    np.testing.assert_array_equal(_segment_start_times(rate), [2.0, 4.0])
    # The rate of a C2 cubic between its corners is C1: no kinks.
    assert rate.kink_times.size == 0
    breaks = np.asarray(fit.breaks)
    grid = np.unique(np.concatenate([np.linspace(0.0, 6.0, 121), breaks]))
    for side in (None, "left", "right"):
        np.testing.assert_array_equal(
            np.asarray(rate.evaluate_many(grid, side=side)),
            np.asarray(fit.poly(grid, nu=1, side=side)),
        )


def test_deriv_of_c2_cubic_has_kinks_only_in_second_derivative() -> None:
    fit = _fit(3)
    interior = np.asarray(fit.breaks)[1:-1]
    assert interior.size > 5

    first, second = fit.deriv(), fit.deriv(2)
    for derivative in (first, second):
        assert derivative.jump_times.size == 0
        np.testing.assert_array_equal(
            np.asarray(derivative.segment_start_piece_idx), [0]
        )
    assert first.kink_times.size == 0
    # The third derivative of a cubic spline steps at every knot.
    np.testing.assert_array_equal(np.asarray(second.kink_times), interior)


def test_deriv_of_degree_1_fit_jumps_at_every_knot() -> None:
    fit = _fit(1, jump_times=[4.0])
    interior = np.asarray(fit.breaks)[1:-1]

    rate = fit.deriv()
    np.testing.assert_array_equal(np.asarray(rate.jump_times), interior)
    np.testing.assert_array_equal(_segment_start_times(rate), interior)
    assert rate.kink_times.size == 0


def test_deriv_order_2_matches_repeated_deriv() -> None:
    fit = _fit(3, jump_times=[4.0], kink_times=[2.0])
    direct, repeated = fit.deriv(2), fit.deriv().deriv()
    for name in ("jump_times", "kink_times", "segment_start_piece_idx", "coeffs"):
        np.testing.assert_array_equal(
            np.asarray(getattr(direct, name)), np.asarray(getattr(repeated, name))
        )
    np.testing.assert_array_equal(np.asarray(direct.jump_times), [2.0, 4.0])


def test_deriv_kinks_need_continuous_value_and_are_not_jumps() -> None:
    # Hand-built derived series (no fit lists an exact zero step):
    # - at 1, the listed kink has zero slope step, so the derivative's value is
    #   continuous there while its slope steps. It is a jump, not a kink. The
    #   kink already starts a segment, which must not be duplicated.
    # - at 2, an unlisted corner steps the derivative's value and slope. With
    #   a value step it is no kink.
    ts = TimeSeries(
        derived=True,
        breaks=[0.0, 1.0, 2.0, 3.0],
        coeffs=[[0.0, 0.0, 1.0, 0.0], [1.0, 2.0, -1.0, 0.0], [2.0, 1.0, 1.0, 0.0]],
        segment_start_piece_idx=[0, 1],
        kink_times=[1.0],
    )
    rate = ts.deriv()
    np.testing.assert_array_equal(np.asarray(rate.jump_times), [1.0])
    np.testing.assert_array_equal(np.asarray(rate.segment_start_piece_idx), [0, 1])
    assert rate.kink_times.size == 0


def test_deriv_of_many_knot_line_has_no_roundoff_kinks() -> None:
    # The rate is constant up to roundoff. Tolerances from the rate's own
    # (near-constant) values would flag that roundoff as kinks.
    t = np.linspace(0.0, 10.0, 200)
    poly = PPoly.from_scipy_ppoly(CubicSpline(t, 1e3 + 0.37 * t))
    ts = TimeSeries(poly=poly, segment_start_piece_idx=[0])
    assert ts.deriv().kink_times.size == 0


def test_deriv_rejects_order_below_one() -> None:
    with pytest.raises(ValueError, match="order must be >= 1"):
        _const_piece_series().deriv(0)


def test_exact_add_matches_pointwise_eval() -> None:
    a = TimeSeries(
        times=[0.0, 1.0, 2.0],
        values=[1.0, 2.0, 3.0],
        breaks=[0.0, 1.0, 2.0],
        coeffs=[[1.0, 2.0, 0.0, 0.0], [5.0, 1.0, 0.0, 0.0]],
        segment_start_piece_idx=[0],
        jump_times=[1.0],
    )
    b = TimeSeries(
        times=[0.0, 0.5, 2.0],
        values=[4.0, 5.0, 6.0],
        breaks=[0.0, 0.5, 2.0],
        coeffs=[[3.0, 0.0, 0.0, 0.0], [7.0, -2.0, 0.0, 0.0]],
        segment_start_piece_idx=[0, 1],
        jump_times=[0.5],
    )

    added = a + b
    probe = np.asarray([0.0, 0.25, 0.5, 1.0, 1.5, 2.0], dtype=np.float32)
    np.testing.assert_allclose(
        np.asarray(added.evaluate_many(probe)),
        np.asarray(a.evaluate_many(probe)) + np.asarray(b.evaluate_many(probe)),
        atol=1e-6,
        rtol=0.0,
    )
    assert added.times is not None
    assert added.values is not None


def test_public_hybrax_format_timeseries_rejects_legacy_timepoints_constructor() -> (
    None
):
    assert hybrax.format.TimeSeries is TimeSeries
    with pytest.raises(TypeError):
        hybrax.format.TimeSeries(
            timepoints=np.array([0.0, 1.0]), values=np.array([1.0, 2.0])
        )


def test_canonical_times_mode_keeps_strict_invariants() -> None:
    with pytest.raises(ValueError, match="times and values must have the same length"):
        hybrax.format.TimeSeries(
            times=np.array([0.0, 1.0, 2.0]),
            values=np.array([1.0, 2.0]),
        )
    with pytest.raises(ValueError, match="times must be strictly increasing"):
        hybrax.format.TimeSeries(
            times=np.array([0.0, 0.0, 1.0]),
            values=np.array([1.0, 2.0, 3.0]),
        )


def test_timepoints_property_is_removed() -> None:
    ts = hybrax.format.TimeSeries(
        times=np.array([0.0, 1.0]), values=np.array([1.0, 2.0])
    )
    with pytest.raises(AttributeError):
        _ = ts.timepoints
