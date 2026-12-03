"""Stable API tests for hybrax.format TimeSeries behavior."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import hybrax.format
from hybrax.format.time_series import TimeSeries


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
