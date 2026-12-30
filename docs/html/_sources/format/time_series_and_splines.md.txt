---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Time series and splines

> How a measurement becomes something evaluable at any `t`.

## `TimeSeries` holds up to two things

A `TimeSeries` can carry **discrete samples**, a **fitted spline**, or both.

```{code-cell} ipython3
import numpy as np
import hybrax.format as hxf

samples = hxf.TimeSeries(times=np.array([0.0, 2.0, 4.0, 6.0, 8.0]),
                        values=np.array([0.1, 0.3, 0.9, 2.4, 4.1]))
print("has samples:", samples.times is not None)
print("has spline :", samples.breaks is not None)
```

The two halves have different jobs, and keeping both is the point:

- **Samples are the experimental ground truth.** The loss is computed against them, and
  validation checks them.
- **The spline is for evaluation during integration.** An ODE solver needs a value at
  whatever `t` it lands on, and re-interpolating at every step would be both slow and
  non-differentiable in the way JAX needs.

A `TimeSeries` may be spline-only, that happens in [pseudobatch
workflows](pseudobatch_transform.md) where the original samples no longer mean anything
on their own.

### Evaluating

```{code-cell} ipython3
print("linear interp on samples:", float(samples.lin_interp(3.0)))
```

`lin_interp` works off the samples. `evaluate` works off the spline and requires one to
be fitted.

### Fitting one

```{code-cell} ipython3
from hybrax.format.splines import fit_timeseries_spline

fitted = fit_timeseries_spline(samples, smoothing_s=0.0)
print("has spline now:", fitted.breaks is not None,
      "| pieces:", None if fitted.coeffs is None else fitted.coeffs.shape[0])
print("spline at t=3:", float(fitted.evaluate(3.0)))
```

`smoothing_s=0.0` interpolates exactly; larger values smooth. For **controlled** signals
 (a noisy pump trace, an online pH) smoothing is usually what you want, because you are
going to differentiate the result and noise differentiates badly.

### Monotone fits for cumulative signals

A cumulative signal, such as the mass a scale reports as having left a feed bottle, can
only move in one direction. Its derivative is the rate the ODE sees, so a fit that wiggles
backwards would feed a negative rate into the model. `fit_smoothing_spline` with
`monotone="increasing"` (or `"decreasing"`) fits a smooth spline whose derivative never
changes sign (up to roundoff on flat stretches, which validation and training
tolerate). Instead of a smoothing parameter you give an error budget `s`, the total
sum of squared residuals in the units of the values squared, and it places knots where
the data need them:

```{code-cell} ipython3
from hybrax.format.splines import fit_smoothing_spline

t = np.linspace(0.0, 10.0, 601)
rng = np.random.default_rng(1)
# A pump that doses in small pulses, starting at t=2 and speeding up at t=6.
rate = np.where(t < 2.0, 0.0, np.where(t < 6.0, 0.02, 0.05))
pulses = rng.random(t.size) < 0.4
increments = np.r_[0.0, np.where(pulses[1:], rate[1:] * np.diff(t) / 0.4, 0.0)]
cumulative = hxf.TimeSeries(times=t, values=np.cumsum(increments))

rms_tol = 3e-3
feed = fit_smoothing_spline(
    cumulative, s=t.size * rms_tol**2, monotone="increasing", pin_endpoints=True
)
info = feed.metadata["smoothing_fit"]
print("RMS error:", round(np.sqrt(info["ssr"] / t.size), 5))
print("interior knots:", info["interior_knots"])
rates = np.asarray(feed.deriv().evaluate_many(np.array([1.0, 4.0, 8.0])))
print("fitted rate at t=1, 4, 8:", rates.round(3), "| true: [0, 0.02, 0.05]")
```

An RMS error budget `rms_tol` corresponds to `s = n * rms_tol**2` for `n` samples.
`pin_endpoints=True` keeps both endpoints up to roundoff, so for a series without jumps
the derivative integrates to the measured net change and the cumulative error never
drifts. For the chosen knots, the fit
minimizes curvature among curves with ordered B-spline coefficients that meet the budget,
so it usually uses all of the budget. The error at individual samples can be larger than
the RMS error: a short pump pause or a reading that dips below the previous one is
smoothed over rather than followed. Every sample counts equally, so densely logged
stretches weigh more towards `s`.

Larger `s` gives a smoother curve and rate; it is the smoothing knob. Choose it from the
scale of the whole process, for example a small fraction of the total feed or reactor
volume, and above the measurement noise: with noise standard deviation `sigma`, start
from about `s = 2 * n * sigma**2` (an RMS error of about 1.4 `sigma`). A budget near or
below the noise can need a knot for nearly
every sample and give a jagged rate. `max_knots` limits the interior knots, by default to
a tenth of the samples, but at least 64; a budget that cannot be met within it raises an
error. Before any spline is fitted, a fast isotonic-regression check rejects a budget
below the error of the closest monotone sequence. Increasing `max_knots` cannot help
then; check the data and requested direction.

Between two samples the fit only knows that the curve rises from one reading to the
next, not when within that interval the pump actually delivered. A large step between
two adjacent readings therefore becomes a smooth rise across that interval and its
neighbours.

### Nonnegative fits for physical quantities

Concentrations, volumes, and other physical quantities cannot be negative, yet an
unconstrained cubic smoothing spline near zero often dips below zero between samples.
Passing `nonnegative=True` to `fit_smoothing_spline` (or `fit_smoothing`) constrains the
fitted spline to stay `>= 0` across the entire fitted domain `[t[0], t[-1]]`, including
between observations and on both sides of jumps, without restricting rises or falls:

```{code-cell} ipython3
t_conc = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
y_conc = np.array([15.0, 4.0, 0.0, 0.0, 0.8, 3.2, 1.0])
conc = hxf.TimeSeries(times=t_conc, values=y_conc)
free_conc = fit_smoothing_spline(conc, s=0.5)
nn_conc = fit_smoothing_spline(conc, s=0.5, nonnegative=True)
grid = np.linspace(0.0, 12.0, 1001)
print("unconstrained min:", round(float(free_conc.evaluate_many(grid).min()), 3))
print("nonnegative min  :", round(float(nn_conc.evaluate_many(grid).min()), 6))
```

`nonnegative=True` is independent of `monotone` and can be combined with it (as well as
with `jump_times`, `kink_times`, and `pin_endpoints=True`). The constraint is exact for
piecewise polynomials of degree 1, 2, and 3, so an already nonnegative fit is returned
unchanged (except for monotone fits with nonunique zero-curvature solutions, where
`nonnegative=True` returns the closest feasible line instead of an arbitrary one). A few
boundaries to keep in mind:

- The guarantee holds over `[t[0], t[-1]]` up to floating-point roundoff; extrapolating
  outside the fitted domain is not constrained.
- With `pin_endpoints=True`, both end samples must be `>= 0`; otherwise the fit raises
  `ValueError` immediately.
- Budgets smaller than the sum of squared negative samples (or the closest monotone
  nonnegative sequence when combined with `monotone`) raise `ValueError` before any
  spline solve. Very small budgets (including `s = 0`) can still be infeasible for a
  smooth `degree >= 2` spline on fixed sample knots when sharp drops meet zero, and
  budgets barely above the feasibility limit can overshoot strongly between samples;
  inspect the fitted range and raise `s` or switch to `degree=1` if needed (and for
  small positive `s`, allowing adaptive knots or raising `max_knots` can help too,
  since clipped negative samples can otherwise attract knots near the cap).

### Jumps and kinks

Where you know that a trace changes abruptly, declare it on the series. Both lists
describe the stored trace itself, not a quantity derived from it:

- `jump_times`: the value steps. Each jump starts a new spline segment, and the fit
  treats the two sides independently, each with its own direction.
- `kink_times`: the value is continuous but the slope steps. A kink in a cumulative
  feed is a step in its rate, like the pump above changing speed at t=2 and t=6.

```{code-cell} ipython3
with_kinks = hxf.TimeSeries(times=t, values=cumulative.values, kink_times=[2.0, 6.0])
feed = fit_smoothing_spline(
    with_kinks, s=t.size * rms_tol**2, monotone="increasing", pin_endpoints=True
)
print("interior knots:", feed.metadata["smoothing_fit"]["interior_knots"])
rate = feed.deriv()
rates = np.asarray(rate.evaluate_many(np.array([1.0, 4.0, 8.0])))
print("fitted rate at t=1, 4, 8:", rates.round(3))
print("rate jumps:", np.asarray(rate.jump_times))
```

With the two kinks the fit needs no interior knots, and the rate steps exactly there
instead of being rounded off. `fit_smoothing_spline` reads both lists from the input
series and keeps them on the result. The samples must still pin down what the curvature
penalty leaves free, a straight line with corners at the kinks in each segment between
jumps: every segment needs two samples, and a kink next to a jump or another kink with
no sample between them can leave a value undetermined. The fit then raises and names
the times. A degree-1 fit (`degree=1`) has a corner at every knot, so its result lists
every interior knot that is not a jump in `kink_times`; to refit it with another budget,
start from the original series.

`deriv()` keeps the metadata right: the feed's kinks become the rate's `jump_times`, and
the rate lists its own kinks. It needs concrete values to classify the breaks, so call
it outside `jax.jit` and evaluate its result inside.

A cumulative feed must not jump. The solver integrates only its rate, so the volume in
a step would be lost, and `validate_breaks` rejects `jump_times` on a continuous
`Inflow` or `Outflow`. Record a bolus as a discrete `Inflow` instead (see [Volume, feeds and
events](volume_feeds_events.md)). `validate_breaks` also checks every stored spline
against its lists: a value step must be a jump, and a slope step a jump or a kink. The
solver stops at the jumps and kinks of every control (see [Validating and
inspecting](validate_and_inspect.md)).

:::{admonition} Why power-basis polynomials
:class: note
Splines are stored as piecewise cubics in power basis: `c₀h³ + c₁h² + c₂h + c₃` with
`h = t − t_break`. Horner's method evaluates that in a few multiply-adds, which
vectorises cleanly under JAX. A B-spline basis would need recursive knot lookups, which
does not.
:::

## Segmentation at events

A real fed-batch trace is not smooth: a bolus makes it jump. Fitting one polynomial
across a discontinuity produces a spline that is wrong on both sides.

So when you pass explicit `boundaries=` to `fit_timeseries_spline`, it fits **per
segment** and lists the interior boundaries in the result's `jump_times`. To build
such boundaries from the process's own volume changes, pass the times of the `bolus`
and `sample` entries of `hxf.discrete_events(process)` to
`hxf.splines.make_segment_boundaries`; `split_timeseries` splits a series at them. The
pseudobatch path does not segment: it transforms the measurements so the jump is
removed, then fits one spline to all of them, and the backtransform restores the jump.

## Gotchas

- **`PPoly` is not root-exported.** `from hybrax.format.time_series import PPoly`.
- **`TimeSeries` arithmetic exists** (`ts_a - ts_b`) with exact and approximate paths
  depending on whether the operands share breaks. Useful, but read the API reference
  before relying on the approximate path.

## See also

- [The pseudobatch transform](pseudobatch_transform.md): fed-batch dilution correction,
  built on the spline machinery above.
- [Volume, feeds and events](volume_feeds_events.md): where the dilution comes from.
- [API reference](../autoapi/hybrax/format/splines/index).
