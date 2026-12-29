# Limits and gotchas

> What hybrax.format deliberately does not do, and the sharp edges in what it does. Worth
> reading the first section before you design a dataset around an assumption that does
> not hold.

## Not implemented

These are not bugs and not oversights; they are boundaries. If your process needs one of
them, you need to know now rather than halfway through.

| Limit | Detail |
|---|---|
| **Time-varying feed composition** | A `FeedMediumComponent` concentration may be a `TimeSeries` in the schema, but `build_rhs_ode` raises `NotImplementedError`. Use `StaticVariable`; split genuinely changing feeds into separate streams. |
| **Declarative level-controlled outflow** | There is no built-in overflow or level-controller object that derives an `Outflow` from reactor volume. Store a known outflow as a controlled cumulative trace, or compute a modeled outflow rate in a custom reaction module. |
| **Pseudobatch on a continuous `Outflow`** | `build_pseudobatch_transform` raises `NotImplementedError` for any continuous `Outflow` (perfusion, continuous harvest), retention or not. Its closed-form ADF assumes volume only grows from `Inflow`s. Only `Inflow` and discrete `Outflow` (sampling) are supported. See [The pseudobatch transform](pseudobatch_transform.md). |
| **Filtered samples** | Every sample is a discrete `Outflow` that removes cells and liquid at the bulk concentration. Retention is only supported on continuous `Outflow`s, so a filtered sample (liquid removed, cells left behind) cannot be represented. |
| **Rate inversion** | There is no facility for computing rates analytically from measured concentrations. Rates come from a model. |
| **Unit conversion** | Units are free-form strings. Nothing is parsed and nothing is converted. |

Continuous `Outflow`s can assign a fixed per-component retention fraction. This
supports, for example, cell retention in perfusion and solute retention during
evaporation. Missing components have zero retention and leave at the well-mixed bulk
concentration.

The last one deserves emphasis: units are only ever compared as strings. The checks are
that quantities you *add* in a `reaction_ode` expression share a unit, that each
declared feed component uses its reactor component's unit, that every volume change
uses the process volume unit, and that processes in a case study agree. `"g/L"` and
`"g/l"` are different strings. Pick one spelling.

For a dimensionless quantity, such as a ratio, pH or a generation count, write `"-"`.
That is the spelling every Hybrax example uses. `unit` is always a string, so don't
use `None`: plot labels print the unit as it is.

## Things that raise

Loud failures, which is the design intent. Each of these is better than the silent
alternative.

**At construction**

- **No `biomass` component** and no explicit `reaction_ode` → `BioProcess(...)` raises.
  Auto-generated reactor-component rates are specific, so they need a biomass. An
  explicit `reaction_ode` gets past construction, but validation and `hybrax.train`
  preparation still require one.
- **`TimeSeries` with neither samples nor spline** → raises. So does `times` without
  `values`, non-increasing `times`, or a `coeffs`/`breaks` shape mismatch.
- **float32 input** → raises rather than upcasting.

**When the process ordering is built**

- A **`StaticVariable` process variable with `is_controlled=False`**: a state with no
  time axis cannot be integrated.
- An **`Inflow` with no `feed_medium`**.
- A **feed naming a species not in `reactor_medium.components`**.
- **Name collisions across groups**: the same name used as both a state and a rate.
- **Cyclic `algebraic` dependencies.**

**During a solve**

- **Reactor volume at or below `1e-10`**: dilution divides by `V`, so this aborts rather
  than producing infinities.
- **`|ADF| ≤ 1e-12`** in the pseudobatch machinery, for the same reason.

## Things that do not raise

The dangerous category. None of these produce an error; some of them can produce
wrong results.

- **`build_pseudobatch_transform` does not set `process.pseudobatch_transform`.** It
  writes `pseudobatch_concentration` onto each component in place and *returns* the
  bundle. If
  you ignore the return value, the components look transformed but the process has no
  transform attached.
- **Feed composition omitting a species.** An omitted species is assumed to have zero
  concentration in that feed. Dilution still applies. Declare any nonzero feed
  concentration explicitly.
- **Sample volume recorded as `0.0`.** That is an assertion that sampling removed nothing,
  which is different from "unknown". If it is unknown, say so; do not write a zero.
- **Bounds are never enforced.** They are metadata for downstream consumers.
- **Saving does not validate.** You can write a file with a sign-flipped feed.

## Performance cliffs

- **Pseudobatch on unfitted control traces.** If continuous-feed `TimeSeries` carry no
  spline, the transform ends up with roughly one polynomial piece per raw sample. On a
  densely logged online trace that is tens of thousands of pieces and seconds per
  species. Fit the control splines first: it is about a hundredfold difference.

## API surprises

- **`hxf.inspect` is not a module handle.** `hxf.inspect.plot_process` raises
  `AttributeError` on a fresh import and only starts working after something else has
  pulled the submodule in. Use `hxf.plot_process(...)`. Same for `hxf.simulation`.
- **Save/load are not on the root.** `hxf.serialization.save_process_collection`, not
  `hxf.save_process_collection`.
- **`PPoly` is not root-exported.** `from hybrax.format.time_series import PPoly`.
- **`plot_timeseries` is not root-exported.** `from hybrax.format.inspect import plot_timeseries`.
- **Importing `hybrax.format` sets `JAX_ENABLE_X64=true` globally**, before JAX loads. If you
  configured JAX yourself first, this changes it underneath you.
- **`AugmentedBioProcess` is a shape with no producer** in hybrax.format. It exists so
  `hybrax.train`'s augmentation can rely on it.
- **`other_discrete_events` only adds solver stops.** Boluses and samples live in
  `volume.volume_changes` with `is_continuous=False`, and control discontinuities in
  the series' `jump_times`/`kink_times`. Listing a time in `other_discrete_events`
  changes no state; use it only for stops neither of those gives.
  `hxf.print_process_events(process)` summarizes every discrete event by source and
  kind (up to five times each), and `hxf.mechanistic.solver_stops(process)` returns
  all the solver stop times.

## See also

- [Errors](../troubleshooting/errors.md): message-to-fix index.
- [Silent failures](../troubleshooting/silent_failures.md): the `hybrax.train` equivalent of
  this page's middle section.
