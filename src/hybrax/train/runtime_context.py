"""Producer-side collection views handed to scale-estimation and
training-parent hooks.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace

import jax
import numpy as np

from hybrax.format.dataclasses import (
    BioProcessCollection,
    Outflow,
    StaticVariable,
)
from hybrax.format.mechanistic import build_rhs_ode
from hybrax.format.time_series.timeseries import TimeSeries
from hybrax.format.validate import validate_reaction_ode_equivalence

from .training_data import TrainingDataStore

RawTrace = tuple[np.ndarray, np.ndarray]
SPLINE_SCALE_SAMPLE_COUNT = 200


@dataclass(frozen=True)
class ControlScaleEvidence:
    """Raw-first control observations used by producer-side scale hooks."""

    cumulative_Inflows: tuple[np.ndarray, ...]
    Inflow_rates: tuple[np.ndarray, ...]
    cumulative_Outflows: tuple[np.ndarray, ...]
    Outflow_rates: tuple[np.ndarray, ...]
    PVs: tuple[np.ndarray, ...]
    controlled_Inflow_Cin: np.ndarray
    modeled_Inflow_Cin: np.ndarray


def _jax_arrays(obj, seen: set[int]):
    """Yield the JAX arrays held by nested dataclasses and containers."""
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, jax.Array):
        yield obj
        return
    if isinstance(obj, dict):
        children = obj.values()
    elif isinstance(obj, (list, tuple)):
        children = obj
    else:
        children = getattr(obj, "__dict__", {}).values()
    for child in children:
        yield from _jax_arrays(child, seen)


def select_parent_collection(
    collection: BioProcessCollection,
    parent_names: tuple[str, ...],
) -> BioProcessCollection:
    """Copy a collection and retain the requested parents in canonical order."""
    metadata = collection.metadata
    hybrax_train_metadata = (metadata or {}).get("hybrax.train")
    if hybrax_train_metadata is not None:
        if not isinstance(hybrax_train_metadata, dict):
            raise ValueError("hybrax.train metadata must be a mapping")
        filtered_hybrax_train_metadata = dict(hybrax_train_metadata)
        if "process_order" in filtered_hybrax_train_metadata:
            filtered_hybrax_train_metadata["process_order"] = list(parent_names)
        if "processes" in filtered_hybrax_train_metadata:
            if not isinstance(filtered_hybrax_train_metadata["processes"], dict):
                raise ValueError("hybrax.train process metadata must be a mapping")
            filtered_hybrax_train_metadata["processes"] = {
                name: filtered_hybrax_train_metadata["processes"][name]
                for name in parent_names
            }
        metadata = dict(metadata or {})
        metadata["hybrax.train"] = filtered_hybrax_train_metadata

    selected = replace(
        collection,
        processes={name: collection.processes[name] for name in parent_names},
        metadata=metadata,
    )
    # JAX arrays are immutable, so the copy can share them. Copying them would
    # compile one copy operation per distinct shape.
    return deepcopy(selected, {id(a): a for a in _jax_arrays(selected, set())})


def original_parent_processes(
    process_order: tuple[str, ...],
    augmentation_parents: tuple[str | None, ...],
) -> tuple[str, ...]:
    """Return every non-augmented process in canonical order."""
    if len(process_order) != len(augmentation_parents):
        raise ValueError("augmentation parent metadata must align with process order")
    return tuple(
        name
        for name, parent in zip(process_order, augmentation_parents, strict=True)
        if parent is None
    )


def training_selection_excluding_holdout(
    process_order: tuple[str, ...],
    augmentation_parents: tuple[str | None, ...],
    requested: tuple[str, ...] | None,
    holdout: tuple[str, ...],
) -> tuple[str, ...]:
    """Exclude whole holdout parent groups before scaling or training.

    An explicit training selection may not overlap a held-out parent or any
    of its children. With no selection, train on all remaining groups.
    """
    parent_of = {
        name: parent or name
        for name, parent in zip(process_order, augmentation_parents, strict=True)
    }
    holdout_parents = {parent_of[name] for name in holdout}
    excluded = {name for name in process_order if parent_of[name] in holdout_parents}
    if requested is None:
        selected = tuple(name for name in process_order if name not in excluded)
    else:
        overlap = sorted(set(requested) & excluded)
        if overlap:
            raise ValueError(
                f"training overlaps holdout augmentation groups: {overlap}"
            )
        selected = requested
    if not selected:
        raise ValueError("training selection contains no processes outside holdout")
    return selected


def canonical_training_parents(
    process_order: tuple[str, ...],
    augmentation_parents: tuple[str | None, ...],
    selected_processes: tuple[str, ...],
) -> tuple[str, ...]:
    """Map a training selection to unique parents in canonical process order."""
    if len(process_order) != len(augmentation_parents):
        raise ValueError("process and augmentation-parent metadata differ in length")
    parent_by_process = dict(zip(process_order, augmentation_parents, strict=True))
    try:
        represented = {parent_by_process[name] or name for name in selected_processes}
    except KeyError as error:
        raise KeyError(f"unknown selected process {error.args[0]!r}") from error

    parent_names = tuple(
        name
        for name, parent in zip(process_order, augmentation_parents, strict=True)
        if parent is None and name in represented
    )
    missing = represented.difference(parent_names)
    if missing:
        raise ValueError(
            f"selected processes reference unknown parents: {sorted(missing)!r}"
        )
    if not parent_names:
        raise ValueError("training selection contains no processes")
    return parent_names


@dataclass(frozen=True)
class ProducerCollectionData:
    """Unfiltered producer-side view of one whole prepared collection.

    This is the broad intermediate the producer builds once. It is never handed
    to a hook: :meth:`select_training_parents` narrows it to the fold's
    represented parents first, and only that narrowed :class:`RuntimeDataContext`
    is hook-visible.
    """

    training_data: TrainingDataStore
    process_time_bounds: tuple[tuple[float, float], ...]
    modeled_volume_change_traces: tuple[tuple[RawTrace, ...], ...]
    raw_state_traces: tuple[tuple[RawTrace, ...], ...]
    sample_volume_event_traces: tuple[RawTrace, ...]

    @property
    def process_order(self) -> tuple[str, ...]:
        """Every process (parents and augmented children), in canonical order."""
        return tuple(self.training_data.process_order)

    @property
    def augmentation_parents(self) -> tuple[str | None, ...]:
        """Each process's parent (``None`` for an original); see the store."""
        return self.training_data.augmentation_parents

    @property
    def parent_process_order(self) -> tuple[str, ...]:
        """Canonical originals aligned with the cached rich trace tuples."""
        return original_parent_processes(self.process_order, self.augmentation_parents)

    @classmethod
    def from_collection(
        cls,
        training_data: TrainingDataStore,
        collection: BioProcessCollection,
    ) -> ProducerCollectionData:
        """Build from a prepared collection, caching every parent's raw traces.

        Args:
            training_data: Prepared training data; its ``process_order`` must
                match ``collection``'s.
            collection: The full prepared collection ``training_data`` was
                built from.

        Returns:
            The producer-side view, with time bounds and raw traces cached
            for every non-augmented parent.

        Raises:
            ValueError: If ``collection`` is empty, or its process order
                differs from ``training_data``'s.
        """
        process_order = tuple(training_data.process_order)
        if not process_order:
            raise ValueError("producer collection data requires a non-empty collection")
        if tuple(collection.processes) != process_order:
            raise ValueError(
                "producer collection data process order differs between "
                "collection and training data"
            )

        rhs_ode = training_data.rhs_ode
        state_names = rhs_ode.name_modeled_RMCs + rhs_ode.name_modeled_PVs
        volume_change_names = (
            training_data.name_modeled_Inflows + training_data.name_modeled_Outflows
        )
        # One source of truth for provenance: the store already carries it.
        parents = training_data.augmentation_parents
        time_bounds: list[tuple[float, float]] = []
        modeled_traces: list[tuple[RawTrace, ...]] = []
        state_traces: list[tuple[RawTrace, ...]] = []
        sample_traces: list[RawTrace] = []

        for process_name, parent in zip(process_order, parents, strict=True):
            process = collection.processes[process_name]
            if parent is not None:
                continue

            start = float(process.time_axis.start)
            end = float(process.time_axis.end)
            time_bounds.append((start, end))
            modeled_traces.append(
                tuple(
                    _trace(
                        process.volume.volume_changes[name].values,
                        process_name,
                        f"modeled volume change {name!r}",
                    )
                    for name in volume_change_names
                )
            )
            state_traces.append(
                tuple(
                    _raw_state_trace(process, process_name, name, start, end)
                    for name in state_names
                )
            )
            sample_traces.append(_sample_volume_events(process, process_name))

        return cls(
            training_data=training_data,
            process_time_bounds=tuple(time_bounds),
            modeled_volume_change_traces=tuple(modeled_traces),
            raw_state_traces=tuple(state_traces),
            sample_volume_event_traces=tuple(sample_traces),
        )

    def select_training_parents(
        self,
        collection: BioProcessCollection,
        selected_processes: tuple[str, ...],
    ) -> RuntimeDataContext:
        """Return the canonical unique parents represented by a train selection."""
        if tuple(collection.processes) != self.process_order:
            raise ValueError(
                "parent selection collection order differs from runtime data"
            )
        parent_names = canonical_training_parents(
            self.process_order, self.augmentation_parents, selected_processes
        )
        parent_collection = select_parent_collection(collection, parent_names)
        indices = tuple(self.parent_process_order.index(name) for name in parent_names)
        selected = RuntimeDataContext(
            training_data=self.training_data.select_processes(
                parent_names, parent_collection
            ),
            training_parent_collection=parent_collection,
            process_time_bounds=tuple(self.process_time_bounds[i] for i in indices),
            modeled_volume_change_traces=tuple(
                self.modeled_volume_change_traces[i] for i in indices
            ),
            raw_state_traces=tuple(self.raw_state_traces[i] for i in indices),
            sample_volume_event_traces=tuple(
                self.sample_volume_event_traces[i] for i in indices
            ),
        )
        return replace(
            selected,
            _control_scale_evidence=selected.control_scale_evidence(),
        )


@dataclass(frozen=True)
class RuntimeDataContext:
    """One fold's training parents, as seen by the producer-side scale hook.

    Every row is a unique non-augmented parent represented by ``fold.train``, in
    canonical parent order, so there is no augmentation mapping to carry.
    """

    training_data: TrainingDataStore
    training_parent_collection: BioProcessCollection
    process_time_bounds: tuple[tuple[float, float], ...]
    modeled_volume_change_traces: tuple[tuple[RawTrace, ...], ...]
    raw_state_traces: tuple[tuple[RawTrace, ...], ...]
    sample_volume_event_traces: tuple[RawTrace, ...]
    _control_scale_evidence: ControlScaleEvidence | None = None

    @property
    def rhs_ode(self):
        """The shared ``RhsOde`` of every training parent; see
        ``training_data.rhs_ode``.
        """
        return self.training_data.rhs_ode

    @property
    def controls_store(self):
        """The fold's ``ControlsStore``; see ``training_data.controls_store``."""
        return self.training_data.controls_store

    @property
    def process_order(self) -> tuple[str, ...]:
        """Every training parent, in canonical order."""
        return tuple(self.training_data.process_order)

    def control_scale_evidence(self) -> ControlScaleEvidence:
        """Collect raw-first control evidence from selected training parents."""
        if self._control_scale_evidence is not None:
            return self._control_scale_evidence
        collection = self.training_parent_collection
        controls = self.controls_store
        cumulative_Inflows = [[] for _ in controls.name_controlled_Inflows]
        Inflow_rates = [[] for _ in controls.name_controlled_Inflows]
        cumulative_Outflows = [[] for _ in controls.name_controlled_Outflows]
        Outflow_rates = [[] for _ in controls.name_controlled_Outflows]
        pvs = [[] for _ in controls.name_controlled_PVs]

        for process in collection.processes.values():
            for names, cumulative, rates, use_magnitude in (
                (
                    controls.name_controlled_Inflows,
                    cumulative_Inflows,
                    Inflow_rates,
                    False,
                ),
                (
                    controls.name_controlled_Outflows,
                    cumulative_Outflows,
                    Outflow_rates,
                    True,
                ),
            ):
                for index, name in enumerate(names):
                    values, derivatives = _series_scale_evidence(
                        process.volume.volume_changes[name].values,
                        derivative=True,
                    )
                    if use_magnitude:
                        values = np.abs(values)
                        derivatives = np.abs(derivatives)
                    cumulative[index].append(values)
                    rates[index].append(derivatives)
            for index, name in enumerate(controls.name_controlled_PVs):
                series = process.process_variables[name].values
                if isinstance(series, StaticVariable):
                    values = np.asarray([series.value], dtype=float)
                else:
                    values, _ = _series_scale_evidence(series, derivative=False)
                pvs[index].append(values)

        def concatenate(traces):
            return tuple(np.concatenate(values) for values in traces)

        return ControlScaleEvidence(
            cumulative_Inflows=concatenate(cumulative_Inflows),
            Inflow_rates=concatenate(Inflow_rates),
            cumulative_Outflows=concatenate(cumulative_Outflows),
            Outflow_rates=concatenate(Outflow_rates),
            PVs=concatenate(pvs),
            controlled_Inflow_Cin=np.asarray(
                self.training_data.Cin_controlled_Inflows, dtype=float
            ),
            modeled_Inflow_Cin=np.asarray(
                self.training_data.Cin_modeled_Inflows, dtype=float
            ),
        )

    def time_bounds(self, process_index: int) -> tuple[float, float]:
        """Return ``(start, end)`` for the training parent at ``process_index``."""
        return self.process_time_bounds[process_index]

    def initial_volume(self, process_index: int) -> float:
        """Return the RAW measured initial reactor volume at ``process_index``."""
        rhs_ode = self.rhs_ode
        volume_index = len(rhs_ode.name_modeled_RMCs) + len(rhs_ode.name_modeled_PVs)
        return float(self.training_data.y0_measured[process_index, volume_index])

    def measured_values(self, process_index: int, name: str) -> np.ndarray:
        """Return one unpadded measured target trace."""
        try:
            column = self.training_data.name_measured.index(name)
        except ValueError as error:
            raise KeyError(f"unknown measured target {name!r}") from error
        mask = np.asarray(self.training_data.mask_measured[process_index, :, column])
        return np.asarray(self.training_data.y_measured[process_index, mask, column])

    def raw_state_trace(self, process_index: int, name: str) -> RawTrace:
        """Return one exact raw modeled state trace."""
        names = self.rhs_ode.name_modeled_RMCs + self.rhs_ode.name_modeled_PVs
        try:
            column = names.index(name)
        except ValueError as error:
            raise KeyError(f"unknown modeled state {name!r}") from error
        return self.raw_state_traces[process_index][column]

    def sample_volume_events(self, process_index: int) -> RawTrace:
        """Return exact sample-volume event times and values."""
        return self.sample_volume_event_traces[process_index]

    def modeled_volume_change_trace(self, process_index: int, name: str) -> RawTrace:
        """Return one exact modeled cumulative volume-change trace."""
        names = (
            self.training_data.name_modeled_Inflows
            + self.training_data.name_modeled_Outflows
        )
        try:
            column = names.index(name)
        except ValueError as error:
            raise KeyError(f"unknown modeled volume change {name!r}") from error
        return self.modeled_volume_change_traces[process_index][column]


def _series_scale_evidence(
    series: TimeSeries,
    *,
    derivative: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if series.times is not None and series.values is not None:
        times = np.asarray(series.times, dtype=float)
        values = np.asarray(series.values, dtype=float)
        slopes = np.diff(values) / np.diff(times) if derivative else np.empty(0)
        return values, slopes
    if series.breaks is None:
        raise ValueError("control TimeSeries has neither raw samples nor spline breaks")
    grid = np.linspace(
        float(series.breaks[0]),
        float(series.breaks[-1]),
        SPLINE_SCALE_SAMPLE_COUNT,
    )
    values = np.asarray(series.evaluate_many(grid), dtype=float)
    slopes = (
        np.asarray(series.deriv().evaluate_many(grid), dtype=float)
        if derivative
        else np.empty(0)
    )
    return values, slopes


def rhs_ode_from_training_parents(
    collection: BioProcessCollection,
    *,
    empty_message: str = "requires a non-empty collection",
):
    """Build the shared RhsOde of a parent collection, rejecting disagreement.

    Every parent must declare an equivalent ``ReactionOde``, so the first
    one's ``RhsOde`` speaks for all of them.

    Args:
        collection: Parent process collection.
        empty_message: Raised verbatim when ``collection`` has no processes,
            so the diagnostic reads in the caller's terms.

    Returns:
        The shared :class:`~hybrax.format.mechanistic.RhsOde`.

    Raises:
        ValueError: If ``collection`` is empty, or its parents declare
            non-equivalent ``reaction_ode`` blocks.
    """
    if not collection.processes:
        raise ValueError(empty_message)
    equivalent, message = validate_reaction_ode_equivalence(collection)
    if not equivalent:
        raise ValueError(message)
    return build_rhs_ode(next(iter(collection.processes.values())))


def _raw_state_trace(
    process, process_name: str, name: str, start: float, end: float
) -> RawTrace:
    if name in process.reactor_medium.components:
        value = process.reactor_medium.components[name].concentration
    else:
        value = process.process_variables[name].values
    if isinstance(value, StaticVariable):
        return _readonly_trace([start, end], [value.value, value.value])
    return _trace(value, process_name, f"modeled state {name!r}")


def _sample_volume_events(process, process_name: str) -> RawTrace:
    traces = tuple(
        _trace(change.values, process_name, f"discrete Outflow {name!r}")
        for name, change in process.volume.volume_changes.items()
        if isinstance(change, Outflow) and not change.is_continuous
    )
    if not traces:
        return _readonly_trace([], [])
    times = np.concatenate([times for times, _ in traces])
    values = np.concatenate([values for _, values in traces])
    order = np.argsort(times, kind="stable")
    return _readonly_trace(times[order], values[order])


def _trace(value, process_name: str, description: str) -> RawTrace:
    if not isinstance(value, TimeSeries) or value.times is None:
        raise TypeError(
            f"{process_name}: unsupported raw trace for {description}: "
            f"{type(value).__name__}"
        )
    return _readonly_trace(value.times, value.values, process_name, description)


def _readonly_trace(
    times, values, process_name: str = "", description: str = ""
) -> RawTrace:
    times_array = np.array(times, dtype=np.float64, copy=True)
    values_array = np.array(values, dtype=np.float64, copy=True)
    if (
        times_array.ndim != 1
        or values_array.ndim != 1
        or times_array.size != values_array.size
        or (description and not times_array.size)
    ):
        raise ValueError(
            f"{process_name}: {description} has invalid non-empty 1D time/value shape"
        )
    times_array.setflags(write=False)
    values_array.setflags(write=False)
    return times_array, values_array
