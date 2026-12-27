"""Preview plot of augmented children against their parent's data and spline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hybrax.format.dataclasses import (
    AugmentedBioProcess,
    BioProcessCollection,
    TimeSeries,
)

from .augmentation import (
    _parent_processes,
    _state_series,
    modeled_state_names,
    noise_sigma,
    state_unit,
)
from .run_config import AugmentationConfig

AUGMENTATION_PLOT_FILENAME = "augmented-data.png"
_SPLINE_GRID_POINTS = 200
_PANEL_WIDTH = 4
_PANEL_HEIGHT = 3
_OUTPUT_DPI = 200
_NORMAL_95_INTERVAL_Z = 1.96


def render_augmentation_plot(
    collection: BioProcessCollection,
    augmentation: AugmentationConfig,
    output_path: Path,
) -> None:
    """Plot the data and augmented observations of every modeled time series.

    A state with a fitted spline also gets its curve and, if it is noised, the
    95% interval of the noise around it.
    """
    # Keep non-plotting CLI commands from paying matplotlib's import cost.
    from matplotlib.figure import Figure

    children_by_parent: dict[str, list[AugmentedBioProcess]] = {}
    for process in collection.processes.values():
        if isinstance(process, AugmentedBioProcess):
            children_by_parent.setdefault(process.parent_process, []).append(process)
    # A process without children (none configured, or added by
    # `transform_augmented_process_collection`) was never checked by augmentation, so
    # it gets no row.
    parents = {
        name: process
        for name, process in _parent_processes(collection)
        if name in children_by_parent
    }
    # Validation requires the same modeled states, stored alike, in every process.
    first_parent = next(iter(parents.values()))
    state_names = [
        name
        for name in modeled_state_names(first_parent)
        if isinstance(_state_series(first_parent, name), TimeSeries)
    ]

    figure = Figure(
        figsize=(
            _PANEL_WIDTH * len(state_names),
            _PANEL_HEIGHT * len(parents),
        )
    )
    axes = figure.subplots(
        len(parents),
        len(state_names),
        squeeze=False,
        sharey="col",
    )
    for row, (parent_name, parent) in enumerate(parents.items()):
        for column, state_name in enumerate(state_names):
            axis = axes[row, column]
            parent_series = _state_series(parent, state_name)
            for child_index, child in enumerate(children_by_parent[parent_name]):
                child_series = _state_series(child, state_name)
                axis.scatter(
                    child_series.times,
                    child_series.values,
                    s=3,
                    color="#888888",
                    alpha=0.35,
                    linewidths=0,
                    label=("Augmented observations" if child_index == 0 else None),
                    zorder=1,
                )

            if parent_series.breaks is not None:
                smooth_times = np.linspace(
                    float(parent.time_axis.start),
                    float(parent.time_axis.end),
                    _SPLINE_GRID_POINTS,
                )
                spline_values = np.asarray(
                    parent_series.evaluate_many(smooth_times),
                    dtype=float,
                )
                if augmentation.noise_std.is_noised(state_name):
                    sigma = noise_sigma(
                        augmentation.noise_std, state_name, spline_values
                    )
                    if not (
                        augmentation.windows_active(parent_name)
                        or augmentation.adds_noise_to_initial_state(state_name)
                    ):
                        sigma[0] = 0.0
                    lower = spline_values - _NORMAL_95_INTERVAL_Z * sigma
                    upper = spline_values + _NORMAL_95_INTERVAL_Z * sigma
                    if state_name in parent.reactor_medium.components:
                        lower = np.clip(lower, 0.0, None)
                        upper = np.clip(upper, 0.0, None)
                    axis.fill_between(
                        smooth_times,
                        lower,
                        upper,
                        color="#A23B72",
                        alpha=0.2,
                        label="Spline fit 95% noise interval",
                        zorder=2,
                    )
                axis.plot(
                    smooth_times,
                    spline_values,
                    color="#2E86AB",
                    linewidth=2,
                    label="Spline fit",
                    zorder=3,
                )
            if parent_series.times is not None:
                axis.scatter(
                    parent_series.times,
                    parent_series.values,
                    s=20,
                    color="#F24236",
                    alpha=0.8,
                    label="Original data",
                    zorder=4,
                )
            if row == 0:
                axis.set_title(state_name)
            unit_label = f"[{state_unit(parent, state_name)}]"
            axis.set_ylabel(
                f"{parent_name}\n{unit_label}" if column == 0 else unit_label
            )
            if row == len(parents) - 1:
                axis.set_xlabel(f"Time [{parent.time_axis.unit}]")
            axis.set_xlim(parent.time_axis.start, parent.time_axis.end)
            axis.grid(alpha=0.3)

    # States differ in what they show, so collect the legend over all panels.
    legend = {}
    for axis in axes.flat:
        for handle, label in zip(*axis.get_legend_handles_labels(), strict=True):
            legend.setdefault(label, handle)
    figure.legend(
        legend.values(),
        legend.keys(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=len(legend),
    )
    figure.suptitle("Spline fits and augmented observations", y=0.999)
    figure.tight_layout(rect=(0, 0, 1, 0.98))
    figure.savefig(output_path, dpi=_OUTPUT_DPI, bbox_inches="tight")
