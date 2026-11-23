"""Read-only introspection helpers for trained modules and wrappers.

Three responsibilities:

- ``format_trainable_structure`` / ``print_trainable_structure``: render a
  table of every array leaf on a :class:`RateModule` subclass,
  tagged ``trainable`` or ``frozen``. Used by the training harness at
  startup so the trainable surface is visible at a glance.

- ``format_reaction_schema`` / ``print_reaction_schema``: render labeled
  tables for the :class:`ReactionInputs` / :class:`ReactionOutputs` axes
  of a wrapper, with names sourced from `rhs_ode`.
  Lets a user cross-reference each SCL vector slot with the underlying
  hybrax.format entity it represents.

- ``format_scale_values`` / ``print_scale_values``: render every RAW <-> SCL
  scale (and offset) value of a reaction module, labelled with the same
  `rhs_ode` names, so implausible scales are easy to spot before training.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax.tree_util as jtu
import numpy as np

from .model_api import AffineScaler, RateModule, _resolve_effective_tag

if TYPE_CHECKING:
    from hybrax.format.mechanistic import RhsOde

    from .controls_store import PerProcessControls
    from .wrapper import HybridOdeWrapper


# ---------------------------------------------------------------------------
# Trainable-structure printer
# ---------------------------------------------------------------------------


def _shape_str(leaf: Any) -> str:
    if eqx.is_array(leaf):
        return str(tuple(leaf.shape))
    return "()"


def _path_to_name(path: tuple) -> str:
    name = ""
    for entry in path:
        if isinstance(entry, jtu.GetAttrKey):
            name = f"{name}.{entry.name}" if name else entry.name
        elif isinstance(entry, jtu.SequenceKey):
            name = f"{name}[{entry.idx}]"
        elif isinstance(entry, jtu.DictKey):
            name = f"{name}[{entry.key!r}]"
        else:
            name = f"{name}.{entry}" if name else str(entry)
    return name


def _collect_structure_rows(
    module: eqx.Module,
) -> list[tuple[str, str, str, int]]:
    """Walk every array leaf of ``module`` via JAX's own pytree flattening.

    Tag resolution is delegated to ``_resolve_effective_tag`` (model_api.py)
    — the same function ``partition_trainable`` uses to build the
    optimizer's filter spec — so this display can't drift from what
    actually gets trained, and no container type (list, tuple, dict, ...)
    can hide a leaf the way a hand-rolled isinstance walk could. Non-array
    leaves (ints, callables, dtypes, etc.) and ``None`` fields are skipped
    entirely, matching what JAX's own flattening already treats as leafless.
    Each row is ``(name, shape, status, size)``.
    """
    rows: list[tuple[str, str, str, int]] = []
    leaves_with_paths, _ = jtu.tree_flatten_with_path(module)
    for path, leaf in leaves_with_paths:
        if not eqx.is_array(leaf):
            continue
        tag = _resolve_effective_tag(module, path)
        leaf_tag = tag if eqx.is_inexact_array(leaf) else False
        status = "trainable" if leaf_tag is True else "frozen"
        rows.append((_path_to_name(path), _shape_str(leaf), status, int(leaf.size)))
    return rows


def format_trainable_structure(
    module: eqx.Module,
    *,
    name_width: int | None = None,
    shape_width: int | None = None,
    status_width: int | None = None,
    title: str = "RateModule",
) -> str:
    """Return a tabular string of (name, shape, status) for the full module.

    Status is ``trainable`` or ``frozen``. A footer gives the total number of
    trainable and frozen array elements.
    """
    rows = _collect_structure_rows(module)

    header = ("name", "shape", "status")
    width_floor = 3
    if name_width is None:
        name_width = max([len(header[0])] + [len(r[0]) for r in rows] + [width_floor])
    if shape_width is None:
        shape_width = max([len(header[1])] + [len(r[1]) for r in rows] + [width_floor])
    if status_width is None:
        status_width = max([len(header[2])] + [len(r[2]) for r in rows] + [width_floor])

    n_trainable = sum(r[3] for r in rows if r[2] == "trainable")
    n_frozen = sum(r[3] for r in rows if r[2] == "frozen")
    totals = f"total: {n_trainable:,} trainable, {n_frozen:,} frozen elements"
    # Widen the name column if the footer would not fit otherwise.
    name_width = max(name_width, len(totals) - shape_width - status_width - 6)
    total_width = name_width + shape_width + status_width + 10

    def _fmt_row(name: str, shape: str, status: str) -> str:
        name_cell = name + " " * (name_width - len(name))
        shape_cell = " " * (shape_width - len(shape)) + shape
        status_cell = " " * (status_width - len(status)) + status
        return f"| {name_cell} | {shape_cell} | {status_cell} |"

    divider = "+" + "-" * (total_width - 2) + "+"
    title = f" {title} Structure "
    title_pad_total = total_width - 2 - len(title)
    title_left = title_pad_total // 2
    title_right = title_pad_total - title_left
    title_line = "+" + "-" * title_left + title + "-" * title_right + "+"

    lines: list[str] = [title_line]
    lines.append(_fmt_row(header[0], header[1], header[2]))
    lines.append(divider)
    if rows:
        for name, shape, status, _size in rows:
            lines.append(_fmt_row(name, shape, status))
    else:
        msg = "no array leaves"
        pad = total_width - 4 - len(msg)
        lines.append(f"| {msg}{' ' * pad} |")
    lines.append(divider)
    lines.append(f"| {totals}{' ' * (total_width - 4 - len(totals))} |")
    lines.append(divider)
    return "\n".join(lines)


def print_trainable_structure(
    module: eqx.Module,
    *,
    title: str = "RateModule",
) -> None:
    """Print the trainable-structure table."""
    print(format_trainable_structure(module, title=title), flush=True)


# ---------------------------------------------------------------------------
# Reaction-schema printer
# ---------------------------------------------------------------------------


_NAMES_CELL_WIDTH = 60  # max width of the wrappable "names" column


def _shape_tuple_str(*dims: int) -> str:
    if len(dims) == 0:
        return "()"
    if len(dims) == 1:
        return f"({dims[0]},)"
    return "(" + ", ".join(str(d) for d in dims) + ")"


def _wrap_names_to_width(
    names: tuple[str, ...], width: int, hang_indent: int = 0
) -> list[str]:
    """Wrap a comma-joined name list to fit ``width`` characters per line.

    ``hang_indent`` adds spaces to continuation lines (used for ``rows:`` /
    ``cols:`` follow-up labels so the wrapped tail aligns under the first
    name rather than the label prefix).
    """
    if not names:
        # Empty cell — the (0,)/(0, N) shape already signals "no entries".
        return [""]
    lines: list[str] = []
    current = ""
    for i, name in enumerate(names):
        piece = name if i == len(names) - 1 else f"{name}, "
        current_width = width if not lines else (width - hang_indent)
        if current and len(current) + len(piece) > current_width:
            # Continuation: keep the trailing comma so readers see the list
            # continues onto the next line.
            lines.append(current.rstrip())
            current = piece
        else:
            current += piece
    if current:
        lines.append(current.rstrip().rstrip(","))
    if hang_indent and len(lines) > 1:
        lines = [lines[0]] + [" " * hang_indent + ln for ln in lines[1:]]
    return lines


def _names_cell_lines(
    names: tuple[str, ...],
    cin_followup: tuple[tuple[str, ...], tuple[str, ...]] | None,
    width: int,
) -> list[str]:
    """Produce the wrapped lines that should appear in the names cell.

    For 2-D Cin matrices ``cin_followup`` carries ``(row_names, col_names)``
    and the cell renders ``rows:`` and ``cols:`` sub-blocks instead of the
    flat name list.
    """
    if cin_followup is None:
        return _wrap_names_to_width(names, width)

    # 2-D Cin: always emit both `rows:` and `cols:` labels so the matrix
    # axes are visible even when one dimension is empty.
    row_names, col_names = cin_followup
    rows_block = _wrap_names_to_width(row_names, width - 6, hang_indent=6)
    rows_block[0] = "rows: " + rows_block[0]
    cols_block = _wrap_names_to_width(col_names, width - 6, hang_indent=6)
    cols_block[0] = "cols: " + cols_block[0]
    return rows_block + cols_block


def _reaction_schema_rows(
    rhs_ode: RhsOde,
    controls: PerProcessControls,
) -> tuple[
    list[tuple[str, str, tuple[str, ...]]],
    list[tuple[str, str, tuple[str, ...]]],
    list[tuple[str, tuple[str, ...], tuple[str, ...]]],
]:
    """Build the (inputs, outputs, matrix_followups) row collections.

    ``matrix_followups`` carries ``(axis_name, row_names, col_names)`` for
    each 2-D Cin matrix so the renderer can emit indented ``rows:``/``cols:``
    lines underneath the table row.
    """
    name_RMCs = tuple(rhs_ode.name_modeled_RMCs)
    name_modeled_PVs = tuple(rhs_ode.name_modeled_PVs)
    name_modeled_Inflows = tuple(rhs_ode.name_modeled_Inflows)
    name_controlled_Inflows = tuple(rhs_ode.name_controlled_Inflows)
    name_modeled_Outflows = tuple(rhs_ode.name_modeled_Outflows)
    name_controlled_Outflows = tuple(rhs_ode.name_controlled_Outflows)
    name_controlled_PVs = tuple(rhs_ode.name_controlled_PVs)
    name_modeled_rates = tuple(rhs_ode.name_modeled_rates)

    n_RMCs = len(name_RMCs)
    n_modeled_PVs = len(name_modeled_PVs)
    n_modeled_Inflows = len(name_modeled_Inflows)
    n_controlled_Inflows = len(name_controlled_Inflows)
    n_modeled_Outflows = len(name_modeled_Outflows)
    n_controlled_Outflows = len(name_controlled_Outflows)
    n_controlled_PVs = len(name_controlled_PVs)
    n_modeled_rates = len(name_modeled_rates)

    inputs: list[tuple[str, str, tuple[str, ...]]] = [
        ("SCL_modeled_RMCs", _shape_tuple_str(n_RMCs), name_RMCs),
        ("SCL_modeled_PVs", _shape_tuple_str(n_modeled_PVs), name_modeled_PVs),
        ("SCL_modeled_V", "()", ("V_real",)),
        (
            "SCL_modeled_Inflows_cumulative",
            _shape_tuple_str(n_modeled_Inflows),
            name_modeled_Inflows,
        ),
        (
            "SCL_modeled_Outflows_cumulative",
            _shape_tuple_str(n_modeled_Outflows),
            name_modeled_Outflows,
        ),
        (
            "SCL_controlled_Inflows_cumulative",
            _shape_tuple_str(n_controlled_Inflows),
            name_controlled_Inflows,
        ),
        (
            "SCL_controlled_Inflows_rates",
            _shape_tuple_str(n_controlled_Inflows),
            name_controlled_Inflows,
        ),
        (
            "SCL_controlled_Inflows_Cin",
            _shape_tuple_str(n_controlled_Inflows, n_RMCs),
            (),  # 2-D: detail rendered as follow-up lines
        ),
        (
            "SCL_controlled_Outflows_cumulative",
            _shape_tuple_str(n_controlled_Outflows),
            name_controlled_Outflows,
        ),
        (
            "SCL_controlled_Outflows_rates",
            _shape_tuple_str(n_controlled_Outflows),
            name_controlled_Outflows,
        ),
        (
            "RAW_controlled_Outflows_retention",
            _shape_tuple_str(n_controlled_Outflows, n_RMCs),
            (),
        ),
        (
            "RAW_modeled_Outflows_retention",
            _shape_tuple_str(n_modeled_Outflows, n_RMCs),
            (),
        ),
        (
            "SCL_controlled_PVs",
            _shape_tuple_str(n_controlled_PVs),
            name_controlled_PVs,
        ),
        (
            "SCL_modeled_Inflows_Cin",
            _shape_tuple_str(n_modeled_Inflows, n_RMCs),
            (),
        ),
    ]

    outputs: list[tuple[str, str, tuple[str, ...]]] = [
        (
            "SCL_modeled_ReactionOde_rates",
            _shape_tuple_str(n_modeled_rates),
            name_modeled_rates,
        ),
        (
            "SCL_modeled_Inflows_rates",
            _shape_tuple_str(n_modeled_Inflows),
            name_modeled_Inflows,
        ),
        (
            "SCL_modeled_Outflows_rates",
            _shape_tuple_str(n_modeled_Outflows),
            name_modeled_Outflows,
        ),
    ]

    matrix_followups: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
        ("SCL_controlled_Inflows_Cin", name_controlled_Inflows, name_RMCs),
        ("SCL_modeled_Inflows_Cin", name_modeled_Inflows, name_RMCs),
        (
            "RAW_controlled_Outflows_retention",
            name_controlled_Outflows,
            name_RMCs,
        ),
        ("RAW_modeled_Outflows_retention", name_modeled_Outflows, name_RMCs),
    ]

    return inputs, outputs, matrix_followups


def _render_schema_table(
    title: str,
    rows: list[tuple[str, str, tuple[str, ...]]],
    matrix_followups_by_name: dict[str, tuple[tuple[str, ...], tuple[str, ...]]],
) -> str:
    """Render a bordered schema table matching the ``RhsOde Structure`` style.

    Names that exceed the names column wrap onto additional rows that
    repeat the same outer ``|`` borders, with the axis + shape cells blank
    on continuation lines. 2-D Cin matrices put their ``rows:`` / ``cols:``
    sub-blocks inside the names cell so the table stays rectangular.
    """
    header = ("axis", "shape", "names")
    width_floor = 3

    pre_lines: list[list[str]] = []
    for axis, shape, names in rows:
        cell_lines = _names_cell_lines(
            names, matrix_followups_by_name.get(axis), _NAMES_CELL_WIDTH
        )
        pre_lines.append(cell_lines)

    axis_width = max([len(header[0])] + [len(r[0]) for r in rows] + [width_floor])
    shape_width = max([len(header[1])] + [len(r[1]) for r in rows] + [width_floor])
    names_width = max(
        [len(header[2])]
        + [len(line) for block in pre_lines for line in block]
        + [width_floor]
    )

    total_width = axis_width + shape_width + names_width + 10  # borders + separators

    def _fmt_row(a: str, b: str, c: str) -> str:
        return (
            f"| {a}{' ' * (axis_width - len(a))}"
            f" | {b}{' ' * (shape_width - len(b))}"
            f" | {c}{' ' * (names_width - len(c))} |"
        )

    divider = "+" + "-" * (total_width - 2) + "+"
    title_pad_total = total_width - 2 - len(title) - 2  # two spaces around title
    title_left = title_pad_total // 2
    title_right = title_pad_total - title_left
    title_line = "+" + "-" * title_left + " " + title + " " + "-" * title_right + "+"

    out: list[str] = [title_line]
    out.append(_fmt_row(header[0], header[1], header[2]))
    out.append(divider)
    for (axis, shape, _names), cell_lines in zip(rows, pre_lines, strict=True):
        out.append(_fmt_row(axis, shape, cell_lines[0]))
        for cont in cell_lines[1:]:
            out.append(_fmt_row("", "", cont))
    out.append(divider)
    return "\n".join(out)


def format_reaction_schema(
    rhs_ode: RhsOde,
    controls: PerProcessControls,
) -> str:
    """Return labeled tables for ReactionInputs + ReactionOutputs axes.

    Each table row names the SCL_* axis, its shape, and the hybrax.format
    entity names that map to each slot. 2-D Cin matrices render as one
    row with shape ``(n_rows, n_cols)`` followed by indented
    ``rows:``/``cols:`` lines naming the matrix axes.
    """
    inputs_rows, outputs_rows, matrix_followups = _reaction_schema_rows(
        rhs_ode, controls
    )
    matrix_followups_by_name = {
        name: (rows, cols) for name, rows, cols in matrix_followups
    }

    inputs_table = _render_schema_table(
        "ReactionInputs Schema", inputs_rows, matrix_followups_by_name
    )
    outputs_table = _render_schema_table("ReactionOutputs Schema", outputs_rows, {})
    return inputs_table + "\n\n" + outputs_table


def print_reaction_schema(wrapper: HybridOdeWrapper) -> None:
    """Print the labeled ReactionInputs / ReactionOutputs tables.

    Sources names from `wrapper.rhs_ode`.
    """
    print(format_reaction_schema(wrapper.rhs_ode, wrapper.controls), flush=True)


# ---------------------------------------------------------------------------
# Scale-values printer
# ---------------------------------------------------------------------------


def _scale_axis_names(
    rhs_ode: RhsOde,
) -> dict[str, tuple[tuple[str, ...], ...] | None]:
    """Map each base :class:`RateModule` ``SCALE_*`` field to its axis names.

    Uses the same `rhs_ode` names as :func:`format_reaction_schema`.
    ``SCALE_latent`` has no names (``None``) and gets index labels.
    """
    rmcs = tuple(rhs_ode.name_modeled_RMCs)
    modeled_in = tuple(rhs_ode.name_modeled_Inflows)
    controlled_in = tuple(rhs_ode.name_controlled_Inflows)
    modeled_out = tuple(rhs_ode.name_modeled_Outflows)
    controlled_out = tuple(rhs_ode.name_controlled_Outflows)
    return {
        "SCALE_modeled_RMCs": (rmcs,),
        "SCALE_modeled_PVs": (tuple(rhs_ode.name_modeled_PVs),),
        "SCALE_V_in_cumulative": (),
        "SCALE_modeled_Inflows_cumulative": (modeled_in,),
        "SCALE_modeled_Outflows_cumulative": (modeled_out,),
        "SCALE_controlled_Inflows_cumulative": (controlled_in,),
        "SCALE_controlled_Inflows_rates": (controlled_in,),
        "SCALE_controlled_Inflows_Cin": (controlled_in, rmcs),
        "SCALE_controlled_Outflows_cumulative": (controlled_out,),
        "SCALE_controlled_Outflows_rates": (controlled_out,),
        "SCALE_controlled_PVs": (tuple(rhs_ode.name_controlled_PVs),),
        "SCALE_modeled_Inflows_Cin": (modeled_in, rmcs),
        "SCALE_modeled_ReactionOde_rates": (tuple(rhs_ode.name_modeled_rates),),
        "SCALE_modeled_Inflows_rates": (modeled_in,),
        "SCALE_modeled_Outflows_rates": (modeled_out,),
        "SCALE_latent": None,
    }


def _element_label(
    index: tuple[int, ...], axis_names: tuple[tuple[str, ...], ...] | None
) -> str:
    if axis_names is None:
        return "[" + ", ".join(str(i) for i in index) + "]"
    if not index:
        return "V_real"  # the only scalar axis: reactor volume
    return "/".join(names[i] for names, i in zip(axis_names, index, strict=True))


def format_scale_values(module: RateModule, rhs_ode: RhsOde) -> str:
    """Return a table of every non-empty ``SCALE_*`` value of ``module``.

    One row per array element: the scale ``s`` and, for an
    :class:`AffineScaler`, the offset ``b`` (``SCL = (RAW - b) / s``). 2-D Cin
    elements are labelled ``inflow/species``. Lists the base
    :class:`RateModule` scale fields, which it always holds as scalers; extra
    ``SCALE_*`` fields of a subclass and composed properties such as
    ``SCALE_state`` are not listed.
    """
    rows: list[tuple[str, str, str, str]] = []
    for name, names in _scale_axis_names(rhs_ode).items():
        scaler = getattr(module, name)
        scale = np.asarray(scaler.scale)
        offset = np.asarray(scaler.offset) if isinstance(scaler, AffineScaler) else None
        for i, index in enumerate(np.ndindex(scale.shape)):
            rows.append(
                (
                    name if i == 0 else "",
                    _element_label(index, names),
                    f"{scale[index]:.4g}",
                    "" if offset is None else f"{offset[index]:.4g}",
                )
            )

    header = ("axis", "name", "scale", "offset")
    widths = [max([len(h)] + [len(r[c]) for r in rows]) for c, h in enumerate(header)]
    total_width = sum(widths) + 3 * len(widths) + 1

    def _fmt_row(row: tuple[str, str, str, str]) -> str:
        axis, name, scale, offset = row
        return (
            f"| {axis.ljust(widths[0])} | {name.ljust(widths[1])}"
            f" | {scale.rjust(widths[2])} | {offset.rjust(widths[3])} |"
        )

    title = " Scale Values "
    title_left = (total_width - 2 - len(title)) // 2
    title_right = total_width - 2 - len(title) - title_left
    divider = "+" + "-" * (total_width - 2) + "+"
    lines = ["+" + "-" * title_left + title + "-" * title_right + "+"]
    lines += [_fmt_row(header), divider]
    lines += [_fmt_row(row) for row in rows]
    lines.append(divider)
    return "\n".join(lines)


def print_scale_values(wrapper: HybridOdeWrapper) -> None:
    """Print the scale-values table of ``wrapper.reaction_module``."""
    print(format_scale_values(wrapper.reaction_module, wrapper.rhs_ode), flush=True)
