"""Generate the architecture diagrams as theme-aware SVG pairs.

Not part of the Sphinx build (source/_data/** is excluded). Run directly to
regenerate source/_static/diagram_*_{light,dark}.svg:

    python source/_data/make_diagrams.py

Each diagram is rendered twice — once with dark ink for light page
backgrounds, once with light ink for dark page backgrounds — both on a fully
transparent canvas. custom.css toggles which one is visible, the same
technique already used for the sidebar logo.
"""

from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.rcParams["svg.hashsalt"] = "hybrax"

OUT = Path(__file__).parent.parent / "_static"

BRAND_LIGHT = "#2563eb"  # matches conf.py html_theme_options light accent
BRAND_DARK = "#60a5fa"  # matches conf.py html_theme_options dark accent

THEMES = {
    "light": {
        "ink": "#1e293b",
        "muted": "#475569",
        "accent": BRAND_LIGHT,
        "box_fill": "#eff6ff",
        "box_edge": "#93b4f0",
    },
    "dark": {
        "ink": "#e5e9f0",
        "muted": "#a8b3c5",
        "accent": BRAND_DARK,
        "box_fill": "#1e2a3f",
        "box_edge": "#3b5578",
    },
}

MONO = FontProperties(family="monospace")


def _save(fig, name, theme):
    fig.patch.set_alpha(0)
    for ax in fig.axes:
        ax.patch.set_alpha(0)
    path = OUT / f"{name}_{theme}.svg"
    fig.savefig(
        path,
        format="svg",
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.15,
        metadata={"Date": None},
    )
    plt.close(fig)
    print("wrote", path)


def box(
    ax, xy, w, h, text, c, *, fontsize=10.5, weight="normal", mono=False, dashed=False
):
    x, y = xy
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.1 if dashed else 1.3,
            edgecolor=c["muted"] if dashed else c["box_edge"],
            facecolor="none" if dashed else c["box_fill"],
            linestyle="--" if dashed else "-",
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=c["muted"] if dashed else c["ink"],
        weight=weight,
        fontproperties=MONO if mono else None,
        linespacing=1.5,
    )


def arrow(ax, p0, p1, c, *, style="-|>", lw=1.6, connectionstyle="arc3,rad=0"):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle=style,
            mutation_scale=14,
            linewidth=lw,
            color=c["accent"],
            connectionstyle=connectionstyle,
            shrinkA=0,
            shrinkB=0,
        )
    )


# ---------------------------------------------------------------------------
# Diagram 1: format/index.md — "what hybrax.format derives from your description"
# ---------------------------------------------------------------------------
def make_format_diagram(theme):
    c = THEMES[theme]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.set_xlim(0, 7.2)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    # Two plain text-stack columns, same style, same row spacing, no arrows
    # between them: the four inputs together produce the four derived
    # objects, not a one-to-one pairing an arrow would misleadingly imply.
    left = [
        ("ReactorMediumComponent", "experimental concentrations of each species"),
        ("Volume, Inflow, Outflow", "feeds, boluses, sample draws"),
        ("ProcessVariable", "pH, DO, temperature, ..."),
        ("ReactionOde", "your rate expressions"),
    ]
    right = [
        ("ProcessOrdering", "canonical name / index layout"),
        ("ControlSplines", "controlled inputs, evaluable at any t"),
        ("RhsOde", "dc/dt = biology + transport"),
        ("PseudobatchTransform", "dilution-corrected concentrations"),
    ]
    left_x, right_x = 0.3, 3.92
    ry0 = 2.85
    for i, ((lname, ldesc), (rname, rdesc)) in enumerate(zip(left, right)):
        y = ry0 - i * 0.72
        ax.text(
            left_x,
            y,
            lname,
            fontsize=10.5,
            weight="bold",
            color=c["accent"],
            fontproperties=MONO,
            va="center",
        )
        ax.text(left_x, y - 0.30, ldesc, fontsize=9, color=c["muted"], va="center")
        ax.text(
            right_x,
            y,
            rname,
            fontsize=10.5,
            weight="bold",
            color=c["accent"],
            fontproperties=MONO,
            va="center",
        )
        ax.text(right_x, y - 0.30, rdesc, fontsize=9, color=c["muted"], va="center")

    # One dashed cell per column, both the same width (the wider column's
    # own content width), with the column's title sitting on top of its own
    # outline rather than floating above both.
    box_top, box_bottom = 3.15, 0.14
    cell_w = 2.87
    for x, title in ((left_x, "your input"), (right_x, "derived objects")):
        x0, x1 = x - 0.2, x + cell_w + 0.2
        ax.add_patch(
            FancyBboxPatch(
                (x0, box_bottom),
                x1 - x0,
                box_top - box_bottom,
                boxstyle="round,pad=0.02,rounding_size=0.1",
                linewidth=1.2,
                edgecolor=c["muted"],
                facecolor="none",
                linestyle="--",
            )
        )
        ax.text(
            x,
            box_top + 0.1,
            title,
            fontsize=11.5,
            weight="bold",
            color=c["ink"],
            va="bottom",
        )

    fig.tight_layout()
    _save(fig, "diagram_format_pipeline", theme)


# ---------------------------------------------------------------------------
# Diagram 2: start/concepts.md and train/index.md — "the shape of the whole
# thing". Shared shape, two detail levels: train/index.md additionally shows
# the real file each arrow and input actually is; concepts.md stays plain.
# ---------------------------------------------------------------------------
def make_shape_diagram(theme, annotate_files):
    c = THEMES[theme]
    if annotate_files:
        fig, ax = plt.subplots(figsize=(8.05, 5.4))
        ax.set_xlim(-0.45, 8.4)
    else:
        fig, ax = plt.subplots(figsize=(7.6, 5.4))
        ax.set_xlim(0, 8.4)
    # Bottom bound sits just under the lowest content (the "predictions,
    # rates, metrics" caption bottoms out at y≈4.14) — matplotlib's tight
    # bbox trims to the axes extent, not the drawn content, so unused ylim
    # range below the last artist shows up as literal blank canvas.
    ax.set_ylim(3.95, 8.95)
    ax.axis("off")

    # One width for every cell in the diagram, solid or dashed: the main
    # pipeline boxes, the left-side input-file boxes, and (annotate_files
    # only) the right-side config-file boxes.
    stage_w, stage_h = 2.2, 0.6
    gap = 0.45
    row_pitch = stage_h + gap
    ARROW_LEN = 0.55  # every simple connector arrow in this diagram is this long

    main_x = 2.75
    main_cx = main_x + stage_w / 2
    ys = [8.15 - i * row_pitch for i in range(4)]  # box bottoms, top to bottom

    # loo folds into train/loo: both just mean "produce a trained model", the
    # only difference is whether it's held out and scored per fold. The
    # ensemble-vs-single distinction lives in prose elsewhere, not here.
    main_labels = [
        "hybrax.format",
        "hybrax\nprepare",
        "hybrax\ntrain / loo",
        "hybrax\nforward",
    ]
    for y, label in zip(ys, main_labels):
        box(
            ax,
            (main_x, y),
            stage_w,
            stage_h,
            label,
            c,
            fontsize=9.5,
            weight="bold",
            mono=True,
        )
    for y0, y1 in pairwise(ys):
        arrow(ax, (main_cx, y0), (main_cx, y1 + stage_h), c, lw=1.8)
    if annotate_files:
        # What actually flows on each main-pipeline arrow, real names only:
        # prepared/ is the directory prepare writes that training reads
        # (prepare.md#what-it-writes); run/ is what forward actually consumes
        # ({"models": ["run"]}, forward.md) since params.eqx alone "is not a
        # model" (save_load_predict.md#gotchas) — the rest is rebuilt from the
        # rest of run/.
        for i, label in zip(range(3), ["data.json", "prepared/", "run/"]):
            mid_y = ys[i] - (ys[i] - ys[i + 1] - stage_h) / 2
            ax.text(
                main_cx + 0.15,
                mid_y,
                label,
                fontsize=7.8,
                color=c["muted"],
                fontproperties=MONO,
                va="center",
            )
    # Same vertical rhythm as every inter-stage arrow above (gap, not
    # ARROW_LEN): the last box's own bottom edge already sets that spacing.
    arrow(ax, (main_cx, ys[3]), (main_cx, ys[3] - gap), c, lw=1.8)
    if annotate_files:
        # forward/ is the directory forward writes its own output into
        # (forward.md#what-it-produces), same as run/ above.
        ax.text(
            main_cx + 0.15,
            ys[3] - gap / 2,
            "forward/",
            fontsize=7.8,
            color=c["muted"],
            fontproperties=MONO,
            va="center",
        )
    ax.text(
        main_cx,
        ys[3] - gap - 0.05,
        "predictions,\nrates, metrics",
        ha="center",
        va="top",
        fontsize=10,
        color=c["ink"],
    )

    # Right side, train/index.md only: each stage's own config file. A config
    # file is an input (--config), same as everything on the left, so the
    # arrow points into the stage box, not out of it.
    if annotate_files:
        config_x = main_x + stage_w + ARROW_LEN
        configs = [
            (ys[0], "import.py"),
            (ys[1], "prepare-config.json"),
            (ys[2], "train-config.json,\nloo-config.json"),
            (ys[3], "forward-config.json"),
        ]
        for y, label in configs:
            cy = y + stage_h / 2
            arrow(ax, (config_x, cy), (main_x + stage_w, cy), c, lw=1.4)
            box(
                ax,
                (config_x, y),
                stage_w,
                stage_h,
                label,
                c,
                fontsize=7.8,
                mono=True,
                dashed=True,
            )

    # What you supply, in plain language, feeding in from the left of each
    # main-pipeline stage. Every arrow here is exactly ARROW_LEN long.
    inputs = [
        (ys[0], ["Measured Data"]),
        (ys[1], ["Process Transformation", "Process Augmentation"]),
        (ys[2], ["Reaction Module, Loss Module", "Scales, Optimizer, Learning Rate"]),
        (ys[3], ["Old/New Controls"]),
    ]
    arrow_right = main_x - 0.05
    arrow_left = arrow_right - ARROW_LEN
    text_x = arrow_left - 0.15
    line_gap = 0.34

    def group_span(y, lines):
        cy = y + stage_h / 2
        half = (len(lines) - 1) / 2 * line_gap
        return cy + half, cy - half  # top, bottom

    for y, lines in inputs:
        cy = y + stage_h / 2
        n = len(lines)
        for i, line in enumerate(lines):
            ty = cy + (n - 1) / 2 * line_gap - i * line_gap
            ax.text(
                text_x,
                ty,
                line,
                ha="right",
                va="center",
                fontsize=8.5,
                color=c["muted"],
            )
        arrow(ax, (arrow_left, cy), (arrow_right, cy), c, lw=1.4)

    # A second layer, train/index.md only: the real file each input group
    # actually lives in. prepare's and train's hooks are both just custom.py,
    # so one dashed box spans both groups rather than repeating the label.
    if annotate_files:

        def file_box(y_top, y_bottom, width, label):
            pad_v, pad_h = 0.2, 0.18
            x0 = text_x - width - pad_h
            x1 = arrow_left + 0.05
            box_top = y_top + pad_v
            ax.add_patch(
                FancyBboxPatch(
                    (x0, y_bottom - pad_v),
                    x1 - x0,
                    box_top - (y_bottom - pad_v),
                    boxstyle="round,pad=0.02,rounding_size=0.08",
                    linewidth=1.1,
                    edgecolor=c["muted"],
                    facecolor="none",
                    linestyle="--",
                )
            )
            ax.text(
                x0 + 0.1,
                box_top + 0.06,
                label,
                fontsize=7.8,
                color=c["muted"],
                fontproperties=MONO,
                va="bottom",
            )

        md_top, md_bottom = group_span(ys[0], inputs[0][1])
        file_box(md_top, md_bottom, stage_w, "data.csv, data.xlsx")

        prep_top, _ = group_span(ys[1], inputs[1][1])
        _, train_bottom = group_span(ys[2], inputs[2][1])
        file_box(prep_top, train_bottom, stage_w, "custom.py")

        nc_top, nc_bottom = group_span(ys[3], inputs[3][1])
        file_box(nc_top, nc_bottom, stage_w, "data.json, new_data.json")

    fig.tight_layout()
    _save(
        fig,
        "diagram_train_pipeline" if annotate_files else "diagram_concepts_shape",
        theme,
    )


# ---------------------------------------------------------------------------
# Diagram 3: RAW vs SCL during a solve and a training step
# (tutorials/04_your_first_custom_py.md, train/scaling.md)
# ---------------------------------------------------------------------------
SPACE = {
    "light": {
        "scl": "#dbeafe",
        "scl_ink": "#1d4ed8",
        "raw": "#fdecc8",
        "raw_ink": "#b45309",
    },
    "dark": {
        "scl": "#1c3354",
        "scl_ink": "#93c5fd",
        "raw": "#3d2f17",
        "raw_ink": "#fbbf24",
    },
}


def _band(ax, x, y, w, h, s, kind):
    """Shaded background marking a region as RAW or SCL space."""
    fill, ink = (s["raw"], s["raw_ink"]) if kind == "RAW" else (s["scl"], s["scl_ink"])
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.12",
            linewidth=0,
            facecolor=fill,
            zorder=0,
        )
    )
    ax.text(
        x + 0.12,
        y + h - 0.1,
        kind,
        ha="left",
        va="top",
        fontsize=8.5,
        color=ink,
        weight="bold",
    )


def _arr(ax, p0, p1, color, *, rad=0.0, dashed=False):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.5,
            color=color,
            linestyle=(0, (4, 3)) if dashed else "-",
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
        )
    )


def _label(ax, x, y, text, color, *, size=8.8, ha="center", style="normal"):
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va="center",
        fontsize=size,
        color=color,
        style=style,
        linespacing=1.4,
    )


def make_scaling_diagram(theme, *, show_loss=True, show_training=True):
    """Where values are RAW and where SCL, in one derivative evaluation and one
    training step. ``show_loss``/``show_training`` drop the outer parts for pages
    that only discuss the solve."""
    c, s = THEMES[theme], SPACE[theme]
    top = 6.85 if show_training else 5.3
    bottom = -0.6 if show_loss else 0.35
    left = -0.85 if show_training else -0.3
    fig, ax = plt.subplots(figsize=((14.4 - left) * 0.92, (top - bottom) * 0.92))
    ax.set_xlim(left, 14.4)
    ax.set_ylim(bottom, top)
    ax.axis("off")
    accent, muted, ink = c["accent"], c["muted"], c["ink"]

    def cbox(cx, cy, w, h, text, **kw):
        box(ax, (cx - w / 2, cy - h / 2), w, h, text, c, **kw)

    # physical_rhs frame and its contents
    fx0, fx1, fy0, fy1 = 5.0, 14.2, 1.35, 5.1
    ax.add_patch(
        FancyBboxPatch(
            (fx0, fy0),
            fx1 - fx0,
            fy1 - fy0,
            boxstyle="round,pad=0,rounding_size=0.15",
            linewidth=1.4,
            edgecolor=c["box_edge"],
            facecolor="none",
        )
    )
    ax.text(
        fx0 + 0.15,
        fy1 - 0.22,
        "physical_rhs",
        ha="left",
        va="center",
        fontsize=10.5,
        color=ink,
        weight="bold",
    )
    _label(
        ax,
        fx0 + 1.75,
        fy1 - 0.22,
        "RAW in, RAW out",
        muted,
        size=8.3,
        ha="left",
        style="italic",
    )
    x0 = fx0 + 0.25  # left edge of the bands
    ry = 3.85  # row of state, network, rate
    _band(ax, x0, 3.25, 2.2, 1.3, s, "RAW")
    _band(ax, x0 + 2.35, 3.25, 4.0, 1.3, s, "SCL")
    _band(ax, x0 + 6.5, 3.25, 2.2, 1.3, s, "RAW")
    _band(ax, x0, 1.6, 8.7, 1.5, s, "RAW")
    cbox(x0 + 1.1, ry, 1.3, 0.6, r"state $c$", fontsize=10)
    _label(ax, x0 + 3.05, ry, r"$\tilde{c}$", ink, size=13)
    cbox(x0 + 4.35, ry, 1.3, 0.8, "neural\nnetwork", weight="bold")
    _label(ax, x0 + 5.7, ry, r"$\tilde{q}$", ink, size=13)
    cbox(x0 + 7.6, ry, 1.3, 0.6, r"rate $q$", fontsize=10)
    rx, ryo, rw, rh = x0 + 4.35, 2.22, 3.1, 0.75
    cbox(rx, ryo, rw, rh, "rhs_ode\ndc/dt = q·X + feeds − dilution", fontsize=9)
    _arr(ax, (x0 + 1.75, ry), (x0 + 2.55, ry), accent)
    _label(ax, x0 + 2.27, ry - 0.32, r"÷ $s_c$", ink, size=8.5)
    _arr(ax, (x0 + 3.5, ry), (x0 + 3.7, ry), accent)
    _arr(ax, (x0 + 5.0, ry), (x0 + 5.2, ry), accent)
    _arr(ax, (x0 + 6.2, ry), (x0 + 6.95, ry), accent)
    _label(ax, x0 + 6.42, ry - 0.32, r"× $s_q$", ink, size=8.5)
    _arr(ax, (x0 + 1.1, ry - 0.3), (rx - rw / 2, ryo + 0.15), accent, rad=0.2)
    _arr(ax, (x0 + 7.6, ry - 0.3), (rx + rw / 2, ryo + 0.15), accent, rad=-0.2)

    # diffrax, and the conversions on the way in and out of physical_rhs
    dx, dw, dy, dh = 0.0, 2.4, 2.65, 1.5
    _band(ax, dx - 0.15, dy - 0.15, dw + 0.3, dh + 0.5, s, "SCL")
    box(
        ax, (dx, dy), dw, dh, "diffrax\nintegrates\n" + r"$\tilde{y}$", c, weight="bold"
    )
    gap = (dx + dw + fx0) / 2
    _arr(ax, (dx + dw, ry), (x0 + 0.45, ry), accent)
    _label(ax, gap, ry + 0.28, r"× $s$", ink, size=9.5)
    _label(ax, gap, ry - 0.3, "SCL → RAW", muted, size=8.2)
    y_low, x_up, y_in = 0.85, 3.45, dy + 0.4
    ax.plot(
        [rx, rx, x_up, x_up], [ryo - rh / 2, y_low, y_low, y_in], color=accent, lw=1.5
    )
    _arr(ax, (x_up, y_in), (dx + dw, y_in), accent)
    _label(
        ax,
        rx + 0.12,
        (fy0 + y_low) / 2 - 0.02,
        r"$dy/dt$ (RAW)",
        muted,
        size=8.2,
        ha="left",
    )
    _label(ax, x_up + 0.15, 1.95, r"÷ $s$", ink, size=9.5, ha="left")
    _label(ax, x_up + 0.15, 1.6, "RAW → SCL", muted, size=8.2, ha="left")
    _label(
        ax,
        6.45,
        y_low - 0.3,
        "one derivative evaluation; diffrax runs this loop many times per solve",
        muted,
        size=7.8,
        style="italic",
        ha="left",
    )

    if show_loss:
        _band(ax, dx - 0.15, -0.45, dw + 0.3, 2.4, s, "SCL")
        box(ax, (dx, 0.95), dw, 0.6, "loss", c, weight="bold")
        box(ax, (dx, -0.3), dw, 0.6, "scaled measurements", c, fontsize=9.2)
        _arr(ax, (dx + dw / 2, 0.3), (dx + dw / 2, 0.95), accent)
        mx, mw = 3.75, 2.3
        _band(ax, mx - 0.15, -0.45, mw + 0.3, 1.0, s, "RAW")
        box(ax, (mx, -0.3), mw, 0.6, "measurements", c)
        _arr(ax, (mx, 0.0), (dx + dw, 0.0), accent)
        _label(ax, (mx + dx + dw) / 2, 0.25, r"÷ $s_c$", ink, size=9.5)
        _arr(ax, (dx + 0.75, dy - 0.15), (dx + 0.75, 1.55), accent)
        _label(
            ax,
            dx + 0.87,
            (dy + 1.95) / 2 - 0.08,
            r"$\tilde{y}$ at" + "\nmeas. times",
            muted,
            size=7.6,
            ha="left",
        )

    if show_training:
        ty, th = 5.95, 0.65
        net_x = x0 + 4.35
        gx, gw = -0.35, 2.3
        box(ax, (gx, ty), gw, th, "gradients", c, dashed=True)
        box(ax, (net_x - 4.4, ty), 2.4, th, "optimizer", c, dashed=True)
        box(ax, (net_x - 1.0, ty), 2.0, th, "weights θ", c, dashed=True)
        _arr(ax, (gx + gw, ty + th / 2), (net_x - 4.4, ty + th / 2), muted, dashed=True)
        _arr(
            ax,
            (net_x - 2.0, ty + th / 2),
            (net_x - 1.0, ty + th / 2),
            muted,
            dashed=True,
        )
        _arr(ax, (net_x, ty), (net_x, ry + 0.4), muted, dashed=True)
        xl = -0.7
        ax.plot(
            [dx, xl, xl], [1.25, 1.25, ty + th / 2], color=muted, lw=1.5, ls=(0, (4, 3))
        )
        _arr(ax, (xl, ty + th / 2), (gx, ty + th / 2), muted, dashed=True)
        _label(
            ax,
            net_x + 1.2,
            ty + th / 2,
            "outer loop: once per training step,\ngradients backprop through the solve",
            muted,
            size=7.8,
            style="italic",
            ha="left",
        )

    _save(fig, "diagram_scaling" if show_training else "diagram_scaling_solve", theme)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        make_format_diagram(theme)
        make_shape_diagram(theme, annotate_files=False)
        make_shape_diagram(theme, annotate_files=True)
        make_scaling_diagram(theme)
        make_scaling_diagram(theme, show_training=False)
