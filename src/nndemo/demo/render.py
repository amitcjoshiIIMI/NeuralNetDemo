"""Draw each step with Matplotlib.

Layout of every screen: a title at the top, the drawing in the middle, and the step's short
phrases along the bottom. Text is at least 18 pt. Highlighted parts use a thick dashed outline
and a text label, never color alone, so they stay visible in grayscale or on a washed-out
projector.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.patches as mpatches
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from nndemo import config
from nndemo.core.activations import sigmoid
from nndemo.core.data import (CENTER, HUMIDITY_RANGE, INNER_RADIUS, OUTER_RADIUS,
                              TEMPERATURE_RANGE, ring_dataset, to_readings)
from nndemo.core.network import DenseLayer, Network
from nndemo.core.training import LearningSession
from nndemo.demo.steps import Step

C = config.COLORS
LABEL = config.LABEL_SIZE
HIGHLIGHT_STYLE = {"edgecolor": C["highlight"], "linewidth": 5, "linestyle": "--"}

# Geometry of network diagrams, in data units. Diagrams that print numbers inside the nodes
# use bigger nodes so 18 pt values fit.
DX, DY, R = 2.6, 1.05, 0.3
NODE_R = R
VALUE_DX, VALUE_DY, VALUE_R = 3.2, 1.3, 0.46


@dataclass
class RenderContext:
    """Everything a step needs besides its own data."""

    session: LearningSession
    position: str = ""  # e.g. "The parts · 3 of 8"
    recap: list[str] | None = None  # set when showing a segment recap instead of the step


def render_step(fig: Figure, step: Step, ctx: RenderContext) -> None:
    """Clear the figure and draw one step (or its segment recap)."""
    fig.clear()
    fig.set_facecolor(C["background"])
    if ctx.recap is not None:
        _title(fig, "Quick recap", ctx.position)
        ax = _main_axes(fig, bottom=0.08)
        _bullets(ax, ctx.recap + ["", f"Next: {step.title}"])
        return

    _title(fig, step.title, ctx.position)
    kind, p = step.scene.kind, step.scene.params
    if kind == "text":
        ax = _main_axes(fig, bottom=0.08)
        _bullets(ax, step.on_screen, big=p.get("big", False))
        return

    _phrases(fig, step.on_screen)
    if kind == "network":
        draw_network_scene(_main_axes(fig), p, ctx)
    elif kind == "neuron_math":
        draw_neuron_math(_main_axes(fig), p)
    elif kind == "sigmoid_curve":
        draw_sigmoid_curve(fig, p)
    elif kind == "straight_line":
        draw_straight_line(fig, p)
    elif kind == "dataset":
        ax = fig.add_axes([0.27, 0.3, 0.4, 0.55])
        draw_dataset(ax, show_circle=True, legend_right=True)
    elif kind == "learning":
        draw_learning(fig, p, ctx)
    elif kind == "comparison":
        draw_comparison(fig, p)
    else:
        raise ValueError(f"Unknown scene kind {kind!r}")


# --- Layout helpers --------------------------------------------------------------------------


def _title(fig: Figure, title: str, position: str) -> None:
    fig.text(0.03, 0.935, title, fontsize=config.TITLE_SIZE, fontweight="bold",
             color=C["text"], va="center")
    if position:
        fig.text(0.97, 0.935, position, fontsize=LABEL, color=C["neutral"], ha="right",
                 va="center")
    fig.add_artist(mpatches.Rectangle((0.03, 0.89), 0.94, 0.004, transform=fig.transFigure,
                                      color=C["faint"]))


def _main_axes(fig: Figure, bottom: float = 0.22) -> Axes:
    ax = fig.add_axes([0.03, bottom, 0.94, 0.86 - bottom])
    ax.set_axis_off()
    return ax


def _phrases(fig: Figure, phrases: list[str]) -> None:
    for i, phrase in enumerate(phrases[:3]):
        fig.text(0.05, 0.155 - i * 0.06, phrase, fontsize=config.PHRASE_SIZE, color=C["text"],
                 va="center")


def _bullets(ax: Axes, lines: list[str], big: bool = False) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    size = config.PHRASE_SIZE + (10 if big else 4)
    gap = 0.17 if big else 0.15
    top = 0.5 + gap * (len(lines) - 1) / 2
    for i, line in enumerate(lines):
        if not line:
            continue
        x, ha = (0.5, "center") if big else (0.03, "left")
        text = line if big else f"\u2022  {line}"
        ax.text(x, top - i * gap, text, fontsize=size, ha=ha, va="center", color=C["text"])


# --- Network diagrams -------------------------------------------------------------------------


def _positions(sizes: list[int], dx: float = DX, dy: float = DY) -> list[list[tuple[float, float]]]:
    """Centre of every node, column by column, vertically centred."""
    return [[(col * dx, ((n - 1) / 2 - j) * dy) for j in range(n)] for col, n in enumerate(sizes)]


def _column_labels(sizes: list[int]) -> list[str]:
    last = len(sizes) - 1
    if last == 1:
        return ["Input layer", "Neuron" if sizes[1] == 1 else "A layer"]
    labels = ["Input layer"]
    hidden = last - 1
    for h in range(hidden):
        labels.append("Hidden layer" if hidden == 1 else f"Hidden {h + 1}")
    labels.append("Output layer")
    return labels


def _node_color(col: int, n_cols: int) -> str:
    if col == 0:
        return C["input"]
    return C["output"] if col == n_cols - 1 and n_cols > 2 else C["hidden"]


def _is_deep(sizes: list[int]) -> bool:
    """Use the network's own rule for 'deep' (two or more hidden layers)."""
    layers = [DenseLayer(np.zeros((a, b)), np.zeros(b)) for a, b in zip(sizes[:-1], sizes[1:])]
    return Network(layers).is_deep


def _sigmoid_glyph(ax: Axes, x: float, y: float, alpha: float, lw: float = 2.0) -> None:
    t = np.linspace(-1, 1, 30)
    ax.plot(x + t * R * 0.6, y + (sigmoid(t * 5) - 0.5) * R * 1.1, color=C["text"],
            linewidth=lw, alpha=alpha, zorder=6, solid_capstyle="round")


def _box_around(ax: Axes, pts: list[tuple[float, float]], label: str, label_above=True,
                r: float = R) -> None:
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    pad = r + 0.22
    x0, x1, y0, y1 = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad
    ax.add_patch(mpatches.FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                         boxstyle="round,pad=0.02,rounding_size=0.2",
                                         fill=False, zorder=7, **HIGHLIGHT_STYLE))
    ax.text((x0 + x1) / 2, (y1 + 0.3) if label_above else (y0 - 0.3), label, fontsize=LABEL + 2,
            fontweight="bold", ha="center", va="bottom" if label_above else "top", zorder=8,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white",
                  "edgecolor": C["highlight"], "linewidth": 2})


def _callout(ax: Axes, x: float, y: float, text: str, tx: float, ty: float) -> None:
    ax.annotate(text, xy=(x, y), xytext=(tx, ty), fontsize=LABEL + 2, fontweight="bold",
                ha="center", va="center", zorder=9,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white",
                      "edgecolor": C["highlight"], "linewidth": 2},
                arrowprops={"arrowstyle": "-|>", "color": C["text"], "linewidth": 2.5,
                            "shrinkB": 4})


def draw_network(ax: Axes, sizes: list[int], highlight: str | None = None,
                 values: list[np.ndarray] | None = None,
                 weights: list[tuple[np.ndarray, np.ndarray]] | None = None,
                 new: str | None = None, depth_badge: bool = False,
                 labels: bool = True) -> None:
    """Draw a network: nodes in columns and every connection between neighbouring columns.

    Args:
        ax: Axes to draw on (turned off and set to equal aspect).
        sizes: Inputs first, then neurons per layer, e.g. ``[2, 4, 1]``.
        highlight: One of ``nndemo.demo.steps.PARTS``; everything else is faded.
        values: Optional numbers to print in each node, one array per column.
        weights: Optional ``(W, b)`` per layer; line thickness then shows weight size and
            negative weights are dashed.
        new: Outline a newly added piece: ``"layer1"``, ``"output"`` or ``"last_hidden"``.
        depth_badge: Show "SHALLOW" or "DEEP" above the network.
        labels: Write the layer names under the columns.
    """
    ax.set_axis_off()
    ax.set_aspect("equal")
    # Bigger nodes when numbers are printed inside them, so 18 pt values fit.
    R, dx, dy = (VALUE_R, VALUE_DX, VALUE_DY) if values is not None else (NODE_R, DX, DY)
    pos = _positions(sizes, dx, dy)
    n_cols = len(sizes)
    faded = 0.25 if highlight else 1.0

    def alpha_for(part: str) -> float:
        return 1.0 if highlight in (None, part) else faded

    # Connections.
    max_w = max(np.abs(W).max() for W, _ in weights) if weights else 1.0
    for col in range(n_cols - 1):
        for i, (x0, y0) in enumerate(pos[col]):
            for j, (x1, y1) in enumerate(pos[col + 1]):
                lw, ls = 1.8, "-"
                if weights is not None:
                    w = weights[col][0][i, j]
                    lw = 0.8 + 6.0 * abs(w) / max_w
                    ls = "-" if w >= 0 else (0, (3, 2))
                is_key = highlight == "weight" and col == 0 and i == 0 and j == 0
                ax.plot([x0 + R, x1 - R], [y0, y1], color=C["highlight"] if is_key else C["neutral"],
                        linewidth=7 if is_key else lw, linestyle=ls, zorder=1 if not is_key else 5,
                        alpha=1.0 if is_key else (faded if highlight else 0.85))
    if highlight == "weight":
        (x0, y0), (x1, y1) = pos[0][0], pos[1][0]
        _callout(ax, (x0 + x1) / 2, (y0 + y1) / 2, "weight", (x0 + x1) / 2 - 0.3,
                 max(y0, y1) + 1.3)

    # Nodes.
    for col, column in enumerate(pos):
        part = "input_layer" if col == 0 else ("output_layer" if col == n_cols - 1 and n_cols > 2
                                               else "hidden_layer")
        for j, (x, y) in enumerate(column):
            a = alpha_for(part)
            if highlight in ("neuron", "activation", "bias") and col == 1 and j == 0:
                a = 1.0
            elif highlight in ("neuron", "activation", "bias"):
                a = faded
            color = _node_color(col, n_cols)
            if col == 0:
                patch = mpatches.FancyBboxPatch((x - R, y - R), 2 * R, 2 * R,
                                                boxstyle="round,pad=0,rounding_size=0.08")
            else:
                patch = mpatches.Circle((x, y), R)
            patch.set(facecolor=color, edgecolor=C["text"], linewidth=2.5, alpha=a, zorder=3)
            ax.add_patch(patch)
            if values is not None:
                ax.text(x, y, f"{values[col][j]:.2f}", fontsize=LABEL, ha="center", va="center",
                        color="white", fontweight="bold", zorder=6)
            elif highlight == "activation" and col > 0:
                _sigmoid_glyph(ax, x, y, alpha=1.0 if (col == 1 and j == 0) else faded,
                               lw=3.0 if (col == 1 and j == 0) else 2.0)
            if highlight == "bias" and col == 1 and j == 0:
                ax.text(x - R - 0.35, y + R + 0.35, "+ b", fontsize=LABEL + 2, ha="center",
                        va="center", zorder=6, fontweight="bold",
                        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white",
                              "edgecolor": C["text"], "linewidth": 2})

    # Highlights.
    labels_text = _column_labels(sizes)
    if highlight == "input_layer":
        _box_around(ax, pos[0], "Input layer", r=R)
    elif highlight == "hidden_layer":
        _box_around(ax, [p for c in pos[1:-1] for p in c], "Hidden layer", r=R)
    elif highlight == "output_layer":
        _box_around(ax, pos[-1], "Output layer", r=R)
    elif highlight in ("neuron", "activation", "bias"):
        x, y = pos[1][0]
        ax.add_patch(mpatches.Circle((x, y), R + 0.14, fill=False, zorder=7, **HIGHLIGHT_STYLE))
        text = {"neuron": "a neuron", "activation": "activation: a dimmer switch",
                "bias": "bias: its own nudge"}[highlight]
        _callout(ax, x + R * 0.7, y + R * 0.7, text, x + 1.2, y + 1.5)

    if new == "layer1":
        _box_around(ax, pos[1], "new", r=R)
    elif new == "output":
        _box_around(ax, pos[-1], "new", r=R)
    elif new == "last_hidden":
        _box_around(ax, pos[-2], "new", r=R)

    if labels:
        bottom = min(y for c in pos for _, y in c) - R - 0.55
        for col, column in enumerate(pos):
            ax.text(column[0][0], bottom, labels_text[col], fontsize=LABEL, ha="center",
                    va="top", color=C["text"])

    top = max(y for c in pos for _, y in c) + R
    if depth_badge:
        deep = _is_deep(sizes)
        hidden = len(sizes) - 2
        text = f"{'DEEP' if deep else 'SHALLOW'}  \u00b7  {hidden} hidden layer{'s' if hidden != 1 else ''}"
        ax.text((len(sizes) - 1) * dx / 2, top + (1.75 if new else 0.9), text, fontsize=LABEL + 6, fontweight="bold",
                ha="center", va="center", color="white" if deep else C["text"], zorder=9,
                bbox={"boxstyle": "round,pad=0.4", "facecolor": C["text"] if deep else "white",
                      "edgecolor": C["text"], "linewidth": 3})

    width = (n_cols - 1) * dx
    ax.set_xlim(-1.4, width + 1.4 + (1.6 if highlight in ("neuron", "activation", "bias") else 0))
    if depth_badge:
        head = 2.3 if new else 1.4
    elif highlight in ("neuron", "activation", "bias", "weight"):
        head = 2.0
    elif highlight or new:
        head = 1.0
    else:
        head = 0.3
    ax.set_ylim(min(y for c in pos for _, y in c) - R - 1.0, top + head)


def draw_network_scene(ax: Axes, p: dict, ctx: RenderContext) -> None:
    sizes = p["sizes"]
    values = None
    if "trace_round" in p:
        snap = ctx.session.snapshots[p["trace_round"]]
        X, _ = ring_dataset()
        trace = snap.network().forward_trace(X[p["point"]: p["point"] + 1])
        values = [t[0] for t in trace]
    draw_network(ax, sizes, highlight=p.get("highlight"), values=values, new=p.get("new"),
                 depth_badge=p.get("depth_badge", False))
    if values is not None:
        out = values[-1][0]
        x_out, _ = _positions(sizes, VALUE_DX, VALUE_DY)[-1][0]
        verdict = "comfortable" if out > 0.5 else "uncomfortable"
        temp, hum = to_readings(X[p["point"]: p["point"] + 1])[0]
        ax.text((len(sizes) - 1) * VALUE_DX / 2, max(y for c in _positions(sizes, VALUE_DX,
                VALUE_DY) for _, y in c) + VALUE_R + 0.5,
                f"Room reading: {temp:.0f} \u00b0C, {hum:.0f}% humidity  \u2192  rescaled to "
                f"{values[0][0]:.2f} and {values[0][1]:.2f}", fontsize=LABEL + 2, ha="center",
                va="bottom", color=C["text"])
        ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] + 1.0)
        ax.text(x_out + VALUE_R + 0.4, 0, f"\u2192 {out:.2f}\n({verdict}?)", fontsize=LABEL + 2,
                ha="left", va="center", color=C["text"])
        ax.set_xlim(ax.get_xlim()[0], ax.get_xlim()[1] + 1.2)


# --- One neuron, step by step -----------------------------------------------------------------


def draw_neuron_math(ax: Axes, p: dict) -> None:
    """One neuron with two inputs, and the arithmetic so far (stages 0 to 3)."""
    x, w, b, stage = p["x"], p["w"], p["b"], p["stage"]
    products = [x[0] * w[0], x[1] * w[1]]
    total = sum(products)
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, 16)
    ax.set_ylim(-3.2, 3.2)
    f = _num

    nx, ny, nr = 5.0, 0.0, 1.0
    for i, (yy, xi, wi) in enumerate([(1.6, x[0], w[0]), (-1.6, x[1], w[1])]):
        ax.add_patch(mpatches.FancyBboxPatch((0, yy - 0.5), 2.0, 1.0,
                                             boxstyle="round,pad=0,rounding_size=0.1",
                                             facecolor=C["input"], edgecolor=C["text"],
                                             linewidth=2.5))
        ax.text(1.0, yy, f"input {f(xi, 1)}", fontsize=LABEL, ha="center", va="center",
                color="white", fontweight="bold")
        ax.annotate("", xy=(nx - nr * 0.95, ny + (0.35 if i == 0 else -0.35)), xytext=(2.0, yy),
                    arrowprops={"arrowstyle": "-|>", "linewidth": 2.5, "color": C["text"],
                                "linestyle": "-" if wi >= 0 else "--"})
        hl = stage == 1
        ax.text(3.3, yy * 0.62 + (0.45 if i == 0 else -0.45), f"weight {f(wi, 1)}",
                fontsize=LABEL, ha="center", va="center", fontweight="bold" if hl else "normal",
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white",
                      "edgecolor": C["highlight"] if hl else C["faint"], "linewidth": 3 if hl else 1})
    ax.add_patch(mpatches.Circle((nx, ny), nr, facecolor=C["hidden"], edgecolor=C["text"],
                                 linewidth=3))
    inside = {0: "neuron", 1: "neuron", 2: f(total), 3: f(total + b)}[stage]
    ax.text(nx, ny, inside, fontsize=LABEL + 4, ha="center", va="center", color="white",
            fontweight="bold")
    # Bias.
    hl = stage == 3
    ax.text(nx, ny + nr + 0.8, f"bias {f(b, 1)}", fontsize=LABEL, ha="center", va="center",
            fontweight="bold" if hl else "normal",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white",
                  "edgecolor": C["highlight"] if hl else C["faint"], "linewidth": 3 if hl else 1})
    ax.annotate("", xy=(nx, ny + nr), xytext=(nx, ny + nr + 0.5),
                arrowprops={"arrowstyle": "-|>", "linewidth": 2.5, "color": C["text"]})
    # Output arrow.
    ax.annotate("", xy=(nx + nr + 1.4, ny), xytext=(nx + nr, ny),
                arrowprops={"arrowstyle": "-|>", "linewidth": 2.5, "color": C["text"]})
    ax.text(nx + nr + 1.6, ny, "?", fontsize=LABEL + 8, ha="left", va="center")

    # Working, line by line.
    lines = []
    if stage >= 1:
        lines.append((1, f"{f(x[0], 1)} \u00d7 {f(w[0], 1)} = {f(products[0])}"))
        lines.append((1, f"{f(x[1], 1)} \u00d7 {f(w[1], 1)} = {f(products[1])}"))
    if stage >= 2:
        second = f(products[1])
        if products[1] < 0:
            second = f"({second})"
        lines.append((2, f"{f(products[0])} + {second} = {f(total)}"))
    if stage >= 3:
        lines.append((3, f"{f(total)} + {f(b, 1)} = {f(total + b)}"))
    headings = {1: "multiply", 2: "add", 3: "add the bias"}
    for k, (s, text) in enumerate(lines):
        current = s == stage
        yy = 2.2 - k * 1.15
        ax.text(9.6, yy, text, fontsize=LABEL + 6, ha="left", va="center",
                fontweight="bold" if current else "normal",
                color=C["text"] if current else C["neutral"])
        if k == 0 or lines[k - 1][0] != s:
            ax.text(9.3, yy, headings[s], fontsize=LABEL, ha="right", va="center",
                    color=C["neutral"], style="italic")
    if stage == 0:
        ax.text(9.6, 0, "inputs \u00d7 weights, add them up,\nadd the bias, then the dimmer switch",
                fontsize=LABEL + 2, ha="left", va="center", color=C["neutral"])


def _num(v: float, places: int = 2) -> str:
    return f"{v:.{places}f}".replace("-", "\u2212")


def _sigmoid_axes(ax: Axes, z: float, out: float) -> None:
    zs = np.linspace(-6, 6, 300)
    ax.plot(zs, sigmoid(zs), color=C["hidden"], linewidth=5)
    ax.plot([z, z], [0, out], color=C["text"], linestyle="--", linewidth=2.5)
    ax.plot([-6, z], [out, out], color=C["text"], linestyle="--", linewidth=2.5)
    ax.plot([z], [out], marker="o", markersize=16, markerfacecolor=C["highlight"],
            markeredgecolor=C["text"], markeredgewidth=2.5, zorder=5)
    ax.annotate(f"{_num(z)} goes in \u2192 {_num(out)} comes out", xy=(z, out),
                xytext=(z + 0.6, out - 0.32), fontsize=LABEL + 2, fontweight="bold",
                arrowprops={"arrowstyle": "-|>", "linewidth": 2})
    ax.set_xlim(-6, 6)
    ax.set_ylim(-0.02, 1.05)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xticks([-6, -4, -2, 0, 2, 4, 6])
    ax.tick_params(labelsize=LABEL)
    ax.set_xlabel("total going in", fontsize=LABEL)
    ax.set_ylabel("output", fontsize=LABEL)
    ax.grid(alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def draw_sigmoid_curve(fig: Figure, p: dict) -> None:
    """The sigmoid curve with the worked value marked, plus a small lookup table."""
    z, out = p["z"], p["output"]
    ax = fig.add_axes([0.08, 0.3, 0.55, 0.55])
    _sigmoid_axes(ax, z, out)
    tab = fig.add_axes([0.7, 0.24, 0.27, 0.62])
    tab.set_axis_off()
    tab.set_xlim(0, 1)
    tab.set_ylim(0, 1)
    tab.text(0.5, 0.97, "Lookup table", fontsize=LABEL + 2, fontweight="bold", ha="center",
             va="top")
    rows = sorted({-4.0, -2.0, -1.0, 0.0, round(z, 2), 1.0, 2.0, 4.0})
    for k, v in enumerate(rows):
        yy = 0.84 - k * 0.1
        bold = np.isclose(v, z)
        weight = "bold" if bold else "normal"
        tab.text(0.3, yy, _num(v), fontsize=LABEL, ha="right", va="center", fontweight=weight)
        tab.text(0.5, yy, "\u2192", fontsize=LABEL, ha="center", va="center")
        tab.text(0.7, yy, _num(float(sigmoid(np.array(v)))), fontsize=LABEL, ha="left",
                 va="center", fontweight=weight)
        if bold:
            tab.add_patch(mpatches.FancyBboxPatch((0.08, yy - 0.04), 0.84, 0.08,
                                                  boxstyle="round,pad=0.005", fill=False,
                                                  **HIGHLIGHT_STYLE))


def draw_straight_line(fig: Figure, p: dict) -> None:
    """With vs without the dimmer switch, and why straight lines are not enough."""
    z, out = p["z"], p["output"]
    left = fig.add_axes([0.03, 0.24, 0.4, 0.62])
    left.set_axis_off()
    left.set_xlim(0, 1)
    left.set_ylim(0, 1)
    left.text(0.05, 0.78, "Without the dimmer switch", fontsize=LABEL + 2, color=C["neutral"])
    left.text(0.05, 0.64, _num(z), fontsize=LABEL + 22, fontweight="bold", color=C["neutral"])
    left.text(0.05, 0.4, "With the dimmer switch", fontsize=LABEL + 2)
    left.text(0.05, 0.26, _num(out), fontsize=LABEL + 22, fontweight="bold")
    # First time the dots appear: say what they are before using them (spec CR-001).
    ax = fig.add_axes([0.52, 0.27, 0.34, 0.47])
    draw_dataset(ax, show_circle=True)
    ax.plot([0, 1], [0.08, 0.92], color=C["text"], linewidth=4, linestyle="--")
    ax.text(0.5, 1.14, "Preview of a later task: which room readings are comfortable?",
            fontsize=LABEL, fontweight="bold", ha="center", va="bottom", transform=ax.transAxes)
    ax.text(0.5, 1.03, "Any straight line (dashed) gets some dots wrong", fontsize=LABEL,
            ha="center", va="bottom", transform=ax.transAxes)


# --- The dataset and learning -----------------------------------------------------------------


def draw_dataset(ax: Axes, show_circle: bool = True, predictions: np.ndarray | None = None,
                 legend_right: bool = False) -> None:
    """The 16 room readings: circles are comfortable, crosses are uncomfortable; rings mark
    wrong answers. Axes are in real units (CR-002)."""
    X, y = ring_dataset()
    inside = y[:, 0] == 1
    ax.scatter(X[inside, 0], X[inside, 1], s=320, marker="o", c=C["inside"],
               edgecolors=C["text"], linewidths=2, zorder=4, label="comfortable")
    ax.scatter(X[~inside, 0], X[~inside, 1], s=360, marker="X", c=C["outside"],
               edgecolors=C["text"], linewidths=1.5, zorder=4, label="uncomfortable")
    if predictions is not None:
        wrong = (predictions[:, 0] > 0.5) != inside
        if wrong.any():
            ax.scatter(X[wrong, 0], X[wrong, 1], s=1100, marker="o", facecolors="none",
                       edgecolors=C["text"], linewidths=3, zorder=5, label="wrong")
    if show_circle:
        radius = (INNER_RADIUS + OUTER_RADIUS) / 2
        ax.add_patch(mpatches.Circle((CENTER, CENTER), radius, fill=False, linestyle="--",
                                     linewidth=2.5, edgecolor=C["neutral"]))
        ax.text(CENTER, CENTER + radius + 0.02, "comfort zone", fontsize=LABEL, ha="center",
                va="bottom", color=C["neutral"], style="italic")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ticks = [0, 0.5, 1]
    (t0, t1), (h0, h1) = TEMPERATURE_RANGE, HUMIDITY_RANGE
    ax.set_xticks(ticks, [f"{t0 + (t1 - t0) * t:.0f}" for t in ticks])
    ax.set_yticks(ticks, [f"{h0 + (h1 - h0) * t:.0f}" for t in ticks])
    ax.tick_params(labelsize=LABEL)
    ax.set_xlabel("temperature (\u00b0C)", fontsize=LABEL, labelpad=2)
    ax.set_ylabel("humidity (%)", fontsize=LABEL, labelpad=2)
    # Groups are named in full, not by colour or marker alone (spec FR-006a).
    if legend_right:
        ax.legend(loc="center left", bbox_to_anchor=(1.04, 0.5), ncol=1, fontsize=LABEL,
                  frameon=False, markerscale=0.7, handletextpad=0.3, labelspacing=1.2)
    else:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=LABEL,
                  frameon=False, markerscale=0.7, columnspacing=1.2, handletextpad=0.3)


def draw_learning(fig: Figure, p: dict, ctx: RenderContext) -> None:
    """Network with weight thickness on the left; dots and the network's current regions right."""
    snap = ctx.session.snapshots[p["round"]]
    net = snap.network()
    left = fig.add_axes([0.02, 0.24, 0.46, 0.62])
    draw_network(left, list(ctx.session.config.layer_sizes), weights=snap.weights)

    ax = fig.add_axes([0.5, 0.29, 0.31, 0.53])
    g = np.linspace(0, 1, 160)
    gx, gy = np.meshgrid(g, g)
    grid = net.forward(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    ax.contourf(gx, gy, grid, levels=[0, 0.5, 1], colors=["#FBE3D2", "#D3E6F5"],
                hatches=["", ".."], zorder=0)
    ax.contour(gx, gy, grid, levels=[0.5], colors=[C["text"]], linewidths=3, zorder=1)
    X, _ = ring_dataset()
    draw_dataset(ax, show_circle=False, predictions=net.forward(X))
    correct = round(snap.accuracy * len(X))
    ax.text(0.5, 1.04, f"Round {snap.round} of {ctx.session.config.rounds}   \u00b7   "
            f"{correct} of {len(X)} correct", fontsize=LABEL + 4, fontweight="bold",
            ha="center", va="bottom", transform=ax.transAxes)
    fig.text(0.835, 0.66, "dotted =\nnetwork says\n'comfortable'", fontsize=LABEL, va="center")
    fig.text(0.835, 0.44, "plain =\nnetwork says\n'uncomfortable'", fontsize=LABEL, va="center")


def draw_comparison(fig: Figure, p: dict) -> None:
    """A shallow and a deep network side by side, with the edges-shapes-objects idea."""
    left = fig.add_axes([0.02, 0.24, 0.36, 0.62])
    draw_network(left, p["left"], depth_badge=True)
    right = fig.add_axes([0.4, 0.24, 0.58, 0.62])
    draw_network(right, p["right"], depth_badge=True)
    pos = _positions(p["right"])
    bottom = min(y for c in pos for _, y in c) - R - 1.05
    for col, word in zip(range(1, 4), ["edges", "shapes", "parts"]):
        right.text(pos[col][0][0], bottom, f"\u2192 {word}", fontsize=LABEL, ha="center",
                   va="top", style="italic", color=C["neutral"])
    right.text(pos[-1][0][0], bottom, "\u2192 face", fontsize=LABEL, ha="center", va="top",
               style="italic", color=C["neutral"])
    right.set_ylim(bottom - 0.6, right.get_ylim()[1])
    left.set_ylim(bottom - 0.6, left.get_ylim()[1])
