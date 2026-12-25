"""The common look of all pictures, and small device symbols for the graphs."""

from __future__ import annotations

import math
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

import common

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
GREY, INK, MUTED, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
HOMES = (BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac", "#008a17", VIOLET, "#ec4647")

type Point = tuple[float, float]


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 150,
            "font.size": 13,
            "text.color": INK,
            "axes.edgecolor": GREY,
            "axes.labelcolor": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.grid": False,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": MUTED,
            "ytick.labelcolor": INK,
            "legend.frameon": False,
        }
    )


def heading(figure: Figure, title: str, subtitle: str = "", x: float = 0.02) -> None:
    """A title that states the finding, and one quieter line that says what is shown."""
    inch = 1 / figure.get_figheight()
    figure.text(x, 1 - 0.18 * inch, title, fontsize=17, fontweight="bold", va="top")
    if subtitle:
        figure.text(x, 1 - 0.56 * inch, subtitle, fontsize=12.5, color=MUTED, va="top")


def save(figure: Figure, name: str) -> None:
    common.IMAGES.mkdir(exist_ok=True)
    path = common.IMAGES / f"{name}.png"
    figure.savefig(path)
    plt.close(figure)
    print(f"wrote {path.relative_to(common.ROOT)}")


def tint(color: str, strength: float) -> tuple[float, float, float]:
    """The colour mixed with white."""
    red, green, blue = (1 - strength * (1 - part) for part in to_rgb(color))
    return red, green, blue


def device(axes: Axes, at: Point, kind: str, color: str, size: float = 0.34) -> None:
    """A small symbol: phone, laptop, tablet, desktop or TV."""
    x, y = at
    s = size

    def box(width: float, height: float, dy: float = 0.0, corner: float = 0.12) -> None:
        shape = f"round,pad=0,rounding_size={corner * s}"
        corner_at = (x - width * s / 2, y - height * s / 2 + dy * s)
        for edge, order in (("white", 5), ("none", 6)):  # a white rim first, then the body
            patch = FancyBboxPatch(corner_at, width * s, height * s, shape, linewidth=2.4)
            patch.set(facecolor=color, edgecolor=edge, zorder=order)
            axes.add_patch(patch)

    def glass(width: float, height: float, dy: float = 0.0) -> None:
        corner_at = (x - width * s / 2, y - height * s / 2 + dy * s)
        patch = Rectangle(corner_at, width * s, height * s, facecolor="white", zorder=7)
        axes.add_patch(patch)

    if kind == "phone":
        box(0.60, 1.05)
        glass(0.40, 0.66, 0.04)
    elif kind == "tablet":
        box(0.82, 1.05)
        glass(0.60, 0.76, 0.03)
    elif kind == "laptop":
        box(1.24, 0.17, -0.40, 0.06)
        box(0.94, 0.70, 0.06)
        glass(0.72, 0.48, 0.06)
    elif kind == "desktop":
        box(0.52, 0.15, -0.50, 0.05)
        box(0.18, 0.30, -0.36, 0.02)
        box(1.02, 0.74, 0.13)
        glass(0.80, 0.52, 0.13)
    else:  # a TV
        box(0.62, 0.12, -0.44, 0.04)
        box(1.30, 0.80, 0.03)
        glass(1.10, 0.60, 0.03)


def address(axes: Axes, at: Point, color: str = MUTED, size: float = 0.20) -> None:
    corner_at = (at[0] - size / 2, at[1] - size / 2)
    axes.add_patch(
        Rectangle(
            corner_at, size, size, facecolor=color, edgecolor="white", linewidth=1.5, zorder=4
        )
    )


def area(axes: Axes, points: Sequence[Point], color: str, margin: float = 0.34) -> None:
    """A soft area around some points: a household that was found."""
    ring = np.linspace(0, 2 * math.pi, 40)
    cloud = np.concatenate(
        [
            np.array(point) + margin * np.column_stack([np.cos(ring), np.sin(ring)])
            for point in points
        ]
    )
    axes.add_patch(
        Polygon(
            _hull(cloud), facecolor=tint(color, 0.16), edgecolor=tint(color, 0.55), linewidth=1.4
        )
    )


def _hull(points: np.ndarray) -> np.ndarray:
    """The convex hull (Andrew's monotone chain)."""
    ordered = sorted(map(tuple, points))

    def half(sequence: Sequence[Point]) -> list[Point]:
        chain: list[Point] = []
        for px, py in sequence:
            while len(chain) > 1:
                (ax, ay), (bx, by) = chain[-2:]
                if (bx - ax) * (py - ay) - (by - ay) * (px - ax) > 0:
                    break
                chain.pop()
            chain.append((px, py))
        return chain[:-1]

    return np.array(half(ordered) + half(ordered[::-1]))


def line(axes: Axes, a: Point, b: Point, color: str, width: float, zorder: float = 2) -> None:
    axes.plot(
        [a[0], b[0]],
        [a[1], b[1]],
        color=color,
        linewidth=width,
        zorder=zorder,
        solid_capstyle="round",
    )
