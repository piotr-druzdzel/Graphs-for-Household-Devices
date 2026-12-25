"""The charts of the README, drawn from the files in results/."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter, NullFormatter, NullLocator

import common
import draw
from draw import AQUA, BLUE, GREY, INK, MUTED, ORANGE
from samehome.linking import DEFAULTS

FULL = "full method"
LADDER = {
    "same address, any time": "Same address at any time",
    "same address, same day": "Same address on the same day",
    "quiet addresses only": "+ only addresses without a crowd",
    "met on several days": "+ met on several days",
    "met on enough of their days": "+ compared with their days online",
    "best groups, not links": "+ look for groups, not for single links",
    FULL: "+ leave out offices",
}
RIVALS = {
    "favourite address": "Same favourite address, no graph",
    "published recipe, tuned": "Published recipe (KDD 2017), tuned",
}
BEHIND = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}  # hides grid lines behind text


def steps() -> None:
    """What each step of the method brings, next to two rivals and to the best possible result."""
    results = common.load("methods")
    rows = [
        *((label, results["methods"][name], BLUE) for name, label in LADDER.items()),
        *((label, results["methods"][name], GREY) for name, label in RIVALS.items()),
        ("Full method, if ports were logged", results["signals"]["port blocks"], AQUA),
    ]
    ceiling = results["ceilings"]["this log"]["f1"]["mean"]
    start = results["methods"]["same address, same day"]["f1"]["mean"]
    end = results["methods"][FULL]["f1"]["mean"]
    figure, axes = plt.subplots(figsize=(11, 6.3))
    figure.subplots_adjust(left=0.375, right=0.955, top=0.80, bottom=0.10)
    places = [0, 1, 2, 3, 4, 5, 6, 7.6, 8.6, 10.2]
    for place, (label, row, color) in zip(places, rows, strict=True):
        _bar(axes, place, row["f1"]["mean"], color)
        _whisker(axes, place, row["f1"])
        axes.text(
            row["f1"]["mean"] + row["f1"]["plus_minus"] + 0.012,
            place,
            f"{row['f1']['mean']:.3f}",
            va="center",
            fontsize=12.5,
            fontweight="bold" if label.startswith(("+ leave", "Full")) else "normal",
            bbox=BEHIND,
        )
    axes.axvline(ceiling, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    axes.text(
        ceiling - 0.015,
        0.5,
        f"if all home addresses\nwere known: {ceiling:.3f}",
        ha="right",
        va="center",
        fontsize=12.5,
        color=MUTED,
        linespacing=1.3,
        bbox=BEHIND,
    )
    axes.set_yticks(places, [label for label, _, _ in rows])
    axes.set_ylim(10.9, -0.7)
    _shares(axes, "F1 over pairs of cookies")
    draw.heading(
        figure,
        f"From {start:.3f} to {end:.3f}: most of what addresses can tell is found",
        "Mean of ten towns that were not used for tuning, with 95% intervals. "
        "Blue: each step is added to the one above.",
    )
    draw.save(figure, "steps")


def _bar(axes: Axes, place: float, value: float, color: str) -> None:
    axes.barh(place, value, height=0.62, color=color, zorder=3)


def _whisker(axes: Axes, place: float, row: dict[str, float]) -> None:
    low, high = row["mean"] - row["plus_minus"], row["mean"] + row["plus_minus"]
    axes.plot([low, high], [place, place], color=INK, linewidth=1.4, zorder=4)


def _shares(axes: Axes, label: str) -> None:
    axes.set_xlim(0, 1)
    axes.set_xticks(np.arange(0, 1.01, 0.2))
    axes.xaxis.grid(True)
    axes.tick_params(length=0)
    axes.spines[["left", "bottom"]].set_visible(False)
    axes.set_xlabel(label)


def days() -> None:
    """F1 for logs of 1 to 56 days."""
    results = common.load("conditions")
    kept = results["days_if_cookies_were_kept"]
    results = results["days"]
    lengths = [int(day) for day in results]
    lines = {
        FULL: ("Full method", BLUE),
        "published recipe, tuned": ("Published recipe, tuned", ORANGE),
        "favourite address": ("Favourite address", AQUA),
        "same address, same day": ("Same address, same day", GREY),
    }
    figure, axes = plt.subplots(figsize=(11, 5.6))
    figure.subplots_adjust(left=0.07, right=0.745, top=0.80, bottom=0.12)
    ends: dict[str, float] = {}
    for name, (label, color) in lines.items():
        mean = np.array([results[str(day)][name]["f1"]["mean"] for day in lengths])
        spread = np.array([results[str(day)][name]["f1"]["plus_minus"] for day in lengths])
        axes.fill_between(
            lengths, mean - spread, mean + spread, color=color, alpha=0.12, linewidth=0
        )
        axes.plot(lengths, mean, color=color, linewidth=2.2, marker="o", markersize=6, zorder=3)
        ends[label] = float(mean[-1])
    dream = [kept[str(day)][FULL]["f1"]["mean"] for day in lengths]
    axes.plot(lengths, dream, color=BLUE, linewidth=1.6, linestyle=(0, (4, 3)), zorder=2)
    ends["if nobody deleted cookies"] = dream[-1]
    for label, height in _apart(ends, 0.055).items():
        axes.annotate(
            label, (lengths[-1], height), xytext=(12, 0), textcoords="offset points", va="center"
        )
    axes.set_xscale("log")
    axes.xaxis.set_minor_locator(NullLocator())
    axes.set_xticks(lengths, [str(day) for day in lengths])
    axes.set_xlim(right=lengths[-1] * 1.03)
    axes.set_ylim(0, 1)
    axes.yaxis.grid(True)
    axes.spines["left"].set_visible(False)
    axes.tick_params(length=0)
    axes.set_xlabel("days of log (logarithmic scale)")
    best = max(lengths, key=lambda day: results[str(day)][FULL]["f1"]["mean"])
    week = results["7"][FULL]["f1"]["mean"]
    axes.annotate(
        f"{week:.2f} after one week",
        (7, week),
        xytext=(-4, -12),
        textcoords="offset points",
        ha="left",
        va="top",
        fontweight="bold",
    )
    if not 7 <= best <= 21:
        raise ValueError(f"the title of this chart no longer holds: best after {best} days")
    draw.heading(
        figure,
        "One week of log is enough. With more of it, the simple rules get worse",
        "F1 over pairs of cookies when the log is cut after some days. Mean of ten towns, with 95% "
        "intervals.",
    )
    draw.save(figure, "days")


def _apart(heights: dict[str, float], gap: float) -> dict[str, float]:
    """Move labels that would overlap apart, by the same distance up and down."""
    placed = sorted(heights.items(), key=lambda item: item[1])
    for index in range(len(placed) - 1):
        (low_name, low), (high_name, high) = placed[index : index + 2]
        push = max(gap - (high - low), 0) / 2
        placed[index : index + 2] = [(low_name, low - push), (high_name, high + push)]
    return dict(placed)


def disturbances() -> None:
    """How much better the result would be if one thing did not exist."""
    results = common.load("conditions")["without"]
    total = results["all of these"]
    rows = sorted(
        ((name, row) for name, row in results.items() if name != "all of these"),
        key=lambda item: -item[1]["mean"],
    )
    figure, axes = plt.subplots(figsize=(11, 5.6))
    figure.subplots_adjust(left=0.36, right=0.95, top=0.80, bottom=0.12)
    for place, (_, row) in enumerate(rows):
        _bar(axes, place, 100 * row["mean"], ORANGE)
        scaled = {key: 100 * value for key, value in row.items()}
        _whisker(axes, place, scaled)
        axes.text(
            max(scaled["mean"] + scaled["plus_minus"], 0) + 0.15,
            place,
            f"{scaled['mean']:+.1f}",
            va="center",
            fontsize=12.5,
            bbox=BEHIND,
        )
    axes.set_yticks(range(len(rows)), [name[0].upper() + name[1:] for name, _ in rows])
    axes.set_ylim(len(rows) - 0.4, -0.6)
    axes.set_xlim(0, 10)
    axes.xaxis.grid(True)
    axes.tick_params(length=0)
    axes.spines[["left", "bottom"]].set_visible(False)
    axes.set_xlabel("points of F1 gained if this did not exist")
    draw.heading(
        figure,
        "Homes that share an address cost most, then deleted cookies and VPNs",
        f"One disturbance at a time is removed from the same ten towns. Without all of them, "
        f"F1 rises by {100 * total['mean']:.0f} points.",
    )
    draw.save(figure, "disturbances")


def random_towns() -> None:
    """The full method against its rivals in towns with random assumptions."""
    towns = common.load("conditions")["random_towns"]
    names = {
        "favourite address": ("Favourite address", AQUA),
        "published recipe, tuned": ("Published recipe, tuned", ORANGE),
        FULL: ("Full method", BLUE),
    }
    order = sorted(range(len(towns)), key=lambda index: towns[index][FULL])
    figure, axes = plt.subplots(figsize=(11, 5.2))
    figure.subplots_adjust(left=0.07, right=0.98, top=0.76, bottom=0.12)
    for rank, index in enumerate(order):
        values = [towns[index][name] for name in names]
        axes.plot([rank, rank], [min(values), max(values)], color=draw.GRID, linewidth=2, zorder=1)
    for name, (label, color) in names.items():
        axes.scatter(
            range(len(order)),
            [towns[index][name] for index in order],
            s=52,
            color=color,
            edgecolor="white",
            linewidth=1.2,
            label=label,
            zorder=3,
        )
    axes.set_ylim(0, 1)
    axes.set_xlim(-1, len(order))
    axes.yaxis.grid(True)
    axes.set_xticks([])
    axes.spines[["left", "bottom"]].set_visible(False)
    axes.tick_params(length=0)
    axes.set_xlabel(
        f"{len(order)} towns with random assumptions, sorted by the result of the method"
    )
    axes.legend(loc="upper left", ncols=3, bbox_to_anchor=(-0.01, 1.13), handletextpad=0.2)
    wins = sum(town[FULL] == max(town.values()) for town in towns)
    draw.heading(
        figure,
        f"The level depends on the town, the ranking does not: {wins} wins in {len(towns)} towns",
        "F1 over pairs of cookies. All assumptions are drawn at random from wide ranges, "
        "the settings stay as they are.",
    )
    draw.save(figure, "random-towns")


def scale() -> None:
    """Time, memory and the number of pairs for growing logs."""
    runs: Sequence[dict[str, Any]] = common.load("scale")["runs"]
    events = [run["events"] for run in runs]
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 5.4))
    figure.subplots_adjust(left=0.07, right=0.97, top=0.74, bottom=0.13, wspace=0.24)
    for axes, title in ((left, "Meetings to count"), (right, "Seconds from file to households")):
        axes.set_xscale("log")
        axes.set_yscale("log")
        axes.xaxis.set_major_formatter(FuncFormatter(_short))
        axes.yaxis.set_major_formatter(FuncFormatter(_short))
        axes.xaxis.set_minor_formatter(NullFormatter())
        axes.yaxis.set_minor_formatter(NullFormatter())
        axes.grid(True, which="major")
        axes.tick_params(length=0, which="both")
        axes.set_xlabel("page views in the log")
        axes.set_title(title, loc="left", fontsize=13.5, fontweight="bold", pad=12)
    for name, color, label in (
        ("meetings_without_limit", ORANGE, "at every address"),
        ("meetings_with_limit", BLUE, f"with at most {DEFAULTS.crowd} cookies a day"),
    ):
        values = [run[name] for run in runs]
        left.plot(events, values, color=color, linewidth=2.2, marker="o", markersize=7, label=label)
        left.annotate(
            _short(values[-1], 0),
            (events[-1], values[-1]),
            xytext=(6, 11),
            textcoords="offset points",
            ha="right",
            va="bottom",
        )
    seconds = [run["seconds"] for run in runs]
    right.plot(events, seconds, color=BLUE, linewidth=2.2, marker="o", markersize=7)
    for run in runs:
        last = run is runs[-1]
        right.annotate(
            f"{run['seconds']:.2g} s, {_gigabytes(run['megabytes'])}",
            (run["events"], run["seconds"]),
            xytext=(6, 11) if last else (8, -12),
            textcoords="offset points",
            ha="right" if last else "left",
            va="bottom" if last else "top",
        )
    million = next(run for run in runs if "without_limit" in run)
    slow = million["without_limit"]
    right.plot(million["events"], slow["seconds"], color=ORANGE, marker="o", markersize=7)
    right.annotate(
        f"without the limit:\n{slow['seconds']:.2g} s, {_gigabytes(slow['megabytes'])}",
        (million["events"], slow["seconds"]),
        xytext=(0, 11),
        textcoords="offset points",
        ha="center",
        va="bottom",
        linespacing=1.3,
    )
    right.set_xlim(left=events[0] * 0.8, right=events[-1] * 1.6)
    left.set_xlim(right.get_xlim())
    right.set_ylim(0.01, 10)
    left.set_ylim(1e4, 3e9)
    left.set_yticks([1e4, 1e5, 1e6, 1e7, 1e8])
    left.legend(loc="upper left", borderaxespad=0.2, handlelength=1.4)
    largest = runs[-1]
    factor = largest["meetings_without_limit"] / largest["meetings_with_limit"]
    draw.heading(
        figure,
        f"A million page views take {million['seconds']:.2g} seconds, "
        "because crowds are never paired up",
        f"The crowd limit removes {1 - 1 / factor:.0%} of all meetings before they are counted. "
        "Peak memory is written next to the time.",
    )
    draw.save(figure, "scale")


def _short(value: float, _position: object) -> str:
    for size, letter in ((1e6, "M"), (1e3, "K")):
        if value >= size:
            return f"{value / size:.3g}{letter}"
    return f"{value:g}"


def _gigabytes(megabytes: float) -> str:
    return (
        f"{megabytes / 1024:.1f} GB"
        if megabytes >= 1000
        else f"{10 * math.ceil(megabytes / 10)} MB"
    )


if __name__ == "__main__":
    draw.style()
    steps()
    days()
    disturbances()
    random_towns()
    scale()
