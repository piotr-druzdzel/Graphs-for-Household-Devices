"""Pictures of small real parts of the graph: the main picture and the failures."""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import common
import draw
from draw import INK, MUTED, Point
from samehome import Links, Settings, Simulation, Town, link, simulate

DAY = date(2026, 2, 10)  # a Tuesday
SYMBOLS = {
    "phone": "phone",
    "laptop": "laptop",
    "tablet": "tablet",
    "desktop": "desktop",
    "tv": "TV",
}


def seen_on(simulation: Simulation, found: Links, day: date) -> pl.DataFrame:
    """Who used which address on that day, with the true home and the household that was found."""
    return (
        simulation.events.with_columns(simulation.through_home)
        .filter(pl.col("time").dt.date() == day)
        .select("cookie", "kind", "address", "through_home")
        .unique()
        .join(simulation.addresses, on="address")
        .join(simulation.cookies.select("cookie", home="household"), on="cookie")
        .join(found.cookies.select("cookie", "household"), on="cookie")
        .with_columns(pl.col("cookie").n_unique().over("address").alias("crowd"))
        .sort("home", "kind", "cookie", "address")
    )


def around(center: Point, count: int, turn: float, tight: float = 1.0) -> list[Point]:
    """Places for the devices of one home: a small circle around its middle."""
    radius = 0.0 if count == 1 else tight * (0.42 + 0.07 * count)
    angles = turn + 2 * np.pi * np.arange(count) / count
    return [
        (center[0] + radius * math.cos(angle), center[1] + radius * math.sin(angle))
        for angle in angles
    ]


def main_picture(simulation: Simulation, found: Links) -> None:
    """The homes of the people who used one small office on one day."""
    seen = seen_on(simulation, found, DAY)
    office = (
        seen.filter(pl.col("network") == "workplace")
        .group_by("address")
        .agg(pl.col("home").drop_nulls().n_unique().alias("homes"), pl.col("crowd").first())
        .filter(pl.col("homes") == len(draw.HOMES))
        .sort("crowd", "address", descending=True)["address"][0]
    )
    homes = seen.filter(pl.col("address") == office)["home"].drop_nulls().unique().sort().to_list()
    part = seen.filter(pl.col("home").is_in(homes) | (pl.col("address") == office))
    members = {
        home: part.filter(pl.col("home") == home)["cookie"].unique(maintain_order=True).to_list()
        for home in homes
    }

    spots: dict[str, Point] = {}
    colors: dict[str, str] = {}
    centers: dict[int, Point] = {}
    order = _ring(homes, members, part)
    for index, home in enumerate(order):
        angle = math.pi / 2 - 2 * math.pi * index / len(order)
        centers[home] = (3.85 * math.cos(angle), 2.95 * math.sin(angle))
        places = around(centers[home], len(members[home]), angle)
        for cookie, spot in zip(members[home], places, strict=True):
            spots[cookie], colors[cookie] = spot, draw.HOMES[index]
    guests = part.filter(pl.col("home").is_null())["cookie"].unique(maintain_order=True)
    for cookie, spot in zip(guests, around((0.0, 0.0), len(guests), 0.8, 1.1), strict=True):
        spots[cookie], colors[cookie] = spot, draw.GREY

    figure, (before, after) = plt.subplots(1, 2, figsize=(14, 8))
    figure.subplots_adjust(left=0.005, right=0.995, top=0.835, bottom=0.065, wspace=0.0)
    for axes in (before, after):
        axes.set_xlim(-5.35, 5.35)
        axes.set_ylim(-4.2, 4.4)
        axes.set_aspect("equal")
        axes.axis("off")

    _draw_addresses(before, part, spots, centers, office)
    _draw_households(after, found, spots, colors)
    kinds = dict(part.select("cookie", "kind").unique().iter_rows())
    for axes in (before, after):
        for cookie, spot in spots.items():
            draw.device(axes, spot, kinds[cookie], colors[cookie])

    before.set_title("One day: who used the same address", fontsize=14.5, fontweight="bold")
    after.set_title(
        "Four weeks: who met again and again at quiet addresses", fontsize=14.5, fontweight="bold"
    )
    _notes(after, simulation, members, centers)
    draw.heading(
        figure,
        "Shared addresses tie strangers together. Repeated meetings tell homes apart.",
        "Eight homes of the simulated town whose people use one small office. Each symbol is one "
        "cookie, a colour is a true home,\nand a shaded area is a household that the method found.",
    )
    _legend(figure)
    draw.save(figure, "homes")


def _ring(homes: list[int], members: Mapping[int, list[str]], part: pl.DataFrame) -> list[int]:
    """An order in which homes that share an address are neighbours and large homes are not."""
    shared: list[tuple[int, int]] = []
    for _, group in part.filter(pl.col("home").is_not_null()).group_by("address"):
        users = group["home"].unique().sort().to_list()
        if len(users) == 2:
            shared.append((users[0], users[1]))
    count = len(homes)

    def cost(order: Sequence[int]) -> float:
        place = {home: index for index, home in enumerate(order)}
        apart = sum(
            min(abs(place[a] - place[b]), count - abs(place[a] - place[b])) for a, b in shared
        )
        crowding = sum(
            (len(members[a]) + len(members[b])) ** 2
            for a, b in itertools.pairwise([*order, order[0]])
        )
        return 100 * apart + crowding

    return [homes[0], *min(itertools.permutations(homes[1:]), key=lambda o: cost([homes[0], *o]))]


def _draw_addresses(
    axes: Axes,
    part: pl.DataFrame,
    spots: Mapping[str, Point],
    centers: Mapping[int, Point],
    office: str,
) -> None:
    """Every address of the day, connected to the devices that used it."""
    place: dict[str, Point] = {office: (0.0, 0.0)}
    at_home = part.filter(pl.col("through_home") == pl.col("home"))
    for home, center in centers.items():
        used = at_home.filter(pl.col("home") == home).group_by("address").len()
        if used.height and len(part.filter(pl.col("home") == home)["cookie"].unique()) > 1:
            place[used.sort("len", "address", descending=True)["address"][0]] = center
    beside: dict[str, int] = defaultdict(int)
    for (name,), group in part.group_by("address", maintain_order=True):
        if name in place:
            continue
        users = group["cookie"].unique(maintain_order=True).to_list()
        middles = [centers[home] for home in group["home"].unique(maintain_order=True)]
        if len(middles) > 1:  # between the two homes, a little towards the center
            place[str(name)] = tuple(np.mean(middles, axis=0) * 0.80)
            continue
        # Beside the device, away from the middle of its home.
        x, y = spots[users[0]]
        away = math.atan2(y - middles[0][1], x - middles[0][0])
        if (x, y) == middles[0]:
            away = math.atan2(y, x)
        turn = (0.0, 0.75, -0.75, 1.5)[beside[users[0]]]
        beside[users[0]] += 1
        place[str(name)] = (x + 0.72 * math.cos(away + turn), y + 0.72 * math.sin(away + turn))
    fixed = {office, *(name for name, spot in place.items() if spot in centers.values())}
    _push_apart(place, fixed, list(spots.values()))
    crowd = dict(part.select("address", "crowd").unique().iter_rows())
    for cookie, name in part.select("cookie", "address").unique(maintain_order=True).iter_rows():
        crowded = crowd[name] > Settings().crowd
        draw.line(axes, spots[cookie], place[name], INK if crowded else draw.GREY, 1.1)
    for name, spot in place.items():
        crowded = crowd[name] > Settings().crowd
        draw.address(axes, spot, INK if crowded else MUTED, 0.42 if crowded else 0.22)
        if crowded:
            axes.text(
                *spot,
                str(crowd[name]),
                fontsize=8.5,
                color="white",
                ha="center",
                va="center",
                zorder=8,
            )


def _push_apart(place: dict[str, Point], fixed: set[str], devices: list[Point]) -> None:
    """Move addresses that lie on top of each other or on a device a little to the side."""
    for _ in range(200):
        for name in [name for name in place if name not in fixed]:
            x, y = place[name]
            others = [(spot, 0.62) for other, spot in place.items() if other != name]
            for (ox, oy), distance in [*others, *((spot, 0.55) for spot in devices)]:
                gap = math.hypot(x - ox, y - oy)
                if gap < distance:
                    push = 0.1 * (distance - gap) / max(gap, 0.01)
                    x, y = x + push * (x - ox), y + push * (y - oy)
            place[name] = (x, y)


def _draw_households(
    axes: Axes, found: Links, spots: Mapping[str, Point], colors: Mapping[str, str]
) -> None:
    """The households that were found, and the links inside them: thicker for more days."""
    group = dict(found.cookies.select("cookie", "household").iter_rows())
    inside: dict[int, list[str]] = defaultdict(list)
    for cookie in spots:
        inside[group[cookie]].append(cookie)
    for cookies in inside.values():
        if len(cookies) > 1:
            draw.area(axes, [spots[c] for c in cookies], colors[cookies[0]], 0.36)
    links = found.pairs.filter(
        pl.col("cookie_a").is_in(list(spots)),
        pl.col("cookie_b").is_in(list(spots)),
        pl.col("evidence") > 0,
    )
    for a, b, days in links.select("cookie_a", "cookie_b", "days_met").iter_rows():
        if group[a] == group[b]:
            draw.line(axes, spots[a], spots[b], MUTED, 0.5 + 0.16 * days)


def _notes(
    axes: Axes,
    simulation: Simulation,
    members: Mapping[int, list[str]],
    centers: Mapping[int, Point],
) -> None:
    lines = dict(simulation.homes.select("household", "line").iter_rows())
    texts = {
        "mobile": "online through a\nmobile network",
        "shared": "behind a shared address",
    }
    for home, (x, y) in centers.items():
        count = len(members[home])
        text = "only one cookie" if count == 1 else texts.get(lines[home])
        if text:
            above = y > 0 and count > 1
            offset = 0.45 if count == 1 else 0.42 + 0.07 * count + 0.40
            axes.text(
                x,
                y + offset if above else y - offset,
                text,
                ha="center",
                va="bottom" if above else "top",
                fontsize=11,
                color=MUTED,
            )
    axes.text(0, -1.15, "computers of the office", ha="center", va="top", fontsize=11, color=MUTED)


def _legend(figure: Figure) -> None:
    axes = figure.add_axes((0.02, 0.005, 0.96, 0.06))
    axes.set_xlim(0, 27)
    axes.set_ylim(-0.6, 0.6)
    axes.set_aspect("equal")
    axes.axis("off")
    x = 0.6
    for kind, name in SYMBOLS.items():
        draw.device(axes, (x, 0), kind, MUTED, 0.62)
        axes.text(x + 0.6, 0, name, va="center", fontsize=12)
        x += 1.5 + 0.21 * len(name)
    draw.address(axes, (x, 0), MUTED, 0.4)
    axes.text(x + 0.45, 0, "address", va="center", fontsize=12)
    draw.address(axes, (x + 3.0, 0), INK, 0.78)
    axes.text(x + 3.0, 0, "140", fontsize=8.5, color="white", ha="center", va="center", zorder=8)
    axes.text(
        x + 3.65,
        0,
        "crowded address and the cookies that used it that day",
        va="center",
        fontsize=12,
    )


# ----------------------------------------------------------------------------------- failures


def failures(simulation: Simulation, found: Links) -> None:
    """Three real mistakes: strangers behind a VPN, a couple with two homes, cookies on the road."""
    truth = simulation.cookies.select("cookie", "kind", home="household")
    cookies = truth.join(found.cookies.select("cookie", "household", "days"), on="cookie")
    figure, panels = plt.subplots(1, 3, figsize=(14, 5.7))
    figure.subplots_adjust(left=0.01, right=0.99, top=0.785, bottom=0.15, wspace=0.03)
    for axes in panels:
        axes.set_xlim(-2.6, 2.6)
        axes.set_ylim(-1.95, 1.95)
        axes.set_aspect("equal")
        axes.axis("off")
    _strangers(panels[0], simulation, found, cookies)
    _couple(panels[1], simulation, found, cookies)
    _never_at_home(panels[2], simulation, found, cookies)
    draw.heading(
        figure,
        "A VPN looks like a home, a couple has two, and some cookies never come home",
        "Three real mistakes from the simulated town. A colour is a true home, a shaded area is a "
        "household that the method found.",
    )
    draw.save(figure, "failures")


def _explain(axes: Axes, title: str, text: str) -> None:
    axes.set_title(title, fontsize=14, fontweight="bold")
    axes.text(0, -2.05, text, ha="center", va="top", fontsize=11.5, color=MUTED, linespacing=1.35)


def _met(found: Links, cookies: Sequence[str]) -> list[tuple[str, str, int]]:
    pairs = found.pairs.filter(pl.col("cookie_a").is_in(cookies), pl.col("cookie_b").is_in(cookies))
    return pairs.select("cookie_a", "cookie_b", "days_met").rows()


def _strangers(
    axes: Axes, simulation: Simulation, found: Links, cookies: pl.DataFrame, count: int = 7
) -> None:
    """The first household that consists of ``count`` cookies from as many homes behind a VPN."""
    hidden = (
        simulation.events.select("cookie", "address")
        .unique()
        .join(simulation.addresses, on="address")
        .group_by("cookie")
        .agg((pl.col("network") == "VPN").all().alias("hidden"))
    )
    household = (
        cookies.join(hidden, on="cookie")
        .group_by("household")
        .agg(pl.len().alias("cookies"), pl.col("home").n_unique(), pl.col("hidden").all())
        .filter(pl.col("cookies") == count, pl.col("home") == count, pl.col("hidden"))
        .sort("household")["household"][0]
    )
    group = cookies.filter(pl.col("household") == household).sort("cookie")
    places = [(1.45 * x, 1.45 * y) for x, y in _circle(count)]
    spots = dict(zip(group["cookie"], places, strict=True))
    draw.area(axes, list(spots.values()), draw.GREY, 0.38)
    for a, b, days in _met(found, group["cookie"].to_list()):
        draw.line(axes, spots[a], spots[b], MUTED, 0.5 + 0.2 * days)
    for index, (cookie, kind) in enumerate(group.select("cookie", "kind").iter_rows()):
        draw.device(axes, spots[cookie], kind, draw.HOMES[index], 0.42)
    draw.address(axes, (0, 0), INK, 0.62)
    axes.text(0, 0, "VPN", fontsize=11, color="white", ha="center", va="center", zorder=8)
    _explain(
        axes,
        "Strangers behind a VPN",
        f"{count} cookies from {count} homes met at the same VPN\naddresses, day after day.",
    )


def _circle(count: int) -> list[Point]:
    angles = np.pi / 2 - 2 * np.pi * np.arange(count) / count
    return [(math.cos(angle), math.sin(angle)) for angle in angles]


def _couple(axes: Axes, simulation: Simulation, found: Links, cookies: pl.DataFrame) -> None:
    """The first household that is made of two complete homes."""
    size = cookies.filter(pl.col("home").is_not_null()).group_by("home").len("size")
    parts = (
        cookies.join(size, on="home")
        .group_by("household", "home")
        .agg(pl.len().alias("inside"), pl.col("size").first())
        .group_by("household")
        .agg(
            pl.len().alias("homes"),
            (pl.col("inside") == pl.col("size")).all().alias("complete"),
            pl.col("inside").min().alias("smallest"),
            pl.col("inside").sum().alias("cookies"),
        )
    )
    household = parts.filter(
        pl.col("homes") == 2, pl.col("complete"), pl.col("smallest") >= 2
    ).sort("cookies", "household")["household"][0]
    group = cookies.filter(pl.col("household") == household).sort("home", "kind", "cookie")
    spots: dict[str, Point] = {}
    for side, (_, members) in zip(
        (-1.25, 1.25), group.group_by("home", maintain_order=True), strict=True
    ):
        places = [(side + 0.72 * x, 0.72 * y) for x, y in _circle(members.height)]
        spots |= dict(zip(members["cookie"], places, strict=True))
    draw.area(axes, list(spots.values()), draw.GREY, 0.42)
    home = dict(group.select("cookie", "home").iter_rows())
    for a, b, days in _met(found, group["cookie"].to_list()):
        color = MUTED if home[a] == home[b] else INK
        draw.line(axes, spots[a], spots[b], color, 0.5 + 0.2 * days)
    left = group["home"][0]
    for cookie, kind in group.select("cookie", "kind").iter_rows():
        color = draw.BLUE if home[cookie] == left else draw.ORANGE
        draw.device(axes, spots[cookie], kind, color, 0.42)
    visits = (
        simulation.events.select("cookie", day=pl.col("time").dt.date())
        .with_columns(simulation.through_home.alias("host"))
        .join(group.select("cookie", "home"), on="cookie")
        .filter(pl.col("host").is_in(list(home.values())), pl.col("host") != pl.col("home"))
    )
    guest = "blue" if visits["home"].unique().to_list() == [left] else "orange"
    host = "orange" if guest == "blue" else "blue"
    days = simulation.events["time"].dt.date().n_unique()
    _explain(
        axes,
        "A couple with two homes",
        f"A phone of the {guest} home was in the {host} home on\n{visits['day'].n_unique()} of "
        f"{days} days (black links). The two become one.",
    )


def _never_at_home(axes: Axes, simulation: Simulation, found: Links, cookies: pl.DataFrame) -> None:
    """The first home of which only two cookies are missing, because they were never seen there."""
    networks = (
        simulation.events.select("cookie", "address")
        .with_columns(simulation.through_home.alias("through"))
        .unique()
        .join(simulation.addresses, on="address")
        .join(cookies.select("cookie", "home"), on="cookie")
        .group_by("cookie")
        .agg(
            (pl.col("through") == pl.col("home")).any().fill_null(False).alias("at_home"),
            pl.col("network").unique().sort().alias("networks"),
        )
    )
    wired = simulation.homes.filter(pl.col("line") == "lasting").select(home="household")
    known = (
        cookies.join(wired, on="home")
        .join(networks, on="cookie")
        .with_columns(alone=pl.len().over("household") == 1)
        .sort("home", "alone", "kind", "cookie")
    )
    missing = pl.col("alone")
    home = (
        known.group_by("home", maintain_order=True)
        .agg(
            (missing == ~pl.col("at_home")).all().alias("clear"),
            missing.sum().alias("missing"),
            pl.col("household").n_unique().alias("groups"),
            pl.len().alias("cookies"),
            pl.col("networks").filter(missing).list.len().max().alias("places"),
        )
        .filter(
            pl.col("clear"),
            pl.col("missing") == 2,
            pl.col("groups") == 3,
            pl.col("places") == 1,
            pl.col("cookies").is_between(6, 7),
        )["home"][0]
    )
    group = known.filter(pl.col("home") == home)
    inside, outside = group.filter(~missing), group.filter(missing)
    places = [(-1.27 + 0.84 * x, 0.84 * y) for x, y in _circle(inside.height)]
    spots = dict(zip(inside["cookie"], places, strict=True))
    draw.area(axes, places, draw.AQUA, 0.40)
    for a, b, days in _met(found, inside["cookie"].to_list()):
        draw.line(axes, spots[a], spots[b], MUTED, 0.5 + 0.12 * days)
    spots |= dict(zip(outside["cookie"], [(0.4, 0.75), (0.4, -0.75)], strict=True))
    for cookie, kind in group.select("cookie", "kind").iter_rows():
        draw.device(axes, spots[cookie], kind, draw.AQUA, 0.42)
    for cookie, seen_in in outside.select("cookie", "networks").iter_rows():
        x, y = spots[cookie]
        article = "a " if seen_in[0] in ("VPN", "mobile network", "workplace") else ""
        axes.text(
            x + 0.42,
            y,
            f"only seen in\n{article}{seen_in[0]}",
            va="center",
            fontsize=11.5,
            color=MUTED,
        )
    _explain(
        axes,
        "Cookies that never come home",
        f"{inside.height} of {group.height} cookies are found. The other two were never\n"
        "seen at the address of their home.",
    )


if __name__ == "__main__":
    draw.style()
    town = simulate(Town(), common.TEST_TOWNS[0])
    links = link(town.events)
    main_picture(town, links)
    failures(town, links)
