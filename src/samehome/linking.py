"""Find the households in a server log.

The log has one row per page view: ``time`` (local), ``cookie``, ``kind`` (phone, laptop, ...)
and ``address`` (hashed). :func:`link` works in five steps:

1. **Days.** Note which cookie was at which address on which day.
2. **Quiet places.** Leave out what cannot be a home: an address with more than ``crowd`` cookies
   on that day, and an address that is busy during office hours only.
3. **Evidence.** Count the days on which two cookies met at a quiet place and compare them with
   the days on which both should have been online.
4. **Households.** Choose the groups that make the evidence inside them as large as possible.
5. **Devices.** Inside a household, join a cookie that ended with a later one of the same kind.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import igraph as ig
import numpy as np
import numpy.typing as npt
import polars as pl

COLUMNS = ("time", "cookie", "kind", "address")

type Labels = npt.NDArray[np.int64]


@dataclass(frozen=True)
class Settings:
    """The defaults were chosen on one simulated town (``experiments/tune.py``)."""

    crowd: int = 14
    """An address with more cookies than this on one day is not treated as a home that day."""
    office_share: float = 0.4
    """An address is an office if less than this share of its page views is in free time."""
    together: float = 0.2
    """Devices of one home meet on at least this share of the days on which both are online."""
    seed: int = 0
    """Starts the random part of the clustering."""

    def __post_init__(self) -> None:
        if self.crowd < 2:
            raise ValueError("crowd must be at least 2: nobody meets at an address for one")
        if not 0 <= self.office_share <= 1 or not 0 < self.together <= 1:
            raise ValueError("office_share and together must be shares")


DEFAULTS = Settings()
OFFICE_VIEWS = 10  # fewer page views than this are not enough to call an address an office


@dataclass(frozen=True)
class DayLog:
    """The log, reduced to who was where on which day."""

    cookies: pl.DataFrame
    """node, cookie, kind, first, last, days: one row per cookie, numbered by appearance."""
    seen: pl.DataFrame
    """node, address, day: one row if the cookie was at the address on that day."""
    addresses: pl.DataFrame
    """address, views, free_time: all page views, and those outside of office hours."""
    days: int
    """Days with any page view."""


@dataclass(frozen=True)
class Links:
    """What :func:`link` found."""

    cookies: pl.DataFrame
    """cookie, kind, household, device, first, last, days."""
    pairs: pl.DataFrame
    """cookie_a, cookie_b, days_met, days_expected, evidence: all that met at a quiet place."""
    places: dict[str, int]
    """How many places (an address on one day) were used, and why the others were not."""


def link(events: pl.DataFrame | pl.LazyFrame, settings: Settings = DEFAULTS) -> Links:
    """Group the cookies of a log into households, and the cookies of a household into devices."""
    log = read_log(events)
    pairs = weigh(log, meetings(quiet(log, settings)), settings.together)
    household = group(log, pairs, settings.together, settings.seed)
    cookies = log.cookies.with_columns(household=pl.Series(household))
    cookies = cookies.with_columns(device=devices(cookies))
    names = log.cookies["cookie"]
    return Links(
        cookies.select("cookie", "kind", "household", "device", "first", "last", "days"),
        pairs.select(
            pl.Series("cookie_a", names.gather(pairs["a"])),
            pl.Series("cookie_b", names.gather(pairs["b"])),
            "days_met",
            "days_expected",
            "evidence",
        ),
        _places(log, settings),
    )


def read_log(events: pl.DataFrame | pl.LazyFrame) -> DayLog:
    """One pass over the page views; every later step works on much smaller tables.

    Page views without a time, a cookie or an address are skipped: they cannot link anything.
    """
    schema = events.lazy().collect_schema()
    missing = set(COLUMNS) - set(schema.names())
    if missing:
        raise ValueError(f"the log lacks the columns {sorted(missing)}")
    if not isinstance(schema["time"], pl.Datetime):
        raise ValueError(f"the column time must hold dates with times, not {schema['time']}")
    time = pl.col("time")
    free_time = (time.dt.hour() < 8) | (time.dt.hour() >= 18) | (time.dt.weekday() > 5)
    visits = (
        events.lazy()
        .drop_nulls(["time", "cookie", "address"])
        .group_by("cookie", "address", time.dt.date().alias("day"))
        .agg(
            pl.col("kind").first(),
            time.min().alias("first"),
            time.max().alias("last"),
            pl.len().alias("views"),
            free_time.sum().alias("free_time"),
        )
        .collect(engine="streaming")
    )
    cookies = (
        visits.group_by("cookie")
        .agg(
            pl.col("kind").first(),
            pl.col("first").min(),
            pl.col("last").max(),
            pl.col("day").n_unique().alias("days"),
        )
        .sort("first", "cookie")
        .with_row_index("node")
    )
    seen = visits.join(cookies.select("cookie", "node"), on="cookie")
    return DayLog(
        cookies,
        seen.select("node", "address", "day"),
        visits.group_by("address").agg(pl.col("views", "free_time").sum()),
        visits["day"].n_unique(),
    )


def quiet(log: DayLog, settings: Settings = DEFAULTS) -> pl.DataFrame:
    """The part of ``log.seen`` that happened at places which could be a home."""
    visitors = pl.len().over("address", "day")
    return log.seen.join(offices(log, settings), on="address", how="anti").filter(
        visitors.is_between(2, settings.crowd)
    )


def offices(log: DayLog, settings: Settings = DEFAULTS) -> pl.DataFrame:
    """The addresses that are busy during office hours only."""
    return log.addresses.filter(
        pl.col("views") >= OFFICE_VIEWS,
        pl.col("free_time") < settings.office_share * pl.col("views"),
    ).select("address")


def meetings(seen: pl.DataFrame) -> pl.DataFrame:
    """a, b, days_met: on how many days two cookies were at the same address, with a < b."""
    here = seen.select("address", "day", a="node")
    return (
        here.join(here.rename({"a": "b"}), on=["address", "day"])
        .filter(pl.col("a") < pl.col("b"))
        .group_by("a", "b")
        .agg(pl.col("day").n_unique().alias("days_met"))
        .sort("a", "b")
    )


def weigh(log: DayLog, met: pl.DataFrame, together: float) -> pl.DataFrame:
    """Add to every pair the days on which both should have been online, and the evidence.

    A cookie that was online on 14 of 28 days and one that was online on 10 of them should have
    been online together on 14 x 10 / 28 = 5 days. The evidence is the number of days on which
    they met minus the share ``together`` of these days.
    """
    days = log.cookies["days"].cast(pl.Float64)
    expected = days.gather(met["a"]) * days.gather(met["b"]) / log.days
    return met.with_columns(days_expected=expected, evidence=met["days_met"] - together * expected)


def group(log: DayLog, pairs: pl.DataFrame, together: float, seed: int = 0) -> Labels:
    """The household of every cookie: the grouping with the most evidence inside the groups.

    Pairs inside a group that never met count as well, with a negative evidence. One false link
    between two homes is therefore outweighed by all the pairs that never met. The search is the
    Leiden algorithm with the constant Potts model.
    """
    if not log.days:
        return np.empty(0, dtype=np.int64)
    graph = ig.Graph(n=log.cookies.height, edges=pairs.select("a", "b").to_numpy())
    # The evidence of a pair, multiplied by this scale, is days_met * scale - days_a * days_b.
    # For the default settings these are whole numbers, so rounding decides nothing and Intel
    # and ARM processors find the same households.
    scale = log.days / together
    ig.set_random_number_generator(random.Random(seed))
    try:
        found = graph.community_leiden(
            objective_function="CPM",
            weights=(pairs["days_met"] * scale).to_list(),
            node_weights=log.cookies["days"].to_list(),
            resolution=1,
            beta=0.01 * scale,
            n_iterations=5,
        )
    finally:
        ig.set_random_number_generator(random)
    return renumber(np.array(found.membership, dtype=np.int64))


def renumber(labels: Labels) -> Labels:
    """Number the groups from 0 in the order of their first member."""
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first)] = np.arange(len(first))
    return rank[inverse]


def devices(cookies: pl.DataFrame) -> pl.Series:
    """The device of every cookie, for cookies with a household that are sorted by ``first``.

    Two cookies of the same home and kind can be one device if the second appears after the last
    sign of the first. Joining whenever this is possible gives the smallest number of devices that
    explains the cookies. If several devices are possible, the one that fell silent last is taken.
    """
    silent_since: dict[tuple[int, str], list[tuple[object, int]]] = {}
    found: list[int] = []
    count = 0
    for household, kind, first, last in cookies.select(
        "household", "kind", "first", "last"
    ).iter_rows():
        known = silent_since.setdefault((household, kind), [])
        free = [entry for entry in known if entry[0] < first]
        if free:
            latest = max(free)
            known.remove(latest)
            device = latest[1]
        else:
            device, count = count, count + 1
        known.append((last, device))
        found.append(device)
    return pl.Series("device", found, dtype=pl.Int64)


def _places(log: DayLog, settings: Settings) -> dict[str, int]:
    visitors = log.seen.group_by("address", "day").len("visitors")
    is_office = offices(log, settings)
    office = visitors.join(is_office, on="address", how="semi")
    other = visitors.join(is_office, on="address", how="anti")["visitors"]
    return {
        "used": int(other.is_between(2, settings.crowd).sum()),
        "one cookie only": int((other < 2).sum()),
        "crowded": int((other > settings.crowd).sum()),
        "offices": office.height,
    }
