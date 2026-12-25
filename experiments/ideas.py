"""Variants of the full method: one step taken away, or one idea added.

``ABLATIONS`` show what each step is worth. ``IDEAS`` sound sensible and were left out, because
they did not pay for themselves. Variants whose settings have another meaning than in the full
method are tuned again.
"""

from __future__ import annotations

import dataclasses
import random

import igraph as ig
import numpy as np
import polars as pl

from methods import LINK_CHOICES, Method, enough_evidence
from samehome import Settings
from samehome.linking import (
    DayLog,
    Labels,
    devices,
    group,
    meetings,
    offices,
    quiet,
    renumber,
)


def no_crowd_limit(log: DayLog) -> Labels:
    return group(log, meetings(quiet(log, Settings(crowd=1_000_000))), Settings().together)


def no_days(log: DayLog, crowd: int, together: float) -> Labels:
    """Four weeks as one long day: an address counts once, however often two cookies met."""
    whole = dataclasses.replace(
        log,
        cookies=log.cookies.with_columns(days=pl.lit(1)),
        seen=log.seen.with_columns(day=pl.lit(1)).unique(),
        days=1,
    )
    return group(whole, meetings(quiet(whole, Settings(crowd=crowd))), together)


def fixed_number_of_days(log: DayLog, days: float) -> Labels:
    """Ask for a number of days that is the same for every pair, however rarely it is online."""
    same = dataclasses.replace(log, cookies=log.cookies.with_columns(days=pl.lit(1)), days=1)
    return group(same, meetings(quiet(log)), days)


def weaker_when_crowded(log: DayLog, crowd: int, together: float) -> Labels:
    """A meeting among N cookies counts 1/(N-1) instead of 1."""
    here = quiet(log, Settings(crowd=crowd)).with_columns(
        weight=1 / (pl.len().over("address", "day") - 1)
    )
    one = here.select("address", "day", "weight", a="node")
    pairs = (
        one.join(one.select("address", "day", b="a"), on=["address", "day"])
        .filter(pl.col("a") < pl.col("b"))
        .group_by("a", "b", "day")
        .agg(pl.col("weight").max())
        .group_by("a", "b")
        .agg(pl.col("weight").sum().round(9).alias("days_met"))  # the same in any order
        .sort("a", "b")
    )
    return group(log, pairs, together)


def modularity(log: DayLog, resolution: float) -> Labels:
    """The usual objective of community detection instead of the evidence per pair."""
    pairs = meetings(quiet(log))
    graph = ig.Graph(n=log.cookies.height, edges=pairs.select("a", "b").to_numpy())
    ig.set_random_number_generator(random.Random(0))
    found = graph.community_leiden(
        objective_function="modularity",
        weights=pairs["days_met"].to_list(),
        resolution=resolution,
        n_iterations=5,
    )
    ig.set_random_number_generator(random)
    return renumber(np.array(found.membership, dtype=np.int64))


def devices_first(log: DayLog) -> Labels:
    """Join the old and the new cookie of a device, then look for households once more."""
    settings = Settings()
    first = group(log, meetings(quiet(log)), settings.together)
    device = devices(log.cookies.with_columns(household=pl.Series(first)))
    node = pl.Series("node", device, dtype=log.seen["node"].dtype)
    seen = log.seen.with_columns(node.gather(log.seen["node"])).unique()
    count = int(device.max() or 0) + 1  # type: ignore[arg-type]
    days = np.zeros(count, np.int64)
    online = seen.group_by("node").agg(pl.col("day").n_unique())
    days[online["node"].to_numpy()] = online["day"].to_numpy()
    joined = DayLog(pl.DataFrame({"days": days}), seen, log.addresses, log.days)
    # The crowd limit is about cookies, so the quiet places stay what they were.
    places = quiet(log).select("address", "day").unique()
    met = meetings(seen.join(places, on=["address", "day"]))
    return renumber(group(joined, met, settings.together)[device.to_numpy()])


def split_crowds(log: DayLog, crowd: int, lag: int, together: float) -> Labels:
    """Devices that share one crowded address today and another one a few days earlier.

    Few strangers move from one crowded address to the next together, so the two addresses are
    combined into one place, and a crowd limit applies to that place.
    """
    visitors = pl.len().over("address", "day")
    crowded = log.seen.join(offices(log), on="address", how="anti").filter(
        visitors > Settings().crowd
    )
    parts = [quiet(log).select("node", "address", "day")]
    for days in range(1, lag + 1):
        earlier = crowded.select("node", pl.col("day") + pl.duration(days=days), before="address")
        both = crowded.join(earlier, on=["node", "day"]).select(
            "node", pl.concat_str("address", "before").alias("address"), "day"
        )
        parts.append(both.filter(visitors.is_between(2, crowd)))
    return group(log, meetings(pl.concat(parts)), together)


# The step "leave out offices" is missing here: taking it away gives the step before it.
ABLATIONS = (
    Method("no crowd limit", no_crowd_limit),
    Method(
        "no days",
        no_days,
        {"crowd": (6, 10, 14, 20, 30, 40, 60), "together": (0.1, 0.2, 0.4, 0.6, 0.8)},
    ),
    Method(
        "a fixed number of days",
        fixed_number_of_days,
        {"days": (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 4)},
    ),
    Method(
        "single links",
        enough_evidence,
        {**LINK_CHOICES, "office_share": (Settings().office_share,)},
    ),
)
IDEAS = (
    Method(
        "weaker when crowded",
        weaker_when_crowded,
        {"crowd": (8, 14, 20), "together": (0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20)},
    ),
    Method("modularity", modularity, {"resolution": (1, 4, 16, 32, 64, 128, 256, 512, 1024)}),
    Method("devices first", devices_first),
    Method(
        "split crowds",
        split_crowds,
        {"crowd": (3, 4, 6, 8, 10, 14), "lag": (1, 3, 7), "together": (0.1, 0.2, 0.3)},
    ),
)
