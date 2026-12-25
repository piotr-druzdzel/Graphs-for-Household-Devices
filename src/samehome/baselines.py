"""Simpler rules, from the obvious one upwards. The method has to beat them to be worth its steps.

Every function returns the household of each cookie in ``log.cookies``.
"""

from __future__ import annotations

import random

import igraph as ig
import numpy as np
import polars as pl

from samehome.linking import DayLog, Labels, renumber


def ever_same_address(log: DayLog) -> Labels:
    """Two cookies belong together if a chain of shared addresses leads from one to the other."""
    return _through_places(log, log.seen.select("node", "address").unique(), ["address"])


def same_address_same_day(log: DayLog, crowd: int | None = None) -> Labels:
    """The same, but the address must be shared on one day, optionally at quiet places only."""
    seen = log.seen
    if crowd is not None:
        seen = seen.filter(pl.len().over("address", "day") <= crowd)
    return _through_places(log, seen, ["address", "day"])


def connect(log: DayLog, pairs: pl.DataFrame) -> Labels:
    """The connected components of these pairs: one link is enough to merge two groups."""
    graph = ig.Graph(n=log.cookies.height, edges=pairs.select("a", "b").to_numpy())
    return renumber(np.array(graph.connected_components().membership, dtype=np.int64))


def favourite_address(log: DayLog, crowd: int) -> Labels:
    """No graph at all: group the cookies by the quiet address where each was on most days."""
    favourite = (
        log.seen.filter(pl.len().over("address", "day") <= crowd)
        .group_by("node", "address")
        .len("days")
        .sort("node", "days", "address", descending=[False, True, False])
        .unique("node", keep="first", maintain_order=True)
        .with_columns(pl.col("address").rank("dense").alias("group"))
    )
    labels = np.arange(log.cookies.height) + favourite.height
    labels[favourite["node"].to_numpy()] = favourite["group"].to_numpy()
    return renumber(labels.astype(np.int64))


def published_recipe(log: DayLog, crowd: int = 20, threshold: float = 0.4, seed: int = 0) -> Labels:
    """The recipe of Malloy et al., Internet Device Graphs, KDD 2017.

    Cookies that share an address with N cookies on one day get a link of weight 1/N. Weights add
    up over the days, links up to the threshold are dropped, and the Louvain method finds groups.
    The defaults are the settings of the paper.
    """
    visitors = pl.len().over("address", "day")
    here = (
        log.seen.with_columns(visitors.alias("visitors"))
        .filter(pl.col("visitors").is_between(2, crowd))
        .select("address", "day", "visitors", a="node")
    )
    pairs = (
        here.join(here.select("address", "day", b="a"), on=["address", "day"])
        .filter(pl.col("a") < pl.col("b"))
        .group_by("a", "b")
        # The order of the additions is not fixed. Rounding makes the sums the same every time.
        .agg((1 / pl.col("visitors")).sum().round(9).alias("weight"))
        .filter(pl.col("weight") > threshold)
        .sort("a", "b")
    )
    if pairs.is_empty():
        return np.arange(log.cookies.height, dtype=np.int64)
    graph = ig.Graph(n=log.cookies.height, edges=pairs.select("a", "b").to_numpy())
    ig.set_random_number_generator(random.Random(seed))
    try:
        # The first level has the smallest groups; later levels merge them into larger ones.
        levels = graph.community_multilevel(weights=pairs["weight"].to_list(), return_levels=True)
    finally:
        ig.set_random_number_generator(random)
    return renumber(np.array(levels[0].membership, dtype=np.int64))


def _through_places(log: DayLog, seen: pl.DataFrame, place: list[str]) -> Labels:
    """Connected components of the graph of cookies and places: no pairs have to be listed."""
    places = seen.select(place).unique().sort(place).with_row_index("place")
    edges = seen.join(places, on=place).select("node", pl.col("place") + log.cookies.height)
    graph = ig.Graph(n=log.cookies.height + places.height, edges=edges.to_numpy())
    membership = graph.connected_components().membership[: log.cookies.height]
    return renumber(np.array(membership, dtype=np.int64))
