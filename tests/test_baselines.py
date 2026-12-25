"""The simpler rules do what their names say."""

from __future__ import annotations

import polars as pl

from logs import make_log
from samehome import baselines
from samehome.linking import DayLog, Labels, meetings, read_log


def together(log: DayLog, labels: Labels) -> set[frozenset[str]]:
    groups = log.cookies.with_columns(group=pl.Series(labels)).group_by("group").agg("cookie")
    return {frozenset(cookies) for cookies in groups["cookie"].to_list()}


# a and b share an address on Monday, b and c another one on Tuesday, and d comes to the first
# address on Wednesday, when the others are gone.
CHAIN = read_log(
    make_log(
        [
            (0, 9, "a", "phone", "x"),
            (0, 10, "b", "phone", "x"),
            (1, 9, "b", "phone", "y"),
            (1, 10, "c", "phone", "y"),
            (2, 9, "d", "phone", "x"),
        ]
    )
)


def test_the_same_address_at_any_time_joins_the_whole_chain() -> None:
    assert together(CHAIN, baselines.ever_same_address(CHAIN)) == {frozenset("abcd")}


def test_the_same_address_on_the_same_day_leaves_the_late_one_out() -> None:
    labels = baselines.same_address_same_day(CHAIN)
    assert together(CHAIN, labels) == {frozenset("abc"), frozenset("d")}


def test_crowded_addresses_can_be_left_out() -> None:
    crowd = read_log(
        make_log(
            [(0, 9, name, "phone", "x") for name in "abc"]
            + [(0, 9, name, "phone", "y") for name in "ad"]
        )
    )
    labels = baselines.same_address_same_day(crowd, crowd=2)
    assert together(crowd, labels) == {frozenset("ad"), frozenset("b"), frozenset("c")}


def test_without_a_meeting_everybody_stays_alone() -> None:
    log = read_log(make_log([(0, 9, name, "phone", f"address of {name}") for name in "abc"]))
    for labels in (
        baselines.ever_same_address(log),
        baselines.same_address_same_day(log),
        baselines.favourite_address(log, crowd=10),
        baselines.published_recipe(log),
    ):
        assert len(together(log, labels)) == 3


def test_connecting_pairs() -> None:
    pairs = meetings(CHAIN.seen)
    assert together(CHAIN, baselines.connect(CHAIN, pairs)) == {frozenset("abc"), frozenset("d")}
    nothing = pairs.clear()
    assert len(together(CHAIN, baselines.connect(CHAIN, nothing))) == 4


def test_the_favourite_address_is_the_one_with_most_days() -> None:
    log = read_log(
        make_log(
            [(day, 20, "a", "phone", "home") for day in range(5)]
            + [(day, 20, "b", "laptop", "home") for day in range(3)]
            + [(day, 10, "a", "phone", "work") for day in range(4)]
            + [(day, 10, "c", "laptop", "work") for day in range(4)]
        )
    )
    labels = baselines.favourite_address(log, crowd=10)
    assert together(log, labels) == {frozenset("ab"), frozenset("c")}


def test_the_published_recipe_adds_up_one_over_the_crowd() -> None:
    """Two cookies that meet alone on one day get 1/2. Three get 1/3 a day, too little for 0.4."""
    log = read_log(
        make_log(
            [(0, 20, name, "phone", "two") for name in "ab"]
            + [(0, 20, name, "phone", "three") for name in "cde"]
        )
    )
    alone = {frozenset(name) for name in "cde"}
    assert together(log, baselines.published_recipe(log)) == {frozenset("ab"), *alone}
    assert together(log, baselines.published_recipe(log, threshold=0.3)) == {
        frozenset("ab"),
        frozenset("cde"),
    }
    assert len(together(log, baselines.published_recipe(log, crowd=2))) == 4
