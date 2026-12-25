"""The method on small logs where the right answer is obvious, and what always has to hold."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import timedelta
from itertools import combinations

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from logs import View, make_log
from samehome import Links, Settings, link
from samehome.linking import (
    DayLog,
    devices,
    group,
    meetings,
    quiet,
    read_log,
    renumber,
    weigh,
)

EVENING = 20.0


def households(found: Links) -> dict[str, int]:
    return dict(found.cookies.select("cookie", "household").iter_rows())


def groups(found: Links) -> set[frozenset[str]]:
    """The households as sets, whatever their numbers are."""
    members: dict[int, set[str]] = defaultdict(set)
    for cookie, household in households(found).items():
        members[household].add(cookie)
    return {frozenset(cookies) for cookies in members.values()}


def every_evening(days: Iterable[int], address: str, **kinds: str) -> list[View]:
    """These cookies (name=kind) are at this address on each of these evenings."""
    return [(day, EVENING, cookie, kind, address) for day in days for cookie, kind in kinds.items()]


# ------------------------------------------------------------------------- one idea, one small log


def test_devices_that_meet_again_and_again_share_a_home() -> None:
    log = make_log(
        every_evening(range(28), "home 1", phone="phone", laptop="laptop")
        + every_evening(range(28), "home 2", tablet="tablet", tv="tv")
    )
    assert groups(link(log)) == {frozenset({"phone", "laptop"}), frozenset({"tablet", "tv"})}


def test_the_address_of_a_home_may_change_every_day() -> None:
    views = [
        (day, EVENING, cookie, cookie, f"address {day}")
        for day in range(28)
        for cookie in ("phone", "laptop")
    ]
    assert groups(link(make_log(views))) == {frozenset({"phone", "laptop"})}


def test_an_address_that_moves_on_to_another_home_does_not_join_the_two() -> None:
    log = make_log(
        every_evening(range(14), "recycled", a="phone", b="laptop")
        + every_evening(range(14), "other", c="phone", d="laptop")
        + every_evening(range(14, 28), "recycled", c="phone", d="laptop")
        + every_evening(range(14, 28), "new", a="phone", b="laptop")
    )
    assert groups(link(log)) == {frozenset("ab"), frozenset("cd")}


def test_one_evening_as_a_guest_is_not_enough() -> None:
    log = make_log(
        every_evening(range(28), "home", phone="phone", laptop="laptop")
        + every_evening(range(27), "elsewhere", guest="phone", friend="laptop")
        + every_evening([27], "home", guest="phone")
    )
    assert groups(link(log)) == {frozenset({"phone", "laptop"}), frozenset({"guest", "friend"})}


def test_what_counts_is_the_share_of_the_days_and_not_their_number() -> None:
    """Two devices that are rarely online belong together after fewer meetings."""
    rare = every_evening([3, 17], "home", tv="tv", tablet="tablet")
    busy = every_evening(range(28), "home 1", a="phone") + every_evening(
        range(28), "home 2", b="phone"
    )
    twice = every_evening([3, 17], "home 1", b="phone")
    found = link(make_log(rare + busy + twice))
    assert groups(found) == {frozenset({"tv", "tablet"}), frozenset("a"), frozenset("b")}


def test_a_crowd_is_not_a_home() -> None:
    names = [f"cookie {number}" for number in range(15)]
    views = [(day, EVENING, name, "phone", "mobile") for day in range(28) for name in names]
    assert len(groups(link(make_log(views)))) == 15
    assert len(groups(link(make_log(views), Settings(crowd=15)))) == 1


def test_a_crowd_on_one_day_does_not_spoil_the_other_days() -> None:
    party = [(5, EVENING, f"guest {number}", "phone", "home") for number in range(20)]
    log = make_log(every_evening(range(28), "home", phone="phone", laptop="laptop") + party)
    assert frozenset({"phone", "laptop"}) in groups(link(log))


def test_an_address_in_use_during_office_hours_only_is_an_office() -> None:
    workdays = [day for day in range(28) if day % 7 < 5]

    def at(hour: float) -> pl.DataFrame:
        return make_log(
            (day, hour, name, "desktop", "office") for day in workdays for name in ("a", "b")
        )

    assert groups(link(at(10))) == {frozenset("a"), frozenset("b")}
    assert groups(link(at(10), Settings(office_share=0))) == {frozenset("ab")}
    assert groups(link(at(20))) == {frozenset("ab")}


def test_old_and_new_cookie_become_one_device() -> None:
    log = make_log(
        every_evening(range(28), "home", laptop="laptop")
        + every_evening(range(14), "home", old="phone")
        + every_evening(range(14, 28), "home", new="phone")
    )
    found = link(log)
    assert groups(found) == {frozenset({"laptop", "old", "new"})}
    device = dict(found.cookies.select("cookie", "device").iter_rows())
    assert device["old"] == device["new"] != device["laptop"]


def test_two_phones_in_use_at_the_same_time_stay_two_devices() -> None:
    found = link(make_log(every_evening(range(28), "home", one="phone", two="phone")))
    assert groups(found) == {frozenset({"one", "two"})}
    assert found.cookies["device"].n_unique() == 2


def test_the_evidence_is_days_met_minus_a_share_of_the_days_expected() -> None:
    log = make_log(
        every_evening(range(20), "home", a="phone") + every_evening(range(10, 20), "home", b="tv")
    )
    pair = link(log).pairs.row(0, named=True)
    assert pair["days_met"] == 10
    assert pair["days_expected"] == pytest.approx(20 * 10 / 20)
    assert pair["evidence"] == pytest.approx(10 - 0.2 * 10)


def test_meeting_twice_on_one_day_counts_once() -> None:
    views = [(0, hour, name, "phone", f"at {hour}") for hour in (9.0, 20.0) for name in ("a", "b")]
    pairs = link(make_log(views)).pairs
    assert pairs["days_met"].to_list() == [1]


@pytest.mark.parametrize("size", [3, 4, 5])
def test_one_false_link_does_not_merge_two_homes(size: int) -> None:
    """A device of one home spends eight of 28 evenings in the other: single links would merge."""
    left = {f"left {number}": "phone" for number in range(size)}
    right = {f"right {number}": "phone" for number in range(size)}
    log = make_log(
        every_evening(range(28), "left home", **left)
        + every_evening(range(28), "right home", **right)
        + every_evening(range(8), "right home", **{"left 0": "phone"})
    )
    found = link(log)
    assert groups(found) == {frozenset(left), frozenset(right)}
    between = found.pairs.filter(
        pl.col("cookie_a").str.slice(0, 1) != pl.col("cookie_b").str.slice(0, 1)
    )
    assert (between["evidence"] > 0).all(), "the test is about links that look good on their own"


# ------------------------------------------------------------------------------ bad input


def test_a_log_without_the_needed_columns_is_refused() -> None:
    log = make_log([(0, 1, "a", "phone", "x")])
    with pytest.raises(ValueError, match="address"):
        link(log.drop("address"))
    with pytest.raises(ValueError, match="time"):
        link(log.with_columns(pl.col("time").cast(pl.String)))


def test_page_views_with_a_hole_are_skipped() -> None:
    """A missing address is not an address that two cookies share."""
    log = make_log(every_evening(range(28), "home", a="phone", b="laptop"))
    nowhere = log.with_columns(
        cookie=pl.col("cookie") + " elsewhere", address=pl.lit(None, pl.String)
    )
    nobody = log.with_columns(cookie=pl.lit(None, pl.String))
    whole = link(log)
    dirty = link(pl.concat([log, nowhere, nobody]))
    assert dirty.cookies.equals(whole.cookies)
    assert dirty.pairs.equals(whole.pairs)


def test_an_empty_log_has_no_households() -> None:
    found = link(make_log([]))
    assert found.cookies.height == found.pairs.height == 0


@pytest.mark.parametrize(
    "wrong", [{"crowd": 1}, {"office_share": 1.5}, {"together": 0.0}, {"together": 1.1}]
)
def test_impossible_settings_are_refused(wrong: Mapping[str, float]) -> None:
    with pytest.raises(ValueError, match="must be"):
        Settings(**wrong)  # type: ignore[arg-type]


# ------------------------------------------------------------------------------ what always holds

views = st.tuples(
    st.integers(0, 9),
    st.sampled_from([3.0, 10.0, 21.0]),
    st.integers(0, 9).map("cookie {}".format),
    st.just("phone"),
    st.integers(0, 5).map("address {}".format),
)
small_logs = st.lists(views, min_size=1, max_size=80).map(make_log)


def evidence_by_pair(days: DayLog, together: float) -> np.ndarray:
    """The evidence of every pair, also of those that never met, computed one by one."""
    online = days.cookies["days"].to_list()
    evidence = np.zeros((len(online), len(online)))
    for a, b in combinations(range(len(online)), 2):
        evidence[a, b] = -together * online[a] * online[b] / days.days
    for a, b, met in meetings(quiet(days)).iter_rows():
        evidence[a, b] += met
    return evidence


@given(small_logs)
def test_every_cookie_is_in_exactly_one_household(log: pl.DataFrame) -> None:
    found = link(log).cookies
    assert found["cookie"].is_unique().all()
    assert set(found["cookie"]) == set(log["cookie"])
    assert set(found["household"]) == set(range(found["household"].n_unique()))
    assert found.group_by("device").agg(pl.col("household").n_unique())["household"].eq(1).all()


@given(small_logs, st.randoms(use_true_random=False))
def test_the_order_of_the_rows_does_not_matter(log: pl.DataFrame, rng: random.Random) -> None:
    order = list(range(log.height))
    rng.shuffle(order)
    mixed = link(log[order])
    assert mixed.cookies.equals(link(log).cookies)
    assert mixed.pairs.equals(link(log).pairs)


@given(small_logs, st.integers(1, 5))
def test_only_the_week_day_matters_and_not_the_date(log: pl.DataFrame, weeks: int) -> None:
    later = log.with_columns(pl.col("time") + timedelta(weeks=weeks))
    assert groups(link(later)) == groups(link(log))


@given(small_logs)
def test_the_names_of_the_addresses_carry_no_information(log: pl.DataFrame) -> None:
    salted = log.with_columns(address=pl.col("address").str.reverse() + " with another salt")
    assert groups(link(salted)) == groups(link(log))


@given(small_logs)
def test_a_household_is_held_together_by_meetings(log: pl.DataFrame) -> None:
    """Nobody is in a household without a chain of meetings to everybody else in it."""
    found = link(log)
    neighbours: dict[str, set[str]] = defaultdict(set)
    home = households(found)
    for a, b in found.pairs.select("cookie_a", "cookie_b").iter_rows():
        if home[a] == home[b]:
            neighbours[a].add(b)
            neighbours[b].add(a)
    for members in groups(found):
        reached, front = set(), {min(members)}
        while front:
            reached |= front
            front = set().union(*(neighbours[cookie] for cookie in front)) - reached
        assert reached == members


@given(small_logs)
def test_no_cookie_would_be_better_placed_elsewhere(log: pl.DataFrame) -> None:
    """Moving one cookie to another household, or out of its own, never adds evidence."""
    days, together = read_log(log), Settings().together
    evidence = evidence_by_pair(days, together)

    def inside(labels: np.ndarray) -> float:
        return float(evidence[labels[:, None] == labels].sum())

    labels = group(days, weigh(days, meetings(quiet(days)), together), together)
    best = inside(labels)
    assert best >= -1e-9, "leaving everybody alone would be better"
    for cookie in range(len(labels)):
        for other in range(int(labels.max()) + 2):
            moved = labels.copy()
            moved[cookie] = other
            assert inside(moved) <= best + 1e-9


@given(st.lists(st.integers(-5, 5), max_size=30))
def test_renumbering_keeps_the_groups_and_counts_from_zero(labels: list[int]) -> None:
    numbers = renumber(np.array(labels, dtype=np.int64))
    for a, b in combinations(range(len(labels)), 2):
        assert (labels[a] == labels[b]) == (numbers[a] == numbers[b])
    first_seen = list(dict.fromkeys(numbers.tolist()))
    assert first_seen == list(range(len(first_seen)))


@given(
    st.lists(
        st.tuples(st.integers(0, 30), st.integers(0, 10), st.sampled_from(["phone", "tv"])),
        min_size=1,
        max_size=12,
    )
)
def test_devices_are_never_used_by_two_cookies_at_once_and_as_few_as_possible(
    spans: list[tuple[int, int, str]],
) -> None:
    cookies = pl.DataFrame(
        {
            "household": 0,
            "kind": [kind for _, _, kind in spans],
            "first": [start for start, _, _ in spans],
            "last": [start + length for start, length, _ in spans],
        }
    ).sort("first")
    found = cookies.with_columns(device=devices(cookies))
    for (_, kind), used in found.group_by("device", "kind"):
        ordered = used.sort("first")
        gap = ordered["first"][1:] > ordered["last"][:-1]
        assert gap.all(), kind
    for (kind,), same_kind in found.group_by("kind"):
        at_once = max(
            same_kind.filter(pl.col("first") <= day, pl.col("last") >= day).height
            for day in range(42)
        )
        assert same_kind["device"].n_unique() == at_once, kind
