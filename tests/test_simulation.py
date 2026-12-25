"""The simulated town: reproducible, consistent, and true to its assumptions."""

from __future__ import annotations

import dataclasses
from datetime import timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from samehome import Simulation, Town, simulate
from samehome.simulation import START, _hand_out, _mix
from samehome.town import KINDS

TOWN = Town(households=300, days=14)
OWN_LINES = ("daily", "weekly", "lasting")


def with_truth(simulation: Simulation) -> pl.DataFrame:
    """Every page view with everything the simulator knows about it."""
    return (
        simulation.events.with_columns(simulation.through_home)
        .join(simulation.cookies.drop("kind"), on="cookie", maintain_order="left")
        .join(simulation.addresses, on="address", maintain_order="left")
    )


def test_the_same_seed_gives_the_same_town(small_town: Simulation) -> None:
    again = simulate(TOWN, seed=7)
    for part in ("events", "cookies", "homes", "addresses"):
        assert getattr(again, part).equals(getattr(small_town, part)), part


def test_another_seed_gives_another_town(small_town: Simulation) -> None:
    other = simulate(TOWN, seed=8)
    assert set(other.cookies["cookie"]).isdisjoint(small_town.cookies["cookie"])
    assert set(other.addresses["address"]).isdisjoint(small_town.addresses["address"])


def test_the_log_shows_what_a_web_server_sees_and_nothing_else(small_town: Simulation) -> None:
    events = small_town.events
    assert events.columns == ["time", "cookie", "kind", "address"]
    assert events["time"].is_sorted()
    assert events["time"].min() >= START  # type: ignore[operator]
    assert events["time"].max() < START + timedelta(days=TOWN.days)  # type: ignore[operator]
    assert set(events["kind"].unique()) == set(KINDS)
    assert sum(events.null_count().row(0)) == 0


def test_the_truth_covers_every_cookie_and_every_address(small_town: Simulation) -> None:
    events, cookies = small_town.events, small_town.cookies
    assert cookies["cookie"].is_unique().all()
    assert set(events["cookie"].unique()) == set(cookies["cookie"])
    assert set(events["address"].unique()) == set(small_town.addresses["address"])
    assert small_town.homes.height == TOWN.households


def test_a_device_has_one_kind_and_one_home(small_town: Simulation) -> None:
    per_device = (
        small_town.cookies.filter(pl.col("device").is_not_null())
        .group_by("device")
        .agg(pl.col("kind", "household").n_unique())
    )
    assert per_device.height > TOWN.households
    assert (per_device["kind"] == 1).all()
    assert (per_device["household"] == 1).all()


def test_a_cookie_is_never_in_two_browsers_or_devices(small_town: Simulation) -> None:
    kinds = small_town.events.group_by("cookie").agg(pl.col("kind").n_unique())
    assert (kinds["kind"] == 1).all()


def test_the_home_line_decides_about_the_network(small_town: Simulation) -> None:
    through_homes = with_truth(small_town).join(
        small_town.homes.select(through_home="household", line="line"), on="through_home"
    )
    expected = {
        "mobile": "mobile network",
        "shared": "shared home line",
        **dict.fromkeys(OWN_LINES, "home"),
    }
    pairs = set(through_homes.select("line", "network").unique().iter_rows())
    assert pairs == set(expected.items())


def test_an_address_of_a_home_line_serves_one_home_at_a_time(small_town: Simulation) -> None:
    lines = small_town.homes.select(through_home="household", line="line")
    homes = (
        with_truth(small_town)
        .join(lines, on="through_home")
        .group_by("line", "address", pl.col("time").dt.truncate("1h"))
        .agg(pl.col("through_home").n_unique().alias("homes"))
    )
    own = homes.filter(pl.col("line").is_in(OWN_LINES))["homes"]
    shared = homes.filter(pl.col("line") == "shared")["homes"]
    assert (own > 1).mean() < 0.001  # type: ignore[operator]  # only in the hour of a change
    assert (shared > 1).mean() > 0.5  # type: ignore[operator]


def test_an_address_can_serve_another_home_later(small_town: Simulation) -> None:
    daily = small_town.homes.filter(pl.col("line") == "daily")["household"]
    homes = (
        with_truth(small_town)
        .filter(pl.col("through_home").is_in(daily.implode()))
        .group_by("address")
        .agg(pl.col("through_home").n_unique())
    )
    assert homes["through_home"].median() > 1  # type: ignore[operator]


@given(
    homes=st.integers(1, 12),
    spare=st.integers(1, 6),
    changes=st.lists(st.tuples(st.integers(0, 11), st.integers(1, 1_000)), max_size=60),
    seed=st.integers(0, 2**32 - 1),
)
def test_no_address_is_handed_out_twice(
    homes: int, spare: int, changes: list[tuple[int, int]], seed: int
) -> None:
    changes = sorted((home % homes, second) for home, second in changes)
    changes.sort(key=lambda change: change[1])
    changer = np.array([home for home, _ in changes], dtype=np.int64)
    second = np.array([second for _, second in changes], dtype=np.int64)
    rng = np.random.default_rng(seed)
    holder, start, address = _hand_out(homes + spare, homes, changer, second, rng)

    holds = {}
    for home, _, new in zip(holder[:homes], start[:homes], address[:homes], strict=True):
        holds[home] = new
    assert len(set(holds.values())) == homes
    for home, new in zip(holder[homes:], address[homes:], strict=True):
        assert new != holds[home], "a change must give another address"
        holds[home] = new
        assert len(set(holds.values())) == homes, "two homes have the same address"


@pytest.mark.parametrize(
    ("change", "network"),
    [
        ({"vpn": 0.0}, "VPN"),
        ({"shared_line": 0.0}, "shared home line"),
        ({"crawlers": 0.0}, "data centre"),
        ({"wifi_in_cafe": 0.0}, "public Wi-Fi"),
    ],
)
def test_a_disturbance_can_be_switched_off(change: dict[str, float], network: str) -> None:
    assert network in simulate(TOWN, 7).addresses["network"]
    without = simulate(dataclasses.replace(TOWN, **change), 7)  # type: ignore[arg-type]
    assert network not in without.addresses["network"]


@pytest.mark.parametrize("change", [{"crawlers": 0.0}, {"cookie_resets": 0.0}, {"vpn": 0.0}])
def test_switching_one_disturbance_off_leaves_the_rest_as_it_was(
    small_town: Simulation, change: dict[str, float]
) -> None:
    def visits(simulation: Simulation) -> pl.DataFrame:
        views = with_truth(simulation).filter(pl.col("household").is_not_null())
        return views.select("device", "household", time=pl.col("time").dt.truncate("1h")).unique()

    def key(frame: pl.DataFrame) -> set[tuple[object, ...]]:
        return set(frame.iter_rows())

    without = simulate(dataclasses.replace(TOWN, **change), 7)  # type: ignore[arg-type]
    before, after = key(visits(small_town)), key(visits(without))
    # Page views after the first one of a visit are drawn anew, the visits stay.
    assert len(before & after) > 0.85 * len(before | after)
    assert small_town.homes.equals(without.homes)


def test_every_request_of_a_crawler_looks_like_a_new_device(small_town: Simulation) -> None:
    crawlers = with_truth(small_town).filter(pl.col("network") == "data centre")
    assert crawlers.height > 0
    assert crawlers["cookie"].n_unique() == crawlers.height
    assert crawlers["household"].null_count() == crawlers.height


def test_an_office_computer_belongs_to_no_home(small_town: Simulation) -> None:
    offices = with_truth(small_town).filter(
        pl.col("network") == "workplace", pl.col("kind") == "desktop"
    )
    assert offices.height > 0
    assert offices["household"].null_count() == offices.height


def test_shares_of_the_town_match_the_assumptions() -> None:
    town = Town(households=20_000, days=1)
    homes = simulate(town, 3).homes
    sizes = homes["people"].value_counts(normalize=True).sort("people")["proportion"]
    assert sizes.to_list() == pytest.approx(list(town.household_size), abs=0.01)
    lines = dict(homes["line"].value_counts(normalize=True).iter_rows())
    assert lines["mobile"] == pytest.approx(town.mobile_only, abs=0.01)
    assert lines["shared"] == pytest.approx(town.shared_line, abs=0.01)
    assert lines["daily"] == pytest.approx(town.daily_change, abs=0.01)
    assert lines["weekly"] == pytest.approx(town.weekly_change, abs=0.01)


def test_deleted_cookies_and_second_browsers_multiply_the_cookies() -> None:
    kept = dataclasses.replace(TOWN, serial_deleters=0.0, cookie_resets=0.0, second_browser=0.0)
    per_device = (
        simulate(kept, 7).cookies.filter(pl.col("device").is_not_null()).group_by("device").len()
    )
    assert (per_device["len"] == 1).all()
    both = dataclasses.replace(kept, second_browser=1.0)
    per_device = (
        simulate(both, 7).cookies.filter(pl.col("household").is_not_null()).group_by("device").len()
    )
    assert per_device["len"].max() == 2


def test_a_tiny_town_works() -> None:
    simulation = simulate(Town(households=1, days=1), 5)
    assert simulation.homes.height == 1


def test_mixed_numbers_do_not_collide_and_depend_on_every_part() -> None:
    numbers = np.arange(10_000)
    assert len(np.unique(_mix(1, "cookie", numbers))) == len(numbers)
    assert not np.intersect1d(_mix(1, "cookie", numbers), _mix(2, "cookie", numbers)).size
    assert not np.intersect1d(_mix(1, "cookie", numbers), _mix(1, "address", numbers)).size
