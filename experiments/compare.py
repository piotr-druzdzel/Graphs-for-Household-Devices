"""Measure every method on towns it was not tuned on, and look at what is left to find."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import polars as pl

import common
from ideas import ABLATIONS, IDEAS
from methods import FULL, LADDER, RIVALS
from samehome import Links, Settings, Simulation, Town, link, score, simulate
from samehome.linking import DayLog, quiet, read_log
from samehome.metrics import by_home_size, exact_homes, overlaps

OWN = ("daily", "weekly", "lasting")  # home lines with an address of their own


def compare(town: int) -> dict[str, Any]:
    simulation = simulate(Town(), town)
    log = read_log(simulation.events)
    tuning = common.load("tuning")
    rows: dict[str, Any] = {"methods": {}, "signals": {}, "ceilings": {}}
    for method in (*LADDER, *RIVALS, *ABLATIONS, *IDEAS):
        labels = method.rule(log, **tuning[method.name]["choice"])
        rows["methods"][method.name] = _scores(log, labels, simulation)
        if method.name == LADDER[1].name:
            sizes = common.as_found(log, labels).group_by("household").len()["len"]
            rows["largest_group"] = int(sizes.max() or 0) / log.cookies.height  # type: ignore[arg-type]
    for name, better in _with_more_signals(simulation, log).items():
        labels = FULL.rule(better, **tuning[FULL.name]["choice"])
        rows["signals"][name] = _scores(better, labels, simulation)
    for name, lines in (("this log", OWN), ("port blocks", (*OWN, "shared", "mobile"))):
        rows["ceilings"][name] = dataclasses.asdict(common.ceiling(simulation, lines))
    found = link(simulation.events)
    rows["pairs"] = _fate_of_pairs(simulation, found)
    rows["wrong_pairs"] = _causes_of_wrong_pairs(simulation, log, found)
    rows["devices"] = _devices(simulation, found)
    rows["home_size"] = by_home_size(found.cookies, simulation.cookies, simulation.homes).rows(
        named=True
    )
    print(f"town {town}: F1 {rows['methods'][FULL.name]['f1']:.3f}", flush=True)
    return rows


def _scores(log: DayLog, labels: Any, simulation: Simulation) -> dict[str, float]:
    return dataclasses.asdict(common.grade(log, labels, simulation))


def _with_more_signals(simulation: Simulation, log: DayLog) -> dict[str, DayLog]:
    """The same log with something added that a real server could know."""
    homes = ("home", "shared home line", "mobile network")
    like_homes = simulation.addresses.filter(pl.col("network").is_in(homes)).select("address")
    nat = simulation.addresses.filter(pl.col("network").is_in(homes[1:]))["address"]
    address = pl.col("address")
    customer = pl.col("through_home").cast(pl.String)
    behind_nat = address.is_in(nat.implode()) & customer.is_not_null()
    with_ports = simulation.events.with_columns(simulation.through_home).with_columns(
        pl.when(behind_nat).then(address + "/" + customer).otherwise(address).alias("address")
    )
    return {
        # Public registers and commercial lists say what kind of network an address is part of.
        "network type": dataclasses.replace(
            log, seen=log.seen.join(like_homes, on="address", how="semi")
        ),
        # A carrier that gives every customer a block of ports makes customers distinguishable,
        # if the server logs the source port.
        "port blocks": read_log(with_ports),
    }


def _fate_of_pairs(simulation: Simulation, found: Links) -> dict[str, float]:
    """Every pair of cookies that lives in one home: found, or missed for which reason."""
    at_home = (
        simulation.events.select("cookie")
        .with_columns(simulation.through_home)
        .unique()
        .rename({"through_home": "household"})
        .with_columns(at_home=pl.lit(True))
    )
    cookies = (
        simulation.cookies.filter(pl.col("household").is_not_null())
        .join(at_home, on=["cookie", "household"], how="left")
        .join(simulation.homes.select("household", "line"), on="household")
        .join(found.cookies.select("cookie", group="household"), on="cookie")
        .select("household", "line", "cookie", "group", pl.col("at_home").fill_null(False))
    )
    pairs = cookies.join(cookies, on="household", suffix="_b").filter(
        pl.col("cookie") < pl.col("cookie_b")
    )
    together = pl.col("group") == pl.col("group_b")
    fate = pairs.select(
        found=together,
        no_own_address=~together & ~pl.col("line").is_in(OWN),
        never_at_home=~together
        & pl.col("line").is_in(OWN)
        & ~(pl.col("at_home") & pl.col("at_home_b")),
        too_few_meetings=~together
        & pl.col("line").is_in(OWN)
        & pl.col("at_home")
        & pl.col("at_home_b"),
    )
    return {name: float(fate[name].mean()) for name in fate.columns}  # type: ignore[arg-type]


PLACES = {
    "VPN": "VPNs",
    "home": "visits to other homes",
    "data centre": "crawlers",
    "workplace": "offices",
    "public Wi-Fi": "public Wi-Fi",
}


def _causes_of_wrong_pairs(simulation: Simulation, log: DayLog, found: Links) -> dict[str, float]:
    """Shares of all wrong pairs, by the kind of place where the strangers met most often."""
    cookies = found.cookies.select("cookie", "household").join(
        simulation.cookies.select("cookie", home="household"), on="cookie"
    )
    homes = cookies.group_by("household", "home").len("cookies")
    # Cookies without a home do not belong together, so each of them counts on its own.
    size = pl.col("cookies").cast(pl.Int64)
    right = pl.when(pl.col("home").is_null()).then(0).otherwise(size * (size - 1) // 2)
    wrong = (
        homes.group_by("household")
        .agg((size.sum() * (size.sum() - 1) // 2 - right.sum()).alias("wrong"))
        .filter(pl.col("wrong") > 0)
    )
    here = (
        quiet(log)
        .join(log.cookies.select("node", "cookie"), on="node")
        .join(cookies, on="cookie")
        .join(wrong, on="household", how="semi")
        .select("address", "day", "household", "home", "cookie")
    )
    strangers = pl.col("home").is_null() | ~pl.col("home").eq_missing(pl.col("home_b"))
    cause = (
        here.join(here, on=["address", "day", "household"], suffix="_b")
        .filter(pl.col("cookie") < pl.col("cookie_b"), strangers)
        .join(simulation.addresses, on="address")
        .group_by("household", "network")
        .len("meetings")
        .sort("household", "meetings", "network", descending=[False, True, False])
        .unique("household", keep="first", maintain_order=True)
    )
    total = wrong["wrong"].sum()
    shares = dict(
        wrong.join(cause, on="household")
        .group_by("network")
        .agg((pl.col("wrong").sum() / total).alias("share"))
        .iter_rows()
    )
    return {name: shares.get(network, 0.0) for network, name in PLACES.items()}


def _devices(simulation: Simulation, found: Links) -> dict[str, float]:
    """How many devices a home has: only for homes that were found exactly."""
    exact = exact_homes(overlaps(found.cookies, simulation.cookies)).select("household")
    truth = simulation.cookies.select("cookie", true="device")
    homes = (
        found.cookies.join(exact, on="household")
        .join(truth, on="cookie")
        .group_by("household")
        .agg(
            pl.len().cast(pl.Int64).alias("cookies"),
            pl.col("device", "true").n_unique().cast(pl.Int64),
        )
    )
    rows: Mapping[str, Any] = homes.select(
        cookies=pl.col("cookies").mean(),
        devices_found=pl.col("device").mean(),
        devices_true=pl.col("true").mean(),
        right_if_counting_cookies=(pl.col("cookies") == pl.col("true")).mean(),
        right_after_joining=(pl.col("device") == pl.col("true")).mean(),
        at_most_one_off=((pl.col("device") - pl.col("true")).abs() <= 1).mean(),
    ).row(0, named=True)
    return dict(rows)


def random_starts(count: int = 20) -> dict[str, float]:
    """The clustering starts at random. How much does the result depend on it?"""
    simulation = simulate(Town(), common.TEST_TOWNS[0])
    values = []
    for seed in range(count):
        found = link(simulation.events, Settings(seed=seed))
        values.append(score(found.cookies, simulation.cookies).f1)
    return {"starts": count, "lowest": min(values), "highest": max(values)}


if __name__ == "__main__":
    towns = common.in_parallel(compare, common.TEST_TOWNS)
    names = list(towns[0]["methods"])
    full = [town["methods"][FULL.name] for town in towns]
    results: dict[str, Any] = {
        "towns": len(towns),
        "largest_group": common.summary([town["largest_group"] for town in towns]),
        "methods": {
            name: common.summaries([town["methods"][name] for town in towns]) for name in names
        },
        # Paired by town: how much F1 the full method has more than each other one.
        "gain": {
            name: common.summary(
                [
                    mine["f1"] - town["methods"][name]["f1"]
                    for mine, town in zip(full, towns, strict=True)
                ]
            )
            for name in names
            if name != FULL.name
        },
        "full_f1_by_town": {
            str(seed): row["f1"] for seed, row in zip(common.TEST_TOWNS, full, strict=True)
        },
        "random_starts": random_starts(),
    }
    for part in ("signals", "ceilings"):
        results[part] = {
            name: common.summaries([town[part][name] for town in towns]) for name in towns[0][part]
        }
    for part in ("pairs", "wrong_pairs", "devices"):
        results[part] = common.summaries([town[part] for town in towns])
    results["home_size"] = {
        people: common.summaries(
            [
                {"homes": row["homes"], "recall": row["recall"], "exact": row["exact"]}
                for town in towns
                for row in town["home_size"]
                if row["people"] == people
            ]
        )
        for people in range(1, 7)
    }
    common.save("methods", results)
