"""Compare the simulated town with what others measured on real homes.

Two of the numbers were used to set up the town. The others were not, so they show where the town
is too kind and where it is too harsh.
"""

from __future__ import annotations

from typing import Any

import polars as pl

import common
from samehome import Simulation, Town, simulate
from samehome.baselines import published_recipe
from samehome.linking import read_log
from samehome.metrics import overlaps

PERSONAL = ("phone", "laptop", "tablet", "desktop")


def in_town(seed: int) -> dict[str, float]:
    simulation = simulate(Town(), seed)
    log = simulation.events.join(
        simulation.cookies.drop("kind").filter(pl.col("household").is_not_null()), on="cookie"
    ).join(simulation.addresses, on="address")
    phones = log.filter(pl.col("kind") == "phone")["network"]
    addresses = (
        log.filter(pl.col("kind") == "desktop")
        .group_by("device")
        .agg(pl.col("address").n_unique())["address"]
    )
    cookies = (
        simulation.cookies.filter(pl.col("household").is_not_null(), pl.col("kind").is_in(PERSONAL))
        .group_by("device")
        .len()["len"]
    )
    return {
        "phone_views_on_wifi": float((phones != "mobile network").mean()),  # type: ignore[arg-type]
        "cookies_per_device": float(cookies.mean()),  # type: ignore[arg-type]
        "one_address": float((addresses == 1).mean()),  # type: ignore[arg-type]
        "over_25_addresses": float((addresses > 25).mean()),  # type: ignore[arg-type]
        "addresses_per_computer": float(addresses.mean()),  # type: ignore[arg-type]
    } | _published_validation(simulate(Town(days=42), seed))


def _published_validation(simulation: Simulation) -> dict[str, float]:
    """The published recipe with its own settings, scored the way its authors did on real homes.

    They took homes with a router of the panel, and cookies that were active there for more than
    two days. A home is matched if more than half of the household is right and more than half of
    the home was found.
    """
    log = read_log(simulation.events)
    found = common.as_found(log, published_recipe(log))
    regular = (
        simulation.events.select("time", "cookie")
        .with_columns(simulation.through_home.alias("household"))
        .join(simulation.cookies.select("cookie", "household"), on=["cookie", "household"])
        .group_by("cookie")
        .agg(pl.col("time").dt.date().n_unique().alias("days"))
        .filter(pl.col("days") > 2)
    )
    wired = simulation.homes.filter(pl.col("line").is_in(["daily", "weekly", "lasting"]))
    panel = (
        simulation.cookies.join(regular, on="cookie", how="semi")
        .join(wired, on="household", how="semi")
        .select("cookie", "household")
    )
    in_household = found.group_by("household").len("size")
    best = (
        overlaps(found.join(panel, on="cookie", how="semi"), panel)
        .join(in_household, on="household")
        .sort("home", "both", "size", descending=[False, True, False])
        .unique("home", keep="first", maintain_order=True)
        .with_columns(
            (pl.col("both") / pl.col("size")).alias("precision"),
            (pl.col("both") / pl.col("true")).alias("recall"),
        )
    )
    matched = best.filter(pl.col("precision") > 0.5, pl.col("recall") > 0.5)
    return {
        "recipe_matched": matched.height / best.height,
        "recipe_precision": float(matched["precision"].mean()),  # type: ignore[arg-type]
        "recipe_recall": float(matched["recall"].mean()),  # type: ignore[arg-type]
    }


# Read in the sources named in docs/assumptions.md and in the README.
MEASURED: dict[str, float] = {
    "phone_views_on_wifi": 0.65,
    "cookies_per_device": 2.5,
    "one_address": 0.366,
    "over_25_addresses": 0.137,
    "addresses_per_computer": 10.5,
    "recipe_matched": 6_401 / 7_037,
    "recipe_precision": 0.908,
    "recipe_recall": 0.838,
}

if __name__ == "__main__":
    town = common.summaries(common.in_parallel(in_town, common.TEST_TOWNS))
    results: dict[str, Any] = {
        name: {"measured": MEASURED[name], "town": town[name]} for name in MEASURED
    }
    common.save("realism", results)
