"""How the results change with the conditions. Every setting of the method stays as it is.

Five questions: how many days of log are needed, which disturbance costs most, which assumption
of the simulator matters most, whether the method still wins in towns where all assumptions are
drawn at random, and whether crowded addresses become useful in larger towns.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import polars as pl

import common
from ideas import split_crowds
from methods import FULL, LADDER, RIVALS
from samehome import Town, simulate
from samehome.linking import read_log
from samehome.simulation import START
from samehome.town import Assumption, assumptions

DAYS = (1, 2, 3, 5, 7, 10, 14, 21, 28, 42, 56)
FEW_TOWNS = common.TEST_TOWNS[:5]
RANDOM_TOWNS = 40

# What each disturbance would have to be for it not to exist.
WITHOUT: dict[str, dict[str, Any]] = {
    "homes online through a mobile network": {"mobile_only": 0.0},
    "home lines that share an address": {"shared_line": 0.0},
    "home addresses that change": {
        "daily_change": 0.0,
        "weekly_change": 0.0,
        "days_between_changes": 1e9,
    },
    "offices": {"wifi_at_work": 0.0, "laptop_to_work": 0.0, "office_computers": 0.0},
    "public Wi-Fi": {"wifi_in_cafe": 0.0},
    "guests and partners": {"guest_evenings": 0.0, "partner_elsewhere": 0.0},
    "VPNs": {"vpn": 0.0},
    "deleted cookies": {"serial_deleters": 0.0, "cookie_resets": 0.0},
    "second browsers": {"second_browser": 0.0},
    "robots and crawlers": {"proxy_robots": 0.0, "crawlers": 0.0},
}
WITHOUT["all of these"] = {
    name: value for change in WITHOUT.values() for name, value in change.items()
}

COMPARED = {method.name: method for method in (LADDER[1], *RIVALS, FULL)}


type Job = tuple[Town, int, tuple[str, ...]]


def f1_scores(job: Job) -> dict[str, float]:
    """F1 of some methods in one town."""
    town, seed, names = job
    simulation = simulate(town, seed)
    log = read_log(simulation.events)
    tuning = common.load("tuning")
    return {
        name: common.grade(log, COMPARED[name].rule(log, **tuning[name]["choice"]), simulation).f1
        for name in names
    }


def days_of_log(job: Job) -> list[dict[str, dict[str, float]]]:
    """Precision, recall and F1 of some methods when a long log is cut after 1, 2, 3, ... days."""
    town, seed, names = job
    simulation = simulate(dataclasses.replace(town, days=max(DAYS)), seed)
    tuning = common.load("tuning")
    rows = []
    for days in DAYS:
        events = simulation.events.filter(pl.col("time") < pl.lit(START) + pl.duration(days=days))
        log = read_log(events)
        truth = simulation.cookies.join(log.cookies.select("cookie"), on="cookie", how="semi")
        shorter = dataclasses.replace(simulation, events=events, cookies=truth)
        row = {}
        for name in names:
            labels = COMPARED[name].rule(log, **tuning[name]["choice"])
            scores = common.grade(log, labels, shorter)
            row[name] = {"precision": scores.precision, "recall": scores.recall, "f1": scores.f1}
        rows.append(row)
    return rows


def extremes(assumption: Assumption) -> list[tuple[float, Town]]:
    """The default town with one assumption at the low and at the high end of its range."""
    if assumption.tried is None:
        raise ValueError(f"{assumption.name} has no range")
    return [(value, _with(Town(), {assumption.name: value})) for value in assumption.tried]


def random_town(rng: np.random.Generator) -> Town:
    """Every assumption drawn from its range; wide ranges on a logarithmic scale."""
    drawn: dict[str, float] = {}
    for assumption in assumptions(Town()):
        if assumption.tried is not None:
            low, high = assumption.tried
            if low > 0 and high / low >= 8:
                drawn[assumption.name] = math.exp(rng.uniform(math.log(low), math.log(high)))
            else:
                drawn[assumption.name] = rng.uniform(low, high)
    return _with(Town(households=1_000), drawn)


def _with(town: Town, changes: Mapping[str, float]) -> Town:
    """Change some settings; keep whole numbers whole and the shares of home lines below 1."""
    changed: dict[str, Any] = dataclasses.asdict(town) | {
        name: round(value) if isinstance(getattr(town, name), int) else value
        for name, value in changes.items()
    }
    lines = ("mobile_only", "shared_line", "daily_change", "weekly_change")
    total = sum(changed[name] for name in lines)
    if total > 1:
        changed |= {name: changed[name] / total for name in lines}
    return Town(**changed)


def larger_towns(job: tuple[int, int]) -> dict[str, float]:
    """In a larger town a provider has more shared addresses. Are crowds still useless?

    The settings of ``split_crowds`` were found by trial on towns of 10,000 homes, so its gain
    there is the best case.
    """
    households, seed = job
    simulation = simulate(Town(households=households), seed)
    log = read_log(simulation.events)
    full = common.grade(
        log, FULL.rule(log, **common.load("tuning")[FULL.name]["choice"]), simulation
    )
    split = common.grade(log, split_crowds(log, crowd=14, lag=7, together=0.2), simulation)
    shared = simulation.addresses.filter(pl.col("network") == "shared home line").height
    return {"full": full.f1, "split crowds": split.f1, "shared addresses": shared}


if __name__ == "__main__":
    results: dict[str, Any] = {}

    kept = _with(Town(), WITHOUT["deleted cookies"])
    for part, town, names in (
        ("days", Town(), tuple(COMPARED)),
        ("days_if_cookies_were_kept", kept, (FULL.name,)),
    ):
        rows = common.in_parallel(days_of_log, [(town, seed, names) for seed in common.TEST_TOWNS])
        results[part] = {
            str(days): {
                name: common.summaries([row[index][name] for row in rows]) for name in names
            }
            for index, days in enumerate(DAYS)
        }

    default = common.in_parallel(
        f1_scores, [(Town(), seed, (FULL.name,)) for seed in common.TEST_TOWNS]
    )
    jobs: list[Job] = [
        (_with(Town(), change), seed, (FULL.name,))
        for change in WITHOUT.values()
        for seed in common.TEST_TOWNS
    ]
    scores = iter(common.in_parallel(f1_scores, jobs))
    results["without"] = {
        name: common.summary([next(scores)[FULL.name] - base[FULL.name] for base in default])
        for name in WITHOUT
    }
    results["default"] = common.summary([row[FULL.name] for row in default])

    ranged = [assumption for assumption in assumptions(Town()) if assumption.tried is not None]
    settings = [(a.name, value, town) for a in ranged for value, town in extremes(a)]
    jobs = [(town, seed, (FULL.name,)) for _, _, town in settings for seed in FEW_TOWNS]
    scores = iter(common.in_parallel(f1_scores, jobs))
    results["assumptions"] = {}
    for name, value, _ in settings:
        change = common.summary(
            [next(scores)[FULL.name] - base[FULL.name] for base in default[: len(FEW_TOWNS)]]
        )
        results["assumptions"].setdefault(name, []).append({"value": value, **change})

    rng = np.random.default_rng(2026)
    names = tuple(name for name in COMPARED if name != LADDER[1].name)
    jobs = [(random_town(rng), 1_000 + index, names) for index in range(RANDOM_TOWNS)]
    results["random_towns"] = common.in_parallel(f1_scores, jobs)

    sizes = (500, 2_000, 10_000)
    larger = common.in_parallel(
        larger_towns, [(size, seed) for size in sizes for seed in common.TEST_TOWNS[:3]]
    )
    results["town_size"] = {
        str(size): common.summaries(larger[3 * index : 3 * index + 3])
        for index, size in enumerate(sizes)
    }
    common.save("conditions", results)
