"""The methods under test: the ladder from the obvious rule to the full method, and its rivals.

A method is a function that gives every cookie of a log a household. ``choices`` lists the
settings that ``tune.py`` tries for it; every method gets the same treatment.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import polars as pl

from samehome import Settings
from samehome.baselines import (
    connect,
    ever_same_address,
    favourite_address,
    published_recipe,
    same_address_same_day,
)
from samehome.linking import DayLog, Labels, group, meetings, quiet, weigh


@dataclass(frozen=True)
class Method:
    name: str
    rule: Callable[..., Labels]
    choices: Mapping[str, Sequence[Any]] = field(default_factory=dict)

    def grid(self) -> Iterator[dict[str, Any]]:
        for values in itertools.product(*self.choices.values()):
            yield dict(zip(self.choices, values, strict=True))


def several_days(log: DayLog, crowd: int, days: int) -> Labels:
    """Connect two cookies that met on several days."""
    met = meetings(quiet(log, Settings(crowd=crowd, office_share=0)))
    return connect(log, met.filter(pl.col("days_met") >= days))


def enough_evidence(
    log: DayLog, crowd: int, together: float, least: float, office_share: float = 0
) -> Labels:
    """Connect two cookies that met often, compared with the days on which both were online."""
    met = meetings(quiet(log, Settings(crowd=crowd, office_share=office_share)))
    return connect(log, weigh(log, met, together).filter(pl.col("evidence") > least))


def households(log: DayLog, crowd: int, together: float, office_share: float = 0) -> Labels:
    """Instead of single links, look for the groups with the most evidence inside."""
    pairs = meetings(quiet(log, Settings(crowd=crowd, office_share=office_share)))
    return group(log, pairs, together)


CROWDS = (4, 6, 8, 10, 12, 14, 16, 20)
TOGETHER = (0.1, 0.2, 0.3, 0.4, 0.5)
LINK_CHOICES = {
    "crowd": CROWDS,
    "together": (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    "least": (0.0, 0.5, 1.0, 1.5, 2.0, 3.0),
}

LADDER = (
    Method("same address, any time", ever_same_address),
    Method("same address, same day", same_address_same_day),
    Method("quiet addresses only", same_address_same_day, {"crowd": (2, 3, *CROWDS)}),
    Method("met on several days", several_days, {"crowd": CROWDS, "days": range(2, 11)}),
    Method("met on enough of their days", enough_evidence, LINK_CHOICES),
    Method("best groups, not links", households, {"crowd": CROWDS, "together": TOGETHER}),
    Method(
        "full method",
        households,
        {"crowd": CROWDS, "together": TOGETHER, "office_share": (0.1, 0.2, 0.3, 0.4, 0.5)},
    ),
)
FULL = LADDER[-1]

RIVALS = (
    Method("favourite address", favourite_address, {"crowd": CROWDS}),
    Method("published recipe", published_recipe),
    Method(
        "published recipe, tuned",
        published_recipe,
        {"crowd": CROWDS, "threshold": (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5)},
    ),
)
