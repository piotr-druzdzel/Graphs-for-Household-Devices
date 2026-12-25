"""The assumptions are documented, have a source that exists, and are checked."""

from __future__ import annotations

from typing import Any

import pytest

from samehome import Town
from samehome.town import KINDS, SOURCES, assumptions


def test_every_assumption_says_what_it_means_and_why() -> None:
    for assumption in assumptions(Town()):
        assert assumption.group, assumption.name
        assert assumption.meaning, assumption.name
        assert assumption.why, assumption.name


def test_an_assumption_without_a_source_says_so() -> None:
    unsourced = [a for a in assumptions(Town()) if not a.sources]
    technical = {"households", "days"}
    for assumption in unsourced:
        assert "assumption" in assumption.why or assumption.name in technical, assumption.name


def test_every_source_is_used() -> None:
    used = {source for assumption in assumptions(Town()) for source in assumption.sources}
    assert used == set(SOURCES)


def test_the_range_that_is_tried_contains_the_default() -> None:
    for assumption in assumptions(Town()):
        if assumption.tried is not None:
            low, high = assumption.tried
            assert low <= assumption.value <= high, assumption.name


def test_every_kind_of_device_has_a_day_of_24_hours() -> None:
    for name, kind in KINDS.items():
        assert len(kind.hours) == 24, name


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        ({"households": 0}, "at least one home"),
        ({"days": 0}, "one day"),
        ({"household_size": (0.5, 0.4)}, "add up to 1"),
        ({"household_size": (1.5, -0.5)}, "must be shares"),
        ({"workplace_size": (0.5, 0.5)}, "four classes"),
        ({"mobile_only": 0.6, "shared_line": 0.6}, "more than 1"),
        ({"visits_per_day": -1.0}, "must not be negative"),
    ],
)
def test_impossible_towns_are_refused(wrong: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Town(**wrong)
