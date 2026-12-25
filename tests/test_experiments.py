"""The stored results belong to this code: settings, scores, pictures."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

import charts
import common
import conditions
import draw
import pictures
from ideas import ABLATIONS, IDEAS
from methods import FULL, LADDER, RIVALS, Method
from samehome import Links, Settings, Simulation, Town, link, score, simulate
from samehome.linking import read_log

METHODS = (*LADDER, *RIVALS, *ABLATIONS, *IDEAS)
OWN_LINES = ("daily", "weekly", "lasting")


@pytest.fixture(scope="module")
def test_town() -> Simulation:
    return simulate(Town(), common.TEST_TOWNS[0])


@pytest.fixture(scope="module")
def found(test_town: Simulation) -> Links:
    return link(test_town.events)


def test_the_defaults_of_the_package_are_the_tuned_settings() -> None:
    choice = common.load("tuning")[FULL.name]["choice"]
    assert Settings(**choice) == Settings()


def test_a_stored_score_can_be_repeated(test_town: Simulation, found: Links) -> None:
    stored = common.load("methods")["full_f1_by_town"][str(common.TEST_TOWNS[0])]
    assert score(found.cookies, test_town.cookies).f1 == pytest.approx(stored, abs=1e-5)


def test_the_experiments_and_the_package_use_the_same_method(
    test_town: Simulation, found: Links
) -> None:
    log = read_log(test_town.events)
    labels = FULL.rule(log, **common.load("tuning")[FULL.name]["choice"])
    assert labels.tolist() == found.cookies["household"].to_list()


@pytest.mark.parametrize("method", METHODS, ids=lambda method: method.name)
def test_every_method_gives_every_cookie_a_household(
    method: Method, small_town: Simulation
) -> None:
    log = read_log(small_town.events)
    first_choice = next(method.grid())
    assert len(method.rule(log, **first_choice)) == log.cookies.height


def test_every_method_was_tuned_and_measured() -> None:
    names = {method.name for method in METHODS}
    assert set(common.load("tuning")) == names
    assert set(common.load("methods")["methods"]) == names


def test_no_tuned_setting_lies_at_the_edge_of_its_grid() -> None:
    """A best value at the edge would mean that the grid was too small."""
    tuning = common.load("tuning")
    natural = {  # nothing lies beyond these
        ("quiet addresses only", "crowd"),  # two cookies are the fewest that can meet
        ("published recipe, tuned", "threshold"),  # no threshold at all
        ("split crowds", "lag"),  # one day is the shortest step
        ("single links", "office_share"),  # the value of the full method, not tuned
    }
    for method in METHODS:
        for name, values in method.choices.items():
            if (method.name, name) not in natural:
                chosen = tuning[method.name]["choice"][name]
                assert min(values) < chosen < max(values), (method.name, name, chosen)


def test_the_ceiling_makes_no_mistake_and_is_above_the_method(
    test_town: Simulation, found: Links
) -> None:
    ceiling = common.ceiling(test_town, OWN_LINES)
    assert ceiling.precision == 1
    assert ceiling.f1 > score(found.cookies, test_town.cookies).f1


def test_the_shares_of_found_and_missed_pairs_add_up() -> None:
    results = common.load("methods")
    for part in ("pairs", "wrong_pairs"):
        assert sum(row["mean"] for row in results[part].values()) == pytest.approx(1, abs=0.001)


def test_an_interval_by_hand() -> None:
    """Mean 2, standard deviation 1, three values: 4.303 / sqrt(3)."""
    assert common.summary([1, 2, 3]) == {"mean": 2, "plus_minus": pytest.approx(2.4843, abs=1e-4)}


def test_random_towns_are_possible_towns() -> None:
    rng = np.random.default_rng(0)
    towns = [conditions.random_town(rng) for _ in range(50)]
    assert len({town.visits_per_day for town in towns}) == 50
    for town in towns:
        dataclasses.replace(town)  # checks all settings once more


def test_every_chart_can_be_drawn_from_the_stored_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.setattr(common, "IMAGES", tmp_path / "images")
    draw.style()
    for chart in (
        charts.steps,
        charts.days,
        charts.disturbances,
        charts.random_towns,
        charts.scale,
    ):
        chart()
    names = {path.stem for path in (tmp_path / "images").iterdir()}
    assert names == {"steps", "days", "disturbances", "random-towns", "scale"}


def test_the_pictures_show_parts_that_exist(
    test_town: Simulation, found: Links, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.setattr(common, "IMAGES", tmp_path / "images")
    draw.style()
    pictures.main_picture(test_town, found)
    pictures.failures(test_town, found)
    assert {path.stem for path in (tmp_path / "images").iterdir()} == {"homes", "failures"}
