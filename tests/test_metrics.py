"""The metrics against a slow and obvious implementation."""

from __future__ import annotations

from itertools import combinations

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from samehome import Scores, score
from samehome.metrics import by_home_size

type Pairs = set[tuple[int, int]]

# For every cookie: the household that was found, and the true home or None for nobody's.
answers = st.lists(
    st.tuples(st.integers(0, 6), st.none() | st.integers(0, 6)), min_size=1, max_size=25
)
homes_only = st.lists(st.tuples(st.integers(0, 6), st.integers(0, 6)), min_size=1, max_size=25)


def table(labels: list[int] | list[int | None]) -> pl.DataFrame:
    names = [f"cookie {number}" for number in range(len(labels))]
    return pl.DataFrame({"cookie": names, "household": pl.Series(labels, dtype=pl.Int64)})


def scores(answer: list[tuple[int, int | None]]) -> Scores:
    return score(table([found for found, _ in answer]), table([true for _, true in answer]))


def harmonic(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


@given(answers)
def test_pairs_and_exact_homes_by_brute_force(answer: list[tuple[int, int | None]]) -> None:
    numbers = range(len(answer))
    linked = {pair for pair in combinations(numbers, 2) if answer[pair[0]][0] == answer[pair[1]][0]}
    true = {
        (a, b)
        for a, b in combinations(numbers, 2)
        if answer[a][1] is not None and answer[a][1] == answer[b][1]
    }
    result = scores(answer)
    precision = len(linked & true) / len(linked) if linked else 1.0
    recall = len(linked & true) / len(true) if true else 1.0
    assert result.precision == pytest.approx(precision)
    assert result.recall == pytest.approx(recall)
    assert result.f1 == pytest.approx(harmonic(precision, recall))

    def members(side: int) -> set[frozenset[int]]:
        labels = {row[side] for row in answer} - {None}
        return {frozenset(n for n in numbers if answer[n][side] == label) for label in labels}

    several = {home for home in members(1) if len(home) > 1}
    exact = len(several & members(0)) / len(several) if several else 1.0
    assert result.exact == pytest.approx(exact)


@given(answers)
def test_bcubed_by_brute_force(answer: list[tuple[int, int | None]]) -> None:
    precisions, recalls = [], []
    for found, true in answer:
        if true is None:
            continue
        household = [row for row in answer if row[0] == found]
        home = [row for row in answer if row[1] == true]
        both = [row for row in household if row[1] == true]
        precisions.append(len(both) / len(household))
        recalls.append(len(both) / len(home))
    result = scores(answer)
    if precisions:
        assert result.bcubed_precision == pytest.approx(sum(precisions) / len(precisions))
        assert result.bcubed_recall == pytest.approx(sum(recalls) / len(recalls))
    assert result.bcubed_f1 == pytest.approx(
        harmonic(result.bcubed_precision, result.bcubed_recall)
    )


@given(homes_only)
def test_precision_and_recall_change_places_when_the_tables_do(
    answer: list[tuple[int, int]],
) -> None:
    there = score(table([a for a, _ in answer]), table([b for _, b in answer]))
    back = score(table([b for _, b in answer]), table([a for a, _ in answer]))
    assert there.precision == pytest.approx(back.recall)
    assert there.bcubed_precision == pytest.approx(back.bcubed_recall)
    assert there.f1 == pytest.approx(back.f1)


@given(answers)
def test_every_score_is_a_share(answer: list[tuple[int, int | None]]) -> None:
    for name, value in vars(scores(answer)).items():
        assert 0 <= value <= 1, name


def test_the_truth_itself_is_perfect() -> None:
    truth = table([0, 0, 1, 1, 1, 2])
    assert set(vars(score(truth, truth)).values()) == {1.0}


def test_a_link_to_a_robot_is_wrong_but_a_missed_robot_is_not() -> None:
    home_and_robot = scores([(0, 0), (0, 0), (0, None)])
    assert home_and_robot.precision == pytest.approx(1 / 3)
    assert home_and_robot.exact == 0
    assert scores([(0, 0), (0, 0), (1, None)]).f1 == 1


def test_two_robots_in_one_household_are_a_mistake_too() -> None:
    assert scores([(0, None), (0, None)]).precision == 0


def test_a_cookie_that_is_missing_from_the_result_is_an_error() -> None:
    with pytest.raises(ValueError, match="no household"):
        score(table([0, 0]), table([0, 0, 1]))


def test_results_by_the_size_of_the_home() -> None:
    found = table([0, 0, 1, 2, 2, 2])
    truth = table([0, 0, 0, 1, 1, 1])
    homes = pl.DataFrame({"household": [0, 1], "people": [1, 4]})
    rows = by_home_size(found, truth, homes).rows()
    assert rows == [(1, 1, pytest.approx(1 / 3), 0.0), (4, 1, 1.0, 1.0)]
