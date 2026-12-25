"""Compare the households that were found with the true ones.

A cookie without a true household (an office computer, a robot) belongs to nobody: every link to
it is a false one. It counts for precision, but there is nothing to find for it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass(frozen=True)
class Scores:
    """All values are shares between 0 and 1."""

    precision: float
    """Of all pairs of cookies put into one household, how many live in one home."""
    recall: float
    """Of all pairs of cookies that live in one home, how many were put into one household."""
    f1: float
    bcubed_precision: float
    """For the average cookie: which share of its household is right."""
    bcubed_recall: float
    """For the average cookie: which share of its home was found."""
    bcubed_f1: float
    exact: float
    """Homes with two or more cookies of which the whole set was found, and nothing else."""


def score(found: pl.DataFrame, truth: pl.DataFrame) -> Scores:
    """Both tables have the columns ``cookie`` and ``household``."""
    overlap = overlaps(found, truth)
    at_home = overlap.filter(pl.col("home").is_not_null())
    right = _pairs(at_home["both"])
    together = _pairs(overlap.group_by("household").agg(pl.col("both").sum())["both"])
    homes = at_home.group_by("home").agg(pl.col("both").sum())["both"]
    precision = right / together if together else 1.0
    recall = right / _pairs(homes) if _pairs(homes) else 1.0

    weight = at_home["both"].to_numpy()
    if weight.sum():
        bcubed_precision = float(np.average(weight / at_home["found"].to_numpy(), weights=weight))
        bcubed_recall = float(np.average(weight / at_home["true"].to_numpy(), weights=weight))
    else:
        bcubed_precision = bcubed_recall = 1.0
    several = int((homes >= 2).sum())
    return Scores(
        precision=precision,
        recall=recall,
        f1=harmonic(precision, recall),
        bcubed_precision=bcubed_precision,
        bcubed_recall=bcubed_recall,
        bcubed_f1=harmonic(bcubed_precision, bcubed_recall),
        exact=exact_homes(overlap).height / several if several else 1.0,
    )


def overlaps(found: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    """home, household, both, found, true: how many cookies each home shares with each household.

    ``found`` and ``true`` are the sizes of the household and of the home.
    """
    both = truth.select("cookie", home="household").join(
        found.select("cookie", "household"), on="cookie", how="left", validate="1:1"
    )
    if both["household"].null_count():
        raise ValueError(f"{both['household'].null_count()} cookies are in no household")
    return (
        both.group_by("home", "household")
        .agg(pl.len().cast(pl.Int64).alias("both"))
        .with_columns(
            pl.col("both").sum().over("household").alias("found"),
            pl.col("both").sum().over("home").alias("true"),
        )
        .sort("home", "household")
    )


def exact_homes(overlap: pl.DataFrame) -> pl.DataFrame:
    """The homes with two or more cookies that were found without a mistake."""
    return overlap.filter(
        pl.col("home").is_not_null(),
        pl.col("both") >= 2,
        pl.col("both") == pl.col("found"),
        pl.col("both") == pl.col("true"),
    )


def by_home_size(found: pl.DataFrame, truth: pl.DataFrame, homes: pl.DataFrame) -> pl.DataFrame:
    """people, homes, recall, exact: the results for homes with 1, 2, ... people."""
    overlap = overlaps(found, truth).filter(pl.col("home").is_not_null())
    per_home = (
        overlap.group_by("home")
        .agg(
            (pl.col("both") * (pl.col("both") - 1) / 2).sum().alias("right"),
            pl.col("true").first(),
            ((pl.col("both") == pl.col("true")) & (pl.col("both") == pl.col("found")))
            .any()
            .alias("exact"),
        )
        .filter(pl.col("true") >= 2)
        .join(homes.select(home="household", people="people"), on="home")
    )
    pairs = pl.col("true") * (pl.col("true") - 1) / 2
    return (
        per_home.group_by("people")
        .agg(
            pl.len().alias("homes"),
            (pl.col("right").sum() / pairs.sum()).alias("recall"),
            pl.col("exact").mean(),
        )
        .sort("people")
    )


def harmonic(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _pairs(sizes: pl.Series) -> float:
    return float((sizes * (sizes - 1) / 2).sum())
