"""What all experiments share: the towns, the ceiling, intervals, worker processes and files."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # four workers with one thread each

import polars as pl

from samehome import Simulation
from samehome.linking import DayLog, Labels
from samehome.metrics import Scores, score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
IMAGES = ROOT / "images"

# Settings are chosen on one town and measured on others. The command line starts with town 2,
# which belongs to neither.
TUNING_TOWN = 1
TEST_TOWNS = tuple(range(101, 111))
WORKERS = min(4, os.cpu_count() or 1)

# Student's t for a two-sided 95% interval, by the number of towns.
T95 = {3: 4.303, 5: 2.776, 10: 2.262}


def in_parallel[Job, Result](work: Callable[[Job], Result], jobs: Iterable[Job]) -> list[Result]:
    """Results in the order of the jobs."""
    with ProcessPoolExecutor(WORKERS) as pool:
        return list(pool.map(work, jobs))


def as_found(log: DayLog, labels: Labels) -> pl.DataFrame:
    return log.cookies.select("cookie").with_columns(household=pl.Series(labels))


def grade(log: DayLog, labels: Labels, simulation: Simulation) -> Scores:
    return score(as_found(log, labels), simulation.cookies)


def ceiling(simulation: Simulation, lines: Sequence[str]) -> Scores:
    """The best possible result if only home lines of these types can be told apart.

    It knows at every moment which home held which address, so it finds every cookie that was
    seen at least once at its own home. A cookie that was never seen there stays alone.
    """
    at_home = (
        simulation.events.with_columns(simulation.through_home)
        .join(simulation.cookies.select("cookie", "household"), on="cookie")
        .join(simulation.homes.select("household", "line"), on="household")
        .filter(pl.col("through_home") == pl.col("household"), pl.col("line").is_in(lines))
        .select("cookie")
        .unique()
        .with_columns(known=pl.lit(True))
    )
    alone = pl.int_range(pl.len()) + simulation.homes.height
    found = simulation.cookies.join(at_home, on="cookie", how="left", maintain_order="left").select(
        "cookie", pl.when(pl.col("known")).then("household").otherwise(alone)
    )
    return score(found, simulation.cookies)


def summary(values: Sequence[float]) -> dict[str, float]:
    """Mean over the towns and half the width of its 95% interval."""
    mean = sum(values) / len(values)
    spread = math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))
    return {"mean": mean, "plus_minus": T95[len(values)] * spread / math.sqrt(len(values))}


def summaries(rows: Sequence[Mapping[str, float]]) -> dict[str, dict[str, float]]:
    return {name: summary([row[name] for row in rows]) for name in rows[0]}


def save(name: str, content: Any) -> None:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(_rounded(content), indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")


def load(name: str) -> Any:
    return json.loads((RESULTS / f"{name}.json").read_text())


def _rounded(content: Any) -> Any:
    if isinstance(content, float):
        return round(content, 5)
    if isinstance(content, Mapping):
        return {str(key): _rounded(value) for key, value in content.items()}
    if isinstance(content, (list, tuple)):
        return [_rounded(value) for value in content]
    return content
