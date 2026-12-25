"""The command line from start to end, and the files it writes."""

from __future__ import annotations

from pathlib import Path

import igraph as ig
import polars as pl
import pytest
from typer.testing import CliRunner

from samehome.cli import app
from samehome.files import find_table, read_table

RUN = CliRunner()


def run(*arguments: object) -> str:
    result = RUN.invoke(app, [str(argument) for argument in arguments])
    assert result.exit_code == 0, result.output
    return result.output


@pytest.fixture(scope="module")
def town(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("town")
    text = run("simulate", folder, "--homes", 200, "--days", 10, "--seed", 3)
    assert "200 homes over 10 days, seed 3" in text
    return folder


@pytest.fixture(scope="module")
def found(town: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("found")
    run("link", town / "events.parquet", folder, "--graph")
    return folder


def test_simulate_link_evaluate(town: Path, found: Path) -> None:
    cookies = pl.read_parquet(found / "cookies.parquet")
    assert set(cookies["cookie"]) == set(pl.read_parquet(town / "cookies.parquet")["cookie"])
    text = run("evaluate", found, town)
    assert "pairs of cookies" in text
    assert "homes found exactly" in text


def test_csv_gives_the_same_households_as_parquet(town: Path, found: Path, tmp_path: Path) -> None:
    run("simulate", tmp_path / "town", "--homes", 200, "--days", 10, "--seed", 3, "--format", "csv")
    run("link", tmp_path / "town" / "events.csv", tmp_path / "found", "--format", "csv")
    columns = ["cookie", "household", "device"]
    csv = find_table(tmp_path / "found", "cookies").select(columns).collect()
    parquet = find_table(found, "cookies").select(columns).collect()
    assert csv.equals(parquet)
    assert run("evaluate", tmp_path / "found", tmp_path / "town") == run("evaluate", found, town)


def test_the_graph_can_be_opened_by_other_tools(found: Path) -> None:
    graph = ig.Graph.Read_GraphML(str(found / "graph.graphml"))
    cookies, pairs = (pl.read_parquet(found / f"{name}.parquet") for name in ("cookies", "pairs"))
    assert graph.vcount() == cookies.height
    assert graph.ecount() == pairs.height
    assert graph.vs["cookie"] == cookies["cookie"].to_list()
    assert graph.vs["household"] == cookies["household"].to_list()
    assert graph.es["evidence"] == pytest.approx(pairs["evidence"].to_list())
    first = graph.es[0]
    ends = {graph.vs[first.source]["cookie"], graph.vs[first.target]["cookie"]}
    assert ends == set(pairs.select("cookie_a", "cookie_b").row(0))
    for edge in graph.es:
        same = graph.vs[edge.source]["household"] == graph.vs[edge.target]["household"]
        assert edge["inside"] == same


def test_settings_reach_the_method(town: Path, found: Path, tmp_path: Path) -> None:
    run("link", town / "events.parquet", tmp_path, "--crowd", 2, "--together", 0.9)
    strict = pl.read_parquet(tmp_path / "cookies.parquet")["household"].n_unique()
    assert strict > pl.read_parquet(found / "cookies.parquet")["household"].n_unique()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["link", "missing.parquet", "out"], "there is no file"),
        (["evaluate", "missing", "missing"], "there is no cookies.parquet"),
        (["link", "{events}", "out", "--crowd", "1"], "crowd must be at least 2"),
    ],
)
def test_a_mistake_is_explained_in_one_sentence(
    town: Path, arguments: list[str], message: str
) -> None:
    filled = [argument.format(events=town / "events.parquet") for argument in arguments]
    result = RUN.invoke(app, filled)
    assert result.exit_code == 2
    assert message in " ".join(result.output.replace("│", " ").split())


def test_other_files_are_refused(tmp_path: Path) -> None:
    (tmp_path / "log.txt").write_text("time,cookie\n")
    with pytest.raises(ValueError, match="expected"):
        read_table(tmp_path / "log.txt")
