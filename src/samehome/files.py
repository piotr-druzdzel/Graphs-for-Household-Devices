"""Tables as Parquet or CSV, and the graph in a format that Gephi, Cytoscape and yEd can open."""

from __future__ import annotations

from pathlib import Path

import igraph as ig
import polars as pl

from samehome.linking import Links

FORMATS = ("parquet", "csv")


def read_table(path: Path) -> pl.LazyFrame:
    """Open a table without loading it; the ending of the file name decides about the format."""
    if not path.exists():
        raise FileNotFoundError(f"there is no file {path}")
    if path.suffix == ".parquet":
        return pl.scan_parquet(path)
    if path.suffix == ".csv":
        return pl.scan_csv(path, try_parse_dates=True)
    raise ValueError(f"{path.name}: expected a .parquet or a .csv file")


def find_table(folder: Path, name: str) -> pl.LazyFrame:
    """The table ``name`` of a folder, in whichever format it was written."""
    for ending in FORMATS:
        if (folder / f"{name}.{ending}").exists():
            return read_table(folder / f"{name}.{ending}")
    raise FileNotFoundError(f"there is no {name}.parquet or {name}.csv in {folder}")


def write_table(table: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        table.write_csv(path)
    else:
        table.write_parquet(path)


def write_graph(links: Links, path: Path) -> None:
    """Cookies are the nodes, and two cookies that met at a quiet place are connected.

    ``inside`` tells links within a household from the links that were judged to be false.
    """
    cookies = links.cookies
    number = cookies.select("cookie", "household").with_row_index("node")
    a = links.pairs.select(cookie="cookie_a").join(
        number, on="cookie", how="left", maintain_order="left"
    )
    b = links.pairs.select(cookie="cookie_b").join(
        number, on="cookie", how="left", maintain_order="left"
    )
    graph = ig.Graph(
        n=cookies.height, edges=list(zip(a["node"].to_list(), b["node"].to_list(), strict=True))
    )
    for name in ("cookie", "kind", "household", "device", "days"):
        graph.vs[name] = cookies[name].to_list()
    for name in ("days_met", "days_expected", "evidence"):
        graph.es[name] = links.pairs[name].to_list()
    graph.es["inside"] = (a["household"] == b["household"]).to_list()
    path.parent.mkdir(parents=True, exist_ok=True)
    graph.write_graphml(str(path))
