"""The command line: ``samehome simulate``, ``samehome link`` and ``samehome evaluate``."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from samehome.files import find_table, read_table, write_graph, write_table
from samehome.linking import DEFAULTS, Settings, link
from samehome.metrics import by_home_size, score
from samehome.simulation import simulate
from samehome.town import Town

app = typer.Typer(
    no_args_is_help=True, add_completion=False, help="Which devices live in the same home?"
)


class Format(StrEnum):
    parquet = "parquet"
    csv = "csv"


FormatOption = Annotated[Format, typer.Option("--format", help="File format of the tables.")]


@contextmanager
def _plain_errors() -> Iterator[None]:
    """A mistake in the input ends with one sentence, not with a traceback."""
    try:
        yield
    except (ValueError, FileNotFoundError) as error:
        raise typer.BadParameter(str(error)) from None


@app.command("simulate")
def simulate_command(
    out: Annotated[Path, typer.Argument(help="Folder for the log and the truth.")],
    homes: Annotated[int, typer.Option(min=1, help="Homes in the town.")] = Town().households,
    days: Annotated[int, typer.Option(min=1, help="Days of log.")] = Town().days,
    seed: Annotated[int, typer.Option(min=0, help="Every seed gives another town.")] = 2,
    fmt: FormatOption = Format.parquet,
) -> None:
    """Simulate a town and write its server log, together with who really lives where."""
    with _plain_errors():
        town = simulate(Town(households=homes, days=days), seed)
    tables = {
        "events": town.events,
        "cookies": town.cookies,
        "homes": town.homes,
        "addresses": town.addresses,
    }
    for name, table in tables.items():
        write_table(table, out / f"{name}.{fmt}")
    typer.echo(f"{homes:,} homes over {days} days, seed {seed}")
    typer.echo(
        f"{town.events.height:,} page views, {town.cookies.height:,} cookies, "
        f"{town.addresses.height:,} addresses"
    )
    typer.echo(f"log: {out / f'events.{fmt}'}   truth: {', '.join(list(tables)[1:])}")


@app.command("link")
def link_command(
    log: Annotated[Path, typer.Argument(help="Log with the columns time, cookie, kind, address.")],
    out: Annotated[Path, typer.Argument(help="Folder for the results.")],
    crowd: Annotated[
        int, typer.Option(help="Most cookies per address and day that can be one home.")
    ] = DEFAULTS.crowd,
    together: Annotated[
        float, typer.Option(help="Share of their common days on which devices of a home meet.")
    ] = DEFAULTS.together,
    office_share: Annotated[
        float, typer.Option(help="An address with less use in free time is an office.")
    ] = DEFAULTS.office_share,
    graph: Annotated[bool, typer.Option("--graph", help="Also write graph.graphml.")] = False,
    fmt: FormatOption = Format.parquet,
) -> None:
    """Find the households in a log."""
    start = time.perf_counter()
    with _plain_errors():
        settings = Settings(crowd=crowd, together=together, office_share=office_share)
        found = link(read_table(log), settings)
    seconds = time.perf_counter() - start
    write_table(found.cookies, out / f"cookies.{fmt}")
    write_table(found.pairs, out / f"pairs.{fmt}")
    if graph:
        write_graph(found, out / "graph.graphml")

    sizes = found.cookies.group_by("household").agg(
        pl.len().alias("cookies"), pl.col("device").n_unique().alias("devices")
    )
    several = sizes.filter(pl.col("cookies") > 1)
    places = found.places
    typer.echo(f"{found.cookies.height:,} cookies, linked in {seconds:.2f} s")
    typer.echo(
        f"places (an address on one day): {places['used']:,} used, "
        f"{places['one cookie only']:,} with one cookie, {places['crowded']:,} too crowded, "
        f"{places['offices']:,} in offices"
    )
    typer.echo(f"{found.pairs.height:,} pairs of cookies met")
    typer.echo(
        f"{several.height:,} households with {several['cookies'].sum():,} cookies "
        f"on {several['devices'].sum():,} devices"
    )
    typer.echo(f"{sizes.height - several.height:,} cookies stay alone")


@app.command("evaluate")
def evaluate_command(
    found: Annotated[Path, typer.Argument(help="Folder written by 'samehome link'.")],
    town: Annotated[Path, typer.Argument(help="Folder written by 'samehome simulate'.")],
) -> None:
    """Compare the households that were found with the true ones."""
    with _plain_errors():
        households = find_table(found, "cookies").select("cookie", "household").collect()
        truth = find_table(town, "cookies").select("cookie", "household").collect()
        homes = find_table(town, "homes").collect()
        result = score(households, truth)
    typer.echo(f"{'':<26}precision  recall     F1")
    rows = {
        "pairs of cookies": (result.precision, result.recall, result.f1),
        "average cookie (B-cubed)": (
            result.bcubed_precision,
            result.bcubed_recall,
            result.bcubed_f1,
        ),
    }
    for name, (precision, recall, f1) in rows.items():
        typer.echo(f"{name:<26}{precision:>9.3f}{recall:>8.3f}{f1:>7.3f}")
    typer.echo(f"{'homes found exactly':<26}{result.exact:>9.1%}")
    typer.echo("")
    typer.echo("people   homes   pairs found   found exactly")
    for row in by_home_size(households, truth, homes).iter_rows(named=True):
        typer.echo(
            f"{row['people']:>6}{row['homes']:>8}{row['recall']:>14.1%}{row['exact']:>16.1%}"
        )
