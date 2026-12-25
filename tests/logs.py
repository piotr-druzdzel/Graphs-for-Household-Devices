"""Logs written by hand, for tests that need to know every page view."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta

import polars as pl

MONDAY = datetime(2026, 2, 2)

type View = tuple[float, float, str, str, str]
"""One page view: day (0 is a Monday), hour, cookie, kind, address."""


def make_log(views: Iterable[View]) -> pl.DataFrame:
    rows = [
        (MONDAY + timedelta(days=day, hours=hour), cookie, kind, address)
        for day, hour, cookie, kind, address in views
    ]
    schema = pl.Schema(
        {
            "time": pl.Datetime("ms"),
            "cookie": pl.String(),
            "kind": pl.String(),
            "address": pl.String(),
        }
    )
    return pl.DataFrame(rows, schema=schema, orient="row")
