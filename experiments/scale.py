"""Time and memory of ``link`` for growing logs, each run in a fresh process.

The log is read from a Parquet file, so reading is part of the time. The best of several runs
counts, because other programs only make a run slower. The times depend on the machine; the number
of pairs does not. The log of a million page views is also linked without the crowd limit.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ["POLARS_MAX_THREADS"] = "4"

import polars as pl

import common
from samehome import Settings, Town, simulate
from samehome.files import read_table, write_table
from samehome.linking import read_log

HOMES = (300, 1_500, 5_000, 15_000)
MILLION = 1_500  # homes that make about a million page views
NO_LIMIT = 1_000_000_000
REPEATS = 7

MEASURE = """
import json, resource, sys, time
from pathlib import Path
from samehome import Settings, link
from samehome.files import read_table
start = time.perf_counter()
link(read_table(Path(sys.argv[1])), Settings(crowd=int(sys.argv[2])))
seconds = time.perf_counter() - start
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
megabytes = peak / (1024 * 1024 if sys.platform == "darwin" else 1024)
print(json.dumps({"seconds": seconds, "megabytes": megabytes}))
"""


def processor() -> str:
    if sys.platform == "darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(command, capture_output=True, check=True, text=True).stdout.strip()
    if sys.platform == "linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def best_run(path: Path, crowd: int) -> dict[str, float]:
    command = [sys.executable, "-c", MEASURE, str(path), str(crowd)]
    runs = [
        json.loads(subprocess.run(command, capture_output=True, check=True, text=True).stdout)
        for _ in range(REPEATS)
    ]
    return {name: min(run[name] for run in runs) for name in ("seconds", "megabytes")}


def measure(homes: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "events.parquet"
        events = simulate(Town(households=homes), common.TEST_TOWNS[0]).events
        write_table(events, path)
        views, cookies = events.height, events["cookie"].n_unique()
        del events
        best = best_run(path, Settings().crowd)
        unlimited = best_run(path, NO_LIMIT) if homes == MILLION else None
        visitors = read_log(read_table(path)).seen.group_by("address", "day").len("n")["n"]
    pairs = visitors.cast(pl.Int64) * (visitors.cast(pl.Int64) - 1) // 2
    quiet = visitors <= Settings().crowd
    row: dict[str, Any] = {
        "homes": homes,
        "events": views,
        "cookies": cookies,
        **best,
        "meetings_with_limit": int(pairs.filter(quiet).sum()),
        "meetings_without_limit": int(pairs.sum()),
        "largest_crowd": int(visitors.max() or 0),  # type: ignore[arg-type]
    }
    if unlimited:
        row["without_limit"] = unlimited
    print(row, flush=True)
    return row


if __name__ == "__main__":
    machine = {"processor": processor(), "threads": pl.thread_pool_size()}
    common.save("scale", {"machine": machine, "runs": [measure(homes) for homes in HOMES]})
