"""Write the generated parts of the README and the list of assumptions.

Tables and the example session stand between two markers in the README. Their text comes from the
files in results/, from the settings of the town and from running the program, never from memory.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Sequence
from itertools import groupby
from pathlib import Path

import polars as pl

import common
from samehome import Town, simulate
from samehome.town import SOURCES, Assumption, assumptions

README = common.ROOT / "README.md"
ASSUMPTIONS = common.ROOT / "docs" / "assumptions.md"

SESSION = (
    "samehome simulate data/town",
    "samehome link data/town/events.parquet data/found --graph",
    "samehome evaluate data/found data/town",
)


def percent(share: float, digits: int = 0) -> str:
    return f"{share:.{digits}%}"


def table(head: Sequence[str], rows: Iterable[Sequence[str]], numbers: int) -> str:
    """A Markdown table whose last ``numbers`` columns are aligned to the right."""
    words = len(head) - numbers
    lines = [head, ["---"] * words + ["---:"] * numbers, *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


# ------------------------------------------------------------------------ blocks of the README


def log_sample() -> str:
    """A few lines of the log, from one evening."""
    events = simulate(Town(households=300, days=1), common.TUNING_TOWN).events
    rows = events.filter(pl.col("time").dt.hour() == 20).head(4)
    return table(
        ["time", "cookie", "kind", "address"],
        [
            [f"{time:%Y-%m-%d %H:%M:%S}", f"`{cookie}`", kind, f"`{address}`"]
            for time, cookie, kind, address in rows.iter_rows()
        ],
        numbers=0,
    )


LEFT_OUT = {
    "no crowd limit": ("the crowd limit", "everybody in one mobile network looks like one home"),
    "single links": (
        "groups: every good link counts on its own",
        "one false link is enough to merge two homes",
    ),
    "no days": (
        "days: an address counts once in four weeks",
        "an address that moves on to another home connects the two",
    ),
    "a fixed number of days": (
        "the comparison with the days online",
        "a few chance meetings are enough to link two busy strangers",
    ),
    "best groups, not links": ("the office rule", "small offices look like homes"),
}


def ablation() -> str:
    methods, gain = common.load("methods")["methods"], common.load("methods")["gain"]
    rows = [["nothing: the full method", f"{methods['full method']['f1']['mean']:.3f}", "", ""]]
    rows += [
        [what, f"{methods[name]['f1']['mean']:.3f}", f"{-gain[name]['mean']:+.3f}", why]
        for name, (what, why) in LEFT_OUT.items()
    ]
    head = ["Left out", "F1", "Change", "What goes wrong"]
    return "\n".join(
        f"| {' | '.join(line)} |" for line in [head, ["---", "---:", "---:", "---"], *rows]
    )


def home_size() -> str:
    rows = common.load("methods")["home_size"]
    return table(
        ["People", "Homes per town", "True pairs found", "Homes found exactly"],
        [
            [
                "6 or more" if people == "6" else people,
                f"{row['homes']['mean']:.0f}",
                percent(row["recall"]["mean"]),
                percent(row["exact"]["mean"]),
            ]
            for people, row in rows.items()
        ],
        numbers=3,
    )


def signals() -> str:
    results = common.load("methods")
    rows = {
        "nothing, only this log": results["methods"]["full method"],
        "the type of network behind every address": results["signals"]["network type"],
        "the source port, where carriers give every customer a fixed block of ports": results[
            "signals"
        ]["port blocks"],
    }
    return table(
        ["What the server also knows", "Precision", "Recall", "F1"],
        [
            [name, *(f"{row[score]['mean']:.3f}" for score in ("precision", "recall", "f1"))]
            for name, row in rows.items()
        ],
        numbers=3,
    )


def strongest_assumptions(count: int = 5) -> str:
    changes = common.load("conditions")["assumptions"]
    known = {assumption.name: assumption for assumption in assumptions(Town())}
    order = sorted(changes, key=lambda name: -max(abs(end["mean"]) for end in changes[name]))
    rows = []
    for name in order[:count]:
        low, high = changes[name]
        assumption = known[name]
        rows.append(
            [
                assumption.meaning,
                written(assumption, assumption.value),
                f"{written(assumption, low['value'])} to {written(assumption, high['value'])}",
                f"{low['mean']:+.3f} to {high['mean']:+.3f}",
            ]
        )
    return table(["Assumption", "Value", "Tried", "F1 changes by"], rows, numbers=3)


MEASURED = {
    "phone_views_on_wifi": ("page views of phones that use Wi-Fi", "wifi-share", True, 0),
    "cookies_per_device": ("cookies per device in a month", "cookie-deletion", True, 1),
    "one_address": ("computers with one address in a month", "cookie-deletion", False, 0),
    "over_25_addresses": (
        "computers with more than 25 addresses in a month",
        "cookie-deletion",
        False,
        0,
    ),
    "addresses_per_computer": ("addresses per computer in a month", "cookie-deletion", False, 1),
    "recipe_matched": ("homes matched by the published recipe", "recipe", False, 0),
    "recipe_precision": ("precision of the published recipe, per home", "recipe", False, 0),
    "recipe_recall": ("recall of the published recipe, per home", "recipe", False, 0),
}


def realism() -> str:
    results = common.load("realism")
    source = {
        "wifi-share": "Ofcom, 2020",
        "cookie-deletion": "comScore, 2007",
        "recipe": "KDD 2017",
    }
    rows = []
    for name, (what, where, used, digits) in MEASURED.items():
        row = results[name]
        values = (row["town"]["mean"], row["measured"])
        shown = [f"{v:.{digits}f}" if max(values) > 1 else percent(v) for v in values]
        rows.append([what, source[where], "yes" if used else "no", *shown])
    head = ["What", "Source", "Used to set up the town", "Town", "Measured"]
    return table(head, rows, numbers=2)


IDEAS = {
    "weaker when crowded": (
        "let a meeting count less when more cookies are present",
        "gains a little, but finds fewer homes exactly",
    ),
    "devices first": (
        "join old and new cookies first, then look for households again",
        "too little for a second pass",
    ),
    "split crowds": (
        "use crowded addresses if two devices move between them together",
        "pays off in large towns only, see below",
    ),
    "modularity": (
        "modularity, the usual measure for groups in a graph",
        "worse: it compares with the whole graph instead of the days of a pair",
    ),
}


def ideas() -> str:
    results = common.load("methods")
    head = ["Idea", "F1", "Change", "Homes found exactly", "Verdict"]
    rows = [
        [
            what,
            f"{results['methods'][name]['f1']['mean']:.3f}",
            f"{-results['gain'][name]['mean']:+.3f}",
            percent(results["methods"][name]["exact"]["mean"], 1),
            verdict,
        ]
        for name, (what, verdict) in IDEAS.items()
    ]
    line = ["---", "---:", "---:", "---:", "---"]
    return "\n".join(f"| {' | '.join(row)} |" for row in [head, line, *rows])


def session() -> str:
    """Run the program in an empty folder and show what it prints."""
    programs = Path(sys.executable).parent
    # The experiments give every process one thread. Users of the program have no such limit.
    environment = {k: v for k, v in os.environ.items() if k != "POLARS_MAX_THREADS"}
    lines = ["```console"]
    with tempfile.TemporaryDirectory() as folder:
        for command in SESSION:
            program, *arguments = shlex.split(command)
            result = subprocess.run(
                [programs / program, *arguments],
                cwd=folder,
                env=environment,
                capture_output=True,
                check=True,
                text=True,
            )
            lines += [f"$ uv run {command}", result.stdout.rstrip(), ""]
    return "\n".join([*lines[:-1], "```"])


BLOCKS: dict[str, Callable[[], str]] = {
    "log": log_sample,
    "ablation": ablation,
    "home-size": home_size,
    "signals": signals,
    "assumptions": strongest_assumptions,
    "realism": realism,
    "ideas": ideas,
    "session": session,
}


def block(text: str, name: str) -> tuple[int, int]:
    """Where the content of a generated block starts and ends."""
    found = re.search(
        rf"<!-- BEGIN generated:{name} -->\n(.*?)<!-- END generated:{name} -->", text, re.S
    )
    if found is None:
        raise ValueError(f"the README has no block {name!r}")
    return found.span(1)


def fill(text: str) -> str:
    for name, content in BLOCKS.items():
        start, end = block(text, name)
        text = f"{text[:start]}{content()}\n{text[end:]}"
    return text


# ----------------------------------------------------------------------- the list of assumptions


def written(assumption: Assumption, value: object) -> str:
    """Shares as percentages, everything else as it is."""
    if isinstance(value, tuple):
        return ", ".join(written(assumption, part) for part in value)
    if isinstance(value, (int, float)) and assumption.meaning.startswith("share of"):
        return f"{100 * value:.3g}%"
    return f"{value:,g}" if isinstance(value, (int, float)) else str(value)


def assumptions_page() -> str:
    lines = [
        "# The assumptions behind the simulated town",
        "",
        "This page is generated from [`src/samehome/town.py`](../src/samehome/town.py) by "
        "`experiments/document.py`. *Tried* is the range from which the sensitivity check in "
        "`experiments/conditions.py` draws. The word assumption in the last column means that "
        "the value is a guess without a public source.",
    ]
    for group, members in groupby(assumptions(Town()), key=lambda assumption: assumption.group):
        lines += ["", f"## {group}", ""]
        rows = []
        for assumption in members:
            tried = assumption.tried
            numbers = [list(SOURCES).index(source) + 1 for source in assumption.sources]
            rows.append(
                [
                    f"`{assumption.name}`",
                    written(assumption, assumption.value),
                    " to ".join(written(assumption, end) for end in tried) if tried else "",
                    assumption.meaning,
                    " ".join([assumption.why, *(f"[{number}]" for number in numbers)]),
                ]
            )
        lines.append(table(["Setting", "Value", "Tried", "Meaning", "Why"], rows, numbers=0))
    lines += ["", "## Sources", ""]
    lines += [f"{number}. {source}" for number, source in enumerate(SOURCES.values(), start=1)]
    return "\n".join(lines) + "\n"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(text)
    print(f"wrote {path.relative_to(common.ROOT)}")


if __name__ == "__main__":
    write(README, fill(README.read_text()))
    write(ASSUMPTIONS, assumptions_page())
