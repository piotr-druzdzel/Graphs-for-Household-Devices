"""Every number in the README comes from results/, and every command and file in it exists.

``CLAIMS`` holds the phrases with numbers, built from the results. The guard test removes them
from the text and fails if a number is left over that nothing stands behind.
"""

from __future__ import annotations

import contextlib
import re
from pathlib import Path
from typing import Any

import pytest

import common
import document
import tune
from logs import make_log
from samehome import Settings, Town, link
from samehome.linking import OFFICE_VIEWS
from samehome.town import assumptions

README = document.README.read_text()
METHODS: Any = common.load("methods")
CONDITIONS: Any = common.load("conditions")
SCALE: Any = common.load("scale")

FULL = METHODS["methods"]["full method"]
RUNS = SCALE["runs"]
LARGEST = RUNS[-1]
MILLION = next(run for run in RUNS if run["events"] >= 1e6)
ALL = list(assumptions(Town()))
RANGED = [assumption for assumption in ALL if assumption.tried is not None]
SOURCED = [assumption for assumption in ALL if assumption.sources]
GUESSED = [a for a in ALL if not a.sources and a.name not in ("households", "days")]
DEFAULTS = Settings()
TIMES = "\N{MULTIPLICATION SIGN}"


def percent(row: Any) -> str:
    return f"{row['mean']:.0%}"


def f1(row: Any, digits: int = 3) -> str:
    return f"{row['f1']['mean']:.{digits}f}"


def after(days: int, method: str, score: str = "f1", digits: int = 2) -> str:
    return f"{CONDITIONS['days'][str(days)][method][score]['mean']:.{digits}f}"


def size(homes: int, method: str) -> str:
    return f"{CONDITIONS['town_size'][str(homes)][method]['mean']:.3f}"


def example(met: int) -> float:
    """The evidence of a phone (14 of 28 days) and a laptop (10 days) that met on some days."""
    phone = [(day, 20, "phone", "phone", "home") for day in range(14)]
    laptop = [
        (day, 20, "laptop", "laptop", "home" if day < 14 else "away")
        for day in range(14 - met, 24 - met)
    ]
    others = [(day, 20, "someone", "tv", "elsewhere") for day in range(28)]
    pair = link(make_log([*phone, *laptop, *others])).pairs.row(0, named=True)
    assert (pair["days_met"], pair["days_expected"]) == (met, 5)
    return float(pair["evidence"])


def claims() -> list[str]:
    methods, signals, ceilings = (METHODS[part] for part in ("methods", "signals", "ceilings"))
    pairs, wrong, devices = (METHODS[part] for part in ("pairs", "wrong_pairs", "devices"))
    starts, towns = METHODS["random_starts"], CONDITIONS["random_towns"]
    mine = [town["full method"] for town in towns]
    margins = [
        town["full method"] - max(value for name, value in town.items() if name != "full method")
        for town in towns
    ]
    visits = {row["value"]: row["mean"] for row in CONDITIONS["assumptions"]["visits_per_day"]}
    kept = CONDITIONS["days_if_cookies_were_kept"]["56"]["full method"]["f1"]["mean"]
    lengths = sorted(map(int, CONDITIONS["days"]))
    crowd = LARGEST["largest_crowd"]
    removed = 1 - LARGEST["meetings_with_limit"] / LARGEST["meetings_without_limit"]
    assert example(met=4) == pytest.approx(3)
    assert tuple(visits) == (0.5, 5.0)
    assert Town().visits_per_day == 2
    return [
        # In short
        f"puts {percent(METHODS['largest_group'])} of them into a single group",
        f"{percent(FULL['precision'])} are right",
        f"finds {percent(FULL['recall'])} of all true ones (F1 {f1(FULL)})",
        f"at every moment would give {f1(ceilings['this log'])}",
        f"F1 reaches {after(7, 'full method')} after seven days",
        f"F1 could rise to {f1(signals['port blocks'], 2)}",
        # No single step is enough
        f"finds {percent(methods['same address, same day']['recall'])} of the true pairs",
        f"it reaches {f1(methods['published recipe'])} here, "
        f"and {f1(methods['published recipe, tuned'])} after it was tuned",
        # A found household is mostly right, but often incomplete
        f"{percent(FULL['bcubed_precision'])} of its household is right, "
        f"but only {percent(FULL['bcubed_recall'])} of its home was found",
        f"{percent(FULL['exact'])} were found without any mistake",
        f"right in {100 * FULL['precision']['mean']:.0f} of 100 cases",
        f"{100 - 100 * FULL['recall']['mean']:.0f} of 100 true pairs stay unlinked",
        f"{devices['cookies']['mean']:.1f} cookies on average",
        f"counts {devices['devices_found']['mean']:.1f} devices",
        f"the truth is {devices['devices_true']['mean']:.1f}",
        f"{percent(wrong['VPNs'])} of them come from VPNs "
        f"and {percent(wrong['visits to other homes'])} from visits",
        f"{percent(pairs['no_own_address'])} are missing because the home",
        f"{percent(pairs['never_at_home'])} because a cookie was never seen at home",
        f"only {percent(pairs['too_few_meetings'])} because the two met too rarely",
        # One week of log is enough
        f"the days of log from {lengths[0]} to {lengths[-1]}",
        f"rises to {after(7, 'full method')} after one week",
        f"({after(1, 'favourite address', digits=3)} against {after(1, 'full method', digits=3)})",
        f"from {after(1, 'full method', 'precision')} on the first day "
        f"to {after(56, 'full method', 'precision')} after eight weeks",
        f"from {after(7, 'full method', 'recall')} after one week "
        f"to {after(56, 'full method', 'recall')}",
        f"keep growing and level off at {kept:.2f}",
        f"falls from {after(1, 'favourite address', 'precision')} "
        f"to {after(56, 'favourite address', 'precision')}",
        # Homes without an address of their own cost most
        f"{100 * CONDITIONS['without']['home addresses that change']['mean']:.1f} points",
        # The ranking holds in other towns, the level does not
        f"F1 in {len(towns)} towns",
        f"First, {len(towns)} towns were drawn in which {len(RANGED)} assumptions change",
        f"from {min(mine):.2f} to {max(mine):.2f}",
        f"in all {sum(margin > 0 for margin in margins)} towns",
        f"in the closest case by {min(margins):.3f}",
        f"only {common.load('realism')['recipe_recall']['measured']:.0%} in the panel",
        # A million page views
        f"logs of {RUNS[0]['events'] / 1e6:.1f} to {LARGEST['events'] / 1e6:.1f} million",
        f"one address with {crowd} cookies on one day holds {crowd * (crowd - 1) // 2:,} pairs",
        f"removes {removed:.0%} of all meetings",
        f"On a laptop ({SCALE['machine']['processor']}, four threads), "
        f"{LARGEST['events'] / 1e6:.1f} million page views take less than three seconds "
        "and less than 2 GB",
        # How it works
        f"more than {DEFAULTS.crowd} cookies on a day",
        f"less than {DEFAULTS.office_share:.0%} of them fall in the evening",
        f"minus {DEFAULTS.together} times the days",
        "of 28 days, a phone was online on 14 and a laptop on 10",
        f"14 {TIMES} 10 / 28 = 5 days",
        f"If they met on 4 days, the evidence is 4 - {DEFAULTS.together} {TIMES} 5 = "
        f"{example(met=4):.0f}",
        f"If they never met, it is {-DEFAULTS.together * 5:.0f}",
        f"{starts['starts']} starts on the same town gave F1 values from {starts['lowest']:.3f} "
        f"to {starts['highest']:.3f}",
        f"The numbers {DEFAULTS.crowd}, {DEFAULTS.office_share:.0%} and {DEFAULTS.together} were",
        f"within {tune.MARGIN} of the best F1",
        f"In a town of 10,000 homes a provider has more shared addresses to choose from, and "
        f"following devices from one crowded address to the next lifts F1 from "
        f"{size(10_000, 'full')} to {size(10_000, 'split crowds')}",
        f"in a town of 2,000 homes ({size(2_000, 'split crowds')} instead of "
        f"{size(2_000, 'full')})",
        # Limits
        f"Of the {len(ALL)} settings of the town, {len(SOURCED)} rest at least in part on "
        f"a public source and {len(GUESSED)} are guesses",
        f"With a quarter of that, F1 falls by {-visits[0.5]:.2f}",
    ]


# Names, years and section numbers, which are no results.
NO_RESULTS = (
    "Python 3.12+",
    "KDD 2017",
    "RFC 7422",
    "RFC 6302",
    "recital 30",
    "FTC, 2024",
    "guidelines 2/2023, section 3.3",
    "are from 2007",
    "F1",
    "IPv4",
    "IPv6",
    *(f"| {step}. " for step in range(1, 6)),
    "step 3",
    "Step 4",
)


def prose() -> str:
    """The text without tables, code and the targets of links, on one line."""
    text = re.sub(r"<!-- BEGIN generated:.*?<!-- END generated:[\w-]+ -->", "", README, flags=re.S)
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"`[^`]*`", "", text)
    return " ".join(text.split())


@pytest.mark.parametrize("claim", claims())
def test_a_claim_with_a_number_is_in_the_text(claim: str) -> None:
    assert claim in prose()


def test_the_times_in_the_text_hold() -> None:
    """Times change from run to run, so the text gives limits instead of numbers."""
    assert prose().count("less than half a second") == 2
    assert MILLION["seconds"] < 0.5
    assert "Without the limit, the log of a million page views takes more than ten times" in prose()
    assert MILLION["without_limit"]["seconds"] > 10 * MILLION["seconds"]
    assert SCALE["machine"]["threads"] == 4
    assert LARGEST["seconds"] < 3
    assert LARGEST["megabytes"] < 2 * 1024


def test_the_numbers_in_words_hold() -> None:
    text = prose()
    assert "One true link in four is out of reach" in text
    assert METHODS["pairs"]["no_own_address"]["mean"] == pytest.approx(1 / 4, abs=0.02)
    assert "Real computers also move between twice as many addresses" in text
    computers = common.load("realism")["addresses_per_computer"]
    assert computers["measured"] / computers["town"]["mean"] == pytest.approx(2, abs=0.1)
    assert "An address with ten page views or more" in text
    assert OFFICE_VIEWS == 10
    assert "met on more than a fifth of the days" in text
    assert DEFAULTS.together == 1 / 5


def test_no_other_number_is_in_the_text() -> None:
    text = prose()
    for phrase in sorted([*claims(), *NO_RESULTS], key=len, reverse=True):
        text = text.replace(phrase, " ")
    left = [text[max(0, m.start() - 40) : m.end() + 20] for m in re.finditer(r"\d[\d.,]*", text)]
    assert not left


def without_times(text: str) -> str:
    return re.sub(r"linked in \d+\.\d+ s", "linked in some s", text)


@pytest.mark.parametrize("name", list(document.BLOCKS))
def test_a_generated_table_is_up_to_date(name: str) -> None:
    start, end = document.block(README, name)
    assert without_times(README[start:end]) == without_times(document.BLOCKS[name]() + "\n")


def test_the_list_of_assumptions_is_up_to_date() -> None:
    assert document.ASSUMPTIONS.read_text() == document.assumptions_page()


def test_every_picture_and_every_linked_file_exists() -> None:
    targets = set(re.findall(r"\]\((?!https?:|#)([^)]+)\)", README))
    assert {f"images/{path.name}" for path in common.IMAGES.iterdir()} <= targets
    for target in targets:
        assert (common.ROOT / target).exists(), target


def test_every_anchor_leads_to_a_heading() -> None:
    headings = {
        re.sub(r"[^\w -]", "", line.lstrip("# ")).lower().replace(" ", "-")
        for line in README.splitlines()
        if line.startswith("#")
    }
    assert set(re.findall(r"\]\(#([^)]+)\)", README)) <= headings


def test_every_make_target_exists() -> None:
    makefile = (common.ROOT / "Makefile").read_text()
    targets = set(re.findall(r"^make (\w+)", README, flags=re.M))
    assert targets
    for target in targets:
        assert re.search(rf"^{target}:", makefile, flags=re.M), target


def test_the_project_structure_is_complete() -> None:
    tree = README[README.index("## Project structure") : README.index("## License")]
    for path in sorted((common.ROOT / "src" / "samehome").glob("*.py")):
        if path.name != "__init__.py":
            assert path.name in tree, path.name


def test_the_python_example_runs(tmp_path: Path) -> None:
    code = re.search(r"```python\n(.*?)```", README, flags=re.S)
    assert code is not None
    log = make_log([(day, 20, name, "phone", "home") for day in range(5) for name in ("a", "b")])
    (tmp_path / "data" / "town").mkdir(parents=True)
    log.write_parquet(tmp_path / "data" / "town" / "events.parquet")
    with contextlib.chdir(tmp_path), contextlib.redirect_stdout(None):
        exec(code.group(1), {})
