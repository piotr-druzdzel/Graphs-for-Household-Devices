"""Choose the settings of every method on one town. The other experiments only read the result.

The rule is the same for all: among the settings whose F1 is within half a point of the best
one, take the one that finds the most homes exactly.
"""

from __future__ import annotations

from typing import Any

import common
from ideas import ABLATIONS, IDEAS
from methods import LADDER, RIVALS, Method
from samehome import Town, simulate
from samehome.linking import read_log

MARGIN = 0.005


def tune(method: Method) -> dict[str, Any]:
    simulation = simulate(Town(), common.TUNING_TOWN)
    log = read_log(simulation.events)
    tried = []
    for choice in method.grid():
        scores = common.grade(log, method.rule(log, **choice), simulation)
        tried.append((choice, scores.f1, scores.exact))
    best = max(f1 for _, f1, _ in tried)
    choice, f1, exact = max(
        (row for row in tried if row[1] >= best - MARGIN), key=lambda row: (row[2], row[1])
    )
    print(f"{method.name}: {choice or 'nothing to choose'}, F1 {f1:.3f}", flush=True)
    return {"choice": choice, "tried": len(tried), "best_f1": best, "f1": f1, "exact": exact}


if __name__ == "__main__":
    methods = [*LADDER, *RIVALS, *ABLATIONS, *IDEAS]
    results = common.in_parallel(tune, methods)
    common.save("tuning", {method.name: row for method, row in zip(methods, results, strict=True)})
