"""A small town that several tests share, and the settings of the property tests."""

from __future__ import annotations

import pytest
from hypothesis import settings

from samehome import Simulation, Town, simulate

# A busy machine is not a failure: no deadline per example.
settings.register_profile("samehome", max_examples=60, deadline=None)
settings.load_profile("samehome")


@pytest.fixture(scope="session")
def small_town() -> Simulation:
    return simulate(Town(households=300, days=14), seed=7)
