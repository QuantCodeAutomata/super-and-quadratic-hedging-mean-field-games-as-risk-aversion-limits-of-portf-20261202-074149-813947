"""Shared pytest fixtures.

This replication has no real-world market data (the paper's results are
theorems about BSDEs on a simulated probability space, see
``data/generate_synthetic.py``), so there is no ``market_data`` marker to
register and no live API dependency to skip around.
"""

from __future__ import annotations

import pytest

from data.generate_synthetic import simulate_paths
from src import config


@pytest.fixture(scope="session")
def small_paths_p() -> dict:
    """A small Monte Carlo sample under the physical measure P, for fast tests."""
    return simulate_paths(400, 12, seed=config.RANDOM_SEED, measure="P")


@pytest.fixture(scope="session")
def small_paths_q() -> dict:
    """A small Monte Carlo sample under the equivalent martingale measure Q."""
    return simulate_paths(400, 12, seed=config.RANDOM_SEED, measure="Q")
