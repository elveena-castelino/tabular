"""Shared pytest fixtures for the tabular test suite.

Fixtures defined here are collected automatically by pytest and are
available to every test module in ``tests/`` and its subdirectories,
so individual test files never need to import them.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tabular.config import Config, load_config

# Configuration


@pytest.fixture()
def config() -> Config:
    """Return the project configuration loaded from disk.

    Loaded fresh per test so a test that mutates the config (for example
    via ``dataclasses.replace``) can never leak state into another test.
    """
    return load_config()


# Data frames


@pytest.fixture()
def frame() -> pd.DataFrame:
    """Return a small synthetic application frame for split tests.

    200 rows, 25% positive rate, so stratified splitting has enough of
    both classes to produce non-empty train, validation and test sets.
    """
    return pd.DataFrame(
        {
            "SK_ID_CURR": range(200),
            "TARGET": [0] * 150 + [1] * 50,
            "AMT_CREDIT": [float(i) for i in range(200)],
        }
    )
