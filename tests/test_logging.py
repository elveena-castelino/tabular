"""Tests for logging setup."""

from __future__ import annotations

import logging

import pytest

from tabular.logging import get_logger, reset_logging, setup_logging


@pytest.fixture(autouse=True)
def _clean_logging() -> None:
    reset_logging()
    yield
    reset_logging()


def test_get_logger_returns_logger() -> None:
    log = get_logger("test.module")
    assert isinstance(log, logging.Logger)
    assert log.name == "test.module"


def test_setup_is_idempotent() -> None:
    setup_logging(level="DEBUG")
    setup_logging(level="DEBUG")
    setup_logging(level="DEBUG")
    root = logging.getLogger()
    assert len(root.handlers) == 1


def test_level_is_applied() -> None:
    setup_logging(level="WARNING")
    assert logging.getLogger().level == logging.WARNING


def test_get_logger_configures_on_first_use() -> None:
    log = get_logger("first.use", level="ERROR")
    assert log is not None
    assert logging.getLogger().level == logging.ERROR
