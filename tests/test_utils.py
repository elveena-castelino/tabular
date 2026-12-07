"""Tests for shared utilities."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tabular.utils import describe_frame, ensure_dirs, seed_everything, timer


def test_seed_everything_is_reproducible() -> None:
    seed_everything(42)
    a = [random.random() for _ in range(5)]
    b = np.random.rand(5).tolist()

    seed_everything(42)
    a2 = [random.random() for _ in range(5)]
    b2 = np.random.rand(5).tolist()

    assert a == a2
    assert b == b2


def test_seed_everything_different_seeds_differ() -> None:
    seed_everything(1)
    first = np.random.rand(3).tolist()
    seed_everything(2)
    second = np.random.rand(3).tolist()
    assert first != second


def test_timer_logs_and_returns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("INFO"), timer("unit-test-block"):
        pass

    messages = [r.message for r in caplog.records]
    assert any("start: unit-test-block" in m for m in messages)
    assert any("done: unit-test-block" in m for m in messages)


def test_timer_logs_even_on_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with (
        caplog.at_level("INFO"),
        pytest.raises(ValueError, match="boom"),
        timer("failing-block"),
    ):
        raise ValueError("boom")

    messages = [r.message for r in caplog.records]
    assert any("done: failing-block" in m for m in messages)


def test_ensure_dirs_creates(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "c"
    ensure_dirs([target])
    assert target.is_dir()


def test_ensure_dirs_is_idempotent(tmp_path: Path) -> None:
    target = tmp_path / "repeat"
    ensure_dirs([target])
    ensure_dirs([target])
    assert target.is_dir()


def test_ensure_dirs_accepts_path_objects(tmp_path: Path) -> None:
    ensure_dirs([tmp_path / "p1", str(tmp_path / "p2")])
    assert (tmp_path / "p1").is_dir()
    assert (tmp_path / "p2").is_dir()


def test_describe_frame_basic() -> None:
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", None, "z"]})
    summary = describe_frame(df, "basic")
    assert summary["rows"] == 3
    assert summary["cols"] == 2
    assert summary["total_nulls"] == 1
    assert summary["duplicate_rows"] == 0


def test_describe_frame_counts_duplicates() -> None:
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    summary = describe_frame(df, "dups")
    assert summary["duplicate_rows"] == 1


def test_describe_frame_empty() -> None:
    df = pd.DataFrame()
    summary = describe_frame(df, "empty")
    assert summary["rows"] == 0
    assert summary["cols"] == 0
    assert summary["null_pct"] == 0.0


def test_describe_frame_logs_worst_nulls(
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = pd.DataFrame(
        {
            "mostly_null": [None] * 9 + [1],
            "half_null": [None] * 5 + [1] * 5,
            "full": list(range(10)),
        }
    )
    with caplog.at_level("INFO"):
        describe_frame(df, "nulls")

    text = "\n".join(str(r.message) for r in caplog.records)
    assert "mostly_null" in text
    assert "half_null" in text
    assert "full" not in text
