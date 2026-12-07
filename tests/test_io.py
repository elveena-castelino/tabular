"""Tests for atomic writes and typed reads."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tabular.exceptions import DataError
from tabular.io import (
    atomic_write,
    read_csv_typed,
    read_json,
    read_parquet,
    write_json,
    write_parquet,
)


def test_atomic_write_text(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"

    def _write(handle: object) -> None:
        handle.write("hello")  # type: ignore[attr-defined]

    atomic_write(target, _write)
    assert target.read_text(encoding="utf-8") == "hello"
    assert not list(tmp_path.glob(".*.tmp"))


def test_atomic_write_creates_parents(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "c.txt"

    def _write(handle: object) -> None:
        handle.write("x")  # type: ignore[attr-defined]

    atomic_write(target, _write)
    assert target.exists()


def test_atomic_write_cleans_up_on_failure(tmp_path: Path) -> None:
    target = tmp_path / "fail.txt"

    def _write(handle: object) -> None:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        atomic_write(target, _write)

    assert not target.exists()
    assert list(tmp_path.glob(".*.tmp")) == []


def test_json_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "meta.json"
    payload = {"auc": 0.78, "seed": 42, "tags": ["a", "b"]}
    write_json(path, payload)
    assert read_json(path) == payload


def test_read_json_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="not found"):
        read_json(tmp_path / "nope.json")


def test_read_json_malformed_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(DataError, match="malformed"):
        read_json(path)


def test_read_csv_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="not found"):
        read_csv_typed(tmp_path / "nope.csv")


def test_read_csv_empty_raises(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(DataError, match="empty"):
        read_csv_typed(path)


def test_read_csv_respects_dtypes(tmp_path: Path) -> None:
    path = tmp_path / "ids.csv"
    path.write_text("SK_ID_CURR,TARGET\n100002,1\n100003,0\n", encoding="utf-8")
    df = read_csv_typed(path, dtypes={"SK_ID_CURR": "int64", "TARGET": "int8"})
    assert str(df["SK_ID_CURR"].dtype) == "int64"
    assert str(df["TARGET"].dtype) == "int8"


def test_read_csv_nrows(tmp_path: Path) -> None:
    path = tmp_path / "rows.csv"
    path.write_text("a,b\n1,2\n3,4\n5,6\n", encoding="utf-8")
    df = read_csv_typed(path, nrows=2)
    assert len(df) == 2


def test_parquet_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "df.parquet"
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    write_parquet(df, path)
    back = read_parquet(path)
    pd.testing.assert_frame_equal(df, back)


def test_read_parquet_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="not found"):
        read_parquet(tmp_path / "nope.parquet")


@settings(max_examples=25, deadline=None)
@given(
    st.lists(st.integers(min_value=-(10**6), max_value=10**6), min_size=1, max_size=50),
    st.lists(st.text(min_size=0, max_size=8), min_size=1, max_size=50),
)
def test_parquet_property_roundtrip(
    tmp_path_factory: pytest.TempPathFactory,
    ints: list[int],
    strs: list[str],
) -> None:
    n = min(len(ints), len(strs))
    df = pd.DataFrame({"i": ints[:n], "s": strs[:n]})
    path = tmp_path_factory.mktemp("pq") / "f.parquet"
    write_parquet(df, path)
    back = read_parquet(path)
    pd.testing.assert_frame_equal(df, back)
