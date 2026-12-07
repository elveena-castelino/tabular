"""Tests for stratified splitting."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd
import pytest

from tabular.config import load_config
from tabular.data.split import _stratified_split, split_application, split_summary, write_splits
from tabular.exceptions import DataError


@pytest.fixture()
def config() -> object:
    return load_config()


@pytest.fixture()
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SK_ID_CURR": list(range(200)),
            "TARGET": [0] * 160 + [1] * 40,
            "AMT_CREDIT": [float(i) for i in range(200)],
        }
    )


def test_split_sizes_match_config(frame: pd.DataFrame, config: object) -> None:
    train, valid, test = split_application(frame, config)
    total = len(frame)
    assert len(train) + len(valid) + len(test) == total
    assert len(test) == pytest.approx(total * config.data.test_size, abs=2)
    assert len(valid) == pytest.approx(total * config.data.valid_size, abs=2)


def test_split_preserves_positive_rate(frame: pd.DataFrame, config: object) -> None:
    train, valid, test = split_application(frame, config)
    overall = frame["TARGET"].mean()
    for part in (train, valid, test):
        assert part["TARGET"].mean() == pytest.approx(overall, abs=0.02)


def test_split_is_reproducible(frame: pd.DataFrame, config: object) -> None:
    a = split_application(frame, config)
    b = split_application(frame, config)
    assert a[0]["SK_ID_CURR"].tolist() == b[0]["SK_ID_CURR"].tolist()


def test_split_rejects_missing_target(frame: pd.DataFrame, config: object) -> None:
    with pytest.raises(DataError, match="missing from frame"):
        split_application(frame.drop(columns=["TARGET"]), config)


def test_split_rejects_single_class(frame: pd.DataFrame, config: object) -> None:
    flat = frame.assign(TARGET=0)
    with pytest.raises(DataError, match="fewer than 2 classes"):
        split_application(flat, config)


def test_split_summary_reports_rates(frame: pd.DataFrame, config: object) -> None:
    train, valid, test = split_application(frame, config)
    rows = split_summary(train, valid, test, "TARGET")
    assert [r["split"] for r in rows] == ["train", "valid", "test"]
    assert all(0.0 <= r["positive_rate"] <= 1.0 for r in rows)


def test_write_splits_round_trips(frame: pd.DataFrame, config: object, tmp_path: Path) -> None:
    train, valid, test = split_application(frame, config)
    written = write_splits(train, valid, test, config)
    for name, path in written.items():
        assert Path(path).is_file()
        back = pd.read_parquet(path)
        assert len(back) == len({"train": train, "valid": valid, "test": test}[name])


def test_splits_are_disjoint(frame: pd.DataFrame, config: object) -> None:
    train, valid, test = split_application(frame, config)
    ids = [set(p["SK_ID_CURR"]) for p in (train, valid, test)]
    assert ids[0].isdisjoint(ids[1])
    assert ids[0].isdisjoint(ids[2])
    assert ids[1].isdisjoint(ids[2])


def test_splits_cover_every_row_once(frame: pd.DataFrame, config: object) -> None:
    train, valid, test = split_application(frame, config)
    combined = pd.concat([train, valid, test])["SK_ID_CURR"]
    assert len(combined) == len(frame)
    assert combined.nunique() == len(frame)
    assert set(combined) == set(frame["SK_ID_CURR"])


def test_exact_split_counts(frame: pd.DataFrame, config: object) -> None:
    train, valid, test = split_application(frame, config)
    # 200 rows: test 0.2 -> 40, valid 0.2 -> 40, train -> 120.
    assert (len(train), len(valid), len(test)) == (120, 40, 40)


def test_valid_is_fraction_of_whole_frame(frame: pd.DataFrame, config: object) -> None:
    _, valid, _ = split_application(frame, config)
    # If valid_fraction were not rescaled, valid would be 0.2 * 160 = 32.
    assert len(valid) == 40


def test_different_seed_changes_split(frame: pd.DataFrame, config: object) -> None:
    a, _, _ = split_application(frame, config)
    other = dataclasses.replace(config, data=dataclasses.replace(config.data, random_state=7))
    b, _, _ = split_application(frame, other)
    assert a["SK_ID_CURR"].tolist() != b["SK_ID_CURR"].tolist()


def test_stratified_split_rejects_bad_size(frame: pd.DataFrame) -> None:
    with pytest.raises(DataError, match="must be in"):
        _stratified_split(frame, "TARGET", 1.5, 42, "test")


def test_write_splits_drops_index(frame: pd.DataFrame, config: object) -> None:
    train, valid, test = split_application(frame, config)
    written = write_splits(train, valid, test, config)
    back = pd.read_parquet(written["train"])
    assert list(back.index) == list(range(len(train)))
