"""Dataset loading with explicit, compact dtypes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from tabular.config import Config
from tabular.exceptions import DataError
from tabular.io import read_csv_typed, write_json
from tabular.logging import get_logger
from tabular.utils import describe_frame

logger = get_logger(__name__)

ID_COLUMNS = frozenset({"SK_ID_CURR", "SK_ID_BUREAU", "SK_ID_PREV"})
FLAG_PREFIXES = ("FLAG_",)
AMOUNT_PREFIXES = ("AMT_",)
DAYS_PREFIXES = ("DAYS_",)
RATE_PREFIXES = ("RATE_",)


def build_dtype_map(columns: list[str], target: str | None = None) -> dict[str, str]:
    """Infer a compact dtype for each column from its name.

    The target column is excluded so it keeps pandas' natural integer type.
    """
    dtypes: dict[str, str] = {}
    for col in columns:
        if target is not None and col == target:
            continue
        if col in ID_COLUMNS or col.endswith("_ID"):
            dtypes[col] = "int64"
        elif col.startswith(FLAG_PREFIXES):
            dtypes[col] = "int8"
        elif col.startswith(DAYS_PREFIXES):
            dtypes[col] = "int32"
        elif col.startswith(AMOUNT_PREFIXES) or col.startswith(RATE_PREFIXES):
            dtypes[col] = "float32"
        else:
            dtypes[col] = "float32"
    return dtypes


def _read_header(path: Path) -> list[str]:
    """Read only the header row of a CSV."""
    if not path.is_file():
        raise DataError(f"dataset file not found: {path}")
    try:
        header = pd.read_csv(path, nrows=0)
    except pd.errors.EmptyDataError as exc:
        raise DataError(f"dataset file is empty: {path}") from exc
    return list(header.columns)


def load_application(config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and test application frames with compact dtypes."""
    raw_dir = config.paths.raw_dir
    train_path = raw_dir / config.data.train_file
    test_path = raw_dir / config.data.test_file
    target = config.data.target

    logger.info("loading %s", train_path)
    train_columns = _read_header(train_path)
    test_columns = _read_header(test_path)

    if target not in train_columns:
        raise DataError(f"target column '{target}' missing from {train_path}")

    dtypes = build_dtype_map(train_columns, target=target)
    test_only = [c for c in test_columns if c not in dtypes]
    if test_only:
        raise DataError(f"test file has columns absent from train: {test_only}")

    train = read_csv_typed(train_path, dtypes=dtypes)
    test = read_csv_typed(test_path, dtypes=dtypes)

    logger.info("train shape: %s", train.shape)
    logger.info("test shape: %s", test.shape)
    return train, test


def assert_column_parity(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
) -> None:
    """Fail loudly if train and test disagree on features."""
    train_cols = set(train.columns) - {target}
    test_cols = set(test.columns)
    if train_cols != test_cols:
        missing = sorted(train_cols - test_cols)
        extra = sorted(test_cols - train_cols)
        raise DataError(
            f"column mismatch between train and test: "
            f"missing_from_test={missing} extra_in_test={extra}"
        )
    logger.info("column parity ok: %d features", len(train_cols))


def summarise_frames(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Return describe_frame summaries for both frames."""
    return [
        describe_frame(train, "application_train"),
        describe_frame(test, "application_test"),
    ]


def write_data_summary(config: Config, summaries: list[dict[str, Any]]) -> Path:
    """Persist frame summaries to reports/data_summary.json."""
    out = config.paths.reports_dir / "data_summary.json"
    write_json(out, {"frames": summaries})
    logger.info("wrote data summary to %s", out)
    return out


def load_and_summarise(config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full step-6 flow: load, check parity, summarise, persist."""
    train, test = load_application(config)
    assert_column_parity(train, test, config.data.target)
    summaries = summarise_frames(train, test)
    write_data_summary(config, summaries)
    return train, test
