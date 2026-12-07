"""Stratified train/valid/test splitting of the cleaned application frame."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from tabular.config import Config
from tabular.exceptions import DataError
from tabular.logging import get_logger

logger = get_logger(__name__)


def _stratified_split(
    frame: pd.DataFrame,
    target: str,
    size: float,
    random_state: int,
    label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split off `size` of `frame`, preserving the target's class balance."""
    if not 0.0 < size < 1.0:
        raise DataError(f"{label} size must be in (0, 1), got {size}")

    keep, held_out = train_test_split(
        frame,
        test_size=size,
        random_state=random_state,
        stratify=frame[target],
    )
    logger.info("%s split: keep=%d held_out=%d", label, len(keep), len(held_out))
    return keep, held_out


def split_application(
    frame: pd.DataFrame,
    config: Config,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train, valid and test frames, stratified on the target.

    The test frame is carved off first, then the valid frame is taken from
    what remains, so `test_size` is always a fraction of the whole frame.
    """
    target = config.data.target
    if target not in frame.columns:
        raise DataError(f"target column '{target}' missing from frame")

    if frame[target].nunique() < 2:
        raise DataError(f"target column '{target}' has fewer than 2 classes; cannot stratify")

    random_state = config.data.random_state

    remaining, test = _stratified_split(frame, target, config.data.test_size, random_state, "test")

    # valid_size is a fraction of the whole frame, so rescale it against
    # what is left after the test split.
    valid_fraction = config.data.valid_size / (1.0 - config.data.test_size)
    train, valid = _stratified_split(remaining, target, valid_fraction, random_state, "valid")

    logger.info(
        "split shapes: train=%s valid=%s test=%s",
        train.shape,
        valid.shape,
        test.shape,
    )
    return train, valid, test


def split_summary(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
) -> list[dict[str, Any]]:
    """Return row counts and positive rate for each split."""
    rows: list[dict[str, Any]] = []
    for name, frame in (("train", train), ("valid", valid), ("test", test)):
        rows.append(
            {
                "split": name,
                "rows": int(len(frame)),
                "positive_rate": float(frame[target].mean()),
            }
        )
    return rows


def write_splits(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    config: Config,
) -> dict[str, str]:
    """Persist the three splits as parquet under processed_dir."""
    out_dir = config.paths.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, str] = {}
    for name, frame in (("train", train), ("valid", valid), ("test", test)):
        path = out_dir / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        written[name] = str(path)
        logger.info("wrote %s (%d rows) to %s", name, len(frame), path)
    return written
