"""Shared helpers: seeding, timing, directory setup, frame summaries."""

from __future__ import annotations

import os
import random
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd

from tabular.logging import get_logger

logger = get_logger(__name__)


def seed_everything(seed: int) -> None:
    """Seed every RNG the pipeline touches."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    logger.debug("seeded everything with %d", seed)


@contextmanager
def timer(name: str) -> Iterator[None]:
    """Log elapsed seconds for the wrapped block."""
    start = time.perf_counter()
    logger.info("start: %s", name)
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info("done: %s in %.2fs", name, elapsed)


def ensure_dirs(paths: list[str | os.PathLike[str]]) -> None:
    """Create every directory, ignoring ones that already exist."""
    for raw in paths:
        path = os.fspath(raw)
        os.makedirs(path, exist_ok=True)
        logger.debug("ensured dir: %s", path)


def describe_frame(df: pd.DataFrame, name: str, top_nulls: int = 10) -> dict[str, Any]:
    """Log and return a compact summary of a DataFrame."""
    n_rows, n_cols = df.shape
    null_counts = df.isna().sum()
    total_nulls = int(null_counts.sum())
    dup_rows = int(df.duplicated().sum())

    summary: dict[str, Any] = {
        "name": name,
        "rows": int(n_rows),
        "cols": int(n_cols),
        "total_nulls": total_nulls,
        "null_pct": round(100 * total_nulls / max(n_rows * n_cols, 1), 2),
        "duplicate_rows": dup_rows,
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
    }

    logger.info(
        "%s: %d rows x %d cols | %.2f%% null | %d dup rows | %.2f MB",
        name,
        n_rows,
        n_cols,
        summary["null_pct"],
        dup_rows,
        summary["memory_mb"],
    )

    if total_nulls:
        worst = null_counts[null_counts > 0].sort_values(ascending=False).head(top_nulls)
        for col, count in worst.items():
            pct = 100 * count / n_rows
            logger.info("  null %-40s %8d  (%5.1f%%)", col, count, pct)

    return summary
