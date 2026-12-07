"""Crash-safe file writes and typed CSV reads."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from tabular.exceptions import DataError


def atomic_write(path: Path | str, writer: Any, *, binary: bool = False) -> None:
    """Write via a temp file then rename, so a crash never leaves a partial file.

    ``writer`` is a callable that receives the open file handle.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    mode = "wb" if binary else "w"
    encoding = None if binary else "utf-8"

    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, mode, encoding=encoding) as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def write_json(path: Path | str, payload: dict[str, Any]) -> None:
    """Write a dict as JSON atomically."""
    import json

    def _write(handle: Any) -> None:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)

    atomic_write(path, _write)


def read_json(path: Path | str) -> dict[str, Any]:
    """Read a JSON file, raising DataError if it is missing or malformed."""
    import json

    p = Path(path)
    if not p.exists():
        raise DataError(f"json file not found: {p}")
    try:
        with p.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise DataError(f"malformed json in {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise DataError(f"expected a json object in {p}, got {type(data).__name__}")
    return data


def read_csv_typed(
    path: Path | str,
    dtypes: dict[str, str] | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Read a CSV with explicit dtypes so pandas does not guess."""
    p = Path(path)
    if not p.exists():
        raise DataError(f"csv file not found: {p}")

    try:
        df = pd.read_csv(p, dtype=dtypes, nrows=nrows, low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise DataError(f"csv file is empty: {p}") from exc
    except pd.errors.ParserError as exc:
        raise DataError(f"csv file is malformed: {p}: {exc}") from exc

    if df.empty:
        raise DataError(f"csv file has no rows: {p}")

    return df


def write_parquet(df: pd.DataFrame, path: Path | str) -> None:
    """Write a DataFrame to parquet atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, target)


def read_parquet(path: Path | str) -> pd.DataFrame:
    """Read a parquet file, raising DataError if missing."""
    p = Path(path)
    if not p.exists():
        raise DataError(f"parquet file not found: {p}")
    return pd.read_parquet(p)
