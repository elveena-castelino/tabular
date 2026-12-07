"""Tests for auxiliary table aggregation."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd
import pytest

from tabular.config import Config
from tabular.data.features import _AUX_TABLES, AUX_AGG_FILENAME, aggregate_auxiliary
from tabular.exceptions import DataError


@pytest.fixture()
def aux_raw_dir(tmp_path: Path) -> Path:
    """Write one tiny CSV per aux table, with the columns that table declares."""
    raw = tmp_path / "raw"
    raw.mkdir()
    for table, columns in _AUX_TABLES.items():
        data: dict[str, list[float | int]] = {"SK_ID_CURR": [1, 1, 2]}
        for col in columns or ["VALUE"]:
            data[col] = [100.0, 300.0, 500.0]
        pd.DataFrame(data).to_csv(raw / f"{table}.csv", index=False)
    return raw


@pytest.fixture()
def aux_config(config: Config, aux_raw_dir: Path, tmp_path: Path) -> Config:
    """Config pointed at the temporary raw and processed dirs."""
    return dataclasses.replace(
        config,
        paths=dataclasses.replace(
            config.paths,
            raw_dir=aux_raw_dir,
            processed_dir=tmp_path / "processed",
        ),
    )


def test_aggregate_auxiliary_creates_parquet(aux_config: Config) -> None:
    result = aggregate_auxiliary(aux_config)

    out = aux_config.paths.processed_dir / AUX_AGG_FILENAME
    assert out.exists()
    assert len(result) == 2  # two distinct SK_ID_CURR values
    assert "SK_ID_CURR" in result.columns


def test_aggregate_auxiliary_matches_hand_computation(aux_config: Config) -> None:
    result = aggregate_auxiliary(aux_config).set_index("SK_ID_CURR")

    # bureau: SK_ID_CURR 1 has AMT_CREDIT_SUM 100 and 300
    assert result.loc[1, "bureau_AMT_CREDIT_SUM_COUNT"] == 2
    assert result.loc[1, "bureau_AMT_CREDIT_SUM_MEAN"] == 200.0
    assert result.loc[1, "bureau_AMT_CREDIT_SUM_MAX"] == 300.0
    assert result.loc[1, "bureau_AMT_CREDIT_SUM_MIN"] == 100.0
    assert result.loc[1, "bureau_AMT_CREDIT_SUM_SUM"] == 400.0

    # SK_ID_CURR 2 appears once
    assert result.loc[2, "bureau_AMT_CREDIT_SUM_COUNT"] == 1
    assert result.loc[2, "bureau_AMT_CREDIT_SUM_MEAN"] == 500.0


def test_aggregate_auxiliary_prefixes_every_table(aux_config: Config) -> None:
    result = aggregate_auxiliary(aux_config)

    for table in _AUX_TABLES:
        prefixed = [c for c in result.columns if c.startswith(f"{table}_")]
        assert prefixed, f"no columns prefixed with {table}_"


def test_missing_table_raises(aux_config: Config) -> None:
    (aux_config.paths.raw_dir / "bureau.csv").unlink()

    with pytest.raises(DataError, match="not found"):
        aggregate_auxiliary(aux_config)


def test_missing_sk_id_raises(aux_config: Config) -> None:
    pd.DataFrame({"OTHER": [1, 2]}).to_csv(aux_config.paths.raw_dir / "bureau.csv", index=False)

    with pytest.raises(DataError, match="no SK_ID_CURR"):
        aggregate_auxiliary(aux_config)
