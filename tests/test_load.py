"""Tests for dataset loading and dtype inference."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tabular.config import (
    Config,
    DataConfig,
    EvaluationConfig,
    FeatureConfig,
    LoggingConfig,
    ModelConfig,
    Paths,
    TuningConfig,
)
from tabular.data.load import (
    assert_column_parity,
    build_dtype_map,
    load_and_summarise,
    load_application,
    summarise_frames,
)
from tabular.exceptions import DataError


def _make_config(tmp_path: Path) -> Config:
    """Build a Config pointing every path at tmp_path."""
    paths = Paths(
        raw_dir=tmp_path / "raw",
        interim_dir=tmp_path / "interim",
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "figures",
    )
    paths.raw_dir.mkdir(parents=True, exist_ok=True)

    return Config(
        paths=paths,
        data=DataConfig(
            train_file="application_train.csv",
            test_file="application_test.csv",
            target="TARGET",
            id_column="SK_ID_CURR",
            tables={},
            test_size=0.2,
            valid_size=0.2,
            random_state=42,
        ),
        features=FeatureConfig(
            numeric_impute_strategy="median",
            categorical_impute_value="missing",
            min_category_frequency=0.01,
            target_encode_smoothing=10.0,
            drop_high_null_threshold=0.6,
            drop_constant=True,
        ),
        model=ModelConfig(name="lightgbm", params={}, early_stopping_rounds=50),
        tuning=TuningConfig(n_trials=10, timeout_seconds=60, metric="auc", direction="maximize"),
        evaluation=EvaluationConfig(threshold_metric="f1", calibration_bins=10, top_k_features=20),
        logging=LoggingConfig(level="INFO", format="%(message)s"),
    )


def _write_csvs(config: Config, train: pd.DataFrame, test: pd.DataFrame) -> None:
    train.to_csv(config.paths.raw_dir / config.data.train_file, index=False)
    test.to_csv(config.paths.raw_dir / config.data.test_file, index=False)


def test_build_dtype_map_ids() -> None:
    dtypes = build_dtype_map(["SK_ID_CURR", "SK_ID_BUREAU", "OTHER_ID"])
    assert dtypes["SK_ID_CURR"] == "int64"
    assert dtypes["SK_ID_BUREAU"] == "int64"
    assert dtypes["OTHER_ID"] == "int64"


def test_build_dtype_map_flags() -> None:
    dtypes = build_dtype_map(["FLAG_OWN_CAR", "FLAG_OWN_REALTY"])
    assert dtypes["FLAG_OWN_CAR"] == "int8"
    assert dtypes["FLAG_OWN_REALTY"] == "int8"


def test_build_dtype_map_amounts_and_rates() -> None:
    dtypes = build_dtype_map(["AMT_INCOME_TOTAL", "RATE_INTEREST_PRIMARY"])
    assert dtypes["AMT_INCOME_TOTAL"] == "float32"
    assert dtypes["RATE_INTEREST_PRIMARY"] == "float32"


def test_build_dtype_map_days() -> None:
    dtypes = build_dtype_map(["DAYS_BIRTH", "DAYS_EMPLOYED"])
    assert dtypes["DAYS_BIRTH"] == "int32"
    assert dtypes["DAYS_EMPLOYED"] == "int32"


def test_build_dtype_map_default() -> None:
    dtypes = build_dtype_map(["NAME_CONTRACT_TYPE"])
    assert dtypes["NAME_CONTRACT_TYPE"] == "float32"


def test_build_dtype_map_excludes_target() -> None:
    dtypes = build_dtype_map(["TARGET", "AMT_CREDIT"], target="TARGET")
    assert "TARGET" not in dtypes
    assert dtypes["AMT_CREDIT"] == "float32"


def test_assert_column_parity_ok() -> None:
    train = pd.DataFrame({"SK_ID_CURR": [1], "AMT_CREDIT": [1.0], "TARGET": [0]})
    test = pd.DataFrame({"SK_ID_CURR": [2], "AMT_CREDIT": [2.0]})
    assert_column_parity(train, test, "TARGET")


def test_assert_column_parity_raises_on_missing() -> None:
    train = pd.DataFrame({"SK_ID_CURR": [1], "AMT_CREDIT": [1.0], "TARGET": [0]})
    test = pd.DataFrame({"SK_ID_CURR": [2]})
    with pytest.raises(DataError, match="missing_from_test"):
        assert_column_parity(train, test, "TARGET")


def test_assert_column_parity_raises_on_extra() -> None:
    train = pd.DataFrame({"SK_ID_CURR": [1], "TARGET": [0]})
    test = pd.DataFrame({"SK_ID_CURR": [2], "AMT_CREDIT": [2.0]})
    with pytest.raises(DataError, match="extra_in_test"):
        assert_column_parity(train, test, "TARGET")


def test_load_application_missing_file(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    with pytest.raises(DataError, match="not found"):
        load_application(config)


def test_load_application_missing_target(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    train = pd.DataFrame({"SK_ID_CURR": [1], "AMT_CREDIT": [1.0]})
    test = pd.DataFrame({"SK_ID_CURR": [2], "AMT_CREDIT": [2.0]})
    _write_csvs(config, train, test)
    with pytest.raises(DataError, match="target column"):
        load_application(config)


def test_load_application_roundtrip(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    train = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3],
            "AMT_CREDIT": [100.0, 200.0, 300.0],
            "FLAG_OWN_CAR": [0, 1, 0],
            "DAYS_BIRTH": [-10000, -20000, -30000],
            "TARGET": [0, 1, 0],
        }
    )
    test = pd.DataFrame(
        {
            "SK_ID_CURR": [4, 5],
            "AMT_CREDIT": [400.0, 500.0],
            "FLAG_OWN_CAR": [1, 0],
            "DAYS_BIRTH": [-15000, -25000],
        }
    )
    _write_csvs(config, train, test)

    loaded_train, loaded_test = load_application(config)

    assert loaded_train.shape == (3, 5)
    assert loaded_test.shape == (2, 4)
    assert loaded_train["SK_ID_CURR"].dtype == "int64"
    assert loaded_train["FLAG_OWN_CAR"].dtype == "int8"
    assert loaded_train["DAYS_BIRTH"].dtype == "int32"
    assert loaded_train["AMT_CREDIT"].dtype == "float32"
    assert "TARGET" in loaded_train.columns
    assert "TARGET" not in loaded_test.columns


def test_summarise_frames_returns_two(tmp_path: Path) -> None:
    train = pd.DataFrame({"a": [1, 2], "b": [None, 3]})
    test = pd.DataFrame({"a": [4]})
    summaries = summarise_frames(train, test)
    assert len(summaries) == 2
    assert summaries[0]["name"] == "application_train"
    assert summaries[1]["name"] == "application_test"
    assert summaries[0]["rows"] == 2
    assert summaries[0]["total_nulls"] == 1


def test_load_and_summarise_writes_json(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    train = pd.DataFrame({"SK_ID_CURR": [1, 2], "AMT_CREDIT": [1.0, 2.0], "TARGET": [0, 1]})
    test = pd.DataFrame({"SK_ID_CURR": [3], "AMT_CREDIT": [3.0]})
    _write_csvs(config, train, test)

    load_and_summarise(config)

    summary_path = config.paths.reports_dir / "data_summary.json"
    assert summary_path.is_file()


def test_load_application_empty_train(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    (config.paths.raw_dir / config.data.train_file).write_text("", encoding="utf-8")
    test = pd.DataFrame({"SK_ID_CURR": [1], "TARGET": [0]})
    test.to_csv(config.paths.raw_dir / config.data.test_file, index=False)
    with pytest.raises(DataError, match="empty"):
        load_application(config)


def test_load_application_test_only_column(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    train = pd.DataFrame({"SK_ID_CURR": [1], "TARGET": [0]})
    test = pd.DataFrame({"SK_ID_CURR": [2], "EXTRA_COL": [1.0]})
    _write_csvs(config, train, test)
    with pytest.raises(DataError, match="absent from train"):
        load_application(config)
