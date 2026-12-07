"""Tests for column pruning, imputation and rare-category collapsing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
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
from tabular.data.clean import (
    OTHER_TOKEN,
    clean_frame,
    collapse_rare_categories,
    drop_constant_columns,
    drop_high_null_columns,
    impute_categorical,
    impute_numeric,
    protected_columns,
    split_by_dtype,
)
from tabular.exceptions import DataError


def _make_config(
    tmp_path: Path,
    drop_high_null_threshold: float = 0.6,
    drop_constant: bool = True,
    numeric_impute_strategy: str = "median",
    categorical_impute_value: str = "missing",
    min_category_frequency: float = 0.01,
) -> Config:
    """Build a Config pointing every path at tmp_path."""
    paths = Paths(
        raw_dir=tmp_path / "raw",
        interim_dir=tmp_path / "interim",
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "figures",
    )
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
            numeric_impute_strategy=numeric_impute_strategy,
            categorical_impute_value=categorical_impute_value,
            min_category_frequency=min_category_frequency,
            target_encode_smoothing=10.0,
            drop_high_null_threshold=drop_high_null_threshold,
            drop_constant=drop_constant,
        ),
        model=ModelConfig(name="lightgbm", params={}, early_stopping_rounds=50),
        tuning=TuningConfig(n_trials=10, timeout_seconds=60, metric="auc", direction="maximize"),
        evaluation=EvaluationConfig(threshold_metric="f1", calibration_bins=10, top_k_features=20),
        logging=LoggingConfig(level="INFO", format="%(message)s"),
    )


def _frame() -> pd.DataFrame:
    """A small frame with nulls, constants and a rare category."""
    return pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "TARGET": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "AMT_CREDIT": [100.0, 200.0, np.nan, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0],
            "AMT_INCOME": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0],
            "SPARSE": [np.nan] * 9 + [1.0],
            "CONSTANT": [7.0] * 10,
            "NAME_TYPE": ["a", "a", "a", "a", "a", "a", "a", "a", "a", "rare"],
            "NAME_NULLY": [None, "b", "b", "b", "b", "b", "b", "b", "b", "b"],
        }
    )


def test_protected_columns(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    assert protected_columns(config) == {"TARGET", "SK_ID_CURR"}


def test_drop_high_null_columns_drops_sparse() -> None:
    df = _frame()
    out, dropped = drop_high_null_columns(df, 0.6, {"TARGET", "SK_ID_CURR"})
    assert "SPARSE" in dropped
    assert "SPARSE" not in out.columns
    assert "AMT_CREDIT" in out.columns


def test_drop_high_null_columns_respects_keep() -> None:
    df = pd.DataFrame({"TARGET": [np.nan] * 10, "X": [1.0] * 10})
    out, dropped = drop_high_null_columns(df, 0.5, {"TARGET"})
    assert dropped == []
    assert "TARGET" in out.columns


def test_drop_high_null_columns_rejects_bad_threshold() -> None:
    with pytest.raises(DataError, match="drop_high_null_threshold"):
        drop_high_null_columns(_frame(), 1.5, set())


def test_drop_constant_columns() -> None:
    df = _frame()
    out, dropped = drop_constant_columns(df, {"TARGET", "SK_ID_CURR"})
    assert "CONSTANT" in dropped
    assert "CONSTANT" not in out.columns
    assert "AMT_CREDIT" in out.columns


def test_drop_constant_columns_all_null() -> None:
    df = pd.DataFrame({"A": [np.nan] * 5, "B": [1.0, 2.0, 3.0, 4.0, 5.0]})
    out, dropped = drop_constant_columns(df, set())
    assert dropped == ["A"]
    assert list(out.columns) == ["B"]


def test_drop_constant_columns_respects_keep() -> None:
    df = pd.DataFrame({"TARGET": [0, 0, 0], "X": [1.0, 1.0, 1.0]})
    out, dropped = drop_constant_columns(df, {"TARGET"})
    assert dropped == ["X"]
    assert "TARGET" in out.columns


def test_split_by_dtype() -> None:
    df = _frame()
    numeric, categorical = split_by_dtype(df, {"TARGET", "SK_ID_CURR"})
    assert "AMT_CREDIT" in numeric
    assert "SPARSE" in numeric
    assert "NAME_TYPE" in categorical
    assert "TARGET" not in numeric
    assert "SK_ID_CURR" not in numeric


def test_impute_numeric_median() -> None:
    df = pd.DataFrame({"A": [1.0, 2.0, np.nan, 4.0]})
    out = impute_numeric(df, ["A"], "median")
    assert out["A"].isna().sum() == 0
    assert out["A"].iloc[2] == pytest.approx(2.0)


def test_impute_numeric_mean() -> None:
    df = pd.DataFrame({"A": [1.0, 2.0, np.nan, 6.0]})
    out = impute_numeric(df, ["A"], "mean")
    assert out["A"].iloc[2] == pytest.approx(3.0)


def test_impute_numeric_zero() -> None:
    df = pd.DataFrame({"A": [1.0, np.nan]})
    out = impute_numeric(df, ["A"], "zero")
    assert out["A"].iloc[1] == 0.0


@pytest.mark.filterwarnings("ignore:Mean of empty slice")
def test_impute_numeric_all_null_falls_back_to_zero() -> None:
    df = pd.DataFrame({"A": [np.nan, np.nan]})
    out = impute_numeric(df, ["A"], "median")
    assert out["A"].isna().sum() == 0
    assert out["A"].iloc[0] == 0.0


def test_impute_numeric_rejects_unknown_strategy() -> None:
    df = pd.DataFrame({"A": [1.0, np.nan]})
    with pytest.raises(DataError, match="unknown numeric_impute_strategy"):
        impute_numeric(df, ["A"], "mode")


def test_impute_numeric_does_not_mutate_input() -> None:
    df = pd.DataFrame({"A": [1.0, np.nan]})
    impute_numeric(df, ["A"], "median")
    assert df["A"].isna().sum() == 1


def test_impute_categorical() -> None:
    df = pd.DataFrame({"B": ["x", None, "y"]})
    out = impute_categorical(df, ["B"], "missing")
    assert out["B"].isna().sum() == 0
    assert out["B"].iloc[1] == "missing"
    assert out["B"].dtype == object


def test_impute_categorical_does_not_mutate_input() -> None:
    df = pd.DataFrame({"B": ["x", None]})
    impute_categorical(df, ["B"], "missing")
    assert df["B"].isna().sum() == 1


def test_collapse_rare_categories() -> None:
    df = pd.DataFrame({"B": ["a"] * 9 + ["rare"]})
    out, collapsed = collapse_rare_categories(df, ["B"], 0.15)
    assert collapsed == {"B": 1}
    assert OTHER_TOKEN in out["B"].values
    assert "rare" not in out["B"].values


def test_collapse_rare_categories_noop_when_all_common() -> None:
    df = pd.DataFrame({"B": ["a", "b", "a", "b"]})
    out, collapsed = collapse_rare_categories(df, ["B"], 0.1)
    assert collapsed == {}
    assert sorted(out["B"].unique()) == ["a", "b"]


def test_collapse_rare_categories_rejects_bad_freq() -> None:
    with pytest.raises(DataError, match="min_category_frequency"):
        collapse_rare_categories(pd.DataFrame({"B": ["a"]}), ["B"], 1.5)


def test_clean_frame_end_to_end(tmp_path: Path) -> None:
    config = _make_config(tmp_path, min_category_frequency=0.15)
    out, report = clean_frame(config, _frame())

    assert "SPARSE" not in out.columns
    assert "CONSTANT" not in out.columns
    assert "TARGET" in out.columns
    assert "SK_ID_CURR" in out.columns
    assert out.isna().sum().sum() == 0
    assert report["remaining_nulls"] == 0
    assert report["columns_before"] == 8
    assert "SPARSE" in report["dropped_high_null"]
    assert "CONSTANT" in report["dropped_constant"]
    assert "NAME_TYPE" in report["collapsed_rare"]
    assert "AMT_CREDIT" in report["numeric_columns"]
    assert "NAME_TYPE" in report["categorical_columns"]


def test_clean_frame_keeps_constants_when_disabled(tmp_path: Path) -> None:
    config = _make_config(tmp_path, drop_constant=False)
    out, report = clean_frame(config, _frame())
    assert "CONSTANT" in out.columns
    assert report["dropped_constant"] == []


def test_clean_frame_rejects_empty(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    with pytest.raises(DataError, match="empty frame"):
        clean_frame(config, pd.DataFrame())


def test_clean_frame_rejects_missing_target(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    df = pd.DataFrame({"SK_ID_CURR": [1], "AMT_CREDIT": [1.0]})
    with pytest.raises(DataError, match="protected columns"):
        clean_frame(config, df)
