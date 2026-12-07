"""Tests for ratio, time and target-encoded features."""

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
from tabular.data.features import DAYS_PER_YEAR, FeatureBuilder
from tabular.exceptions import DataError


def _make_config(
    tmp_path: Path,
    target_encode_smoothing: float = 10.0,
    numeric_impute_strategy: str = "median",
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
            categorical_impute_value="missing",
            min_category_frequency=0.01,
            target_encode_smoothing=target_encode_smoothing,
            drop_high_null_threshold=0.6,
            drop_constant=True,
        ),
        model=ModelConfig(name="lightgbm", params={}, early_stopping_rounds=50),
        tuning=TuningConfig(n_trials=10, timeout_seconds=60, metric="auc", direction="maximize"),
        evaluation=EvaluationConfig(threshold_metric="f1", calibration_bins=10, top_k_features=20),
        logging=LoggingConfig(level="INFO", format="%(message)s"),
    )


def _train_frame() -> pd.DataFrame:
    """A frame with every column the builder looks for."""
    return pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3, 4, 5, 6],
            "TARGET": [0, 1, 0, 1, 0, 1],
            "AMT_CREDIT": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
            "AMT_INCOME_TOTAL": [50.0, 50.0, 100.0, 100.0, 200.0, 200.0],
            "AMT_ANNUITY": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "AMT_GOODS_PRICE": [80.0, 160.0, 240.0, 320.0, 400.0, 480.0],
            "CNT_FAM_MEMBERS": [2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
            "DAYS_BIRTH": [-10000, -12000, -14000, -16000, -18000, -20000],
            "DAYS_EMPLOYED": [-1000, -2000, -3000, -4000, -5000, -6000],
            "DAYS_REGISTRATION": [-500, -600, -700, -800, -900, -1000],
            "DAYS_ID_PUBLISH": [-200, -300, -400, -500, -600, -700],
            "DAYS_LAST_PHONE_CHANGE": [-100, -200, -300, -400, -500, -600],
            "NAME_CONTRACT_TYPE": ["Cash", "Cash", "Revolving", "Revolving", "Cash", "Cash"],
            "CODE_GENDER": ["M", "F", "M", "F", "M", "F"],
        }
    )


def _big_frame(n_per_class: int = 60) -> pd.DataFrame:
    """A frame large enough for 5-fold stratified out-of-fold encoding."""
    rows = n_per_class * 2
    return pd.DataFrame(
        {
            "SK_ID_CURR": list(range(rows)),
            "TARGET": [0] * n_per_class + [1] * n_per_class,
            "AMT_CREDIT": [float(i) for i in range(rows)],
            "AMT_INCOME_TOTAL": [100.0] * rows,
            "AMT_ANNUITY": [10.0] * rows,
            "AMT_GOODS_PRICE": [90.0] * rows,
            "CNT_FAM_MEMBERS": [3.0] * rows,
            "DAYS_BIRTH": [-10000 - i for i in range(rows)],
            "DAYS_EMPLOYED": [-1000 - i for i in range(rows)],
            "DAYS_REGISTRATION": [-500 - i for i in range(rows)],
            "DAYS_ID_PUBLISH": [-200 - i for i in range(rows)],
            "DAYS_LAST_PHONE_CHANGE": [-100 - i for i in range(rows)],
            "NAME_CONTRACT_TYPE": ["Cash", "Revolving"] * n_per_class,
            "CODE_GENDER": ["M", "F"] * n_per_class,
        }
    )


def _test_frame() -> pd.DataFrame:
    """A frame with the same features but no target."""
    return pd.DataFrame(
        {
            "SK_ID_CURR": [7, 8],
            "AMT_CREDIT": [700.0, 800.0],
            "AMT_INCOME_TOTAL": [250.0, 300.0],
            "AMT_ANNUITY": [70.0, 80.0],
            "AMT_GOODS_PRICE": [560.0, 640.0],
            "CNT_FAM_MEMBERS": [5.0, 5.0],
            "DAYS_BIRTH": [-22000, -24000],
            "DAYS_EMPLOYED": [-7000, -8000],
            "DAYS_REGISTRATION": [-1100, -1200],
            "DAYS_ID_PUBLISH": [-800, -900],
            "DAYS_LAST_PHONE_CHANGE": [-700, -800],
            "NAME_CONTRACT_TYPE": ["Cash", "Revolving"],
            "CODE_GENDER": ["M", "F"],
        }
    )


CATEGORICALS = ["NAME_CONTRACT_TYPE", "CODE_GENDER"]


# ratio features


def test_add_ratios_credit_income(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    out = builder._add_ratios(_train_frame())
    assert "CREDIT_INCOME_RATIO" in out.columns
    assert out["CREDIT_INCOME_RATIO"].iloc[0] == pytest.approx(2.0)


def test_add_ratios_annuity_income(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    out = builder._add_ratios(_train_frame())
    assert out["ANNUITY_INCOME_RATIO"].iloc[0] == pytest.approx(0.2)


def test_add_ratios_credit_term(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    out = builder._add_ratios(_train_frame())
    assert out["CREDIT_TERM"].iloc[0] == pytest.approx(0.1)


def test_add_ratios_zero_denominator_becomes_nan(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    df = _train_frame()
    df.loc[0, "AMT_INCOME_TOTAL"] = 0.0
    out = builder._add_ratios(df)
    assert pd.isna(out["CREDIT_INCOME_RATIO"].iloc[0])


def test_add_ratios_skips_missing_columns(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    df = _train_frame().drop(columns=["AMT_GOODS_PRICE"])
    out = builder._add_ratios(df)
    assert "CREDIT_GOODS_RATIO" not in out.columns
    assert "CREDIT_INCOME_RATIO" in out.columns


def test_add_ratios_dtype_is_float32(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    out = builder._add_ratios(_train_frame())
    assert out["CREDIT_INCOME_RATIO"].dtype == "float32"


def test_add_ratios_does_not_mutate_input(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    df = _train_frame()
    builder._add_ratios(df)
    assert "CREDIT_INCOME_RATIO" not in df.columns


# time features


def test_add_time_features_age_years(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    out = builder._add_time_features(_train_frame())
    assert "AGE_YEARS" in out.columns
    assert out["AGE_YEARS"].iloc[0] == pytest.approx(10000 / DAYS_PER_YEAR)


def test_add_time_features_uses_abs(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    out = builder._add_time_features(_train_frame())
    assert (out["AGE_YEARS"] > 0).all()
    assert (out["EMPLOYED_YEARS"] > 0).all()


def test_add_time_features_employed_age_ratio(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    out = builder._add_time_features(_train_frame())
    assert "EMPLOYED_AGE_RATIO" in out.columns
    assert out["EMPLOYED_AGE_RATIO"].iloc[0] == pytest.approx(0.1)


def test_add_time_features_skips_missing_source(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    df = _train_frame().drop(columns=["DAYS_REGISTRATION"])
    out = builder._add_time_features(df)
    assert "REGISTRATION_YEARS" not in out.columns
    assert "AGE_YEARS" in out.columns


def test_add_time_features_no_ratio_without_both(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    df = _train_frame().drop(columns=["DAYS_EMPLOYED"])
    out = builder._add_time_features(df)
    assert "EMPLOYED_AGE_RATIO" not in out.columns


# target encoding


def test_fit_target_encoding_learns_map(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    df = _train_frame()
    builder._fit_target_encoding(df, CATEGORICALS, "TARGET")
    assert set(builder.target_maps) == set(CATEGORICALS)
    assert builder.global_mean == pytest.approx(0.5)


def test_fit_target_encoding_smoothing_pulls_to_mean(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path, target_encode_smoothing=10.0))
    df = _train_frame()
    builder._fit_target_encoding(df, CATEGORICALS, "TARGET")
    # CODE_GENDER: "M" at rows 0,2,4 -> TARGET 0,0,0 -> mean 0.0, count 3
    # smoothed = (0.0*3 + 0.5*10) / (3 + 10) = 5.0 / 13
    assert builder.target_maps["CODE_GENDER"]["M"] == pytest.approx(5.0 / 13.0)


def test_fit_target_encoding_heavy_smoothing(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path, target_encode_smoothing=1000.0))
    df = _train_frame()
    builder._fit_target_encoding(df, CATEGORICALS, "TARGET")
    value = builder.target_maps["CODE_GENDER"]["M"]
    assert value == pytest.approx(0.5, abs=0.01)


def test_fit_target_encoding_small_frame_uses_fewer_folds(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    builder._fit_target_encoding(_train_frame(), CATEGORICALS, "TARGET")
    # 6 rows, 3 per class -> folds clamp to 3, OOF still runs.
    assert not builder.oof_encoded.empty
    assert set(builder.oof_encoded.columns) == set(CATEGORICALS)
    assert len(builder.oof_encoded) == 6


def test_fit_target_encoding_single_class_member_skips_oof(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    frame = pd.DataFrame(
        {
            "TARGET": [0, 0, 0, 1],
            "NAME_CONTRACT_TYPE": ["Cash", "Cash", "Revolving", "Cash"],
            "CODE_GENDER": ["M", "F", "M", "F"],
        }
    )
    builder._fit_target_encoding(frame, CATEGORICALS, "TARGET")
    # smallest class has 1 member -> folds = 1 -> below MIN_OOF_FOLDS.
    assert builder.oof_encoded.empty
    assert set(builder.target_maps) == set(CATEGORICALS)


def test_fit_target_encoding_large_frame_builds_oof(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    builder._fit_target_encoding(_big_frame(), CATEGORICALS, "TARGET")
    assert not builder.oof_encoded.empty
    assert set(builder.oof_encoded.columns) == set(CATEGORICALS)


def test_apply_target_encoding_replaces_categories(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    df = _train_frame()
    builder._fit_target_encoding(df, CATEGORICALS, "TARGET")
    out = builder._apply_target_encoding(df)
    assert out["NAME_CONTRACT_TYPE"].dtype == "float32"
    assert out["NAME_CONTRACT_TYPE"].notna().all()


def test_apply_target_encoding_unseen_category_gets_global_mean(
    tmp_path: Path,
) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    builder._fit_target_encoding(_train_frame(), CATEGORICALS, "TARGET")
    unseen = pd.DataFrame({"NAME_CONTRACT_TYPE": ["Brand New Type"]})
    out = builder._apply_target_encoding(unseen)
    assert out["NAME_CONTRACT_TYPE"].iloc[0] == pytest.approx(builder.global_mean)


# fit / transform


def test_fit_requires_target(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    df = _train_frame().drop(columns=["TARGET"])
    with pytest.raises(DataError, match="no target column"):
        builder.fit(df, CATEGORICALS)


def test_transform_before_fit_raises(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    with pytest.raises(DataError, match="before fit"):
        builder.transform(_test_frame())


def test_fit_returns_self(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    assert builder.fit(_train_frame(), CATEGORICALS) is builder


def test_fit_sets_feature_names(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    builder.fit(_train_frame(), CATEGORICALS)
    assert "CREDIT_INCOME_RATIO" in builder.feature_names
    assert "AGE_YEARS" in builder.feature_names
    assert "NAME_CONTRACT_TYPE" in builder.feature_names
    assert "TARGET" not in builder.feature_names


def test_fit_records_numeric_medians(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    builder.fit(_train_frame(), CATEGORICALS)
    assert "AMT_CREDIT" in builder.numeric_medians
    assert builder.numeric_medians["AMT_CREDIT"] == pytest.approx(350.0)


def test_fit_unknown_impute_strategy_raises(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path, numeric_impute_strategy="mode"))
    with pytest.raises(DataError, match="unknown numeric_impute_strategy"):
        builder.fit(_train_frame(), CATEGORICALS)


def test_transform_fills_nulls_with_fitted_median(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    builder.fit(_train_frame(), CATEGORICALS)
    df = _test_frame()
    df.loc[0, "AMT_CREDIT"] = np.nan
    out = builder.transform(df)
    assert out["AMT_CREDIT"].iloc[0] == pytest.approx(350.0)


def test_transform_output_has_no_nulls(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    builder.fit(_train_frame(), CATEGORICALS)
    out = builder.transform(_test_frame())
    assert out[builder.feature_names].isna().sum().sum() == 0


def test_transform_keeps_all_fitted_features(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    builder.fit(_train_frame(), CATEGORICALS)
    out = builder.transform(_test_frame())
    missing = [c for c in builder.feature_names if c not in out.columns]
    assert missing == []


def test_transform_raises_on_missing_feature(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    builder.fit(_train_frame(), CATEGORICALS)
    df = _test_frame().drop(columns=["AMT_CREDIT"])
    with pytest.raises(DataError, match="missing fitted features"):
        builder.transform(df)


def test_transform_numeric_columns_are_float32(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    builder.fit(_train_frame(), CATEGORICALS)
    out = builder.transform(_test_frame())
    for col in builder.feature_names:
        assert out[col].dtype == "float32", col


def test_transform_does_not_mutate_input(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    builder.fit(_train_frame(), CATEGORICALS)
    df = _test_frame()
    before = df.shape[1]
    builder.transform(df)
    assert df.shape[1] == before
    assert "CREDIT_INCOME_RATIO" not in df.columns


def test_no_leakage_test_rows_do_not_change_maps(tmp_path: Path) -> None:
    builder = FeatureBuilder(_make_config(tmp_path))
    builder.fit(_train_frame(), CATEGORICALS)
    before = dict(builder.target_maps["NAME_CONTRACT_TYPE"])
    builder.transform(_test_frame())
    assert builder.target_maps["NAME_CONTRACT_TYPE"] == before


# leakage and config behaviour


def test_target_encoding_is_out_of_fold(tmp_path: Path) -> None:
    frame = _big_frame(n_per_class=60)
    builder = FeatureBuilder(_make_config(tmp_path)).fit(frame, ["CODE_GENDER"])
    encoded = builder.transform_train(frame)["CODE_GENDER"]
    # In-sample encoding would give every "M" row exactly one value.
    assert encoded[frame["CODE_GENDER"] == "M"].nunique() > 1


def test_transform_train_matches_full_map_when_oof_skipped(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "TARGET": [0, 0, 0, 1],
            "NAME_CONTRACT_TYPE": ["Cash", "Cash", "Revolving", "Cash"],
            "CODE_GENDER": ["M", "F", "M", "F"],
            "AMT_CREDIT": [100.0, 200.0, 300.0, 400.0],
        }
    )
    builder = FeatureBuilder(_make_config(tmp_path)).fit(frame, CATEGORICALS)
    assert builder.oof_encoded.empty
    oof = builder.transform_train(frame)
    full = builder.transform(frame)
    pd.testing.assert_series_equal(oof["CODE_GENDER"], full["CODE_GENDER"])


def test_rare_categories_collapse(tmp_path: Path) -> None:
    frame = _big_frame(n_per_class=100)
    frame["NAME_CONTRACT_TYPE"] = "common"
    frame.loc[0, "NAME_CONTRACT_TYPE"] = "rare"
    builder = FeatureBuilder(_make_config(tmp_path)).fit(frame, ["NAME_CONTRACT_TYPE"])
    assert "rare" not in builder.target_maps["NAME_CONTRACT_TYPE"]


def test_constant_columns_dropped(tmp_path: Path) -> None:
    frame = _big_frame(n_per_class=60)
    frame["CONST"] = 5
    builder = FeatureBuilder(_make_config(tmp_path)).fit(frame, [])
    assert "CONST" not in builder.feature_names


def test_high_null_columns_dropped(tmp_path: Path) -> None:
    frame = _big_frame(n_per_class=60)
    frame["MOSTLY_NULL"] = np.nan
    frame.loc[frame.index[:10], "MOSTLY_NULL"] = 1.0
    builder = FeatureBuilder(_make_config(tmp_path)).fit(frame, [])
    assert "MOSTLY_NULL" not in builder.feature_names


def test_high_null_kept_when_below_threshold(tmp_path: Path) -> None:
    frame = _big_frame(n_per_class=60)
    frame["HALF_NULL"] = np.nan
    frame.loc[frame.index[:60], "HALF_NULL"] = 1.0
    builder = FeatureBuilder(_make_config(tmp_path)).fit(frame, [])
    assert "HALF_NULL" in builder.feature_names


def test_target_never_dropped_as_constant(tmp_path: Path) -> None:
    frame = _big_frame(n_per_class=60)
    frame["TARGET"] = 0
    builder = FeatureBuilder(_make_config(tmp_path)).fit(frame, [])
    assert "TARGET" not in builder.feature_names
