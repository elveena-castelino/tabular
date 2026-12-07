"""Smoke-check the feature pipeline on the real Home Credit data."""

from __future__ import annotations

import time

from tabular.config import load_config
from tabular.data.clean import clean_frame
from tabular.data.features import FeatureBuilder
from tabular.data.load import load_application


def main() -> None:
    config = load_config()

    start = time.perf_counter()
    train_raw, test_raw = load_application(config)
    print(f"raw train: {train_raw.shape}  ({time.perf_counter() - start:.1f}s)")
    print(f"raw test:  {test_raw.shape}")

    start = time.perf_counter()
    train = clean_frame(train_raw, config)
    print(f"cleaned: {train.shape}  ({time.perf_counter() - start:.1f}s)")

    categoricals = [
        c
        for c in train.select_dtypes(include=["object", "category"]).columns
        if c != config.data.target
    ]
    print(f"categoricals: {len(categoricals)}")

    start = time.perf_counter()
    builder = FeatureBuilder(config).fit(train, categoricals)
    print(f"fit: {time.perf_counter() - start:.1f}s")

    start = time.perf_counter()
    features = builder.transform(train)
    print(f"transform: {time.perf_counter() - start:.1f}s")

    print(f"features: {features.shape}")
    print(f"feature count: {len(builder.feature_names)}")
    nulls = int(features[builder.feature_names].isna().sum().sum())
    print(f"nulls in feature set: {nulls}")
    print("dtypes:")
    print(features[builder.feature_names].dtypes.value_counts().to_string())
    print("sample engineered columns:")
    for col in [
        "CREDIT_INCOME_RATIO",
        "ANNUITY_INCOME_RATIO",
        "CREDIT_TERM",
        "AGE_YEARS",
        "EMPLOYED_AGE_RATIO",
    ]:
        if col in features.columns:
            print(
                f"  {col}: min={features[col].min():.4f} "
                f"median={features[col].median():.4f} "
                f"max={features[col].max():.4f}"
            )


if __name__ == "__main__":
    main()
