"""Column pruning, imputation and rare-category collapsing."""

from __future__ import annotations

from typing import Any

import pandas as pd

from tabular.config import Config
from tabular.exceptions import DataError
from tabular.logging import get_logger

logger = get_logger(__name__)

OTHER_TOKEN = "other"
VALID_NUMERIC_STRATEGIES = frozenset({"median", "mean", "zero"})


def protected_columns(config: Config) -> set[str]:
    """Columns that no cleaning step may drop."""
    return {config.data.target, config.data.id_column}


def drop_high_null_columns(
    df: pd.DataFrame,
    threshold: float,
    keep: set[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Drop columns whose null fraction exceeds ``threshold``."""
    if not (0.0 <= threshold <= 1.0):
        raise DataError(f"drop_high_null_threshold must be in [0, 1], got {threshold}")

    null_fraction = df.isna().mean()
    to_drop = [
        str(col) for col, frac in null_fraction.items() if frac > threshold and str(col) not in keep
    ]

    logger.info("dropping %d columns above %.0f%% null", len(to_drop), threshold * 100)
    if to_drop:
        logger.debug("high-null columns: %s", to_drop)
    return df.drop(columns=to_drop), to_drop


def drop_constant_columns(
    df: pd.DataFrame,
    keep: set[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Drop columns that hold a single value throughout."""
    to_drop = [col for col in df.columns if col not in keep and df[col].nunique(dropna=False) <= 1]
    logger.info("dropping %d constant columns", len(to_drop))
    if to_drop:
        logger.debug("constant columns: %s", to_drop)
    return df.drop(columns=to_drop), to_drop


def split_by_dtype(
    df: pd.DataFrame,
    keep: set[str],
) -> tuple[list[str], list[str]]:
    """Return numeric and categorical column names, excluding ``keep``."""
    numeric = [col for col in df.select_dtypes(include="number").columns if col not in keep]
    categorical = [col for col in df.select_dtypes(exclude="number").columns if col not in keep]
    logger.info("split: %d numeric, %d categorical", len(numeric), len(categorical))
    return numeric, categorical


def impute_numeric(
    df: pd.DataFrame,
    columns: list[str],
    strategy: str,
) -> pd.DataFrame:
    """Fill numeric nulls using the configured strategy."""
    if strategy not in VALID_NUMERIC_STRATEGIES:
        raise DataError(
            f"unknown numeric_impute_strategy: {strategy!r}; "
            f"expected one of {sorted(VALID_NUMERIC_STRATEGIES)}"
        )

    out = df.copy()
    filled = 0
    for col in columns:
        if not out[col].isna().any():
            continue
        fill_value: float
        if strategy == "median":
            fill_value = float(out[col].median())
        elif strategy == "mean":
            fill_value = float(out[col].mean())
        else:
            fill_value = 0.0
        if fill_value != fill_value:  # NaN check without pd.isna
            fill_value = 0.0
        out[col] = out[col].fillna(fill_value)
        filled += 1

    logger.info("imputed %d numeric columns with %s", filled, strategy)
    return out


def impute_categorical(
    df: pd.DataFrame,
    columns: list[str],
    value: str,
) -> pd.DataFrame:
    """Fill categorical nulls with a literal token and cast to str."""
    out = df.copy()
    filled = 0
    for col in columns:
        if not out[col].isna().any():
            continue
        out[col] = out[col].fillna(value).astype(str)
        filled += 1

    logger.info("imputed %d categorical columns with %r", filled, value)
    return out


def collapse_rare_categories(
    df: pd.DataFrame,
    columns: list[str],
    min_freq: float,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Replace categories below ``min_freq`` with the token 'other'."""
    if not (0.0 <= min_freq < 1.0):
        raise DataError(f"min_category_frequency must be in [0, 1), got {min_freq}")

    out = df.copy()
    collapsed: dict[str, int] = {}
    for col in columns:
        frequencies = out[col].value_counts(normalize=True)
        rare = frequencies[frequencies < min_freq].index
        if len(rare) == 0:
            continue
        out[col] = out[col].where(~out[col].isin(rare), OTHER_TOKEN)
        collapsed[col] = int(len(rare))
        logger.debug("%s: collapsed %d rare categories", col, len(rare))

    logger.info("collapsed rare categories in %d columns", len(collapsed))
    return out, collapsed


def clean_frame(
    config: Config,
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the full cleaning pipeline and return the frame plus a report."""
    if df.empty:
        raise DataError("cannot clean an empty frame")

    keep = protected_columns(config)
    missing = keep - set(df.columns)
    if missing:
        raise DataError(f"frame is missing protected columns: {sorted(missing)}")

    report: dict[str, Any] = {
        "rows": int(len(df)),
        "columns_before": int(df.shape[1]),
    }

    df, dropped_null = drop_high_null_columns(df, config.features.drop_high_null_threshold, keep)
    report["dropped_high_null"] = dropped_null

    dropped_const: list[str] = []
    if config.features.drop_constant:
        df, dropped_const = drop_constant_columns(df, keep)
    report["dropped_constant"] = dropped_const

    numeric, categorical = split_by_dtype(df, keep)
    df = impute_numeric(df, numeric, config.features.numeric_impute_strategy)
    df = impute_categorical(df, categorical, config.features.categorical_impute_value)

    df, collapsed = collapse_rare_categories(
        df, categorical, config.features.min_category_frequency
    )

    report["collapsed_rare"] = collapsed
    report["numeric_columns"] = numeric
    report["categorical_columns"] = categorical
    report["columns_after"] = int(df.shape[1])
    report["remaining_nulls"] = int(df.isna().sum().sum())

    logger.info(
        "cleaned frame: %s (%d -> %d columns)",
        df.shape,
        report["columns_before"],
        report["columns_after"],
    )
    return df, report
