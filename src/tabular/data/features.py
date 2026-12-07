"""Feature engineering: ratios, time features, target encoding."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tabular.config import Config
from tabular.exceptions import DataError
from tabular.logging import get_logger

logger = get_logger(__name__)

DAYS_PER_YEAR = 365.25


@dataclass
class FeatureBuilder:
    """Fit-on-train, transform-both feature pipeline."""

    config: Config
    numeric_medians: dict[str, float] = field(default_factory=dict)
    category_frequencies: dict[str, float] = field(default_factory=dict)
    target_maps: dict[str, dict[str, float]] = field(default_factory=dict)
    global_mean: float = 0.0
    feature_names: list[str] = field(default_factory=list)
    _fitted: bool = False

    # ---------- ratio features ----------

    def _add_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add credit/income/annuity ratios where both columns exist."""
        out = df.copy()

        pairs = [
            ("CREDIT_INCOME_RATIO", "AMT_CREDIT", "AMT_INCOME_TOTAL"),
            ("ANNUITY_INCOME_RATIO", "AMT_ANNUITY", "AMT_INCOME_TOTAL"),
            ("CREDIT_GOODS_RATIO", "AMT_CREDIT", "AMT_GOODS_PRICE"),
            ("CREDIT_TERM", "AMT_ANNUITY", "AMT_CREDIT"),
            ("INCOME_PER_PERSON", "AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"),
            ("GOODS_INCOME_RATIO", "AMT_GOODS_PRICE", "AMT_INCOME_TOTAL"),
        ]

        added = 0
        for name, numerator, denominator in pairs:
            if numerator not in out.columns or denominator not in out.columns:
                continue
            denom = out[denominator].replace(0, np.nan)
            out[name] = (out[numerator] / denom).astype("float32")
            added += 1

        logger.info("added %d ratio features", added)
        return out

    # ---------- time features ----------

    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert DAYS_* columns to years and add employment ratios."""
        out = df.copy()

        conversions = [
            ("AGE_YEARS", "DAYS_BIRTH"),
            ("EMPLOYED_YEARS", "DAYS_EMPLOYED"),
            ("REGISTRATION_YEARS", "DAYS_REGISTRATION"),
            ("ID_PUBLISH_YEARS", "DAYS_ID_PUBLISH"),
            ("PHONE_CHANGE_YEARS", "DAYS_LAST_PHONE_CHANGE"),
        ]

        added = 0
        for name, source in conversions:
            if source not in out.columns:
                continue
            out[name] = (out[source].abs() / DAYS_PER_YEAR).astype("float32")
            added += 1

        if "AGE_YEARS" in out.columns and "EMPLOYED_YEARS" in out.columns:
            age = out["AGE_YEARS"].replace(0, np.nan)
            out["EMPLOYED_AGE_RATIO"] = (out["EMPLOYED_YEARS"] / age).astype("float32")
            added += 1

        logger.info("added %d time features", added)
        return out

    # ---------- target encoding ----------

    def _fit_target_encoding(
        self,
        df: pd.DataFrame,
        columns: list[str],
        target: str,
    ) -> None:
        """Learn smoothed target means per category from train only."""
        smoothing = self.config.features.target_encode_smoothing
        self.global_mean = float(df[target].mean())

        for col in columns:
            stats = df.groupby(col, dropna=False)[target].agg(["mean", "count"])
            smoothed = (stats["mean"] * stats["count"] + self.global_mean * smoothing) / (
                stats["count"] + smoothing
            )
            self.target_maps[col] = {str(k): float(v) for k, v in smoothed.items()}
            logger.debug("%s: learned %d target-encoded categories", col, len(smoothed))

        logger.info("target encoding fitted on %d columns", len(columns))

    def _apply_target_encoding(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replace categorical columns with their learned target means."""
        out = df.copy()
        for col, mapping in self.target_maps.items():
            if col not in out.columns:
                continue
            encoded = out[col].astype(str).map(mapping)
            out[col] = encoded.fillna(self.global_mean).astype("float32")
        return out

    # ---------- public API ----------

    def fit(self, df: pd.DataFrame, categorical_columns: list[str]) -> FeatureBuilder:
        """Learn medians, frequencies and target maps from the training frame."""
        target = self.config.data.target
        if target not in df.columns:
            raise DataError(f"training frame has no target column '{target}'")

        engineered = self._add_time_features(self._add_ratios(df))
        present = [c for c in categorical_columns if c in engineered.columns]

        self._fit_target_encoding(engineered, present, target)

        numeric = [c for c in engineered.select_dtypes(include="number").columns if c != target]
        self.numeric_medians = {c: float(engineered[c].median()) for c in numeric}

        self.feature_names = numeric + present
        self._fitted = True
        logger.info("fitted FeatureBuilder: %d features", len(self.feature_names))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted pipeline to any frame."""
        if not self._fitted:
            raise DataError("FeatureBuilder.transform called before fit")

        out = self._add_time_features(self._add_ratios(df))
        out = self._apply_target_encoding(out)

        for col, median in self.numeric_medians.items():
            if col in out.columns:
                out[col] = out[col].fillna(median).astype("float32")

        missing = [c for c in self.feature_names if c not in out.columns]
        if missing:
            raise DataError(f"transform is missing fitted features: {missing}")

        logger.info("transformed frame: %s", out.shape)
        return out
