"""Feature engineering: ratios, time features, target encoding."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from tabular.config import Config
from tabular.exceptions import DataError
from tabular.logging import get_logger

logger = get_logger(__name__)

DAYS_PER_YEAR = 365.25
MIN_OOF_FOLDS = 2


@dataclass
class FeatureBuilder:
    """Fit-on-train, transform-both feature pipeline."""

    config: Config
    numeric_medians: dict[str, float] = field(default_factory=dict)
    target_maps: dict[str, dict[str, float]] = field(default_factory=dict)
    global_mean: float = 0.0
    feature_names: list[str] = field(default_factory=list)
    oof_encoded: pd.DataFrame = field(default_factory=pd.DataFrame)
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

    # ---------- column selection ----------

    def _drop_high_null(self, df: pd.DataFrame, target: str) -> pd.DataFrame:
        """Drop columns whose null fraction exceeds the configured threshold."""
        threshold = self.config.features.drop_high_null_threshold
        null_frac = df.isna().mean()
        drop = [c for c in df.columns if c != target and null_frac[c] > threshold]
        if drop:
            logger.info("dropping %d high-null columns (>%.0f%%)", len(drop), threshold * 100)
        return df.drop(columns=drop)

    def _drop_constant(self, df: pd.DataFrame, target: str) -> pd.DataFrame:
        """Drop zero-variance columns when configured to."""
        if not self.config.features.drop_constant:
            return df
        keep = [c for c in df.columns if c == target or df[c].nunique(dropna=False) > 1]
        dropped = len(df.columns) - len(keep)
        if dropped:
            logger.info("dropping %d constant columns", dropped)
        return df[keep]

    def _collapse_rare(self, df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        """Map categories below the frequency floor to the impute value."""
        floor = self.config.features.min_category_frequency
        fill = self.config.features.categorical_impute_value
        out = df.copy()
        for col in columns:
            freq = out[col].value_counts(normalize=True, dropna=False)
            rare = freq[freq < floor].index
            if len(rare):
                out[col] = out[col].where(~out[col].isin(rare), fill)
        return out

    # ---------- target encoding ----------

    @staticmethod
    def _smoothed_map(
        df: pd.DataFrame,
        col: str,
        target: str,
        global_mean: float,
        smoothing: float,
    ) -> dict[str, float]:
        """Smoothed target mean per category, keyed by string."""
        stats = df.groupby(col, dropna=False)[target].agg(["mean", "count"])
        smoothed = (stats["mean"] * stats["count"] + global_mean * smoothing) / (
            stats["count"] + smoothing
        )
        return {str(k): float(v) for k, v in smoothed.items()}

    def _fit_target_encoding(
        self,
        df: pd.DataFrame,
        columns: list[str],
        target: str,
        n_folds: int = 5,
    ) -> None:
        """Learn smoothed target means with out-of-fold encoding on train.

        Stores a full-train map for transforming unseen frames, and an
        out-of-fold encoded copy of train so training rows never see their
        own target. Falls back to the full-train map when the frame is too
        small to stratify.
        """
        smoothing = self.config.features.target_encode_smoothing
        self.global_mean = float(df[target].mean())

        for col in columns:
            self.target_maps[col] = self._smoothed_map(df, col, target, self.global_mean, smoothing)

        smallest_class = int(df[target].value_counts().min()) if len(df) else 0
        folds = min(n_folds, smallest_class)
        if folds < MIN_OOF_FOLDS:
            logger.warning(
                "skipping out-of-fold encoding: smallest class has %d rows (need %d)",
                smallest_class,
                MIN_OOF_FOLDS,
            )
            self.oof_encoded = pd.DataFrame()
            logger.info("target encoding fitted on %d columns (full map only)", len(columns))
            return

        oof = pd.DataFrame(index=df.index, columns=columns, dtype="float32")
        skf = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=self.config.data.random_state,
        )
        for train_idx, hold_idx in skf.split(df, df[target]):
            fold = df.iloc[train_idx]
            held = df.iloc[hold_idx]
            for col in columns:
                mapping = self._smoothed_map(fold, col, target, self.global_mean, smoothing)
                oof.loc[held.index, col] = (
                    held[col].astype(str).map(mapping).fillna(self.global_mean).astype("float32")
                )

        self.oof_encoded = oof
        logger.info("target encoding fitted on %d columns (%d folds)", len(columns), folds)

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

        frame = self._add_time_features(self._add_ratios(df))
        frame = self._drop_high_null(frame, target)
        frame = self._drop_constant(frame, target)

        present = [c for c in categorical_columns if c in frame.columns]
        frame = self._collapse_rare(frame, present)

        self._fit_target_encoding(frame, present, target)

        numeric = [c for c in frame.select_dtypes(include="number").columns if c != target]
        strategy = self.config.features.numeric_impute_strategy
        if strategy == "median":
            self.numeric_medians = {c: float(frame[c].median()) for c in numeric}
        elif strategy == "mean":
            self.numeric_medians = {c: float(frame[c].mean()) for c in numeric}
        else:
            raise DataError(f"unknown numeric_impute_strategy: {strategy}")

        self.feature_names = numeric + present
        self._fitted = True
        logger.info("fitted FeatureBuilder: %d features", len(self.feature_names))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted pipeline to any unseen frame."""
        if not self._fitted:
            raise DataError("FeatureBuilder.transform called before fit")

        out = self._add_time_features(self._add_ratios(df))
        present = [c for c in self.target_maps if c in out.columns]
        out = self._collapse_rare(out, present)
        out = self._apply_target_encoding(out)

        for col, value in self.numeric_medians.items():
            if col in out.columns:
                out[col] = out[col].fillna(value).astype("float32")

        missing = [c for c in self.feature_names if c not in out.columns]
        if missing:
            raise DataError(f"transform is missing fitted features: {missing}")

        logger.info("transformed frame: %s", out.shape)
        return out

    def transform_train(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform the training frame using its out-of-fold encodings."""
        out = self.transform(df)
        if self.oof_encoded.empty:
            logger.warning("no out-of-fold encodings stored; using full-train map")
            return out
        for col in self.oof_encoded.columns:
            if col in out.columns:
                out[col] = self.oof_encoded[col].reindex(out.index).to_numpy()
        return out


# Auxiliary table aggregation

AUX_AGG_FILENAME = "aux_agg.parquet"

# table name -> columns to aggregate (None = every numeric column)
_AUX_TABLES: dict[str, list[str] | None] = {
    "bureau": ["DAYS_CREDIT", "CREDIT_DAY_OVERDUE", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT"],
    "bureau_balance": ["MONTHS_BALANCE"],
    "previous_application": [
        "AMT_APPLICATION",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "DAYS_DECISION",
        "CNT_PAYMENT",
    ],
    "POS_CASH_balance": ["MONTHS_BALANCE", "CNT_INSTALMENT", "SK_DPD"],
    "installments_payments": ["AMT_INSTALMENT", "AMT_PAYMENT", "DAYS_ENTRY_PAYMENT"],
    "credit_card_balance": ["AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL", "SK_DPD"],
}


def aggregate_auxiliary(config: Config) -> pd.DataFrame:
    """Aggregate every auxiliary table to one row per SK_ID_CURR.

    Each source table is grouped by SK_ID_CURR and summarised with count,
    mean, max, min and sum on its chosen numeric columns. Output columns are
    prefixed with the source table name so joins never collide. The result is
    written to <processed_dir>/aux_agg.parquet and returned.
    """
    raw_dir = config.paths.raw_dir
    out_path = config.paths.processed_dir / AUX_AGG_FILENAME

    frames: list[pd.DataFrame] = []

    for table, columns in _AUX_TABLES.items():
        path = raw_dir / f"{table}.csv"
        if not path.exists():
            raise DataError(f"Auxiliary table not found: {path}")

        df = pd.read_csv(path)
        if "SK_ID_CURR" not in df.columns:
            raise DataError(f"{table} has no SK_ID_CURR column")

        use = columns or [
            c for c in df.columns if c != "SK_ID_CURR" and pd.api.types.is_numeric_dtype(df[c])
        ]
        use = [c for c in use if c in df.columns]
        if not use:
            raise DataError(f"{table} has no numeric columns to aggregate")
        stat_names: list[str] = ["count", "mean", "max", "min", "sum"]
        agg = df.groupby("SK_ID_CURR")[use].agg(stat_names)  # type: ignore[arg-type]

        new_columns: list[str] = [
            f"{table}_{column}_{stat.upper()}" for column in use for stat in stat_names
        ]

        agg.columns = pd.Index(new_columns)

        frames.append(agg.reset_index())

        logger.info("Aggregated %s: %d rows -> %d features", table, len(df), agg.shape[1] - 1)

    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on="SK_ID_CURR", how="outer")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_path, index=False)
    logger.info("Wrote %s with shape %s", out_path, merged.shape)

    return merged
