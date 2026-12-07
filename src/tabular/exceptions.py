"""Exception hierarchy for tabular."""

from __future__ import annotations

from mlkit import MLKitError


class TabularError(MLKitError):
    """Base class for every error raised by this package."""


class ConfigError(TabularError):
    """Raised when a config file is missing, malformed, or invalid."""


class DataError(TabularError):
    """Raised when a data file is missing, empty, or has the wrong schema."""


class FeatureError(TabularError):
    """Raised when feature engineering cannot proceed."""


class ModelError(TabularError):
    """Raised when training, loading, or predicting fails."""


class EvaluationError(TabularError):
    """Raised when metrics cannot be computed."""
