"""Typed, validated access to configs/base.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from tabular.exceptions import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "base.yaml"


@dataclass(frozen=True)
class Paths:
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    models_dir: Path
    reports_dir: Path
    figures_dir: Path


@dataclass(frozen=True)
class DataConfig:
    train_file: str
    test_file: str
    target: str
    id_column: str
    tables: dict[str, str]
    test_size: float
    valid_size: float
    random_state: int


@dataclass(frozen=True)
class FeatureConfig:
    numeric_impute_strategy: str
    categorical_impute_value: str
    min_category_frequency: float
    target_encode_smoothing: float
    drop_high_null_threshold: float
    drop_constant: bool


@dataclass(frozen=True)
class ModelConfig:
    name: str
    params: dict[str, Any]
    early_stopping_rounds: int


@dataclass(frozen=True)
class TuningConfig:
    n_trials: int
    timeout_seconds: int
    metric: str
    direction: str


@dataclass(frozen=True)
class EvaluationConfig:
    threshold_metric: str
    calibration_bins: int
    top_k_features: int


@dataclass(frozen=True)
class LoggingConfig:
    level: str
    format: str


@dataclass(frozen=True)
class Config:
    paths: Paths
    data: DataConfig
    features: FeatureConfig
    model: ModelConfig
    tuning: TuningConfig
    evaluation: EvaluationConfig
    logging: LoggingConfig


def _require(section: dict[str, Any], key: str, where: str) -> Any:
    if key not in section:
        raise ConfigError(f"missing key '{key}' in section '{where}'")
    return section[key]


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = _require(raw, name, "root")
    if not isinstance(value, dict):
        raise ConfigError(f"section '{name}' must be a mapping, got {type(value).__name__}")
    return value


def load_config(path: Path | str | None = None) -> Config:
    """Load and validate the YAML config into frozen dataclasses."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG

    if not config_path.exists():
        raise ConfigError(f"config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ConfigError(f"config root must be a mapping, got {type(raw).__name__}")

    p = _section(raw, "paths")
    paths = Paths(
        raw_dir=REPO_ROOT / _require(p, "raw_dir", "paths"),
        interim_dir=REPO_ROOT / _require(p, "interim_dir", "paths"),
        processed_dir=REPO_ROOT / _require(p, "processed_dir", "paths"),
        models_dir=REPO_ROOT / _require(p, "models_dir", "paths"),
        reports_dir=REPO_ROOT / _require(p, "reports_dir", "paths"),
        figures_dir=REPO_ROOT / _require(p, "figures_dir", "paths"),
    )

    d = _section(raw, "data")
    data = DataConfig(
        train_file=_require(d, "train_file", "data"),
        test_file=_require(d, "test_file", "data"),
        target=_require(d, "target", "data"),
        id_column=_require(d, "id_column", "data"),
        tables=_require(d, "tables", "data"),
        test_size=float(_require(d, "test_size", "data")),
        valid_size=float(_require(d, "valid_size", "data")),
        random_state=int(_require(d, "random_state", "data")),
    )

    f = _section(raw, "features")
    features = FeatureConfig(
        numeric_impute_strategy=_require(f, "numeric_impute_strategy", "features"),
        categorical_impute_value=_require(f, "categorical_impute_value", "features"),
        min_category_frequency=float(_require(f, "min_category_frequency", "features")),
        target_encode_smoothing=float(_require(f, "target_encode_smoothing", "features")),
        drop_high_null_threshold=float(_require(f, "drop_high_null_threshold", "features")),
        drop_constant=bool(_require(f, "drop_constant", "features")),
    )

    m = _section(raw, "model")
    model = ModelConfig(
        name=_require(m, "name", "model"),
        params=_require(m, "params", "model"),
        early_stopping_rounds=int(_require(m, "early_stopping_rounds", "model")),
    )

    t = _section(raw, "tuning")
    tuning = TuningConfig(
        n_trials=int(_require(t, "n_trials", "tuning")),
        timeout_seconds=int(_require(t, "timeout_seconds", "tuning")),
        metric=_require(t, "metric", "tuning"),
        direction=_require(t, "direction", "tuning"),
    )

    e = _section(raw, "evaluation")
    evaluation = EvaluationConfig(
        threshold_metric=_require(e, "threshold_metric", "evaluation"),
        calibration_bins=int(_require(e, "calibration_bins", "evaluation")),
        top_k_features=int(_require(e, "top_k_features", "evaluation")),
    )

    lg = _section(raw, "logging")
    logging_cfg = LoggingConfig(
        level=_require(lg, "level", "logging"),
        format=_require(lg, "format", "logging"),
    )

    if not (0.0 < data.test_size < 1.0):
        raise ConfigError(f"data.test_size must be in (0, 1), got {data.test_size}")
    if not (0.0 < data.valid_size < 1.0):
        raise ConfigError(f"data.valid_size must be in (0, 1), got {data.valid_size}")
    if data.test_size + data.valid_size >= 1.0:
        raise ConfigError("data.test_size + data.valid_size must be < 1.0")
    if tuning.direction not in {"maximize", "minimize"}:
        raise ConfigError(f"tuning.direction must be maximize or minimize, got {tuning.direction}")

    return Config(
        paths=paths,
        data=data,
        features=features,
        model=model,
        tuning=tuning,
        evaluation=evaluation,
        logging=logging_cfg,
    )
