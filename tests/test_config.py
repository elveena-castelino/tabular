"""Tests for the config loader."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from tabular.config import Config, load_config
from tabular.exceptions import ConfigError


def test_loads_default_config() -> None:
    cfg = load_config()
    assert isinstance(cfg, Config)
    assert cfg.data.target == "TARGET"
    assert cfg.data.id_column == "SK_ID_CURR"
    assert cfg.model.name == "lightgbm"
    assert cfg.data.random_state == 42


def test_paths_are_absolute() -> None:
    cfg = load_config()
    assert cfg.paths.raw_dir.is_absolute()
    assert cfg.paths.models_dir.is_absolute()
    assert cfg.paths.raw_dir.name == "raw"


def test_missing_file_raises() -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(Path("does_not_exist.yaml"))


def test_missing_key_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "paths:\n  raw_dir: data/raw\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="missing key"):
        load_config(bad)


def test_bad_split_sum_raises(tmp_path: Path) -> None:
    text = Path("configs/base.yaml").read_text(encoding="utf-8")
    broken = text.replace("test_size: 0.2", "test_size: 0.9").replace(
        "valid_size: 0.2", "valid_size: 0.5"
    )
    bad = tmp_path / "bad.yaml"
    bad.write_text(broken, encoding="utf-8")
    with pytest.raises(ConfigError, match="must be < 1.0"):
        load_config(bad)


def test_bad_direction_raises(tmp_path: Path) -> None:
    text = Path("configs/base.yaml").read_text(encoding="utf-8")
    broken = text.replace("direction: maximize", "direction: sideways")
    bad = tmp_path / "bad.yaml"
    bad.write_text(broken, encoding="utf-8")
    with pytest.raises(ConfigError, match="maximize or minimize"):
        load_config(bad)


def test_config_is_frozen() -> None:
    cfg = load_config()
    with pytest.raises(FrozenInstanceError):
        cfg.data.test_size = 0.5  # type: ignore[misc]
