"""Logging setup driven by config."""

from __future__ import annotations

import logging
import sys
from typing import Any

_CONFIGURED = False


def setup_logging(level: str = "INFO", fmt: str | None = None) -> None:
    """Configure the root logger once. Safe to call repeatedly."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    if fmt is None:
        fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter(fmt))

    root = logging.getLogger()
    root.setLevel(level.upper())
    root.handlers.clear()
    root.addHandler(handler)

    _CONFIGURED = True


def get_logger(name: str, **kwargs: Any) -> logging.Logger:
    """Return a named logger, configuring logging on first use."""
    if not _CONFIGURED:
        setup_logging(
            level=kwargs.get("level", "INFO"),
            fmt=kwargs.get("fmt"),
        )
    return logging.getLogger(name)


def reset_logging() -> None:
    """Tear down configuration. Tests use this between cases."""
    global _CONFIGURED
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.WARNING)
    _CONFIGURED = False
