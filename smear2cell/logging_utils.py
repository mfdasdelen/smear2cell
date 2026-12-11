"""Lightweight logging helpers.

The package logs through the standard :mod:`logging` module under the
``smear2cell`` namespace and never configures handlers on import (a library
should stay silent unless the application opts in). Call
:func:`configure_logging` from scripts/notebooks to get sensible output.
"""

from __future__ import annotations

import logging

_LOGGER_NAME = "smear2cell"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger under the ``smear2cell`` namespace."""
    if name is None or name == _LOGGER_NAME:
        return logging.getLogger(_LOGGER_NAME)
    return logging.getLogger(f"{_LOGGER_NAME}.{name}")


def configure_logging(level: int | str = logging.INFO) -> None:
    """Attach a simple stream handler to the package logger (idempotent)."""
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(level)
    if not any(getattr(h, "_smear2cell", False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S")
        )
        handler._smear2cell = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    logger.propagate = False
