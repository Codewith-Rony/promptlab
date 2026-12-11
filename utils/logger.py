"""Structured logging setup for PromptLab."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from config.settings import get_settings


def get_logger(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    """Return a configured logger without attaching duplicate handlers.

    Args:
        name: Logger namespace, typically ``__name__``.
        log_file: Optional path for file logging. Defaults to ``logs/promptlab.log``.

    Returns:
        Configured ``logging.Logger`` instance.
    """
    settings = get_settings()
    logger = logging.getLogger(name)
    level = getattr(logging, settings.log_level, logging.INFO)
    logger.setLevel(level)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    target_file = log_file or (settings.logs_dir / "promptlab.log")
    try:
        target_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(target_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        # Console logging remains active if file logging is unavailable.
        logger.debug("File logging could not be initialized at %s", target_file)

    logger.propagate = False
    return logger
