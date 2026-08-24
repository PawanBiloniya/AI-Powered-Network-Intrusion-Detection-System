"""
utils/logger.py
==========================================================
Centralized logging configuration for the AI_IDS project.

Every module obtains a logger via `get_logger(__name__)` so log
formatting, log level, and log destinations (console + rotating
file) stay consistent across the whole application instead of
each module configuring logging independently.
==========================================================
"""

import logging
import os
from logging.handlers import RotatingFileHandler

from config import Config

_CONFIGURED_LOGGERS = set()

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str) -> logging.Logger:
    """
    Returns a configured `logging.Logger` for the given module name.

    The first time a given logger name is requested, it is wired up
    with:
      - a console (stream) handler for interactive feedback
      - a rotating file handler writing to Config.LOG_FILE

    Subsequent calls with the same name reuse the same handlers
    (guarded via `_CONFIGURED_LOGGERS`) so restarts / repeated
    imports never duplicate log lines.
    """
    logger = logging.getLogger(name)

    if name in _CONFIGURED_LOGGERS:
        return logger

    logger.setLevel(getattr(logging, Config.LOG_LEVEL, logging.INFO))

    os.makedirs(Config.LOGS_DIR, exist_ok=True)

    formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = RotatingFileHandler(
        Config.LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=3
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    _CONFIGURED_LOGGERS.add(name)

    return logger
