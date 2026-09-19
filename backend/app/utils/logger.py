"""
Centralized Production Logging Subsystem for Purananuru RAG.

Provides a unified logger configuration with formatted console output
and persistent UTF-8 file logging in backend/logs/app.log.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
LOGS_DIR = BACKEND_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOGS_DIR / "app.log"

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Configure root app logger
_root_logger = logging.getLogger("purananuru")
_root_logger.setLevel(logging.INFO)

if not _root_logger.handlers:
    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    console_handler.setFormatter(console_formatter)
    _root_logger.addHandler(console_handler)

    # File Handler
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    file_handler.setFormatter(file_formatter)
    _root_logger.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance scoped under the 'purananuru' hierarchy.

    Args:
        name: Usually __name__ or module identifier.

    Returns:
        logging.Logger instance.
    """
    if name.startswith("app."):
        logger_name = f"purananuru.{name}"
    elif not name.startswith("purananuru"):
        logger_name = f"purananuru.{name}"
    else:
        logger_name = name

    return logging.getLogger(logger_name)
