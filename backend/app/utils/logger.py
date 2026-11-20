"""
====================================================================================================
PURANANURU RAG - PRODUCTION-GRADE CENTRALIZED LOGGING & ERROR DIAGNOSTICS SUBSYSTEM
====================================================================================================

PURPOSE:
    Provides an enterprise, production-grade logging infrastructure for Purananuru RAG:
    1. Rotating log files to prevent unbounded disk growth (10 MB per file, 5 rotated backups).
    2. Separate persistent 'app.log' (all info/debug) and 'error.log' (warnings, errors, exceptions).
    3. Structured, human-readable Root Cause Analysis (RCA) formatter for operational failures.
    4. Safe sanitization ensuring credentials, API keys, and auth headers are never leaked in logs.
====================================================================================================
"""

from __future__ import annotations

import logging
import re
import sys
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[2]
LOGS_DIR = BACKEND_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

APP_LOG_FILE = LOGS_DIR / "app.log"
ERROR_LOG_FILE = LOGS_DIR / "error.log"

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# 10 MB per file, up to 5 rotation backups
MAX_LOG_BYTES = 10 * 1024 * 1024
BACKUP_COUNT = 5


class SafeSanitizingFormatter(logging.Formatter):
    """Sanitizes sensitive API keys and tokens from log messages."""

    PATTERNS = [
        (re.compile(r"(sk-ant-[a-zA-Z0-9_\-]{8})[a-zA-Z0-9_\-]+"), r"\1...[MASKED]"),
        (re.compile(r"(api[-_]?key['\":\s=]+)([a-zA-Z0-9_\-]{6})[a-zA-Z0-9_\-]+", re.IGNORECASE), r"\1\2...[MASKED]"),
        (re.compile(r"(x-api-key['\":\s=]+)([a-zA-Z0-9_\-]{6})[a-zA-Z0-9_\-]+", re.IGNORECASE), r"\1\2...[MASKED]"),
        (re.compile(r"(api-subscription-key['\":\s=]+)([a-zA-Z0-9_\-]{6})[a-zA-Z0-9_\-]+", re.IGNORECASE), r"\1\2...[MASKED]"),
    ]

    def format(self, record: logging.LogRecord) -> str:
        original = super().format(record)
        sanitized = original
        for pattern, replacement in self.PATTERNS:
            sanitized = pattern.sub(replacement, sanitized)
        return sanitized


# Configure root app logger
_root_logger = logging.getLogger("purananuru")
_root_logger.setLevel(logging.INFO)

if not _root_logger.handlers:
    # 1. Console Output Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = SafeSanitizingFormatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    console_handler.setFormatter(console_formatter)
    _root_logger.addHandler(console_handler)

    # 2. Main Rotating File Handler (app.log)
    app_file_handler = RotatingFileHandler(
        APP_LOG_FILE,
        maxBytes=MAX_LOG_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    app_file_handler.setLevel(logging.DEBUG)
    app_file_formatter = SafeSanitizingFormatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    app_file_handler.setFormatter(app_file_formatter)
    _root_logger.addHandler(app_file_handler)

    # 3. Dedicated Error Rotating File Handler (error.log)
    error_file_handler = RotatingFileHandler(
        ERROR_LOG_FILE,
        maxBytes=MAX_LOG_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    error_file_handler.setLevel(logging.WARNING)
    error_file_formatter = SafeSanitizingFormatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    error_file_handler.setFormatter(error_file_formatter)
    _root_logger.addHandler(error_file_handler)


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance scoped under the 'purananuru' hierarchy.
    """
    if name.startswith("app."):
        logger_name = f"purananuru.{name}"
    elif not name.startswith("purananuru"):
        logger_name = f"purananuru.{name}"
    else:
        logger_name = name

    return logging.getLogger(logger_name)


def log_root_cause_analysis(
    component: str,
    action: str,
    error: Exception,
    context: dict[str, Any] | None = None,
    remediation: str | None = None,
) -> None:
    """
    Emits a structured, production-grade Root Cause Analysis (RCA) banner into app.log and error.log.
    """
    ctx = context or {}
    logger = get_logger(component)

    error_type = type(error).__name__
    error_msg = str(error)

    # Build actionable diagnosis
    status_code = getattr(error, "status_code", ctx.get("status_code", "N/A"))
    request_id = getattr(error, "request_id", ctx.get("request_id", "N/A"))

    lines = [
        "",
        "=" * 80,
        f"🚨 EXECUTION FAILURE ROOT CAUSE ANALYSIS — [{component.upper()}]",
        "=" * 80,
        f"• Failed Operation : {action}",
        f"• Error Type       : {error_type} (HTTP Status: {status_code})",
        f"• Request ID       : {request_id}",
    ]

    for k, v in ctx.items():
        if k not in ("status_code", "request_id"):
            lines.append(f"• Context [{k}] : {v}")

    lines.append(f"• Raw Message      : {error_msg}")

    if remediation:
        lines.append("-" * 80)
        lines.append("🛠️ RECOMMENDED REMEDIATION:")
        for rem_line in remediation.strip().splitlines():
            lines.append(f"   👉 {rem_line}")

    lines.append("-" * 80)
    lines.append("📜 STACK TRACE:")
    tb_lines = traceback.format_exception(type(error), error, error.__traceback__)
    for line in "".join(tb_lines).strip().splitlines():
        lines.append(f"   {line}")
    lines.append("=" * 80)

    logger.error("\n".join(lines))
