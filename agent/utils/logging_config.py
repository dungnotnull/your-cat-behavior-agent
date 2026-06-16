
"""
Production logging configuration: structured console output, rotating files,
and optional webhook alerting.
"""
from __future__ import annotations

import logging
import logging.handlers
import os
from typing import Optional

from agent.utils.alerting import WebhookAlertHandler


def configure_logging(level: Optional[str] = None) -> None:
    """Configure rotating logs and optional alerting for production."""
    log_level = (level or os.environ.get("LOG_LEVEL", "INFO")).upper()
    log_dir = os.environ.get("LOG_DIR", "logs")
    os.makedirs(log_dir, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(log_level)
    root.handlers.clear()

    fmt = "%(asctime)s %(levelname)s %(name)s %(message)s"
    formatter = logging.Formatter(fmt)

    # Console handler
    console = logging.StreamHandler()
    console.setLevel(log_level)
    console.setFormatter(formatter)
    root.addHandler(console)

    # Rotating file handler (10 MB x 5 backups)
    file_handler = logging.handlers.RotatingFileHandler(
        os.path.join(log_dir, "cat_behavior_agent.log"),
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    # Error-only rotating file handler
    error_handler = logging.handlers.RotatingFileHandler(
        os.path.join(log_dir, "cat_behavior_agent.errors.log"),
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(formatter)
    root.addHandler(error_handler)

    # Webhook alerting handler (env-controlled)
    alert_handler = WebhookAlertHandler()
    alert_handler.setFormatter(formatter)
    root.addHandler(alert_handler)
