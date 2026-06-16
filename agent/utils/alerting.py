
"""
Webhook alerting handler: emits alerts for ERROR+ log records.
"""
from __future__ import annotations

import json
import logging
import os
import urllib.request
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_WEBHOOK = os.environ.get("ALERT_WEBHOOK_URL", "")
DEFAULT_TIMEOUT = float(os.environ.get("ALERT_TIMEOUT", "5"))


class WebhookAlertHandler(logging.Handler):
    """A logging handler that POSTs ERROR and CRITICAL records to a webhook."""

    def __init__(self, webhook_url: Optional[str] = None, timeout: float = DEFAULT_TIMEOUT):
        super().__init__()
        self.webhook_url = (webhook_url or DEFAULT_WEBHOOK).rstrip("/")
        self.timeout = timeout
        self.setLevel(logging.ERROR)

    def emit(self, record: logging.LogRecord) -> None:
        if not self.webhook_url:
            return
        try:
            payload = {
                "agent": "cat-behavior-agent",
                "level": record.levelname,
                "message": self.format(record),
                "logger": record.name,
                "timestamp": __import__('datetime').datetime.utcnow().isoformat() + "Z",
            }
            data = json.dumps(payload).encode()
            req = urllib.request.Request(
                self.webhook_url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                _ = resp.read()
        except Exception as e:
            logger.debug("Alert webhook failed: %s", e)
