
"""
Benchmark analysis feed for ai-benchmark-agent (folder 22).

Pushes per-session quality metrics to the configured benchmark agent via HTTP.
If the remote agent is unreachable, payloads are queued in SQLite and retried
on the next successful analysis.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

DEFAULT_ENDPOINT = os.environ.get("AI_BENCHMARK_AGENT_URL", "")
DEFAULT_TIMEOUT = float(os.environ.get("BENCHMARK_FEED_TIMEOUT", "5"))


@dataclass
class BenchmarkPayload:
    session_id: str
    cat_id: str
    behavior_label: str
    confidence: float
    urgency_level: str
    llm_provider: str
    llm_cost_usd: float
    latency_ms: float
    model_used: str
    has_wav2vec2: bool
    created_at: str


class BenchmarkFeed:
    """Publish analysis sessions to an external benchmark/quality agent."""

    def __init__(self, memory_manager=None, endpoint: Optional[str] = None):
        self._memory = memory_manager
        self.endpoint = (endpoint or DEFAULT_ENDPOINT).rstrip("/")
        self._timeout = DEFAULT_TIMEOUT
        self._lock = threading.Lock()
        self._ensure_queue_table()

    def _db_conn(self) -> sqlite3.Connection:
        db_path = "data/benchmark_queue.db"
        if self._memory and hasattr(self._memory, "db_path"):
            db_path = self._memory.db_path.replace(".db", "_benchmark_queue.db")
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_queue_table(self) -> None:
        with self._lock, self._db_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS benchmark_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    payload TEXT NOT NULL,
                    attempts INTEGER DEFAULT 0,
                    created_at TEXT
                )
            """)

    def publish(self, payload: BenchmarkPayload) -> Dict[str, Any]:
        """Publish a payload. If the endpoint is unset, queue for later retry."""
        if not self.endpoint:
            self._enqueue(payload)
            return {"status": "queued", "reason": "no_benchmark_endpoint"}

        body = payload.__dict__
        try:
            import urllib.request
            data = json.dumps(body).encode()
            req = urllib.request.Request(
                f"{self.endpoint}/api/v1/benchmark/session",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                result = json.loads(resp.read())
            self._flush_queue()
            return {"status": "published", "response": result}
        except Exception as e:
            logger.warning("Benchmark publish failed: %s", e)
            self._enqueue(payload)
            return {"status": "queued", "reason": str(e)}

    def _enqueue(self, payload: BenchmarkPayload) -> None:
        with self._lock, self._db_conn() as conn:
            conn.execute(
                "INSERT INTO benchmark_queue (payload, attempts, created_at) VALUES (?, 0, ?)",
                (json.dumps(payload.__dict__), datetime.utcnow().isoformat()),
            )
        logger.debug("Benchmark payload queued for %s", payload.session_id)

    def _flush_queue(self) -> None:
        """Retry any queued payloads when the endpoint is healthy."""
        with self._lock, self._db_conn() as conn:
            rows = conn.execute(
                "SELECT id, payload, attempts FROM benchmark_queue ORDER BY id ASC LIMIT 10"
            ).fetchall()
            for row in rows:
                try:
                    body = json.loads(row["payload"])
                    import urllib.request
                    data = json.dumps(body).encode()
                    req = urllib.request.Request(
                        f"{self.endpoint}/api/v1/benchmark/session",
                        data=data,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                        _ = resp.read()
                    conn.execute("DELETE FROM benchmark_queue WHERE id=?", (row["id"],))
                except Exception as e:
                    logger.debug("Retry failed for queued payload %s: %s", row["id"], e)
                    conn.execute(
                        "UPDATE benchmark_queue SET attempts=attempts+1 WHERE id=?",
                        (row["id"],),
                    )
            conn.execute("DELETE FROM benchmark_queue WHERE attempts >= 5")

    def build_payload(
        self,
        session_id: str,
        classification,
        interpretation,
        latency_ms: float,
        cat_id: Optional[str] = None,
    ) -> BenchmarkPayload:
        cost_summary = {"grand_total_usd": 0.0}
        if self._memory:
            try:
                cost_summary = self._memory.get_cost_summary()
            except Exception as e:
                logger.debug("Cost summary fetch failed: %s", e)
        return BenchmarkPayload(
            session_id=session_id,
            cat_id=cat_id or "",
            behavior_label=classification.behavior_label,
            confidence=classification.confidence,
            urgency_level=interpretation.urgency_level,
            llm_provider=interpretation.llm_provider,
            llm_cost_usd=float(cost_summary.get("grand_total_usd", 0.0)),
            latency_ms=latency_ms,
            model_used=classification.model_used,
            has_wav2vec2=classification.has_wav2vec2,
            created_at=datetime.utcnow().isoformat(),
        )
