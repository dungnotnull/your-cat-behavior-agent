"""
Persistent memory management for cat behavior agent.
SQLite WAL mode: 5 tables — analysis_sessions, cat_profiles, behavior_patterns,
llm_cost_log, knowledge_hashes.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import hashlib
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "cat_behavior.db"
)


class MemoryManager:
    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self._lock = threading.Lock()
        self._closed = False
        self._init_db()

    def close(self) -> None:
        """Checkpoint WAL files and release any open SQLite handles."""
        with self._lock:
            if self._closed:
                return
            try:
                conn = sqlite3.connect(self.db_path, check_same_thread=False)
                conn.execute("PRAGMA wal_checkpoint")
                conn.close()
            except Exception as e:
                logger.debug("MemoryManager close error: %s", e)
            self._closed = True

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._conn() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS analysis_sessions (
                session_id TEXT PRIMARY KEY,
                cat_id TEXT,
                audio_path TEXT,
                behavior_label TEXT,
                confidence REAL,
                secondary_label TEXT,
                secondary_confidence REAL,
                urgency_level TEXT,
                f0_mean REAL,
                purr_detected INTEGER,
                purr_band_energy REAL,
                duration REAL,
                feature_dims INTEGER,
                has_wav2vec2 INTEGER,
                heuristic_cat_score REAL,
                model_used TEXT,
                llm_provider TEXT,
                narrative TEXT,
                guidance_steps TEXT,
                breed_context TEXT,
                created_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_sessions_cat ON analysis_sessions(cat_id);
            CREATE INDEX IF NOT EXISTS idx_sessions_label ON analysis_sessions(behavior_label);
            CREATE INDEX IF NOT EXISTS idx_sessions_time ON analysis_sessions(created_at);

            CREATE TABLE IF NOT EXISTS cat_profiles (
                cat_id TEXT PRIMARY KEY,
                name TEXT,
                breed TEXT,
                age_years REAL,
                sex TEXT,
                is_neutered INTEGER,
                notes TEXT,
                created_at TEXT,
                updated_at TEXT
            );

            CREATE TABLE IF NOT EXISTS behavior_patterns (
                pattern_id INTEGER PRIMARY KEY AUTOINCREMENT,
                cat_id TEXT,
                behavior_label TEXT,
                occurrence_count INTEGER DEFAULT 1,
                avg_confidence REAL,
                avg_f0 REAL,
                last_seen TEXT,
                UNIQUE(cat_id, behavior_label)
            );

            CREATE TABLE IF NOT EXISTS llm_cost_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                provider TEXT,
                model TEXT,
                input_tokens INTEGER,
                output_tokens INTEGER,
                cost_usd REAL,
                task TEXT,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS knowledge_hashes (
                paper_hash TEXT PRIMARY KEY,
                title TEXT,
                doi TEXT,
                added_at TEXT
            );
            """)

    def save_session(
        self,
        session_id: str,
        features,
        classification,
        interpretation,
        cat_id: Optional[str] = None,
        audio_path: str = "",
    ) -> None:
        guidance_json = json.dumps(interpretation.guidance_steps)
        with self._lock, self._conn() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO analysis_sessions VALUES
                (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    session_id,
                    cat_id or "",
                    audio_path,
                    classification.behavior_label,
                    classification.confidence,
                    classification.secondary_label,
                    classification.secondary_confidence,
                    interpretation.urgency_level,
                    features.f0_mean,
                    int(features.purr_detected),
                    features.purr_band_energy,
                    features.duration,
                    features.feature_vector_dim if hasattr(features, 'feature_vector_dim') else len(features.feature_vector),
                    int(features.wav2vec2_vector is not None),
                    features.heuristic_cat_score,
                    classification.model_used,
                    interpretation.llm_provider,
                    interpretation.narrative,
                    guidance_json,
                    interpretation.breed_context,
                    datetime.utcnow().isoformat(),
                ),
            )
        if cat_id:
            self._update_behavior_patterns(
                cat_id,
                classification.behavior_label,
                classification.confidence,
                features.f0_mean,
            )

    def _update_behavior_patterns(
        self, cat_id: str, label: str, confidence: float, f0: float
    ) -> None:
        with self._lock, self._conn() as conn:
            existing = conn.execute(
                "SELECT * FROM behavior_patterns WHERE cat_id=? AND behavior_label=?",
                (cat_id, label),
            ).fetchone()
            now = datetime.utcnow().isoformat()
            if existing:
                new_count = existing["occurrence_count"] + 1
                new_avg_conf = (existing["avg_confidence"] * existing["occurrence_count"] + confidence) / new_count
                new_avg_f0 = (existing["avg_f0"] * existing["occurrence_count"] + f0) / new_count
                conn.execute(
                    """UPDATE behavior_patterns
                       SET occurrence_count=?, avg_confidence=?, avg_f0=?, last_seen=?
                       WHERE cat_id=? AND behavior_label=?""",
                    (new_count, new_avg_conf, new_avg_f0, now, cat_id, label),
                )
            else:
                conn.execute(
                    """INSERT INTO behavior_patterns
                       (cat_id, behavior_label, occurrence_count, avg_confidence, avg_f0, last_seen)
                       VALUES (?,?,1,?,?,?)""",
                    (cat_id, label, confidence, f0, now),
                )

    def upsert_cat_profile(
        self,
        cat_id: str,
        name: str = "",
        breed: str = "",
        age_years: float = 0.0,
        sex: str = "",
        is_neutered: bool = False,
        notes: str = "",
    ) -> None:
        now = datetime.utcnow().isoformat()
        with self._lock, self._conn() as conn:
            existing = conn.execute(
                "SELECT cat_id FROM cat_profiles WHERE cat_id=?", (cat_id,)
            ).fetchone()
            if existing:
                conn.execute(
                    """UPDATE cat_profiles
                       SET name=?, breed=?, age_years=?, sex=?, is_neutered=?, notes=?, updated_at=?
                       WHERE cat_id=?""",
                    (name, breed, age_years, sex, int(is_neutered), notes, now, cat_id),
                )
            else:
                conn.execute(
                    """INSERT INTO cat_profiles VALUES (?,?,?,?,?,?,?,?,?)""",
                    (cat_id, name, breed, age_years, sex, int(is_neutered), notes, now, now),
                )

    def get_cat_profile(self, cat_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM cat_profiles WHERE cat_id=?", (cat_id,)
            ).fetchone()
        return dict(row) if row else None

    def get_recent_sessions(
        self, cat_id: Optional[str] = None, limit: int = 20
    ) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as conn:
            if cat_id:
                rows = conn.execute(
                    "SELECT * FROM analysis_sessions WHERE cat_id=? ORDER BY created_at DESC LIMIT ?",
                    (cat_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM analysis_sessions ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_behavior_patterns(self, cat_id: str) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM behavior_patterns WHERE cat_id=? ORDER BY occurrence_count DESC",
                (cat_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def log_llm_cost(
        self,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        task: str = "",
    ) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                "INSERT INTO llm_cost_log (provider,model,input_tokens,output_tokens,cost_usd,task,created_at) VALUES (?,?,?,?,?,?,?)",
                (provider, model, input_tokens, output_tokens, cost_usd, task, datetime.utcnow().isoformat()),
            )

    def get_cost_summary(self, days: int = 30) -> Dict[str, Any]:
        cutoff = (datetime.utcnow() - __import__("datetime").timedelta(days=days)).isoformat()
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT provider, SUM(cost_usd) as total, COUNT(*) as calls FROM llm_cost_log WHERE created_at >= ? GROUP BY provider",
                (cutoff,),
            ).fetchall()
            total_row = conn.execute(
                "SELECT SUM(cost_usd) as grand_total, COUNT(*) as total_calls FROM llm_cost_log"
            ).fetchone()
        return {
            "by_provider": [dict(r) for r in rows],
            "grand_total_usd": total_row["grand_total"] or 0.0,
            "total_calls": total_row["total_calls"] or 0,
        }

    def is_known_paper(self, title: str, doi: str = "") -> bool:
        h = hashlib.sha256(f"{title}{doi}".encode()).hexdigest()
        with self._lock, self._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM knowledge_hashes WHERE paper_hash=?", (h,)
            ).fetchone()
        return row is not None

    def mark_paper_known(self, title: str, doi: str = "") -> None:
        h = hashlib.sha256(f"{title}{doi}".encode()).hexdigest()
        with self._lock, self._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO knowledge_hashes (paper_hash, title, doi, added_at) VALUES (?,?,?,?)",
                (h, title, doi, datetime.utcnow().isoformat()),
            )

    def get_stats(self) -> Dict[str, Any]:
        with self._lock, self._conn() as conn:
            sessions = conn.execute("SELECT COUNT(*) as n FROM analysis_sessions").fetchone()["n"]
            profiles = conn.execute("SELECT COUNT(*) as n FROM cat_profiles").fetchone()["n"]
            papers = conn.execute("SELECT COUNT(*) as n FROM knowledge_hashes").fetchone()["n"]
        return {"total_sessions": sessions, "cat_profiles": profiles, "known_papers": papers}
