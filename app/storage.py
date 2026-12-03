from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS insurance_quotes (
    id TEXT PRIMARY KEY,
    applicant_profile_json TEXT NOT NULL,
    predicted_premium REAL NOT NULL,
    lower_bound_ci REAL NOT NULL,
    upper_bound_ci REAL NOT NULL,
    risk_tier TEXT NOT NULL,
    status TEXT NOT NULL,
    drivers_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class InsuranceStorage:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        if not self._initialized:
            conn.executescript(SCHEMA_SQL)
            conn.commit()
            self._initialized = True
        return conn

    def save_quote(self, profile: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        quote_id = f"pol-{uuid.uuid4().hex[:10]}"
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO insurance_quotes (
                        id, applicant_profile_json, predicted_premium, lower_bound_ci,
                        upper_bound_ci, risk_tier, status, drivers_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        quote_id,
                        json.dumps(profile),
                        result["predicted_premium"],
                        result["lower_bound_ci"],
                        result["upper_bound_ci"],
                        result["risk_tier"],
                        "QUOTED",
                        json.dumps(result["top_drivers"]),
                        now,
                        now,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return {**result, "quote_id": quote_id, "status": "QUOTED", "profile": profile, "created_at": now}

    def list_quotes(self, limit: int = 40) -> list[dict[str, Any]]:
        safe_limit = max(1, min(200, int(limit)))
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM insurance_quotes ORDER BY created_at DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
            finally:
                conn.close()
        return [
            {
                "quote_id": r["id"],
                "profile": json.loads(r["applicant_profile_json"]),
                "predicted_premium": r["predicted_premium"],
                "lower_bound_ci": r["lower_bound_ci"],
                "upper_bound_ci": r["upper_bound_ci"],
                "risk_tier": r["risk_tier"],
                "status": r["status"],
                "top_drivers": json.loads(r["drivers_json"]),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def update_quote_status(self, quote_id: str, new_status: str) -> Optional[dict[str, Any]]:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "UPDATE insurance_quotes SET status = ?, updated_at = ? WHERE id = ?",
                    (new_status, now, quote_id),
                )
                if cur.rowcount == 0:
                    return None
                conn.commit()
                row = conn.execute("SELECT * FROM insurance_quotes WHERE id = ?", (quote_id,)).fetchone()
            finally:
                conn.close()
        if row is None:
            return None
        return {
            "quote_id": row["id"],
            "status": row["status"],
            "predicted_premium": row["predicted_premium"],
            "updated_at": row["updated_at"],
        }

    def get_counts(self) -> dict[str, int]:
        with self._lock:
            conn = self._connect()
            try:
                total = conn.execute("SELECT COUNT(*) FROM insurance_quotes").fetchone()[0]
                bound = conn.execute("SELECT COUNT(*) FROM insurance_quotes WHERE status = 'BOUND'").fetchone()[0]
            finally:
                conn.close()
        return {"total_quotes": total, "bound_policies": bound}
