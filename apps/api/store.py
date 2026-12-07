"""SQLite persistence for incidents + async SSE event broker."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from agents.schemas import IncidentRecord


class IncidentStore:
    """Thread-safe SQLite store for IncidentRecord objects."""

    def __init__(self, db_path: Path | str = "data/ci_doctor.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=15.0)

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    repo TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save(self, record: IncidentRecord) -> IncidentRecord:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO incidents
                (incident_id, repo, status, created_at, updated_at, payload)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.incident_id,
                    record.repo,
                    record.status.value,
                    record.created_at,
                    record.updated_at,
                    record.model_dump_json(),
                ),
            )
            conn.commit()
        return record

    def get(self, incident_id: str) -> IncidentRecord | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT payload FROM incidents WHERE incident_id = ?",
                (incident_id,),
            ).fetchone()
        if not row:
            return None
        return IncidentRecord.model_validate_json(row[0])

    def list_all(self, limit: int = 100) -> list[IncidentRecord]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT payload FROM incidents ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [IncidentRecord.model_validate_json(r[0]) for r in rows]


class EventBroker:
    """In-memory pub/sub broker for Server-Sent Events (SSE) live dashboard updates."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    async def publish(self, event_type: str, data: dict[str, Any]) -> None:
        payload = {"type": event_type, "data": data}
        stale: list[asyncio.Queue[dict[str, Any]]] = []
        for q in list(self._subscribers):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                stale.append(q)
        for q in stale:
            self._subscribers.discard(q)

    @staticmethod
    def format_sse(event: dict[str, Any]) -> str:
        return f"event: {event['type']}\ndata: {json.dumps(event['data'])}\n\n"
