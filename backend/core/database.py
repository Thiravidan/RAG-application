"""SQLite persistence layer for documents and conversation history."""
from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

from backend.core.config import get_settings
from backend.core.logger import get_logger

log = get_logger(__name__)


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id           TEXT PRIMARY KEY,
    filename     TEXT NOT NULL,
    path         TEXT NOT NULL,
    size_bytes   INTEGER NOT NULL,
    num_chunks   INTEGER NOT NULL DEFAULT 0,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id           TEXT PRIMARY KEY,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    role            TEXT NOT NULL,    -- 'user' | 'assistant'
    content         TEXT NOT NULL,
    sources_json    TEXT,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id);
"""


class Database:
    """Thin sqlite3 wrapper. Single-process safe."""

    def __init__(self, path: str | None = None) -> None:
        self.path = path or get_settings().sqlite_path
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as c:
            c.executescript(SCHEMA)

    # ---------- documents ----------
    def add_document(
        self, filename: str, path: str, size_bytes: int, num_chunks: int
    ) -> str:
        doc_id = str(uuid.uuid4())
        with self._conn() as c:
            c.execute(
                "INSERT INTO documents(id, filename, path, size_bytes, num_chunks, created_at)"
                " VALUES (?,?,?,?,?,?)",
                (doc_id, filename, path, size_bytes, num_chunks, _now()),
            )
        return doc_id

    def list_documents(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    # ---------- conversations ----------
    def create_conversation(self) -> str:
        cid = str(uuid.uuid4())
        with self._conn() as c:
            c.execute(
                "INSERT INTO conversations(id, created_at) VALUES (?, ?)",
                (cid, _now()),
            )
        return cid

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        sources_json: str | None = None,
    ) -> None:
        with self._conn() as c:
            # Auto-create conversation if missing (frontend convenience)
            c.execute(
                "INSERT OR IGNORE INTO conversations(id, created_at) VALUES (?, ?)",
                (conversation_id, _now()),
            )
            c.execute(
                "INSERT INTO messages(conversation_id, role, content, sources_json, created_at)"
                " VALUES (?,?,?,?,?)",
                (conversation_id, role, content, sources_json, _now()),
            )

    def get_history(self, conversation_id: str, limit: int = 50) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT role, content, sources_json, created_at FROM messages"
                " WHERE conversation_id = ? ORDER BY id ASC LIMIT ?",
                (conversation_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]


def _now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"
