"""SQLite-backed rolling conversation history.

Keyed by session id (currently the satellite's connection address - see
`shared/server.py`), so each satellite gets its own conversation thread with
Jarvis, but the storage/schema is shared so this could easily be widened to
a single cross-room session later.
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Dict, List


class ConversationMemory:
    def __init__(self, db_path: str, max_turns: int = 12) -> None:
        self.db_path = db_path
        self.max_turns = max_turns
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id)"
            )

    def add_message(self, session_id: str, role: str, content: str) -> None:
        if not content:
            return
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (session_id, role, content, time.time()),
            )

    def get_recent_messages(self, session_id: str) -> List[Dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content FROM messages WHERE session_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (session_id, self.max_turns * 2),
            ).fetchall()
        return [{"role": role, "content": content} for role, content in reversed(rows)]

    def clear_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
