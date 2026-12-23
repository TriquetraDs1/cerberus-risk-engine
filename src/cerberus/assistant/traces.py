"""One row per question: which model, which tools, how long, how many tokens, what was flagged.
Stored beside the decision audit log so one file answers "what did it do, and what did it say".
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    role TEXT NOT NULL,
    caller TEXT NOT NULL,
    question TEXT NOT NULL,
    source TEXT NOT NULL,
    model TEXT,
    tools TEXT NOT NULL,
    flags TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL
);
"""


class TraceLog:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(SCHEMA)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def record(self, *, role: str, caller: str, question: str, source: str, model: str | None,
               tools: list[str], flags: list[str], latency_ms: float,
               input_tokens: int, output_tokens: int) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO chat_traces (at, role, caller, question, source, model, tools, flags,"
                " latency_ms, input_tokens, output_tokens) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(), role, caller, question[:200], source, model,
                 ",".join(tools), ",".join(flags), round(latency_ms, 1), input_tokens, output_tokens),
            )
            return cursor.lastrowid

    def recent(self, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM chat_traces ORDER BY id DESC LIMIT ?", (min(limit, 500),))
            return [dict(r) for r in rows.fetchall()]
