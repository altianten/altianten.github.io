"""A SQLite copy of every message, so nothing is lost if a notification fails."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .schemas import MessageIn

SCHEMA = """
create table if not exists messages (
    id          integer primary key,
    received_at text    not null,
    name        text    not null,
    reply_to    text    not null,
    needs       text    not null,
    details     text    not null,
    lang        text    not null,
    delivered   integer not null default 0
)
"""


class MessageStore:
    def __init__(self, path: str) -> None:
        self._path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # One connection per store; FastAPI runs sync work in a thread pool, hence check_same_thread.
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._connection.execute(SCHEMA)
        self._connection.commit()

    def add(self, message: MessageIn) -> int:
        cursor = self._connection.execute(
            "insert into messages (received_at, name, reply_to, needs, details, lang) values (?, ?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                message.name,
                message.reply_to,
                json.dumps(message.needs),
                message.details,
                message.lang,
            ),
        )
        self._connection.commit()
        return int(cursor.lastrowid)

    def mark_delivered(self, message_id: int) -> None:
        self._connection.execute("update messages set delivered = 1 where id = ?", (message_id,))
        self._connection.commit()

    def count(self) -> int:
        return int(self._connection.execute("select count(*) from messages").fetchone()[0])

    def close(self) -> None:
        self._connection.close()
