"""Local storage for completed exchanges. Attachment tags remain inert text."""

import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path


class HistoryArchive:
    def __init__(self, owner: int, module: str) -> None:
        self._path = Path.home() / '.openagent' / 'history.db'
        self._scope = (owner, module)

    def _execute(self, sql: str, params: tuple[object, ...]) -> list[tuple[int, str, str]]:
        self._path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute('''CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner INTEGER NOT NULL, module TEXT NOT NULL, chat TEXT NOT NULL,
                prompt TEXT NOT NULL, answer TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )''')
            db.execute('''CREATE INDEX IF NOT EXISTS turns_by_chat
                          ON turns(owner, module, chat, id)''')
            return db.execute(sql, self._scope + params).fetchall()

    async def append(self, chat_id: int | str, prompt: str, answer: str) -> None:
        await asyncio.to_thread(
            self._execute,
            'INSERT INTO turns(owner, module, chat, prompt, answer) VALUES (?, ?, ?, ?, ?)',
            (str(chat_id), prompt, answer),
        )

    async def page(
        self, chat_id: int | str, *, before: int | None = None, limit: int = 10
    ) -> list[tuple[int, str, str]]:
        return await asyncio.to_thread(
            self._execute,
            'SELECT id, prompt, answer FROM turns WHERE owner=? AND module=? AND chat=? '
            'AND id < ? ORDER BY id DESC LIMIT ?',
            (str(chat_id), before if before is not None else 2**63 - 1, min(max(limit, 1), 50)),
        )

    async def clear(self, chat_id: int | str) -> None:
        await asyncio.to_thread(
            self._execute,
            'DELETE FROM turns WHERE owner=? AND module=? AND chat=?',
            (str(chat_id),),
        )
