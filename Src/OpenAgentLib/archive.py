"""SQLite conversation storage and content-addressed files."""

import asyncio
import hashlib
import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any


class HistoryArchive:
    def __init__(self, owner: int, module: str) -> None:
        self._path = Path.home() / '.openagent' / 'history.db'
        self._scope = (owner, module)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self._path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._path)) as db, db:
            db.executescript('''
                PRAGMA foreign_keys=ON;
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    owner INTEGER NOT NULL, module TEXT NOT NULL, chat TEXT NOT NULL,
                    prompt TEXT NOT NULL, answer TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP);
                CREATE INDEX IF NOT EXISTS turns_by_chat ON turns(owner,module,chat,id);
                CREATE TABLE IF NOT EXISTS chat_state (
                    owner INTEGER, module TEXT, key TEXT, value TEXT NOT NULL,
                    PRIMARY KEY(owner,module,key));
                CREATE TABLE IF NOT EXISTS attachments (
                    turn_id INTEGER REFERENCES turns(id) ON DELETE CASCADE,
                    name TEXT, digest TEXT, size INTEGER);
                CREATE INDEX IF NOT EXISTS by_digest ON attachments(digest);
                CREATE INDEX IF NOT EXISTS by_turn ON attachments(turn_id);
            ''')
            yield db

    def _get(self, key: str) -> Any:
        with self._connect() as db:
            row = db.execute('SELECT value FROM chat_state WHERE owner=? AND module=? AND key=?',
                             (*self._scope, key)).fetchone()
            return json.loads(row[0]) if row else None

    async def get(self, key: str) -> Any:
        return await asyncio.to_thread(self._get, key)

    def _put(self, db: sqlite3.Connection, key: str, value: Any) -> None:
        db.execute('INSERT OR REPLACE INTO chat_state VALUES (?,?,?,?)',
                   (*self._scope, key, json.dumps(value, ensure_ascii=False)))

    def _save(self, key: str, value: Any) -> None:
        with self._connect() as db:
            self._put(db, key, value)

    async def save(self, key: str, value: Any) -> None:
        await asyncio.to_thread(self._save, key, value)

    def migrate(self, values: dict[str, Any]) -> None:
        # The registry doubles as the per-account migration marker.
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute("SELECT 1 FROM chat_state WHERE owner=? AND module=? AND key='history_chats'",
                          self._scope).fetchone():
                return
            for key, value in values.items():
                self._put(db, key, value)
                if not key.startswith('ctx_'):
                    continue
                scope = (*self._scope, key[4:])
                history = value['history']
                pairs = [(u['content'], a['content']) for u, a in zip(history[::2], history[1::2])]
                old = db.execute('SELECT prompt,answer FROM turns WHERE owner=? AND module=? AND chat=? '
                                 'ORDER BY id DESC LIMIT ?', (*scope, len(pairs))).fetchall()[::-1]
                # Existing archive ends with the same recent exchanges. Put older
                # pairs before all positive IDs without changing existing IDs.
                overlap = 0
                for pair, archived in zip(reversed(pairs), reversed(old)):
                    if pair != archived:
                        break
                    overlap += 1
                missing = pairs[:len(pairs) - overlap]
                first = db.execute('SELECT min(0,coalesce(min(id),0)) FROM turns').fetchone()[0] - len(missing)
                db.executemany('INSERT INTO turns(id,owner,module,chat,prompt,answer) VALUES (?,?,?,?,?,?)',
                               ((first + i, *scope, *pair) for i, pair in enumerate(missing)))
            for key, value in values.items():
                row = db.execute('SELECT value FROM chat_state WHERE owner=? AND module=? AND key=?',
                                 (*self._scope, key)).fetchone()
                if not row or json.loads(row[0]) != value:
                    raise ValueError('Chat migration verification failed')

    def _blob(self, digest: str) -> Path:
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid attachment digest')
        return self._path.parent / 'attachments' / digest[:2] / digest

    def append(self, chat: str, prompt: str, answer: str, state: dict[str, Any],
               files: list[tuple[Path, str, int]]) -> None:
        with self._connect() as db:
            self._put(db, 'ctx_' + chat, state)
            turn = db.execute('INSERT INTO turns(owner,module,chat,prompt,answer) VALUES (?,?,?,?,?)',
                              (*self._scope, chat, prompt, answer)).lastrowid
            for source, digest, size in files:
                target = self._blob(digest)
                try:
                    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    if not target.exists():
                        source.replace(target)
                except OSError:
                    logging.exception('Failed to archive attachment')
                    continue
                db.execute('INSERT INTO attachments VALUES (?,?,?,?)', (turn, source.name, digest, size))

    def _page(self, chat: str, before: int, limit: int) -> list[tuple[int, str, str]]:
        with self._connect() as db:
            return db.execute('SELECT id,prompt,answer FROM turns WHERE owner=? AND module=? AND chat=? '
                              'AND id < ? ORDER BY id DESC LIMIT ?', (*self._scope, chat, before, limit)).fetchall()

    async def page(self, chat_id: int | str, *, before: int | None = None,
                   limit: int = 10) -> list[tuple[int, str, str]]:
        return await asyncio.to_thread(self._page, str(chat_id), before if before is not None else 2**63 - 1,
                                       min(max(limit, 1), 50))

    def clear_chat(self, chat: str, *, registry: dict[str, Any] | None = None) -> None:
        with self._connect() as db:
            if registry is None:
                self._put(db, 'ctx_' + chat, {'history': [], 'summary': ''})
                self._put(db, 'usage_' + chat, 0)
            else:
                # Delete the chat and persist its replacement selection in one transaction.
                self._put(db, 'history_chats', registry)
                db.execute('DELETE FROM chat_state WHERE owner=? AND module=? AND key IN (?,?)',
                           (*self._scope, 'ctx_' + chat, 'usage_' + chat))
            scope = (*self._scope, chat)
            hashes = db.execute('SELECT DISTINCT digest FROM attachments JOIN turns ON turn_id=id '
                                'WHERE owner=? AND module=? AND chat=?', scope).fetchall()
            db.execute('DELETE FROM turns WHERE owner=? AND module=? AND chat=?', scope)
        # Commit deletions first, then exclude concurrent inserts during collection.
        if not hashes:
            return
        try:
            with self._connect() as db:
                db.execute('BEGIN IMMEDIATE')
                for (digest,) in hashes:
                    if not db.execute('SELECT 1 FROM attachments WHERE digest=?', (digest,)).fetchone():
                        try:
                            self._blob(digest).unlink(missing_ok=True)
                        except OSError:
                            logging.exception('Failed to remove unused attachment')
        except sqlite3.Error:
            logging.exception('Chat cleared, but attachment cleanup failed')


def stage_file(source: Path, directory: Path, index: int) -> tuple[Path, str, int]:
    target = directory / str(index) / source.name
    target.parent.mkdir(mode=0o700)
    digest = hashlib.sha256()
    with source.open('rb') as src, target.open('xb') as dst:
        while chunk := src.read(1024 * 1024):
            digest.update(chunk)
            dst.write(chunk)
    return target, digest.hexdigest(), target.stat().st_size
