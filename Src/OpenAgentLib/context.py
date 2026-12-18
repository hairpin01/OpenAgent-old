"""Chat context: DB-backed history store and provider message building.

``ContextStore`` keeps the (user, assistant) pairs of one conversation in
SQLite; ``build_messages`` turns a config + history + prompt into
the message list the provider receives. Neither part knows about the
telegram UI or the harness loop.
"""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from Settings import (
    CONTEXT_TOOL_RECORD_CHARS,
    RICH_HTML_RULES,
    TOOL_RULES,
)
from .archive import HistoryArchive
from .Tools import Tool


@dataclass
class Conversation:
    history: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""

    def summary_messages(self) -> list[dict[str, str]]:
        # Summaries may quote user input. Keep them outside system instructions.
        if not self.summary:
            return []
        return [{"role": "assistant", "content": f"[Earlier conversation summary]\n{self.summary}"}]


class ContextStore:
    """One conversation's history, stored under ``ctx_{chat_id}``."""

    def __init__(self, db: Any, prefix: str, log: Any, *, owner: int) -> None:
        self.archive = HistoryArchive(owner, prefix)
        self._db = db
        self._prefix = prefix
        self._log = log
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        # In-flight requests can outlive a deleted chat. Its UUID is never reused.
        self._deleted: set[str] = set()

    def _key(self, chat_id: int | str) -> str:
        return f"ctx_{chat_id}"

    def _usage_key(self, chat_id: int | str) -> str:
        return f"usage_{chat_id}"

    async def initialize(self, default: str) -> dict[str, Any]:
        registry = await self.archive.get('history_chats')
        if registry is not None:
            return registry
        saved = await self._db.db_get(self._prefix, 'history_chats')
        if isinstance(saved, str):
            saved = json.loads(saved)
        saved = saved or {}
        chats = {default: default, **saved.get('chats', {})}
        active = saved.get('active')
        values = {'history_chats': {'chats': chats, 'active': active if active in chats else default}}
        for chat in chats:
            key = self._key(chat)
            raw = await self._db.db_get(self._prefix, key)
            conversation = self._decode(raw, strict=True)
            values[key] = {'history': conversation.history, 'summary': conversation.summary}
            usage = self._usage_key(chat)
            values[usage] = max(0, int(await self._db.db_get(self._prefix, usage) or 0))
        await asyncio.to_thread(self.archive.migrate, values)
        return await self.archive.get('history_chats')

    async def load_usage(self, chat_id: int | str) -> int:
        return int(await self.archive.get(self._usage_key(chat_id)) or 0)

    async def add_usage(self, chat_id: int | str, tokens: int) -> int:
        async with self._locks[self._key(chat_id)]:
            if str(chat_id) in self._deleted:
                return 0
            total = await self.load_usage(chat_id) + max(int(tokens), 0)
            await self.archive.save(self._usage_key(chat_id), total)
            return total

    async def load(
        self, chat_id: int | str, *, limit_turns: int = 0
    ) -> list[dict[str, Any]]:
        return (await self.snapshot(chat_id, limit_turns=limit_turns)).history

    async def snapshot(
        self, chat_id: int | str, *, limit_turns: int = 0, strict: bool = False
    ) -> Conversation:
        try:
            raw = await self.archive.get(self._key(chat_id))
        except Exception as exc:
            self._log.error("OpenAgent context load failed: %s", exc)
            if strict:
                raise
            return Conversation()

        return self._decode(raw, strict=strict, limit_turns=limit_turns)

    def _decode(self, raw: Any, *, strict: bool, limit_turns: int = 0) -> Conversation:
        if raw is None:
            return Conversation()

        if isinstance(raw, str):
            s = raw.strip()
            if not s:
                return Conversation()
            try:
                raw = json.loads(s)
            except ValueError:
                try:
                    raw = ast.literal_eval(s)
                except (ValueError, SyntaxError):
                    self._log.error("OpenAgent ctx unparsable: %r", raw[:200])
                    if strict:
                        raise ValueError(
                            "Stored OpenAgent context is unparsable"
                        ) from None
                    return Conversation()

        # Legacy rows contain just a list of user/assistant pairs.
        summary = ""
        if isinstance(raw, dict):
            summary = raw.get("summary", "")
            raw = raw.get("history")
        if not isinstance(raw, list) or not isinstance(summary, str):
            if strict:
                raise ValueError("Invalid stored OpenAgent conversation")
            return Conversation()

        out: list[dict[str, Any]] = []
        pending_user = None
        for item in raw:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content:
                entry: dict[str, Any] = {"role": role, "content": content}
                if isinstance(item.get("tools"), list):
                    entry["tools"] = item["tools"]
                if role == "user":
                    pending_user = entry
                elif pending_user is not None:
                    out.extend((pending_user, entry))
                    pending_user = None
        if strict and len(out) != len(raw):
            raise ValueError('Incomplete OpenAgent conversation')
        if limit_turns > 0:
            out = out[-2 * limit_turns :]
        return Conversation(out, summary)

    async def _save(self, chat_id: int | str, value: Conversation) -> None:
        # One row keeps the summary and its remaining turns consistent.
        payload = {"summary": value.summary, "history": value.history}
        await self.archive.save(self._key(chat_id), payload)

    async def replace(
        self, chat_id: int | str, expected: Conversation, updated: Conversation
    ) -> None:
        """Commit only if the loaded window still matches this request."""
        async with self._locks[self._key(chat_id)]:
            if str(chat_id) in self._deleted:
                raise RuntimeError('Chat was deleted during this request.')
            current = await self.snapshot(chat_id, strict=True)
            offset = len(current.history) - len(expected.history)
            if (
                offset < 0
                or current.summary != expected.summary
                or current.history[offset:] != expected.history
            ):
                raise RuntimeError("Conversation changed during this request. Retry with fresh history.")
            await self._save(chat_id, Conversation(
                current.history[:offset] + updated.history, updated.summary
            ))

    async def delete_chat(self, key: str, registry: dict[str, Any]) -> None:
        async with self._locks[self._key(key)]:
            await asyncio.to_thread(self.archive.clear_chat, key, registry=registry)
            self._deleted.add(key)

    async def clear(self, chat_id: int | str) -> int:
        async with self._locks[self._key(chat_id)]:
            if str(chat_id) in self._deleted:
                return 0
            current = await self.snapshot(chat_id, strict=True)
            removed = len(current.history) + bool(current.summary)
            await asyncio.to_thread(self.archive.clear_chat, str(chat_id))
            return removed

    async def append(
        self,
        chat_id: int | str,
        prompt: str,
        answer: str,
        tools_record: list[dict[str, str]] | None = None,
        *,
        limit_turns: int = 0,
        files: list[tuple[Path, str, int]] | None = None,
    ) -> int:
        async with self._locks[self._key(chat_id)]:
            if str(chat_id) in self._deleted:
                return 0
            current = await self.snapshot(chat_id, limit_turns=limit_turns, strict=True)
            history = current.history
            answer_entry: dict[str, Any] = {"role": "assistant", "content": answer}
            if tools_record:
                answer_entry["tools"] = tools_record
            history.extend(({"role": "user", "content": prompt}, answer_entry))
            if limit_turns > 0:
                history = history[-2 * limit_turns :]
            await asyncio.to_thread(
                self.archive.append, str(chat_id), prompt, answer,
                {'history': history, 'summary': current.summary}, files or [],
            )
            return len(history) // 2


def history_to_messages(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert stored context entries to provider messages.

    Tool records saved alongside an answer are inlined into it as a
    compact transcript, so the model keeps memory of which tools ran
    and what they returned.
    """
    out: list[dict[str, Any]] = []
    for item in history:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role == "user" and isinstance(content, str) and content:
            out.append({"role": "user", "content": content})
        elif role == "assistant" and isinstance(content, str):
            message: dict[str, Any] = {"role": "assistant", "content": content}
            calls = item.get("tool_calls")
            if isinstance(calls, list) and calls:
                message["tool_calls"] = calls
            tools = item.get("tools")
            if isinstance(tools, list) and tools:
                lines = [
                    f"[{i}] {str(rec.get('name') or '?')}: "
                    f"{str(rec.get('output') or '')[:CONTEXT_TOOL_RECORD_CHARS]}"
                    for i, rec in enumerate(tools, 1)
                    if isinstance(rec, dict)
                ]
                if lines:
                    transcript = (
                        "\n<tool-outputs>\n" + "\n".join(lines) + "\n</tool-outputs>"
                    )
                    message["content"] = (
                        content + transcript if content else transcript.strip()
                    )
            out.append(message)
    return out


def _format_system_prompt_modules(
    modules: list[tuple[str, Mapping[str, Any] | str]],
) -> str:
    """Render request-scoped plugin modules as ``[name]`` blocks."""
    blocks: list[str] = []
    for name, values in modules:
        lines = [f"[{name}]"]
        if isinstance(values, Mapping):
            lines.extend(f"{key}: {value}" for key, value in values.items())
        else:
            text = str(values).strip()
            if text:
                lines.append(text)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_messages(
    system_prompt: str,
    tool_rules: bool,
    tools: list[Tool],
    history: list[dict[str, Any]],
    prompt: str,
    system_prompt_modules: list[tuple[str, Mapping[str, Any] | str]] | None = None,
    *,
    summary: str = "",
    prompt_content: Any | None = None,
) -> list[dict[str, Any]]:
    """Assemble the provider message list for one request."""
    system = str(system_prompt).strip()
    # The built-in rules always apply, even when the user prompt is empty
    rules = f"<rules>{RICH_HTML_RULES}</rules>"
    if tool_rules and tools:
        listing = "\n".join(f"- {tool.name}: {tool.description}" for tool in tools)
        rules += f"\n<tool-rules>{TOOL_RULES.format(tools=listing)}</tool-rules>"
    if system:
        rules += "\nUser system prompt:\n<user-prompt>" + system + "</user-prompt>"
    if system_prompt_modules:
        modules = _format_system_prompt_modules(system_prompt_modules)
        if modules:
            rules += "\n" + modules

    messages: list[dict[str, Any]] = [{"role": "system", "content": rules}]
    messages.extend(Conversation(history, summary).summary_messages())
    messages.extend(history_to_messages(history))
    messages.append({
        "role": "user",
        "content": prompt_content if prompt_content is not None else prompt,
    })
    return messages
