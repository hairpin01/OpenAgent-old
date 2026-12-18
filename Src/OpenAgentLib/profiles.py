"""Profile storage for OpenAgent: named provider settings kept in the DB.

One JSON document under the module DB namespace holds every profile plus the
name of the active one. Profiles own the per-provider settings that used to
live in ModuleConfig: api_key, base_url, model and the generation parameters.
Global settings (system prompt, context, review mode, ...) stay in
ModuleConfig.
"""

from __future__ import annotations

import asyncio
import ast
import json
import re
from typing import Any

from Settings import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT,
    REASONING_EFFORTS,
    REASONING_PROFILES,
)

DEFAULT_PROFILE_NAME = "default"
PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9_.\- ]{1,32}$")

# (field, default) pairs; the order is also the order in the profile menu.
PROFILE_FIELDS: tuple[tuple[str, Any], ...] = (
    ("api_key", ""),
    ("base_url", DEFAULT_BASE_URL),
    ("model", DEFAULT_MODEL),
    ("models", ""),
    ("temperature", DEFAULT_TEMPERATURE),
    ("timeout", DEFAULT_TIMEOUT),
    ("reasoning_profile", "auto"),
    ("reasoning_effort", "default"),
    ("max_completion_tokens", 0),
)

_INT_FIELDS = {"timeout", "max_completion_tokens"}


def normalize_profile_field(field: str, value: Any) -> tuple[Any, str]:
    """Coerce ``value`` to the type of ``field``.

    Returns ``(value, "")`` on success and ``(None, error)`` on failure.
    """
    defaults = dict(PROFILE_FIELDS)
    if field not in defaults:
        return None, f"unknown field {field!r}"

    if field in ("api_key", "model"):
        text = str(value or "").strip()
        if field == "model" and not text:
            return None, "model must not be empty"
        return text, ""

    if field == "base_url":
        text = str(value or "").strip()
        if not text.startswith(("http://", "https://")):
            return None, "base_url must start with http:// or https://"
        return text, ""

    if field in _INT_FIELDS:
        try:
            number = int(value)
        except (TypeError, ValueError):
            return None, f"{field} must be an integer"
        low, high = (1, 600) if field == "timeout" else (0, 200_000)
        if not low <= number <= high:
            return None, f"{field} must be between {low} and {high}"
        return number, ""

    if field == "temperature":
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None, "temperature must be a number"
        if not 0.0 <= number <= 2.0:
            return None, "temperature must be between 0 and 2"
        return number, ""

    if field == "reasoning_profile":
        text = str(value or "").strip()
        if text not in REASONING_PROFILES:
            return None, (
                f"reasoning_profile must be one of {', '.join(REASONING_PROFILES)}"
            )
        return text, ""

    if field == "reasoning_effort":
        text = str(value or "").strip()
        if text not in REASONING_EFFORTS:
            return None, (
                f"reasoning_effort must be one of {', '.join(REASONING_EFFORTS)}"
            )
        return text, ""

    return str(value or ""), ""


class ProfileStore:
    """DB-backed named profiles plus an active-profile pointer."""

    def __init__(self, db: Any, prefix: str, log: Any) -> None:
        self._db = db
        self._prefix = prefix
        self._log = log
        self._cache: dict[str, Any] | None = None
        self._lock = asyncio.Lock()

    @staticmethod
    def _empty() -> dict[str, Any]:
        return {"active": "", "profiles": {}}

    @staticmethod
    def _default_profile() -> dict[str, Any]:
        return dict(PROFILE_FIELDS)

    def _normalize_profile(self, data: Any) -> dict[str, Any]:
        """Drop unknown keys and coerce every known field to its type."""
        if not isinstance(data, dict):
            data = {}
        profile: dict[str, Any] = {}
        for field, default in PROFILE_FIELDS:
            value, error = normalize_profile_field(field, data.get(field, default))
            profile[field] = default if error else value
        return profile

    async def _load(self) -> dict[str, Any]:
        try:
            raw = await self._db.db_get(self._prefix, "profiles")
        except Exception as exc:
            self._log.error("OpenAgent profiles load failed: %s", exc)
            return self._empty()

        data: Any = raw
        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                return self._empty()
            try:
                data = json.loads(text)
            except ValueError:
                try:
                    data = ast.literal_eval(text)
                except (ValueError, SyntaxError):
                    self._log.error("OpenAgent profiles unparsable: %r", text[:200])
                    return self._empty()
        if not isinstance(data, dict):
            return self._empty()

        profiles_raw = data.get("profiles")
        if not isinstance(profiles_raw, dict):
            profiles_raw = {}
        profiles: dict[str, dict[str, Any]] = {}
        for name, value in profiles_raw.items():
            if not isinstance(name, str):
                continue
            clean = name.strip()
            if not clean or not PROFILE_NAME_RE.fullmatch(clean):
                continue
            profiles[clean] = self._normalize_profile(value)

        active = str(data.get("active") or "").strip()
        if active not in profiles:
            active = (
                DEFAULT_PROFILE_NAME
                if DEFAULT_PROFILE_NAME in profiles
                else (next(iter(profiles)) if profiles else "")
            )
        return {"active": active, "profiles": profiles}

    async def refresh(self) -> None:
        """(Re)load profiles from the DB into the in-memory cache."""
        async with self._lock:
            self._cache = await self._load()

    def cached(self) -> dict[str, Any]:
        if self._cache is None:
            return self._empty()
        return self._cache

    def names(self) -> list[str]:
        return sorted(self.cached()["profiles"])

    def get(self, name: str) -> dict[str, Any] | None:
        profile = self.cached()["profiles"].get(str(name).strip())
        return dict(profile) if profile is not None else None

    def active_profile(self) -> tuple[str, dict[str, Any]]:
        data = self.cached()
        name = data["active"]
        profile = data["profiles"].get(name)
        if profile is None:
            profile = self._default_profile()
        return name, dict(profile)

    async def _save(self) -> None:
        try:
            await self._db.db_set(
                self._prefix,
                "profiles",
                json.dumps(self.cached(), ensure_ascii=False),
            )
        except Exception as exc:
            self._log.error("OpenAgent profiles save failed: %s", exc)

    async def set_active(self, name: str) -> bool:
        """Switch the active profile; False when the profile does not exist."""
        async with self._lock:
            data = self.cached()
            clean = str(name).strip()
            if clean not in data["profiles"]:
                return False
            data["active"] = clean
            await self._save()
            return True

    async def set_field(self, name: str, field: str, value: Any) -> tuple[bool, str]:
        """Set one field of a profile. Returns ``(ok, error)``."""
        async with self._lock:
            data = self.cached()
            profile = data["profiles"].get(str(name).strip())
            if profile is None:
                return False, "no such profile"
            normalized, error = normalize_profile_field(field, value)
            if error:
                return False, error
            profile[field] = normalized
            await self._save()
            return True, ""

    async def delete(self, name: str) -> tuple[bool, str]:
        """Delete a profile; the last remaining one cannot be removed.

        Returns ``(ok, code)`` where code is ``""``, ``"missing"`` or
        ``"last"``.
        """
        async with self._lock:
            data = self.cached()
            clean = str(name).strip()
            if clean not in data["profiles"]:
                return False, "missing"
            if len(data["profiles"]) <= 1:
                return False, "last"
            del data["profiles"][clean]
            if data["active"] == clean:
                data["active"] = (
                    DEFAULT_PROFILE_NAME
                    if DEFAULT_PROFILE_NAME in data["profiles"]
                    else next(iter(data["profiles"]))
                )
            await self._save()
            return True, ""

    async def create(self, name: str, values: Any = None) -> tuple[bool, str]:
        """Create a profile and make it active.

        Returns ``(ok, code)`` where code is ``""``, ``"bad_name"`` or
        ``"exists"``.
        """
        async with self._lock:
            data = self.cached()
            clean = str(name or "").strip()
            if not PROFILE_NAME_RE.fullmatch(clean):
                return False, "bad_name"
            if clean in data["profiles"]:
                return False, "exists"
            data["profiles"][clean] = self._normalize_profile(values)
            data["active"] = clean
            await self._save()
            return True, ""
