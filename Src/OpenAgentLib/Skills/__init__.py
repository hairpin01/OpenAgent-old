"""Discover SKILL.md metadata without loading instructions into the prompt."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import yaml

from . import chat_admin, openagent_editor

ROOTS = (Path(__file__).parent, Path.home() / ".openagent" / "skills")
HEADER_LIMIT = 16384


def _header(stream: TextIO) -> str:
    if stream.readline(5).rstrip("\n") != "---":
        raise ValueError("missing YAML front matter")
    remaining = HEADER_LIMIT
    lines = []
    while remaining > 0:
        line = stream.readline(remaining)
        if not line:
            break
        if line.rstrip("\n") == "---":
            return "".join(lines)
        lines.append(line)
        remaining -= len(line)
    raise ValueError("unterminated or oversized YAML front matter")


@dataclass(frozen=True, slots=True)
class Skill:
    path: Path | None
    description: str
    text: str = ""

    def read(self, offset: int, limit: int) -> str:
        if self.path is None:
            return self.text[offset:offset + limit]
        with self.path.open(encoding="utf-8-sig") as stream:
            _header(stream)
            while offset:
                chunk = stream.read(min(offset, 8192))
                if not chunk:
                    return ""
                offset -= len(chunk)
            return stream.read(limit)


def _metadata(path: Path) -> Skill:
    name = path.parent.name
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) or len(name) > 64:
        raise ValueError("invalid skill directory name")
    with path.open(encoding="utf-8-sig") as stream:
        data = yaml.safe_load(_header(stream))
    if not isinstance(data, dict) or data.get("name") != name:
        raise ValueError("name must match the directory")
    description = data.get("description")
    if not isinstance(description, str) or not 1 <= len(description.strip()) <= 1024:
        raise ValueError("expected a description of 1–1024 characters")
    return Skill(path, " ".join(description.split()))


def discover(logger: logging.Logger) -> dict[str, Skill]:
    """Keep the first valid definition, giving bundled skills precedence."""
    skills = {
        openagent_editor.SKILL_NAME: Skill(
            None, openagent_editor.SKILL_DESCRIPTION, openagent_editor.SKILL_TEXT
        ),
        chat_admin.SKILL_NAME: Skill(
            None, chat_admin.SKILL_DESCRIPTION, chat_admin.SKILL_TEXT
        ),
    }
    for root in ROOTS:
        try:
            directories = sorted(root.iterdir())
        except FileNotFoundError:
            continue
        except OSError as exc:
            logger.warning("Cannot list skills in %s: %s", root, exc)
            continue
        for directory in directories:
            path = directory / "SKILL.md"
            try:
                if directory.is_symlink() or path.is_symlink() or not path.is_file():
                    continue
                if directory.name in skills:
                    logger.warning("Duplicate skill skipped: %s", path)
                    continue
                skills[directory.name] = _metadata(path)
            except (OSError, ValueError, yaml.YAMLError, RecursionError) as exc:
                logger.warning("Invalid skill %s: %s", path, exc)
    return skills
