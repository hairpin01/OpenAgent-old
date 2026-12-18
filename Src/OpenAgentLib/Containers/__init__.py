from __future__ import annotations

from typing import Any, Protocol

from .droidspaces import DroidspacesContainer


class Container(Protocol):
    enabled: bool

    async def exec(self, command: str, cwd: str | None = None) -> tuple[int, str]: ...

    async def info(self) -> dict[str, Any]: ...


CONTAINER_APIS = {"droidspaces": DroidspacesContainer}


class DisabledContainer:
    """No container is selected for the current request."""

    enabled = False

    async def exec(self, command: str, cwd: str | None = None) -> tuple[int, str]:
        raise RuntimeError("Container execution is disabled")

    async def info(self) -> dict[str, Any]:
        raise RuntimeError("Container execution is disabled")


def create_container(
    api: str, name: str, enabled: bool, user: str = ""
) -> Container:
    if not enabled:
        return DisabledContainer()
    if api not in CONTAINER_APIS:
        raise ValueError(f"Unsupported container API: {api}")
    return CONTAINER_APIS[api](name, user=user)
