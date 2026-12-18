from __future__ import annotations

import asyncio
import json
import os
import shlex
import signal


DROIDSPACES = "/data/local/Droidspaces/bin/droidspaces"


class DroidspacesContainer:
    """Execute commands in a named running Droidspaces container."""

    enabled = True

    def __init__(
        self, name: str, user: str = "", executable: str = DROIDSPACES
    ) -> None:
        self.name = name
        self.user = user
        self.executable = executable

    async def _run(self, *arguments: str) -> tuple[int, str]:
        if not self.name or self.name.startswith("-"):
            raise ValueError("Set a valid container_name in OpenAgent settings")
        command_args = [self.executable, f"--name={self.name}"]
        if self.user:
            command_args.append(f"--user={self.user}")
        command = shlex.join([*command_args, *arguments])
        process = await asyncio.create_subprocess_exec(
            "su",
            "-c",
            command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            output, _ = await process.communicate()
        finally:
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await process.wait()

        text = output.decode("utf-8", errors="replace")
        return process.returncode or 0, text

    async def exec(self, command: str, cwd: str | None = None) -> tuple[int, str]:
        if not command.strip():
            raise ValueError("command is empty")
        if cwd:
            command = f"cd {shlex.quote(cwd)} && {command}"
        return await self._run("run", "--", "sh", "-lc", command)

    async def info(self) -> dict[str, object]:
        import json

        return_code, output = await self._run("info", "--json")
        if return_code:
            raise RuntimeError(f"Droidspaces info failed (exit code {return_code}):\n{output}")
        result = json.loads(output)
        if not isinstance(result, dict):
            raise ValueError("Droidspaces info returned invalid JSON")
        return result
