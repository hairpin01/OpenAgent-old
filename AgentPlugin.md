# Writing OpenAgent plugins with AgentPlugin

An `AgentPlugin` can expose a tool to the model, respond to lifecycle events, or do both. Leave `name` empty if you only need hooks. OpenAgent will run the hooks without advertising a callable tool.

## Quick start: count words

Create `Src/OpenAgentLib/Tools/Custom/count_words.py`:

```python
import json
from typing import Any

from ..core import AgentPlugin, ToolContext


class CountWords(AgentPlugin):
    name = "count_words"
    description = "Count whitespace-separated words in the supplied text."
    parameters = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    }
    timeout = 5.0

    async def execute(self, ctx: ToolContext, args: dict[str, Any]) -> str:
        text = args.get("text")
        if not isinstance(text, str):
            return json.dumps({"ok": False, "error": "text must be a string"})
        return json.dumps({"ok": True, "words": len(text.split())})


PLUGIN = CountWords()
```

For `{"text": "One, two and three"}`, the tool returns `{"ok": true, "words": 4}`. It splits on whitespace, so punctuation stays attached to words. An empty string produces a count of zero.

If you use CubKit, run `cubkit build --debug` from the repository root and load the updated `Dist/OpenDebug.py`. Do not edit generated files in `Dist/`. Enable `use_tools` and ask the agent to call `count_words` with the sample text. Check the tool log, not just the answer: the model might count the words itself.

## How OpenAgent loads plugins

At startup, `load_tools()` scans `Tools/Builtin/` first and `Tools/Custom/` second. It sorts modules by name within each package and skips names starting with `_`. This is why `Custom/_example.py` is inactive.

- Export one **instance** as `PLUGIN`, not the class. The loader also accepts `TOOL`, and `Tool` is a compatibility alias for `AgentPlugin`.
- The first plugin with a given nonempty name wins. A custom plugin cannot override a built-in tool by reusing its name.
- The loader logs a warning and skips modules that fail to import, lack a valid export, or declare a duplicate tool name.
- With `use_tools=False`, the agent loop receives an empty plugin list. This disables both tools and hooks, but does not prevent Python modules from being imported. Install only trusted plugins.

## Tool interface

| Member | Contract |
| --- | --- |
| `name` | Unique ASCII name using lowercase letters, digits and underscores. It cannot start with a digit or consist entirely of underscores. Use `""` for a hooks-only plugin. |
| `description` | Required for named tools. Tell the model when to call the tool and what it returns. |
| `parameters` | JSON Schema dictionary with `type: object` at the root. Defaults to an object with no declared properties. |
| `timeout` | Positive number of seconds, or `None` to use the dispatcher limit. |
| `execute(ctx, args)` | Async method returning a string for the model. It does not send a Telegram message. |

For a simple tool, pass `handler=handle` to `AgentPlugin(name=..., description=..., parameters=..., handler=handle)` instead of subclassing. The default `execute` awaits `handle(ctx, args)`. If you override `__init__`, call `super().__init__()` to initialize the handler and validate the tool definition.

**Validate arguments in your handler.** The schema guides the model, but `call_tool()` does not perform full JSON Schema validation. Reserve `thinking` for OpenAgent: `tool_schemas()` adds this field to a copy of the schema for ordinary tools, and the harness removes it before dispatch.

## Request lifecycle

1. `on_system_prompt` contributes blocks before OpenAgent assembles the messages.
2. The model receives schemas for available named tools. Each call that reaches `call_tool()` goes through `on_before_call`.
3. Unless a hook supplies a response, the dispatcher runs the selected tool's `execute` method.
4. `on_after_call` processes the result before the harness appends it to `messages`. Steps 2–4 can repeat.
5. On normal completion, `on_final_response` processes the reviewed answer.

Hooks run sequentially in load order across **all active plugins**, not just the selected tool. To handle only your own calls, check `name == self.name`.

### on_system_prompt(self, ctx)

Return `None` or a mapping of block names to strings or mappings. For example, `return {"writing": {"language": "en"}}` adds a `[writing]` block with a `language: en` line.

Alternatively, call `ctx.add_system_prompt_module("writing", "language: en", replace=True)` and return `None`. Block names must be nonempty and fit on one line. Duplicate names are ignored unless you request replacement. Do not insert untrusted user input into system instructions.

### on_before_call(self, name, args, ctx)

| Return value | Effect |
| --- | --- |
| `None` | Continue with the current arguments. |
| `dict` | Replace the entire argument dictionary. Return `{**args, "limit": 10}` to preserve other fields. |
| `str` | Skip the remaining pre-call hooks and `execute`. All post-call hooks still process the supplied string. |

The dispatcher logs hook exceptions and continues. Raising an exception here does **not** prevent execution. Enforce required permission checks in the handler itself.

### on_after_call(self, name, args, result, ctx, messages)

Return a string for the next hook. Return `result`, not `None`, to leave it unchanged. Hooks also receive timeout and execution errors. If no pre-call hook supplies a response and the dispatcher cannot find the tool, it returns an `unknown tool` error without running post-call hooks.

`messages` is the mutable message list for the current loop. It does not yet contain this call's result. To change only the result, return a new string. If editing history, keep tool calls paired with their responses.

### on_final_response(self, content, ctx, messages)

Return the revised answer or the original `content`. Each hook receives the previous hook's output. This hook processes the complete answer, not individual streaming chunks.

## Example: a hooks-only plugin

Save this as `Src/OpenAgentLib/Tools/Custom/word_stats.py`. It counts successful `count_words` calls within one request and appends the total to the answer without exposing another tool.

```python
import json
from typing import Any

from ..core import AgentPlugin, ToolContext


class WordStats(AgentPlugin):
    async def on_after_call(
        self, name: str, args: dict[str, Any], result: str,
        ctx: ToolContext, messages: list[dict[str, Any]],
    ) -> str:
        if name != "count_words":
            return result
        try:
            data = json.loads(result)
        except json.JSONDecodeError:
            ctx.logger.warning("Unexpected count_words response format")
            return result
        if isinstance(data, dict) and data.get("ok") is True:
            stats = ctx.state.setdefault("word_stats", {"calls": 0})
            stats["calls"] += 1
        return result

    async def on_final_response(
        self, content: str, ctx: ToolContext, messages: list[dict[str, Any]],
    ) -> str:
        calls = ctx.state.get("word_stats", {}).get("calls", 0)
        if not calls:
            return content
        return f"{content}\n\nSuccessful counts: {calls}"


PLUGIN = WordStats()
```

## ToolContext reference

| Member | Purpose |
| --- | --- |
| `ctx.logger` | Logger. Keep secrets and private message contents out of logs. |
| `ctx.state` | Request state. Store plugin data under a dedicated key such as `word_stats`. |
| `ctx.event`, `ctx.client`, `ctx.inline_bot_id` | Telegram event, userbot client and inline bot ID. Use `ctx.event.chat_id` for the current chat. `ctx.chat_id` may be the history key `"global"`. |
| `ctx.http`, `ctx.provider` | Shared HTTP session and model provider. Do not close the shared session. |
| `ctx.tools`, `ctx.plugins` | Tool and plugin lists, if supplied by the caller. |
| `ctx.context_store`, `ctx.conversation`, `ctx.current_prompt` | History store, conversation and current prompt, when available. |
| `ctx.add_module(format_name, module, fn=None, *, after=None)` | Add a UI component for this request, not a system prompt block. |
| `ctx.add_system_prompt_module(name, values, *, replace=False)` | Register a block in `ctx.system_prompt_modules` before message assembly. |

Only `logger` is required to construct `ToolContext`. Check for optional dependencies in standalone tests. OpenAgent reuses plugin instances across requests, so do not store user or request data on `self`.

## Container execution

During dispatch, `self.container` and `ctx.container` refer to the same request-specific adapter. Check `self.container.enabled` before calling `metadata = await self.container.info()` or `code, output = await self.container.exec(command, cwd="/tmp")`. The built-in shell uses the host only when disabled. Other plugins must opt in. Set `container_enabled`, select `container_api` and enter the exact running `container_name` in ModuleConfig.

## Timeouts, errors and output limits

- `call_tool()` wraps `execute` in `asyncio.wait_for`, not the hook chain. `plugin.timeout` overrides the dispatcher limit. `DEFAULT_TOOL_TIMEOUT` in `Src/Settings.py` is 20 seconds.
- Avoid blocking the event loop with synchronous I/O. If you catch task cancellation, re-raise it.
- On timeout or execution failure, the dispatcher returns a JSON string containing `ok: false` and `error`. Exception text may reach the model. For expected failures, return a clear error without sensitive details.
- The dispatcher clips output to `MAX_TOOL_OUTPUT_CHARS` (8,000 characters) and adds an ellipsis. It clips after post-call hooks and, for early responses, also before them. Paginate large results: truncated JSON may be invalid.

## Test without Telegram or a model

Save both examples, then run this from the repository root in your OpenAgent environment:

```sh
PYTHONPATH=Src python - <<'PY'
import asyncio
import json
import logging

from OpenAgentLib.Tools.core import (
    ToolContext, call_tool, run_final_response_hooks, tool_schemas,
)
from OpenAgentLib.Tools.Custom.count_words import PLUGIN as counter
from OpenAgentLib.Tools.Custom.word_stats import PLUGIN as stats


async def main() -> None:
    plugins = [counter, stats]
    ctx = ToolContext(logger=logging.getLogger("demo"))
    assert len(tool_schemas(plugins)) == 1
    for args, words in [({"text": "One, two and three"}, 4), ({"text": ""}, 0)]:
        result = await call_tool(plugins, "count_words", args, ctx)
        assert json.loads(result) == {"ok": True, "words": words}
    error = await call_tool(plugins, "count_words", {}, ctx)
    assert json.loads(error)["ok"] is False
    answer = await run_final_response_hooks(plugins, "Done", ctx, [])
    assert answer == "Done\n\nSuccessful counts: 2"
    print(answer)


asyncio.run(main())
PY
```

This test imports both plugins directly. If it passes but the model cannot see the tool, check `use_tools`, the filename, the exported instance, loader warnings and the version of the deployed build.

## Source references

- [Tools/core.py](Src/OpenAgentLib/Tools/core.py) — base class, context, loader, schemas and dispatcher.
- [OpenAgentMain.py](Src/OpenAgentMain.py) — context creation and system prompt hooks.
- [harness.py](Src/OpenAgentLib/harness.py) — tool calls and final response processing.
- [Custom/_example.py](Src/OpenAgentLib/Tools/Custom/_example.py) — minimal function-based tool.
- [Builtin/recall.py](Src/OpenAgentLib/Tools/Builtin/recall.py) — built-in system prompt hook.
