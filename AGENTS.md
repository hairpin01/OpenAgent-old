# OpenAgent Development Guidelines

These guidelines apply throughout the repository. All paths are relative to the repository root.

## Python Style

- Match the style of the surrounding code. Use `snake_case` for functions and variables, `PascalCase` for classes, and `UPPER_CASE` for constants.
- Give functions and parameters descriptive names. Include type hints for parameters and return values. Use `T | None` for values that can be `None`.
- Choose the simplest solution that meets the requirements. Before adding a wrapper or class, check whether the project already provides what you need.
- Access required attributes directly. Use `getattr` only when an attribute may legitimately be missing. For example, in `resolve_reply_message`, use `getattr(event, "message", None)` and return `None` if there is no message.
- Handle expected errors where recovery is possible. Never silently suppress exceptions. If you catch a task cancellation, re-raise it with `raise`.
- Avoid blocking operations in async handlers. Reuse the existing HTTP session and use `await asyncio.sleep(...)` for delays.
- Use comments to explain design decisions and API constraints. Skip comments that restate what the code does.
- Keep changes within the scope of the task. Preserve other contributors' edits and avoid unrelated whole-file formatting.

## Where to Make Changes

- Edit source files in `Src/`. CubKit generates the files in `Dist/` and overwrites manual edits on the next build.
- Use `Src/OpenAgentMain.py` for userbot integration, event handling, and passing data to the library.
- Keep the shared loop for model requests and tool execution in `Src/OpenAgentLib/harness.py`. Isolate provider-specific API logic in `Src/OpenAgentLib/providers/`.
- Place built-in tools in `Src/OpenAgentLib/Tools/Builtin/`. Keep shared tool logic in `Src/OpenAgentLib/Tools/core.py`.
- Use the existing components in `Src/OpenAgentLib/Format/TextRender.py` to render messages and buttons.

## Tools and Settings

- Specify each tool's parameters and special requirements in its definition. Set a custom timeout through the tool's `timeout` property. The dispatcher should apply it without checking the tool's name.
- When `use_tools=False`, omit tools from model requests and prevent tool execution. Apply this setting to retries through Again as well. The default is `True`.
- Define defaults for global settings in `Src/Settings.py`. Register each key through `cfg.ConfigValue` with an appropriate validator. Store provider settings in the corresponding provider profile.
- Add RU, EN, and UK translations for new UI text. Use the same placeholder names across all translations.
- When adding a QuickSettings button, keep its rendering consistent with the `on_quick_setting` handler. If saving the setting fails, restore the previous value and notify the user of the error.

## Telegram and Conversation History

- Use `event.chat_id` for actions in the current Telegram chat. The history key `chat_id` may be `"global"`.
- Fetch the inline bot's ID once in `on_load` using `(await self.subinline.bot.get_me()).id`. Store it in `self._inline_bot_id` and reuse it.
- Keep `user` and `assistant` messages paired when trimming or summarizing history so Back and Again work correctly.
- Include the previous summary when summarizing history again. Save the summary with the history, restore it after a restart, and clear it when the conversation is reset. Run the summarizer without tools.

## Verifying Changes

- Test the changed behavior and relevant edge cases. For bug fixes, reproduce the original scenario. Local tests may mock calls to Telegram and model providers.
- When changing settings, test both toggle states and verify that the value persists. When changing history handling, test Back, Again, and conversation reset.
- For a debug build, run `cubkit build --debug` from the repository root. The expected output is `Dist/OpenDebug.py`.
- Report what you verified. State separately whether the build succeeded, the module loaded, and the behavior was tested in Telegram.
