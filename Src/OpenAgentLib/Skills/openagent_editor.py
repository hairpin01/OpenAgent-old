"""Built-in instructions for editing the OpenAgent module."""

SKILL_NAME = "openagent-editor"
SKILL_DESCRIPTION = (
    "Use when asked to locate, edit, fix, extend or test the OpenAgent module itself."
)
SKILL_TEXT = r'''Respond in the user's language. Do not tie the instructions to a specific owner, operating system, directory name, or branch.

1. Find the sources. Use recall(query="openagent") if memory has not been checked for this task. First check the path explicitly provided by the user, then suitable paths from memory and the current project. Verify paths with shell and expand `~` with `Path.expanduser()`. Memory entries may be outdated. Source markers are `Src/OpenAgentMain.py` and the `Src/OpenAgentLib` directory; `cubkit.toml` is an additional indicator. An installed `OpenAgent.py` or a file from `Dist` is not a source repository.

2. If no suitable path is available, check only the home directory itself and its immediate children. Do not run `find` over HOME, recursive globs, `os.walk`, or a full disk scan. For example, use Python from shell:

    from pathlib import Path
    home = Path.home()
    for root in (home, *home.iterdir()):
        if (root / 'Src/OpenAgentMain.py').is_file() and (root / 'Src/OpenAgentLib').is_dir():
            print(root)

Do not output unrelated names. If several suitable copies exist and the user did not specify one, ask which to use. If none is found, stop and ask: "Where are the OpenAgent sources, or should I clone the repository? If cloning, send the URL and destination path." Do not guess a URL, clone without consent, or overwrite existing files. After cloning, verify the structure again.

3. Before editing, read the complete `AGENTS.md` at the root and any applicable nested `AGENTS.md` files on the path to the files being changed. If a file does not exist, do not invent rules. Check `git status --short --branch` at the Git project root. Preserve other people's changes. When the task and path are clear, start working without asking for repeated confirmation.

4. Follow the rules for this exact project version. Read the relevant parts before editing. Change source files in `Src`, not generated files in `Dist` or the installed copy. Use the architecture map below to locate the relevant code. Do not change the UI unless necessary. Avoid unrelated changes.

5. Verify the changed behavior according to `AGENTS.md` and run `git diff --check` at the Git project root. Do not deploy, restart, commit, or push unless requested. Briefly report what changed and what was checked. Distinguish between building, loading the module, and testing the behavior in Telegram.

## OpenAgent architecture

Paths below are relative to `Src/`; `Lib/` stands for `OpenAgentLib/`. Check the current checkout before relying on a symbol or storage layout.

### Trace a request

1. `OpenAgentMain.py`: `guest_cmd_agent` routes subcommands and prepares the prompt. `Lib/reply_context.py` helps resolve replies and identify senders. `_run_request` manages request state, progress, cancellation and the conversation snapshot. Use `event.chat_id` for Telegram operations, not the history key (which can be `global`).
2. `_chat_with_tools` prepares `ToolContext`. For a fresh request, prompt hooks and `Lib/context.py:build_messages` assemble the model input. For retries, check the `RunCheckpoint` path too.
3. `Lib/harness.py:run` owns the shared model/tool loop. Keep API-specific request and response handling in `Lib/providers/`. When tools are disabled, neither advertise nor execute them, including on Again.
4. Back in `_run_request`, `_prepare_attachments` handles uploads. With history enabled, `ContextStore.append` records the completed exchange and staged uploads. The result is rendered for Telegram.

### Where to make changes

- UI: compose screens and buttons with `@text_module` and `text_format` in `Lib/Format/TextRender.py`. Keep callbacks and state in Main. `Lib/Format/RichBoby.py` parses rich body markup including `<attached-file>`. Add matching RU/EN/UK strings in the repository's `Locales/` directory.
- History: `Lib/context.py` manages `Conversation`, summaries and paired turns. Inspect `history_to_messages` for what the model sees, including compact tool outputs. `Lib/archive.py` handles SQLite persistence and attachment blobs. Do not feed the entire archive into the prompt. Test Back, Again and reset; preserve earlier summaries and summarize without tools.
- Tools: put individual definitions and handlers in `Lib/Tools/Builtin/`; use `Lib/Tools/core.py` for shared behavior. Define parameters and timeouts on the tool. Check `context_manager.py` for context operations and `chat_manager.py` for local chat management.
- Skills: `Lib/Skills/__init__.py` discovers bundled and user skills. `Lib/Tools/Builtin/load_skill.py` reads instructions on demand. This guide lives in `Lib/Skills/openagent_editor.py`; keep its description short and detailed guidance in `SKILL_TEXT`.
- Settings: define global defaults in `Settings.py` and register validated `cfg.ConfigValue` entries in Main. Provider-specific values belong in profiles (`Lib/profiles.py`).
- Packaging: inspect the repository's `cubkit.toml` for entrypoint, bundled packages, outputs and hooks before building. Generated `Dist/` files are not editing targets.
'''
