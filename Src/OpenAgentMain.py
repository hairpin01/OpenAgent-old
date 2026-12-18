from __future__ import annotations

# Standard library
import asyncio
import tempfile
import copy
import html
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

# Third-party dependencies
import aiohttp

# SDK
import core.lib.loader.module_base as loader
import core.lib.loader.module_config as cfg
import core.lib.types as typ
from cubkit import load_strings
from utils.tg_emoji import tg_emoji_to_link

# Build config
from .Settings import (
    DEFAULT_AGENT_TIMEOUT,
    DEFAULT_REASONING_MODE,
    REASONING_MODES,
    DEFAULT_STREAM,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TOOL_RULES_ENABLED,
    DEFAULT_TOOL_TIMEOUT,
    DEFAULT_USE_TOOLS,
    DEFAULT_CONTAINER_ENABLED,
    DEFAULT_CONTAINER_API,
    DEFAULT_CONTAINER_NAME,
    DEFAULT_CONTAINER_USER,
    QUICK_SETTING_KEYS,
    MAX_DETAIL_CHARS,
    MAX_MODELS_LISTED,
    MAX_REPLY_CHARS,
    MODELS_ARG,
    PROFILE_ARG,
    REASONING_PROFILES,
    REASONING_EFFORTS,
    MODELS_PAGE_SIZE,
    PROGRESS_UPDATE_INTERVAL,
    STREAM_UPDATE_INTERVAL,
    CUSTOM_EMOJI,
    DEFAULT_CONTEXT_ENABLED,
    DEFAULT_CONTEXT_SIZE,
    DEFAULT_CONTEXT_WINDOW,
    MAX_CONTEXT_MESSAGES,
    CONTEXT_RESET_ARGS,
    CHAT_ID,
)

# Profile storage: per-provider settings (api_key, base_url, model, ...)
from .OpenAgentLib.profiles import (
    DEFAULT_PROFILE_NAME,
    PROFILE_FIELDS,
    ProfileStore,
    normalize_profile_field,
)

# Tools / Plugins
from .OpenAgentLib.Containers import CONTAINER_APIS, create_container
from .OpenAgentLib.Tools import (
    AgentPlugin,
    Tool,
    ToolContext,
    load_tools,
    run_system_prompt_hooks,
)

# Harness: the agent loop and the provider (UI-agnostic)
from .OpenAgentLib.harness import AgentError, RunCheckpoint, RunInput, run as harness_run
from .OpenAgentLib.providers import OpenAIProvider

# Chat context: DB history store + provider message building
from .OpenAgentLib.context import ContextStore, Conversation, build_messages
from .OpenAgentLib.reply_context import resolve_reply_message, sender_label
from .OpenAgentLib.vision import ImageInput, attach_images, image_mime_type, prepare_image

# Text rendering
from .OpenAgentLib.Format.RichBoby import document_tag, render_body
from .OpenAgentLib.archive import stage_file
from .OpenAgentLib.Format.TextRender import (
    RenderContext,
    prepare_request_buttons,
    render as render_text,
)


class OpenAgent(loader.ModuleBase):
    name = "OpenAgent"
    version = "2.0.0"
    author = "@hairpin00"
    description: dict[str, str] = {
        "ru": "mini клиент LLM (OpenAI-совместимый API)",
        "en": "mini LLM client (OpenAI compatible API)",
    }

    strings = load_strings()

    # User config (global settings; per-provider values live in DB profiles)
    config = cfg.ModuleConfig(
        cfg.ConfigValue(
            "reasoning_mode",
            DEFAULT_REASONING_MODE,
            description=lambda self: self.strings("cfg_reasoning_mode"),
            validator=cfg.Choice(list(REASONING_MODES)),
        ),
        cfg.ConfigValue(
            "agent_timeout",
            DEFAULT_AGENT_TIMEOUT,
            description=lambda self: self.strings("cfg_agent_timeout"),
            validator=cfg.Integer(min=15, max=3600),
        ),
        cfg.ConfigValue(
            "system_prompt",
            DEFAULT_SYSTEM_PROMPT,
            description=lambda self: self.strings("cfg_system_prompt"),
            validator=cfg.String(),
        ),
        cfg.ConfigValue(
            "context_enabled",
            DEFAULT_CONTEXT_ENABLED,
            description=lambda self: self.strings("cfg_context_enabled"),
            validator=cfg.Boolean(),
        ),
        cfg.ConfigValue(
            "context_size",
            DEFAULT_CONTEXT_SIZE,
            description=lambda self: self.strings("cfg_context_size"),
            validator=cfg.Integer(min=0, max=MAX_CONTEXT_MESSAGES),
        ),
        cfg.ConfigValue(
            "context_window",
            DEFAULT_CONTEXT_WINDOW,
            description=lambda self: self.strings("cfg_context_window"),
            validator=cfg.Integer(min=0, max=100_000_000),
        ),
        cfg.ConfigValue(
            "use_tools",
            DEFAULT_USE_TOOLS,
            description=lambda self: self.strings("cfg_use_tools"),
            validator=cfg.Boolean(),
        ),
        cfg.ConfigValue(
            "container_enabled",
            DEFAULT_CONTAINER_ENABLED,
            description=lambda self: self.strings("cfg_container_enabled"),
            validator=cfg.Boolean(),
        ),
        cfg.ConfigValue(
            "container_api",
            DEFAULT_CONTAINER_API,
            description=lambda self: self.strings("cfg_container_api"),
            validator=cfg.Choice(list(CONTAINER_APIS)),
            show_if=lambda module: module.config["container_enabled"],
        ),
        cfg.ConfigValue(
            "container_name",
            DEFAULT_CONTAINER_NAME,
            description=lambda self: self.strings("cfg_container_name"),
            validator=cfg.RegExp(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*)?"),
            show_if=lambda module: module.config["container_enabled"],
        ),
        cfg.ConfigValue(
            "container_user",
            DEFAULT_CONTAINER_USER,
            description=lambda self: self.strings("cfg_container_user"),
            validator=cfg.RegExp(r"(?:[A-Za-z_][A-Za-z0-9_.-]*)?"),
            show_if=lambda module: module.config["container_enabled"],
        ),
        cfg.ConfigValue(
            "tool_rules",
            DEFAULT_TOOL_RULES_ENABLED,
            description=lambda self: self.strings("cfg_tool_rules"),
            validator=cfg.Boolean(),
        ),
        cfg.ConfigValue(
            "stream",
            DEFAULT_STREAM,
            description=lambda self: self.strings("cfg_stream"),
            validator=cfg.Boolean(),
        ),
    )

    _http: aiohttp.ClientSession | None = None
    _active_requests: dict[str, dict[str, Any]] = {}
    _finished_requests: dict[str, dict[str, Any]] = {}
    _models_cache: tuple[str, ...] = ()
    _tools: list[Tool] = []
    _provider: OpenAIProvider | None = None
    _context_store: ContextStore | None = None
    _profiles: ProfileStore | None = None

    async def on_load(self) -> None:
        await super().on_load()

        self._inline_bot_id = (await self.subinline.bot.get_me()).id
        self._active_requests = {}
        self._finished_requests = {}
        self._models_cache = ()
        self._tools = load_tools(self.log)
        self._context_store = ContextStore(
            self.db, self.name.lower(), self.log, owner=self.kernel.ADMIN_ID
        )
        self.log.debug("OpenAgent tools loaded: %s", len(self._tools))

        # Named provider profiles (api_key, base_url, model, ...) live in the DB
        self._profiles = ProfileStore(self.db, self.name.lower(), self.log)
        await self._profiles.refresh()
        await self._migrate_profile_defaults()

        self.me = await self.client.get_me()
        if self.me.premium is False:
            for key, html_emoji in CUSTOM_EMOJI.items():
                CUSTOM_EMOJI[key] = tg_emoji_to_link(html_emoji)

        # One shared session for all requests, closed in on_unload
        self._quick_settings_lock = asyncio.Lock()
        self._chat_lock = asyncio.Lock()
        await self._load_chats()
        trace = aiohttp.TraceConfig()

        async def body_sent(session, trace_ctx, params):
            # Chat payloads are serialized JSON bodies, written as a single chunk.
            notify = trace_ctx.trace_request_ctx
            if notify is not None:
                notify()

        trace.on_request_chunk_sent.append(body_sent)
        self._http = aiohttp.ClientSession(trace_configs=[trace])

    def emoji(self, name) -> str:
        if self.me.premium:
            return self.CUSTOM_EMOJI[name]
        else:
            return ''

    async def _migrate_profile_defaults(self) -> None:
        """Seed the ``default`` profile from the old per-provider ModuleConfig keys.

        The old keys (api_key, model, base_url, ...) are no longer part of
        ModuleConfig; after the first migration the stored module config is
        rewritten without them.
        """
        if self._profiles.names():
            return

        seed: dict[str, Any] = {}
        try:
            raw = await self.kernel.get_module_config(self.name, None)
        except Exception as exc:
            self.log.debug("OpenAgent old module config read failed: %s", exc)
            raw = None
        if isinstance(raw, dict):
            for field, default in PROFILE_FIELDS:
                seed[field] = raw.get(field, default)
        else:
            seed = dict(PROFILE_FIELDS)

        created, error = await self._profiles.create(DEFAULT_PROFILE_NAME, seed)
        if not created:
            self.log.error("OpenAgent default profile creation failed: %s", error)
            return
        self.log.debug("OpenAgent default profile seeded from ModuleConfig")

        # Drop the old per-provider keys (including the api_key secret) from
        # the stored module config.
        try:
            await self.kernel.save_module_config(self.name, self.config.to_dict())
        except Exception as exc:
            self.log.warning("OpenAgent module config cleanup failed: %s", exc)

    async def on_unload(self) -> None:
        for state in self._active_requests.values():
            state["task"].cancel()
        self._active_requests.clear()
        self._finished_requests.clear()
        self._tools = []
        self._provider = None
        self._context_store = None
        self._profiles = None

        if self._http is not None:
            await self._http.close()
            self._http = None
        await super().on_unload()

    @property
    def provider(self) -> OpenAIProvider:
        """The provider of the active profile; built once the http session exists."""
        if self._provider is None:
            self._provider = OpenAIProvider(
                self._http, self.active_profile_data(), self.strings, self.log
            )
        return self._provider

    def profile_value(self, field: str) -> Any:
        """One value of the active profile (with a safe pre-load fallback)."""
        default = dict(PROFILE_FIELDS).get(field)
        if self._profiles is None:
            return default
        return self._profiles.active_profile()[1].get(field, default)

    def active_profile_name(self) -> str:
        if self._profiles is None:
            return DEFAULT_PROFILE_NAME
        return self._profiles.active_profile()[0]

    def active_profile_data(self) -> dict[str, Any]:
        if self._profiles is None:
            return dict(PROFILE_FIELDS)
        return self._profiles.active_profile()[1]

    def profile_names(self) -> list[str]:
        if self._profiles is None:
            return [DEFAULT_PROFILE_NAME]
        return self._profiles.names() or [DEFAULT_PROFILE_NAME]

    @staticmethod
    def profile_choices(field: str) -> tuple[str, ...] | None:
        """Allowed values for a choice field, or None when free-form."""
        if field == "reasoning_profile":
            return REASONING_PROFILES
        if field == "reasoning_effort":
            return REASONING_EFFORTS
        return None

    def _request_state(self, request_id: Any) -> dict[str, Any] | None:
        """State of a running or finished request (picker works after done)."""
        if not request_id:
            return None
        return self._active_requests.get(request_id) or self._finished_requests.get(
            request_id
        )

    async def _rerender_request(self, state: dict[str, Any]) -> None:
        """Re-render the request message, keeping done/error as a result."""
        message = state.get("message")
        if message is None:
            return
        last = state.get("last_result")
        if last is not None:
            await self._edit_rich(
                message,
                self._build_result_text(
                    state, last["kind"], last["text"], message=message
                ),
                files=state.get("rich_files"),
            )
        else:
            await self._edit_rich(message, self._build_progress_text(state))

    def _is_admin(self, event: Any) -> bool:
        """Admin check that works for both callback and input events."""
        user_id = getattr(event, "sender_id", None) or getattr(event, "user_id", None)
        return user_id == self.kernel.ADMIN_ID

    async def _chat_with_tools(
        self,
        prompt: str,
        conversation: Conversation | None,
        state: dict[str, Any],
        message: Any,
        event: typ.Event,
        chat_id: int | str,
        profile: dict[str, Any],
        checkpoint: RunCheckpoint | None = None,
        images: list[ImageInput] | None = None,
    ) -> str:
        """Thin UI adapter over the provider-agnostic harness loop.

        The harness drives the chat <-> tool steps; this method only
        translates its events into rich-message updates. ``profile`` is the
        active profile snapshot taken before the request started, so switching
        profiles later does not affect a run in progress.
        """

        async def on_event(name: str, payload: dict[str, Any]) -> None:
            if name == "provider_start":
                state["phase"] = "gathering" if payload["gathering"] else "sending"
                # The timer picks up transport events without delaying the POST.
                return
            if name == "finalizing":
                state["phase"] = "finalizing"
                return
            if name in ("tool_start", "tool_done"):
                state["phase"] = name
                state["phase_tool"] = payload["name"]
            elif name == "review":
                state["phase"] = state["review_status"]
            await self._edit_rich(message, self._build_progress_text(state))

        def on_request_sent() -> None:
            if state["phase"] == "sending":
                state["phase"] = "waiting"

        async def on_usage(usage: dict[str, Any]) -> None:
            # Latest provider step's token counts for the token_stats widget
            state["tokens"] = usage
            details = usage.get("completion_tokens_details")
            reasoning = (
                details.get("reasoning_tokens") if isinstance(details, dict) else None
            )
            if isinstance(reasoning, int) and reasoning >= 0:
                state["reasoning_tokens"] = state.get("reasoning_tokens", 0) + reasoning
            # Tokens billed by this step; the header pill adds them to the
            # chat total saved by the earlier requests
            total = int(usage.get("total_tokens") or 0) or (
                int(usage.get("prompt_tokens") or 0)
                + int(usage.get("completion_tokens") or 0)
            )
            state["request_tokens"] = int(state.get("request_tokens") or 0) + total

        async def on_stream(text: str) -> None:
            # Picked up by the refresh loop (_wait_for_reply); no edit here,
            # so a fast stream cannot flood Telegram with message edits
            state["stream_text"] = text
            if text:
                state["phase"] = "streaming"

        async def on_reasoning(fragment: str) -> None:
            # Keep the tail because reasoning can be much larger than a
            # Telegram message, while the latest part is the useful live view.
            reasoning = str(state.get("reasoning_text") or "") + fragment
            state["reasoning_text"] = reasoning[-300:]
            if reasoning:
                state["phase"] = "reasoning"

        tools = self._tools if self.config["use_tools"] else []
        can_manage = bool(tools) and state["user_id"] == self.kernel.ADMIN_ID
        if not can_manage:
            tools = [tool for tool in tools if tool.name != "manage_chat"]
        state["allow_attachments"] = can_manage
        tool_context = ToolContext(
            logger=self.log,
            container=create_container(
                api=self.config["container_api"],
                name=self.config["container_name"],
                user=self.config["container_user"],
                enabled=bool(tools) and self.config["container_enabled"],
            ),
            http=self._http,
            event=event,
            chat_id=chat_id,
            client=self.client,
            inline_bot_id=self._inline_bot_id,
            provider=OpenAIProvider(
                self._http, profile, self.strings, self.log
            ),
            context_store=self._context_store if conversation is not None else None,
            manage_chat=self._manage_chat if can_manage else None,
            conversation=conversation,
            current_prompt=checkpoint.prompt if checkpoint else None,
            tools=tools,
            state=state,
        )
        if checkpoint is None:
            await run_system_prompt_hooks(tools, tool_context)
            messages = build_messages(
                self.config["system_prompt"],
                self.config["tool_rules"],
                tools,
                conversation.history if conversation is not None else [],
                prompt,
                tool_context.system_prompt_modules,
                summary=conversation.summary if conversation is not None else "",
                prompt_content=attach_images(prompt, images or []) if images else None,
            )
        else:
            messages = checkpoint.messages
        return await harness_run(
            RunInput(
                messages=messages,
                tools=tools,
                tool_context=tool_context,
                state=state,
                provider=OpenAIProvider(
                    self._http, profile, self.strings, self.log, on_request_sent
                ),
                reasoning_mode=state["reasoning_mode"],
                agent_timeout=state["agent_timeout"],
                logger=self.log,
                strings=self.strings,
                on_event=on_event,
                on_usage=on_usage,
                tool_timeout=DEFAULT_TOOL_TIMEOUT,
                on_stream=on_stream if state["stream_enabled"] else None,
                on_reasoning=on_reasoning,
            )
        )

    @staticmethod
    def _clip(text: str) -> str:
        text = str(text)
        if len(text) <= MAX_REPLY_CHARS:
            return text
        return text[:MAX_REPLY_CHARS].rstrip() + "…"

    def _provider_label(self) -> str:
        raw = str(self.profile_value("base_url") or "").strip()
        parsed = urlparse(raw)
        label = parsed.netloc or parsed.path or raw or "provider"
        if len(label) > 40:
            label = label[:39] + "…"
        return label

    def _header(self, state: dict[str, Any], kind: str) -> str:
        return render_text(self, "status_header", RenderContext(state=state, kind=kind))

    def _guest_mention(self) -> str:
        username = (
            str(self.kernel.config.get("inline_bot_username") or "").strip().lstrip("@")
        )
        return f"@{username}" if username else "@bot"

    def _build_progress_text(self, state: dict[str, Any]) -> str:
        return render_text(
            self,
            "progress",
            RenderContext(kind="running", state=state),
        )

    def _build_result_text(
        self,
        state: dict[str, Any],
        kind: str,
        text: str = "",
        message: typ.Message = None,
    ) -> str:
        fmt = "cancelled" if kind == "cancelled" else "result"
        # Freeze the request duration once it has finished. Re-rendering the
        # result while paging through history must not keep advancing the timer.
        if "elapsed" not in state and state.get("start") is not None:
            state["elapsed"] = max(
                time.perf_counter() - float(state["start"]), 0.0
            )
        # Kept so a tool button can re-render the final message on click
        state["last_result"] = {"kind": kind, "text": text, "message": message}
        return render_text(
            self,
            fmt,
            RenderContext(
                kind=kind,
                text=text,
                copy_text=text,
                state=state,
                extra={"message": message, "attached_body": state.get("attached_body")},
            ),
        )

    def _build_error_text(self, text: str, detail: str | None = None) -> str:
        state = {"error_detail": detail} if detail else None
        return render_text(
            self,
            "error_standalone",
            RenderContext(kind="error", text=text, state=state),
        )

    def _build_usage_text(self) -> str:
        mention = self._guest_mention()
        command = html.escape(f"{mention} agent ", quote=True)
        return render_text(
            self,
            "usage",
            RenderContext(copy_text=command, label=self.strings("btn_copy_prompt")),
        )

    def _render_models(self, state: dict[str, Any]) -> str:
        """Render one page of the model list; ``state`` keeps the full list."""
        models = list(state.get("models") or [])
        pages = max((len(models) + MODELS_PAGE_SIZE - 1) // MODELS_PAGE_SIZE, 1)
        page = max(0, min(int(state.get("page") or 0), pages - 1))
        state["page"] = page
        start = page * MODELS_PAGE_SIZE
        return render_text(
            self,
            "models",
            RenderContext(
                state=state,
                extra={
                    "models": models[start : start + MODELS_PAGE_SIZE],
                    "page": page,
                    "pages": pages,
                },
            ),
        )

    async def _build_models_text(self) -> str:
        try:
            list_models = await self.provider.models()
        except AgentError as exc:
            return self._build_error_text(str(exc), detail=exc.detail)
        except Exception as exc:
            return self._build_error_text(
                self.strings("err_unexpected", error=str(exc))
            )

        self._models_cache = tuple(list_models)
        return self._render_models({"models": list(list_models), "page": 0})

    async def _prepare_attachments(
        self, state: dict[str, Any], text: str, directory: Path | None = None
    ) -> list[tuple[Path, str, int]]:
        if "<attached-file" not in text.lower():
            return []
        uploaded = []
        attachments: dict[str, str] = {}
        body = render_body(text, MAX_REPLY_CHARS, attachments=attachments)
        files = []
        for index, (src, media_id) in enumerate(attachments.items()):
            tag = document_tag(media_id)
            if tag not in body:
                continue  # Trimmed out of the visible answer.
            path = Path(src)
            if state.get("allow_attachments") and self.config["use_tools"]:
                try:
                    path = path.expanduser()
                    if path.is_absolute() and path.is_file():
                        staged = None
                        if directory is not None:
                            try:
                                staged = await asyncio.to_thread(stage_file, path, directory, index)
                                path = staged[0]
                            except OSError as exc:
                                self.log.warning("OpenAgent attachment staging failed: %s", exc)
                        files.append(await self.subinline._upload_source_as_rich_file(
                            media_id, path, "document"
                        ))
                        if staged:
                            uploaded.append(staged)
                        continue
                except Exception as exc:
                    self.log.warning("OpenAgent attachment upload failed: %s", exc)
            error = self.strings("err_attachment", name=path.name)
            body = body.replace(tag, f"<p>{html.escape(error)}</p>")
        state["attached_body"] = body
        state["rich_files"] = files
        return uploaded

    async def _edit_rich(
        self, message: Any, text: str, *, files: list[Any] | None = None
    ) -> bool:
        try:
            if files:
                await message.edit_rich(text, files=files, fallback=False)
            else:
                await message.edit_rich(text)
            return True
        except Exception as exc:
            self.log.warning("OpenAgent rich message edit failed: %s", exc)
            # Fallback: if edit failed because of invalid Rich HTML syntax, try fallback formatting
            try:
                # Replace content inside body or render clean escaped text
                plain_escaped = f"<blockquote><b>⚠️ HTML Error:</b> <code>{html.escape(str(exc))}</code></blockquote>\n<pre><code>{html.escape(text)}</code></pre>"
                await message.edit_rich(plain_escaped)
                return True
            except Exception as fallback_exc:
                self.log.debug(
                    "OpenAgent message update fallback failed: %s", fallback_exc
                )
                return False

    async def _wait_for_reply(
        self, task: asyncio.Task[str], message: Any, state: dict[str, Any]
    ) -> str:
        """Wait for the provider while refreshing the header and the live answer."""
        last_content: tuple[str, str] | None = None
        last_edit = 0.0
        while True:
            streaming = bool(
                state.get("stream_text") or state.get("reasoning_text")
            )
            interval = STREAM_UPDATE_INTERVAL if streaming else PROGRESS_UPDATE_INTERVAL
            timeout = interval if state["ui_alive"] else None
            done, _ = await asyncio.wait({task}, timeout=timeout)
            if done:
                return task.result()

            if streaming:
                # Nothing new in the answer: the header timer alone can wait
                # for the normal (slower) refresh
                content = (
                    state.get("stream_text") or "",
                    state.get("reasoning_text") or "",
                )
                now = time.perf_counter()
                if content == last_content and now - last_edit < PROGRESS_UPDATE_INTERVAL:
                    continue
                last_content, last_edit = content, now

            try:
                progress_text = self._build_progress_text(state)
                await message.edit_rich(progress_text)
                state["ui_errors"] = 0
            except Exception as exc:
                # If rich rendering or HTML in stream fails, fallback to escaped preview or report
                state["ui_errors"] = int(state.get("ui_errors") or 0) + 1
                self.log.debug("OpenAgent progress update failed: %s", exc)
                # If error is due to bad markup in live stream, don't let UI freeze
                if streaming:
                    try:
                        # Clean stream text in state if it's breaking HTML
                        fallback_text = self._build_progress_text(state)
                        await message.edit_rich(fallback_text)
                    except Exception:
                        pass
                if not streaming or state["ui_errors"] >= 3:
                    state["ui_alive"] = False

    def _build_notice_text(
        self, text: str, style: str = "primary", label: str | None = None
    ) -> str:
        return render_text(
            self,
            "notice",
            RenderContext(
                kind="notice",
                text=text,
                extra={"label": label or self.strings("status_done"), "style": style},
            ),
        )

    async def _handle_context_reset(self, event: typ.Message) -> str:
        chat_id = self._active_chat
        if chat_id is None:
            return self._build_notice_text(
                self.strings("err_context_no_chat"),
                style="danger",
                label=self.strings("status_error"),
            )
        removed = await self._context_store.clear(chat_id)
        text = (
            self.strings("context_cleared", count=removed)
            if removed
            else self.strings("context_empty")
        )
        return self._build_notice_text(text)

    @loader.callback()
    async def on_cancel_request(self, call: typ.InlineMessage, data=None) -> None:
        if not call.sender_id == self.kernel.ADMIN_ID:
            return

        state = self._active_requests.get(data) if data else None
        if state is None or state["task"].done():
            await call.answer(self.strings("already_finished"))
            return
        state["cancelled"] = True
        state["task"].cancel()
        await call.answer(self.strings("cancelling"))

    @loader.callback()
    async def on_quick_setting(self, call: typ.InlineMessage, data=None) -> None:
        if not self._is_admin(call) or not isinstance(data, dict):
            return
        state = self._request_state(data.get("request_id"))
        key = data.get("key")
        if state is None or key not in QUICK_SETTING_KEYS:
            return
        async with self._quick_settings_lock:
            old = self.config[key]
            # A click on an older panel should only advance the value displayed.
            if old == data.get("value"):
                if key == "reasoning_mode":
                    new = REASONING_MODES[(REASONING_MODES.index(old) + 1) % len(REASONING_MODES)]
                else:
                    new = not old
                self.config[key] = new
                try:
                    saved = await self.kernel.save_module_config(self.name, self.config.to_dict())
                except Exception:
                    self.log.exception("Could not save QuickSettings")
                    saved = False
                if not saved:
                    self.config[key] = old
                    await call.answer(self.strings("quick_save_error"))
        await self._rerender_request(state)

    @loader.callback()
    async def on_model_picker_toggle(self, call: typ.InlineMessage, data=None) -> None:
        """Toggle the model picker plate under the status header."""
        if not self._is_admin(call):
            return

        state = self._request_state(data)
        if state is None:
            return
        state["model_picker_open"] = not bool(state.get("model_picker_open"))
        await self._rerender_request(state)

    @loader.callback()
    async def on_model_pick(self, call: typ.InlineMessage, data=None) -> None:
        """Apply one of the profile models and close the picker plate."""
        if not self._is_admin(call):
            return

        payload = data or {}
        request_id = payload.get("request_id")
        model = str(payload.get("model") or "").strip()
        state = self._request_state(request_id)
        if state is None or not model:
            return

        saved, _ = await self._profiles.set_field(
            self.active_profile_name(), "model", model
        )
        if saved:
            self._provider = None
            state["model"] = model
        state["model_picker_open"] = False
        await self._rerender_request(state)

    async def on_supplement(self, event: typ.InlineMessage, text, data=None) -> None:
        """Queue extra user text for a running request (Supplement input button)."""
        if getattr(event, "user_id", None) != self.kernel.ADMIN_ID:
            return

        text = str(text or "").strip()
        state = self._active_requests.get(data) if data else None
        if not text or state is None or state["task"].done():
            return
        # The harness drains this queue before the next provider step
        state.setdefault("supplements", []).append(text)

    @loader.callback()
    async def on_tool_args(self, call: typ.InlineMessage, data=None) -> None:
        """Toggle the details block (tool, description, args, output, time)."""
        if not call.sender_id == self.kernel.ADMIN_ID:
            return
        if not data:
            return

        state, entry = data
        entry["open"] = not entry.get("open")
        # Drop the cached buttons so they are rebuilt with the new style
        entry.pop("button", None)
        entry.pop("details_button", None)
        await call.answer()

        last = state.get("last_result")
        if last is None:
            # Still running: the next progress refresh renders the block
            return
        await self._edit_rich(
            call,
            self._build_result_text(state, last["kind"], last["text"], last["message"]),
            files=state.get("rich_files"),
        )

    @staticmethod
    def _repeat_prompt(state: dict[str, Any], from_history: bool) -> str:
        """Prompt shown by the current view, used by the Again button."""
        if from_history:
            history = state.get("history") or []
            total = len(history) // 2
            pos = int(state.get("history_pos", total - 1))
            if 0 <= pos < total:
                return str(history[2 * pos]["content"])
        return str(state.get("prompt") or "")

    @loader.callback()
    async def on_repeat_request(self, call: typ.InlineMessage, data=None) -> None:
        """Repeat the prompt of the exchange currently shown in the message."""
        if not call.sender_id == self.kernel.ADMIN_ID:
            return
        if not data:
            return

        state, from_history = data
        if state.get('history_key', CHAT_ID) not in self._chats:
            await call.answer(self.strings('chat_deleted'))
            return
        prompt = self._repeat_prompt(state, bool(from_history))
        if not prompt:
            await call.answer(self.strings("repeat_empty"))
            return

        await call.answer()
        # Re-run through the normal guest flow, editing the same message
        mode = state.get("reasoning_mode") if not from_history else None
        call.guest_args = f"--{mode} {prompt}" if mode in ("direct", "deep") else prompt
        call.reply_rich = call.edit_rich
        call.reply = call.edit
        try:
            call.agent_history_key = state.get("history_key", self._active_chat)
            if not from_history and state.get("checkpoint") is not None:
                await self._run_request(call, prompt, mode, retry=state)
            else:
                await self.guest_cmd_agent(call)
        except Exception as exc:
            await self.kernel.handle_error(
                exc, message="OpenAgent repeat request failed"
            )

    def _build_history_text(self, state: dict[str, Any]) -> str:
        """Render the exchange at ``state['history_pos']`` (the latest one is the normal result)."""
        history = state["history"]
        pos = state["history_pos"]
        total = len(history) // 2
        last = state.get("last_result")
        if pos == total - 1 and last is not None:
            return self._build_result_text(
                state, last["kind"], last["text"], last["message"]
            )
        return render_text(
            self,
            "history",
            RenderContext(
                kind="done",
                text=history[2 * pos + 1]["content"],
                state=state,
                extra={
                    "prompt": history[2 * pos]["content"],
                    "pos": pos,
                    "total": total,
                },
            ),
        )

    @loader.callback()
    async def on_history_scroll(self, call: typ.InlineMessage, data=None) -> None:
        """Back / Next through the saved exchanges, editing the message in place."""
        if not call.sender_id == self.kernel.ADMIN_ID:
            return
        if not data:
            return

        state, step = data
        if state.get('history_key', CHAT_ID) not in self._chats:
            await call.answer(self.strings('chat_deleted'))
            return
        total = len(state.get("history") or []) // 2
        pos = int(state.get("history_pos", total - 1)) + step
        if pos < 0:
            await call.answer(self.strings("history_first"))
            return
        if pos >= total:
            await call.answer(self.strings("history_last"))
            return

        state["history_pos"] = pos
        await call.answer()
        await self._edit_rich(
            call, self._build_history_text(state),
            files=state.get("rich_files") if pos == total - 1 else None,
        )

    @loader.callback()
    async def on_change_model(self, call: typ.InlineMessage, data=None) -> None:
        if not call.sender_id == self.kernel.ADMIN_ID:
            return

        if not data:
            return

        if isinstance(data, tuple) and len(data) == 2:
            state, model = data
            model = str(model)
        else:
            state, model = None, str(data)

        profile_name = self.active_profile_name()
        saved, error = await self._profiles.set_field(profile_name, "model", model)
        if not saved:
            await call.answer(
                self.strings("err_profile_value", error=error), alert=True
            )
            return

        self._provider = None
        await call.answer(self.strings("model_changed", model=model))
        if state is not None:
            await self._edit_rich(call, self._render_models(state))
        elif self._models_cache:
            await self._edit_rich(
                call,
                self._render_models({"models": list(self._models_cache), "page": 0}),
            )

    @loader.callback()
    async def on_models_scroll(self, call: typ.InlineMessage, data=None) -> None:
        """Back / Next through the paginated model list."""
        if not call.sender_id == self.kernel.ADMIN_ID:
            return
        if not data:
            return

        state, step = data
        models = state.get("models") or []
        pages = max((len(models) + MODELS_PAGE_SIZE - 1) // MODELS_PAGE_SIZE, 1)
        page = int(state.get("page") or 0) + step
        if page < 0:
            await call.answer(self.strings("models_first"))
            return
        if page >= pages:
            await call.answer(self.strings("models_last"))
            return

        state["page"] = page
        await call.answer()
        await self._edit_rich(call, self._render_models(state))

    def _build_profile_menu_text(self, menu: dict[str, Any]) -> str:
        """Render the profile menu; ``menu`` carries the live message reference."""
        menu["profile"] = self.active_profile_name()
        menu["profile_data"] = self.active_profile_data()
        return render_text(
            self,
            "profile_menu",
            RenderContext(extra={"menu": menu}),
        )

    async def _load_chats(self) -> None:
        saved = await self._context_store.initialize(CHAT_ID)
        self._chats = {CHAT_ID: CHAT_ID, **saved.get("chats", {})}
        active = saved.get("active")
        self._active_chat = active if active in self._chats else CHAT_ID

    async def _select_chat(self, key: str, name: str = "") -> None:
        async with self._chat_lock:
            chats = self._chats.copy()
            if name:
                existing = next((k for k, v in chats.items() if v.casefold() == name.casefold()), None)
                if existing is None:
                    chats[key] = name
                else:
                    key = existing
            if key not in chats:
                return
            await self._context_store.archive.save("history_chats", {"chats": chats, "active": key})
            self._chats, self._active_chat = chats, key

    async def _delete_chat(self, key: str) -> bool:
        async with self._chat_lock:
            if key == CHAT_ID or key not in self._chats:
                return False
            chats = self._chats.copy()
            del chats[key]
            active = CHAT_ID if key == self._active_chat else self._active_chat
            await self._context_store.delete_chat(key, {'chats': chats, 'active': active})
            self._chats, self._active_chat = chats, active
            return True

    async def _manage_chat(self, action: str, name: str) -> str:
        if action == 'current':
            return self._chats[self._active_chat]
        name = ' '.join(name.split())
        if not name or len(name) > 48 or any(c in name for c in '<>&'):
            return 'Error: invalid chat name.'
        key = next((k for k, v in self._chats.items() if v.casefold() == name.casefold()), None)
        if action == 'create':
            if key is not None:
                return 'Error: chat already exists.'
            await self._select_chat('chat_' + uuid.uuid4().hex, name)
            return f'Created and selected: {name}'
        if action == 'delete' and key is not None and await self._delete_chat(key):
            return f'Deleted: {name}'
        return 'Error: chat not found or protected.'

    @loader.callback()
    async def on_chat_delete(self, call: typ.InlineMessage, data: dict[str, Any] | None = None) -> None:
        if not self._is_admin(call) or not data:
            return
        menu, key = data['menu'], data['key']
        pending = menu.pop('delete_key', None)
        if data.get('confirm'):
            if key == pending:
                await self._delete_chat(key)
        elif key in self._chats and key != CHAT_ID:
            menu['delete_key'] = key
        await call.answer()
        await call.edit_rich(self._chat_menu(menu))

    def _chat_menu(self, menu: dict[str, Any]) -> str:
        return render_text(self, "chat_menu", RenderContext(extra={"menu": menu}))

    @loader.callback()
    async def on_chat_select(self, call: typ.InlineMessage, data: dict[str, Any] | None = None) -> None:
        if not self._is_admin(call) or not data:
            return
        data['menu'].pop('delete_key', None)
        await self._select_chat(data["key"])
        await call.answer()
        await call.edit_rich(self._chat_menu(data["menu"]))

    async def on_chat_create(self, call: typ.InlineMessage, text: str, data: dict[str, Any] | None = None) -> None:
        if not self._is_admin(call) or not data:
            return
        await self._manage_chat('create', text)
        menu = data["menu"]
        menu.pop('delete_key', None)
        await self._edit_rich(menu["message"], self._chat_menu(menu))

    async def _handle_profile_subcommand(self, event: typ.Event, target: str) -> None:
        """Open the profile menu, optionally switching to ``target`` first."""
        menu: dict[str, Any] = {
            "message": None,  # filled after the rich reply is sent
            "reveal": False,
            "profile": "",
            "profile_data": {},
        }
        if target:
            switched = await self._profiles.set_active(target)
            if not switched:
                await event.reply_rich(
                    self._build_notice_text(
                        self.strings("profile_missing", name=target),
                        style="danger",
                        label=self.strings("status_error"),
                    )
                )
                return
            self._provider = None

        message = await event.reply_rich(self._build_profile_menu_text(menu))
        menu["message"] = message
        # Re-render once so the buttons carry the live message reference
        await self._edit_rich(message, self._build_profile_menu_text(menu))

    @loader.callback()
    async def on_profile_switch(self, call: typ.InlineMessage, data=None) -> None:
        """Switch the active profile from the bottom row of the profile menu."""
        if not self._is_admin(call):
            return

        payload = data or {}
        menu = payload.get("menu") or {}
        name = str(payload.get("profile") or "")
        if not name:
            return

        if not await self._profiles.set_active(name):
            await call.answer(self.strings("profile_missing", name=name), alert=True)
            return

        self._provider = None
        await call.answer(self.strings("profile_switched", name=name))
        await self._edit_rich(call, self._build_profile_menu_text(menu))

    @loader.callback()
    async def on_profile_reveal(self, call: typ.InlineMessage, data=None) -> None:
        """Toggle the API key between masked and revealed in the profile menu."""
        if not self._is_admin(call):
            return

        payload = data or {}
        menu = payload.get("menu") or {}
        menu["reveal"] = not bool(menu.get("reveal"))
        await call.answer()
        await self._edit_rich(call, self._build_profile_menu_text(menu))

    async def on_profile_edit(self, call: typ.InlineMessage, text, data=None) -> None:
        """Set one profile field from the value typed into an input button."""
        if not self._is_admin(call):
            return

        payload = data or {}
        menu = payload.get("menu") or {}
        field = str(payload.get("field") or "")
        raw_text = str(text or "").strip()

        value, error = normalize_profile_field(field, raw_text)
        if not error:
            profile_name = str(menu.get("profile") or self.active_profile_name())
            saved, _ = await self._profiles.set_field(profile_name, field, value)
            if saved:
                self._provider = None

        message = menu.get("message")
        if message is not None:
            await self._edit_rich(message, self._build_profile_menu_text(menu))

    async def on_profile_create(self, call: typ.InlineMessage, text, data=None) -> None:
        """Create a profile from the name typed into the create input button."""
        if not self._is_admin(call):
            return

        payload = data or {}
        menu = payload.get("menu") or {}
        name = str(text or "").strip()

        created, _ = await self._profiles.create(name)
        if created:
            self._provider = None

        message = menu.get("message")
        if message is not None:
            await self._edit_rich(message, self._build_profile_menu_text(menu))

    async def on_profile_delete(self, call: typ.InlineMessage, text, data=None) -> None:
        """Delete the profile named by the typed text."""
        if not self._is_admin(call):
            return

        payload = data or {}
        menu = payload.get("menu") or {}
        name = str(text or "").strip()
        deleted, _ = await self._profiles.delete(name)
        if deleted:
            self._provider = None

        message = menu.get("message")
        if message is not None:
            await self._edit_rich(message, self._build_profile_menu_text(menu))

    @loader.callback()
    async def on_profile_cycle(self, call: typ.InlineMessage, data=None) -> None:
        """Cycle a choice field to the next allowed value."""
        if not self._is_admin(call):
            return

        payload = data or {}
        menu = payload.get("menu") or {}
        field = str(payload.get("field") or "")
        choices = self.profile_choices(field)
        if not choices:
            return

        current = str(self.profile_value(field) or "")
        index = choices.index(current) if current in choices else -1
        next_value = choices[(index + 1) % len(choices)]
        saved, _ = await self._profiles.set_field(
            self.active_profile_name(), field, next_value
        )
        if saved:
            self._provider = None

        message = menu.get("message")
        if message is not None:
            await self._edit_rich(message, self._build_profile_menu_text(menu))

    @loader.guest_command(
        "agent",
        doc_ru="[--deep | --direct] <запрос> | models | history | reset | profile [имя]",
        doc_en="[--deep | --direct] <prompt> | models | history | reset | profile [name]",
    )
    async def guest_cmd_agent(self, event: typ.Event) -> None:
        raw = (event.guest_args or "").strip()
        reasoning_mode = str(self.config["reasoning_mode"])
        flag, _, remainder = raw.partition(" ")
        if flag in ("--deep", "--direct"):
            reasoning_mode = flag[2:]
            raw = remainder.lstrip()
        if raw.lower() == "history":
            if self._is_admin(event) or event.message.sender_id == self.kernel.ADMIN_ID:
                menu = {"message": None}
                menu["message"] = await event.reply_rich(self._chat_menu(menu))
                await self._edit_rich(menu["message"], self._chat_menu(menu))
            return
        msg = await resolve_reply_message(event, self._inline_bot_id)

        file_text_parts: list[str] = []
        images: list[ImageInput] = []
        if msg is not None:
            image_mime = image_mime_type(msg)
            if image_mime:
                try:
                    images.append(prepare_image(await msg.download_media(bytes), image_mime))
                    file_text_parts.append(f"\n\n[Attached image: {image_mime}]")
                except Exception as exc:
                    file_text_parts.append(f"\n\n[Attached image - could not read: {exc}]")
            # Handle document (file)
            elif getattr(msg, "document", None):
                doc = msg.document
                # Only process text-based files (by mime type or extension)
                mime = getattr(doc, "mime_type", "") or ""
                name = msg.file.name or "file"
                is_text = (
                    mime.startswith("text/")
                    or mime
                    in (
                        "application/json",
                        "application/xml",
                        "application/javascript",
                        "application/x-python-code",
                    )
                    or name.lower().endswith(
                        (
                            ".txt",
                            ".md",
                            ".py",
                            ".js",
                            ".json",
                            ".xml",
                            ".html",
                            ".css",
                            ".csv",
                            ".log",
                            ".ini",
                            ".cfg",
                            ".yaml",
                            ".yml",
                            ".toml",
                            ".sh",
                            ".sql",
                        )
                    )
                )
                if is_text:
                    try:
                        file_bytes = await msg.download_media(bytes)
                        content = file_bytes.decode("utf-8", errors="replace")
                        file_text_parts.append(
                            f"\n\n--- Attached file: {name} ({len(content)} chars) ---\n{'Use tool: get_reply_media. limit chars: 1000 in prompt' if len(content) >= 1000 else content}\n--- End of {name} ---"
                        )
                    except Exception as exc:
                        self.log.debug(
                            "OpenAgent failed to read attached document: %s", exc
                        )
                        file_text_parts.append(
                            f"\n\n[Attached file: {name} - could not read: {exc}]"
                        )
                else:
                    file_text_parts.append(
                        f"\n\n[Attached file: {name} (type: {mime or 'unknown'}) - binary file, not processed]"
                    )

        if not file_text_parts:
            if not raw:
                await event.reply_rich(self._build_usage_text())
                return

            if raw == PROFILE_ARG or raw.startswith(PROFILE_ARG + " "):
                await self._handle_profile_subcommand(event, raw.partition(" ")[2].strip())
                return

            if raw == MODELS_ARG:
                await event.reply_rich(await self._build_models_text())
                return

            if raw.lower() in CONTEXT_RESET_ARGS:
                await event.reply_rich(await self._handle_context_reset(event))
                return

        raw = f"[command sender: event.message.id({event.message.id}), event.message.chat_id({event.message.chat_id}) event.message.sender_id({event.message.sender_id})]: {await sender_label(event.message)}\n{raw}"
        reply_text = msg.html_text if msg is not None else None
        if msg is not None and (reply_text or file_text_parts):
            raw += f"\n[reply context: event.id({msg.id}), event.chat_id({msg.chat_id}) event.sender_id({msg.sender_id})]:\n[reply sender]: {await sender_label(msg)}"
            if reply_text:
                raw += f"\n{reply_text}"
            raw += "".join(file_text_parts)

        await self._run_request(event, raw, reasoning_mode, images=images)

    async def _run_request(
        self,
        event: typ.Event | typ.InlineMessage,
        raw: str,
        reasoning_mode: str,
        *,
        retry: dict[str, Any] | None = None,
        images: list[ImageInput] | None = None,
    ) -> None:
        start = time.perf_counter()
        request_id = uuid.uuid4().hex
        agent_timeout = int(self.config["agent_timeout"])
        ttl = agent_timeout + 60
        profile_name, profile = self._profiles.active_profile()
        profile_snapshot = dict(profile)
        chat_id = getattr(event, "agent_history_key", self._active_chat)
        context_enabled = chat_id is not None and bool(self.config["context_enabled"])
        state: dict[str, Any] = {
            "history_key": chat_id,
            "request_id": request_id,
            "message": None,
            "models": [
                m.strip()
                for m in str(profile_snapshot.get("models") or "").split(",")
                if m.strip()
            ],
            "model_picker_open": False,
            "phase": "prepare",
            "stream_enabled": bool(self.config["stream"]),
            "reasoning_mode": reasoning_mode,
            "agent_timeout": agent_timeout,
            "start": start,
            "model": str(profile_snapshot.get("model")),
            "provider": self._provider_label(),
            "cancelled": False,
            "ui_alive": True,
            "prompt": raw,
            "tool": "",
            "tool_calls": 0,
            "reasoning_text": "",
            "context_window": int(self.config.get("context_window") or 0),
            "user_id": retry["user_id"] if retry else event.message.sender_id,
            "images": images if images is not None else (retry or {}).get("images") or [],
        }
        checkpoint = None
        tool_event = event
        if retry is not None:
            checkpoint = copy.deepcopy(retry["checkpoint"])
            tool_event = retry["tool_event"]
            for key in ("tool_calls", "todos", "supplements"):
                if key in retry:
                    state[key] = copy.deepcopy(retry[key])
        state["tool_event"] = tool_event
        task = None
        try:
            prepare_request_buttons(self, state, request_id, ttl)

            message = await event.reply_rich(self._build_progress_text(state))
            state["message"] = message

            context_size = int(self.config["context_size"])
            conversation = None
            if context_enabled:
                if checkpoint is not None:
                    conversation = checkpoint.conversation
                else:
                    conversation = await self._context_store.snapshot(
                        chat_id, limit_turns=context_size
                    )
            history = conversation.history if conversation is not None else []
            state["context_count"] = len(history) // 2
            # Tokens of the earlier requests in this chat (the pill adds the live one)
            state["chat_tokens_base"] = (
                await self._context_store.load_usage(chat_id) if context_enabled else 0
            )
            if context_enabled:
                # Snapshot for the pager: errors can still scroll back
                state["history"] = history
                state["history_pos"] = max(len(history) // 2 - 1, 0)
            task = asyncio.create_task(
                self._chat_with_tools(
                    raw, conversation, state, message, tool_event, chat_id,
                    profile_snapshot, checkpoint=checkpoint,
                    images=state.get("images"),
                )
            )
            state["task"] = task
            self._active_requests[request_id] = state

        except BaseException:
            if task is not None:
                task.cancel()
            self._active_requests.pop(request_id, None)
            raise

        if message is None:
            task.cancel()
            self._active_requests.pop(request_id, None)
            return

        try:
            text = await self._wait_for_reply(task, message, state)
        except asyncio.CancelledError:
            if not state["cancelled"]:
                raise
            await self._edit_rich(message, self._build_result_text(state, "cancelled"))
        except AgentError as exc:
            state["error_detail"] = exc.detail
            await self._edit_rich(
                message,
                self._build_result_text(state, "error", str(exc), message=message),
            )
        except Exception as exc:
            await self._edit_rich(
                message,
                self._build_result_text(
                    state,
                    "error",
                    self.strings("err_unexpected", error=str(exc)),
                ),
            )
        else:
            staging = None
            try:
                if context_enabled and "<attached-file" in text.lower():
                    try:
                        staging = await asyncio.to_thread(tempfile.TemporaryDirectory, dir=Path.home() / '.openagent')
                    except OSError as exc:
                        self.log.warning('OpenAgent attachment staging unavailable: %s', exc)
                uploaded = await self._prepare_attachments(state, text, Path(staging.name) if staging else None)
                if context_enabled:
                    state["context_count"] = await self._context_store.append(
                        chat_id, state["prompt"], text, state.get("exchange_tools") or None,
                        limit_turns=context_size, files=uploaded,
                    )
            finally:
                if staging is not None:
                    await asyncio.to_thread(staging.cleanup)
            if context_enabled:
                # Snapshot for the history pager: stable even if later requests
                # append to the stored context
                state["history"] = await self._context_store.load(
                    chat_id, limit_turns=context_size
                )
                state["history_pos"] = len(state["history"]) // 2 - 1

            await self._edit_rich(
                message, self._build_result_text(state, "done", text, message=message),
                files=state.get("rich_files"),
            )
        finally:
            self._active_requests.pop(request_id, None)
            state.pop("active_messages", None)
            if "checkpoint" not in state:
                state.pop("tool_event", None)
            self._finished_requests[request_id] = state
            while len(self._finished_requests) > 10:
                self._finished_requests.pop(next(iter(self._finished_requests)))
            if not task.done():
                task.cancel()
            # Spent tokens count even when the request failed or was cancelled
            spent = int(state.get("request_tokens") or 0)
            if context_enabled and spent:
                await self._context_store.add_usage(chat_id, spent)
