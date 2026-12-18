"""OpenAI-compatible provider: chat/completions + models listing."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Awaitable, Callable, TypeVar
from urllib.parse import urlsplit

import aiohttp

from Settings import (
    CHAT_PATH,
    DEBUG,
    MAX_DETAIL_CHARS,
    MAX_MODELS_LISTED,
    MAX_PROVIDER_ERROR_CHARS,
    MODELS_PATH,
)
from ..harness import AgentError, REASONING_FIELDS, reasoning_fragments

_RETRY_DELAYS = (1, 2)
_RETRYABLE_HTTP_STATUSES = frozenset({408, 500, 502, 503, 504})
_Result = TypeVar("_Result")


class _RetryableProviderError(AgentError):
    """A temporary provider failure that may succeed on a new request."""


async def _retry_provider_call(
    call: Callable[[], Awaitable[_Result]],
    can_retry: Callable[[], bool] | None = None,
) -> _Result:
    for delay in _RETRY_DELAYS:
        try:
            return await call()
        except _RetryableProviderError:
            if can_retry is not None and not can_retry():
                raise
            await asyncio.sleep(delay)
    return await call()


def _one_line(text: object) -> str:
    """Flatten ``text`` to one line (for pill-sized error summaries)."""
    return " ".join(str(text).split())


def error_detail(body: Any, raw: str = "") -> str:
    """Extract the provider error text from a response body.

    JSON bodies take the message from ``error.message`` / ``error`` /
    ``message``; anything else falls back to the raw response text, so
    non-JSON error pages are not lost either.
    """
    text = ""
    if isinstance(body, dict):
        err = body.get("error", body.get("message", ""))
        if isinstance(err, dict):
            text = str(
                err.get("message") or err.get("detail") or err.get("details") or ""
            )
        elif err:
            text = str(err)
    elif isinstance(body, str) and body:
        text = body
    if not text:
        text = _one_line(raw)
    text = text.strip()
    return text[:MAX_PROVIDER_ERROR_CHARS]


class OpenAIProvider:
    """Speaks the OpenAI wire format (chat/completions, models)."""

    def __init__(
        self,
        http: aiohttp.ClientSession | None,
        config: Any,  # ModuleConfig: read live, may change at runtime
        strings: Callable[..., str],
        log: Any,
        on_request_sent: Callable[[], None] | None = None,
    ) -> None:
        self._http = http
        self._config = config
        self._strings = strings
        self._log = log
        self._on_request_sent = on_request_sent

    def snapshot(self) -> OpenAIProvider:
        """Keep one endpoint, model and protocol for the duration of a run."""
        return OpenAIProvider(
            self._http, dict(self._config.items()), self._strings, self._log, self._on_request_sent
        )

    def _reasoning_profile(self) -> str:
        profile = self._config.get("reasoning_profile", "auto")
        if profile != "auto":
            return profile
        host = urlsplit(str(self._config["base_url"])).hostname
        return {
            "api.openai.com": "openai",
            "api.deepseek.com": "deepseek",
            "openrouter.ai": "openrouter",
        }.get(host, "off")

    def _generation_options(self, model: str) -> dict[str, Any]:
        profile = self._reasoning_profile()
        effort = self._config.get("reasoning_effort", "default")
        limit = int(self._config.get("max_completion_tokens") or 0)
        options: dict[str, Any] = {}
        official_reasoning = profile == "openai" and model.lower().startswith(
            ("o1", "o3", "o4", "gpt-5", "gpt-6")
        )
        deepseek_thinking = profile == "deepseek" and effort != "none"
        if not (
            official_reasoning
            or deepseek_thinking
            or (profile == "openai" and effort != "default")
        ):
            options["temperature"] = float(self._config["temperature"])
        if profile == "openai" and effort != "default":
            options["reasoning_effort"] = effort
        elif profile == "deepseek" and effort != "default":
            options["thinking"] = {
                "type": "disabled" if effort == "none" else "enabled"
            }
            if effort != "none":
                options["reasoning_effort"] = effort
        elif profile == "openrouter" and effort != "default":
            options["reasoning"] = {"effort": effort}
        if limit:
            options[
                "max_tokens" if profile == "deepseek" else "max_completion_tokens"
            ] = limit
        return options

    def _prepare(self, path: str) -> tuple[str, dict[str, str]]:
        """Validate the config and return (url, headers) for ``path``."""
        api_key = str(self._config["api_key"]).strip()
        if not api_key:
            raise AgentError(self._strings("err_no_key"))
        if self._http is None:
            raise AgentError(self._strings("err_network", error="no session"))

        url = str(self._config["base_url"]).rstrip("/") + path
        return url, {"Authorization": f"Bearer {api_key}"}

    def _http_error(self, status: int, body: Any, raw: str) -> AgentError:
        """Build the user-facing error for an HTTP status >= 400."""
        detail = error_detail(body, raw)
        short = _one_line(detail)
        if len(short) > MAX_DETAIL_CHARS:
            short = short[:MAX_DETAIL_CHARS].rstrip() + "…"
        if short:
            text = self._strings("err_http", status=status, detail=short)
        else:
            text = self._strings("err_http", status=status, detail="").rstrip(": ")
        error_type = (
            _RetryableProviderError
            if status in _RETRYABLE_HTTP_STATUSES
            else AgentError
        )
        return error_type(text, detail=detail or None)

    def _network_error(self, exc: Exception) -> AgentError:
        if isinstance(exc, asyncio.TimeoutError):
            return _RetryableProviderError(self._strings("err_timeout"))
        error_type = AgentError
        if isinstance(exc, (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError)):
            if not isinstance(exc, aiohttp.ClientSSLError):
                error_type = _RetryableProviderError
        return error_type(self._strings("err_network", error=str(exc)))

    async def _request(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> Any:
        """Send a GET or POST request to the provider and return JSON."""
        url, headers = self._prepare(path)
        timeout = aiohttp.ClientTimeout(total=int(self._config["timeout"]))
        if DEBUG:
            self._log.debug(f"{method} {url}")

        try:
            async with self._http.request(
                method, url, json=payload, headers=headers, timeout=timeout,
                trace_request_ctx=self._on_request_sent,
            ) as resp:
                status = resp.status
                # Read as text first: providers may answer with a non-JSON
                # error page, and the text must not be lost on json failure
                raw = (await resp.read()).decode("utf-8", "replace")
                try:
                    body: Any = json.loads(raw)
                except ValueError:
                    body = None
        except (asyncio.TimeoutError, aiohttp.ClientError, ValueError) as exc:
            raise self._network_error(exc) from None

        if status >= 400:
            raise self._http_error(status, body, raw)
        return body

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_delta: Callable[[str], Awaitable[None]] | None = None,
        on_reasoning: Callable[[str], Awaitable[None]] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """One chat completion; returns (assistant message, usage).

        With ``on_delta`` the answer is requested as a stream and every text
        piece is passed to it as it arrives; the returned message is still
        the complete one, so callers handle both modes the same way.
        """
        payload: dict[str, Any] = {
            "model": str(self._config["model"]),
            "messages": messages,
        }
        payload.update(self._generation_options(payload["model"]))
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        if on_delta is not None:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
            emitted_text = False

            async def emit(text: str) -> None:
                nonlocal emitted_text
                emitted_text = True
                await on_delta(text)

            async def emit_reasoning(text: str) -> None:
                if on_reasoning is not None:
                    await on_reasoning(text)

            return await _retry_provider_call(
                lambda: self._chat_stream(payload, emit, emit_reasoning),
                lambda: not emitted_text,
            )

        data = await _retry_provider_call(
            lambda: self._request("POST", CHAT_PATH, payload)
        )
        return self._parse_completion(data)

    def _parse_completion(
        self, data: Any
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Pick (message, usage) out of a non-streamed completion body."""
        # Some providers wrap errors in a 200 body
        if (
            isinstance(data, dict)
            and "choices" not in data
            and (data.get("error") or data.get("message"))
        ):
            detail = error_detail(data, "")
            raise AgentError(self._strings("err_bad_reply"), detail=detail or None)
        try:
            choice = data["choices"][0]
            message = choice.get("message")
        except (AttributeError, KeyError, IndexError, TypeError):
            raise AgentError(self._strings("err_bad_reply")) from None
        if not isinstance(message, dict):
            raise AgentError(self._strings("err_bad_reply"))
        usage = data.get("usage") if isinstance(data, dict) else None
        return {**message, "finish_reason": choice.get("finish_reason")}, (
            usage if isinstance(usage, dict) else None
        )

    async def _chat_stream(
        self,
        payload: dict[str, Any],
        on_delta: Callable[[str], Awaitable[None]],
        on_reasoning: Callable[[str], Awaitable[None]],
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """POST a streamed completion (SSE) and fold the chunks into a message."""
        url, headers = self._prepare(CHAT_PATH)
        seconds = int(self._config["timeout"])
        # For a stream the timeout is the longest silence between chunks:
        # a long answer may take more than ``seconds`` in total
        timeout = aiohttp.ClientTimeout(
            total=None, sock_connect=seconds, sock_read=seconds
        )
        if DEBUG:
            self._log.debug(f"POST {url} (stream)")

        parts: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        reasoning: dict[str, list[str]] = {field: [] for field in REASONING_FIELDS[:2]}
        details: list[dict[str, Any]] = []
        finish_reason = None
        usage: dict[str, Any] | None = None

        try:
            async with self._http.post(
                url, json=payload, headers=headers, timeout=timeout,
                trace_request_ctx=self._on_request_sent,
            ) as resp:
                if resp.status >= 400:
                    raw = (await resp.read()).decode("utf-8", "replace")
                    try:
                        body: Any = json.loads(raw)
                    except ValueError:
                        body = None
                    raise self._http_error(resp.status, body, raw)

                if "text/event-stream" not in resp.headers.get("Content-Type", ""):
                    # The provider ignored stream=true: plain completion body
                    raw = (await resp.read()).decode("utf-8", "replace")
                    try:
                        data: Any = json.loads(raw)
                    except ValueError:
                        raise AgentError(self._strings("err_bad_reply")) from None
                    message, usage = self._parse_completion(data)
                    content = message.get("content")
                    if isinstance(content, str) and content:
                        await on_delta(content)
                    return message, usage

                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", "replace").strip()
                    # Skip blanks, ":" keep-alive comments and other SSE fields
                    if not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    if chunk == "[DONE]":
                        break
                    try:
                        data = json.loads(chunk)
                    except ValueError:
                        continue
                    if not isinstance(data, dict):
                        continue

                    if data.get("error") and not data.get("choices"):
                        detail = error_detail(data, "")
                        raise AgentError(
                            self._strings("err_bad_reply"), detail=detail or None
                        )
                    if isinstance(data.get("usage"), dict):
                        usage = data["usage"]

                    choices = data.get("choices") or []
                    if not choices or not isinstance(choices[0], dict):
                        continue
                    choice = choices[0]
                    finish_reason = choice.get("finish_reason") or finish_reason
                    delta = choice.get("delta") or {}
                    if not isinstance(delta, dict):
                        continue

                    for part in reasoning_fragments(delta):
                        await on_reasoning(part)
                    for field, fragments in reasoning.items():
                        part = delta.get(field)
                        if isinstance(part, str):
                            fragments.append(part)
                    blocks = delta.get("reasoning_details")
                    if isinstance(blocks, list):
                        details.extend(
                            block for block in blocks if isinstance(block, dict)
                        )

                    text = delta.get("content")
                    if isinstance(text, str) and text:
                        parts.append(text)
                        await on_delta(text)

                    for item in delta.get("tool_calls") or []:
                        if not isinstance(item, dict):
                            continue
                        index = item.get("index")
                        if not isinstance(index, int):
                            # No index: a new id starts a call, otherwise the
                            # chunk continues the last one
                            index = (
                                len(calls) if item.get("id") else max(calls, default=0)
                            )
                        entry = calls.setdefault(
                            index, {"id": "", "name": "", "arguments": ""}
                        )
                        if item.get("id"):
                            entry["id"] = str(item["id"])
                        if "extra_content" in item:
                            entry["extra_content"] = item["extra_content"]
                        function = item.get("function") or {}
                        if function.get("name") and not entry["name"]:
                            entry["name"] = str(function["name"])
                        if isinstance(function.get("arguments"), str):
                            entry["arguments"] += function["arguments"]
        except (asyncio.TimeoutError, aiohttp.ClientError, ValueError) as exc:
            raise self._network_error(exc) from None

        message: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(parts),
            "finish_reason": finish_reason,
        }
        for field, fragments in reasoning.items():
            if fragments:
                message[field] = "".join(fragments)
        if details:
            message["reasoning_details"] = details
        if calls:
            message["tool_calls"] = [
                {
                    "id": entry["id"] or f"call_{index}",
                    "type": "function",
                    "function": {
                        "name": entry["name"],
                        "arguments": entry["arguments"] or "{}",
                    },
                    **(
                        {"extra_content": entry["extra_content"]}
                        if "extra_content" in entry
                        else {}
                    ),
                }
                for index, entry in sorted(calls.items())
            ]
        return message, usage

    async def models(self) -> list[str]:
        """GET the model list and return it as plain ids."""
        data = await _retry_provider_call(lambda: self._request("GET", MODELS_PATH))
        items = data.get("data", []) if isinstance(data, dict) else []
        ids = sorted(
            {
                str(item.get("id", ""))
                for item in items
                if isinstance(item, dict) and item.get("id")
            }
        )
        return ids[:MAX_MODELS_LISTED]
