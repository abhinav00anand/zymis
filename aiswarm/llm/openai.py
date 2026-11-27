"""OpenAI provider adapter (also handles OpenAI-compatible APIs)."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import structlog

from aiswarm.llm.adapter import BaseLLMAdapter, LLMMessage, LLMResponse, ToolCall

AsyncOpenAI = None
APIError = Exception
RateLimitError = Exception
APITimeoutError = Exception


def _ensure_openai() -> None:
    global AsyncOpenAI, APIError, RateLimitError, APITimeoutError
    if AsyncOpenAI is None:
        try:
            import openai

            AsyncOpenAI = openai.AsyncOpenAI
            APIError = openai.APIError
            RateLimitError = openai.RateLimitError
            APITimeoutError = openai.APITimeoutError
        except ImportError:
            pass


logger = structlog.get_logger(__name__)


def _normalize_tool_call_dict(tc: Any) -> dict[str, Any]:
    """Normalize an outbound tool_call entry so function.arguments is a JSON string."""
    if isinstance(tc, ToolCall):
        return {
            "id": tc.id,
            "type": "function",
            "function": {
                "name": tc.name,
                "arguments": tc.raw_arguments or json.dumps(tc.arguments),
            },
        }
    tc_copy = dict(tc)
    fn = tc_copy.get("function")
    if isinstance(fn, dict):
        fn_copy = dict(fn)
        if isinstance(fn_copy.get("arguments"), dict):
            fn_copy["arguments"] = json.dumps(fn_copy["arguments"])
        tc_copy["function"] = fn_copy
    return tc_copy


def _serialize_openai_messages(
    messages: list[LLMMessage],
    *,
    empty_tool_content: str | None = None,
) -> list[dict[str, Any]]:
    """Serialize LLMMessage list to OpenAI chat completion dicts."""
    api_messages: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "assistant" and m.tool_calls:
            entry: dict[str, Any] = {
                "role": m.role,
                "content": m.content if m.content else empty_tool_content,
                "tool_calls": [_normalize_tool_call_dict(tc) for tc in m.tool_calls],
            }
        else:
            entry = {"role": m.role, "content": m.content}
            if m.tool_calls:
                entry["tool_calls"] = [_normalize_tool_call_dict(tc) for tc in m.tool_calls]
        if m.tool_call_id is not None:
            entry["tool_call_id"] = m.tool_call_id
        if m.name is not None:
            entry["name"] = m.name
        api_messages.append(entry)
    return api_messages


def _sanitize_openai_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Omit None-valued tools/tool_choice and empty tools list."""
    call_kwargs = dict(kwargs)
    if call_kwargs.get("tools") is None or call_kwargs.get("tools") == []:
        call_kwargs.pop("tools", None)
        call_kwargs.pop("tool_choice", None)
    elif call_kwargs.get("tool_choice") is None:
        call_kwargs.pop("tool_choice", None)
    return call_kwargs


def _parse_openai_tool_calls(message_obj: Any) -> list[ToolCall]:
    """Parse OpenAI-compatible choice.message.tool_calls safely into ToolCall list."""
    if message_obj is None:
        return []
    raw_tool_calls = (
        message_obj.get("tool_calls")
        if isinstance(message_obj, dict)
        else getattr(message_obj, "tool_calls", None)
    )
    if not isinstance(raw_tool_calls, (list, tuple)):
        return []

    parsed_calls: list[ToolCall] = []
    for tc in raw_tool_calls:
        is_dict = isinstance(tc, dict)
        tc_id = tc.get("id", "") if is_dict else getattr(tc, "id", "")
        fn = tc.get("function") if is_dict else getattr(tc, "function", None)
        if fn is None:
            fn = tc
        fn_is_dict = isinstance(fn, dict)
        fn_name = fn.get("name", "") if fn_is_dict else getattr(fn, "name", "")
        raw_args = fn.get("arguments", "") if fn_is_dict else getattr(fn, "arguments", "")

        if isinstance(raw_args, dict):
            parsed_args = raw_args
            raw_args_str = json.dumps(raw_args)
        else:
            raw_args_str = "" if raw_args is None else str(raw_args)
            if raw_args_str.strip():
                try:
                    loaded = json.loads(raw_args_str)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                    else:
                        logger.warning(
                            "llm.invalid_tool_call_arguments",
                            name=fn_name,
                            reason="non_dict_json",
                        )
                        parsed_args = {}
                except (json.JSONDecodeError, TypeError) as exc:
                    logger.warning(
                        "llm.invalid_tool_call_arguments",
                        name=fn_name,
                        error=str(exc),
                    )
                    parsed_args = {}
            else:
                parsed_args = {}

        parsed_calls.append(
            ToolCall(
                id=str(tc_id) if tc_id is not None else "",
                name=str(fn_name) if fn_name is not None else "",
                arguments=parsed_args,
                raw_arguments=raw_args_str,
            )
        )
    return parsed_calls


# Cost per 1k tokens (USD) — used for budget tracking
_COST_TABLE: dict[str, tuple[float, float]] = {
    "gpt-4o": (0.005, 0.015),
    "gpt-4o-mini": (0.00015, 0.0006),
    "o1-preview": (0.015, 0.060),
    "o1-mini": (0.003, 0.012),
}


class OpenAIAdapter(BaseLLMAdapter):
    """Adapter for OpenAI and OpenAI-compatible APIs (e.g. Novita, DeepSeek)."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        provider_name: str = "openai",
        timeout: float = 120.0,
        cost_table: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        self.provider_name = provider_name
        self._key = api_key or os.getenv("OPENAI_API_KEY", "")
        self._base_url = base_url
        self._timeout = timeout
        self._cost_table = cost_table or _COST_TABLE
        self._client: AsyncOpenAI | None = None

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            _ensure_openai()
            if AsyncOpenAI is None:
                raise RuntimeError("openai package is not installed")
            kwargs: dict[str, Any] = {
                "api_key": self._key or "placeholder",
                "timeout": self._timeout,
            }
            if self._base_url:
                kwargs["base_url"] = self._base_url
            self._client = AsyncOpenAI(**kwargs)
        return self._client

    def is_available(self) -> bool:
        return bool(self._key)

    def _cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        inp, out = self._cost_table.get(model, (0.0, 0.0))
        return (prompt_tokens * inp + completion_tokens * out) / 1000.0

    async def chat(
        self,
        messages: list[LLMMessage],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> LLMResponse:
        client = self._get_client()
        empty_content = "" if self.provider_name == "cloudflare" else None
        api_messages = _serialize_openai_messages(messages, empty_tool_content=empty_content)
        call_kwargs = _sanitize_openai_kwargs(kwargs)

        t0 = time.monotonic()
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=api_messages,  # type: ignore[arg-type]
                temperature=temperature,
                max_tokens=max_tokens,
                **call_kwargs,
            )
        except RateLimitError:
            logger.warning("llm.rate_limit", provider=self.provider_name, model=model)
            raise
        except APITimeoutError:
            logger.error("llm.timeout", provider=self.provider_name, model=model)
            raise
        except APIError as exc:
            logger.error("llm.api_error", provider=self.provider_name, model=model, error=str(exc))
            raise

        latency_ms = (time.monotonic() - t0) * 1000
        choice = response.choices[0]
        usage = getattr(response, "usage", None)
        raw_pt = getattr(usage, "prompt_tokens", 0) if usage is not None else 0
        raw_ct = getattr(usage, "completion_tokens", 0) if usage is not None else 0
        prompt_tokens = raw_pt if isinstance(raw_pt, int) and not isinstance(raw_pt, bool) else 0
        completion_tokens = (
            raw_ct if isinstance(raw_ct, int) and not isinstance(raw_ct, bool) else 0
        )

        cost = self._cost(model, prompt_tokens, completion_tokens)

        is_choice_dict = isinstance(choice, dict)
        msg = choice.get("message") if is_choice_dict else getattr(choice, "message", None)
        is_msg_dict = isinstance(msg, dict)
        raw_content = (
            (msg.get("content") if is_msg_dict else getattr(msg, "content", None))
            if msg is not None
            else None
        )
        content = raw_content if isinstance(raw_content, str) else ""
        tool_calls = _parse_openai_tool_calls(msg)
        raw_finish_reason = (
            choice.get("finish_reason")
            if is_choice_dict
            else getattr(choice, "finish_reason", None)
        )
        finish_reason = (
            raw_finish_reason
            if isinstance(raw_finish_reason, str) and raw_finish_reason
            else ("tool_calls" if tool_calls else "stop")
        )

        logger.debug(
            "llm.response",
            provider=self.provider_name,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(latency_ms, 1),
            cost_usd=round(cost, 6),
        )

        return LLMResponse(
            content=content,
            model=model,
            provider=self.provider_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
            cost_usd=cost,
            raw=response,
            tool_calls=tool_calls,
        )
