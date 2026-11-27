"""Anthropic Claude provider adapter."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import structlog

from aiswarm.llm.adapter import BaseLLMAdapter, LLMMessage, LLMResponse, ToolCall

AsyncAnthropic = None
APIError = Exception
RateLimitError = Exception


def _ensure_anthropic() -> None:
    global AsyncAnthropic, APIError, RateLimitError
    if AsyncAnthropic is None:
        try:
            import anthropic

            AsyncAnthropic = anthropic.AsyncAnthropic
            APIError = anthropic.APIError
            RateLimitError = anthropic.RateLimitError
        except ImportError:
            pass


logger = structlog.get_logger(__name__)


def _parse_args_dict(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            loaded = json.loads(raw_args)
            return loaded if isinstance(loaded, dict) else {}
        except (json.JSONDecodeError, TypeError):
            return {}
    return {}


def _convert_tools_to_anthropic(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if "input_schema" in tool:
            converted.append(tool)
        elif tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            converted.append(
                {
                    "name": fn.get("name", ""),
                    "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
                }
            )
    return converted


def _convert_tool_choice_to_anthropic(tool_choice: Any) -> dict[str, Any] | None:
    if tool_choice is None:
        return None
    if tool_choice == "auto":
        return {"type": "auto"}
    if tool_choice == "required":
        return {"type": "any"}
    if tool_choice == "none":
        return {"type": "none"}
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function" and isinstance(tool_choice.get("function"), dict):
            fn_name = tool_choice["function"].get("name")
            if fn_name:
                return {"type": "tool", "name": fn_name}
        elif tool_choice.get("type") in ("auto", "any", "tool", "none"):
            return tool_choice
    return None


def _serialize_anthropic_messages(messages: list[LLMMessage]) -> tuple[str, list[dict[str, Any]]]:
    system_parts = [m.content for m in messages if m.role == "system" and m.content]
    system_prompt = "\n\n".join(system_parts)
    api_messages: list[dict[str, Any]] = []

    for m in messages:
        if m.role == "system":
            continue
        if m.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": m.tool_call_id or "",
                "content": m.content or "",
            }
            if api_messages and api_messages[-1]["role"] == "user":
                if isinstance(api_messages[-1]["content"], str):
                    prev_text = api_messages[-1]["content"]
                    api_messages[-1]["content"] = (
                        [{"type": "text", "text": prev_text}] if prev_text else []
                    )
                api_messages[-1]["content"].append(block)
            else:
                api_messages.append({"role": "user", "content": [block]})
        elif m.role == "assistant" and m.tool_calls:
            blocks: list[dict[str, Any]] = []
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            for tc in m.tool_calls:
                if isinstance(tc, ToolCall):
                    tc_id, tc_name, tc_input = tc.id, tc.name, dict(tc.arguments)
                elif isinstance(tc, dict):
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    tc_id = str(tc.get("id", "") or "")
                    tc_name = str(fn.get("name", "") or "")
                    tc_input = _parse_args_dict(fn.get("arguments", {}))
                else:
                    continue
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc_id,
                        "name": tc_name,
                        "input": tc_input,
                    }
                )
            api_messages.append({"role": "assistant", "content": blocks})
        else:
            if (
                m.role == "user"
                and api_messages
                and api_messages[-1]["role"] == "user"
                and isinstance(api_messages[-1]["content"], list)
            ):
                if m.content:
                    api_messages[-1]["content"].append({"type": "text", "text": m.content})
            else:
                api_messages.append({"role": m.role, "content": m.content})

    return system_prompt, api_messages


_COST_TABLE: dict[str, tuple[float, float]] = {
    "claude-3-5-sonnet-20241022": (0.003, 0.015),
    "claude-3-5-haiku-20241022": (0.001, 0.005),
    "claude-3-opus-20240229": (0.015, 0.075),
}


class AnthropicAdapter(BaseLLMAdapter):
    """Adapter for Anthropic Claude models."""

    provider_name = "anthropic"

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self._key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self._timeout = timeout
        self._client: AsyncAnthropic | None = None

    def _get_client(self) -> AsyncAnthropic:
        if self._client is None:
            _ensure_anthropic()
            if AsyncAnthropic is None:
                raise RuntimeError("anthropic package is not installed")
            self._client = AsyncAnthropic(
                api_key=self._key,
                timeout=self._timeout,
            )
        return self._client

    def is_available(self) -> bool:
        return bool(self._key)

    def _cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        inp, out = _COST_TABLE.get(model, (0.0, 0.0))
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

        # Anthropic separates system from user/assistant messages and uses tool_use/tool_result blocks
        system_prompt, api_messages = _serialize_anthropic_messages(messages)

        call_kwargs = dict(kwargs)
        call_kwargs.pop("do_sample", None)
        raw_tools = call_kwargs.pop("tools", None)
        raw_tool_choice = call_kwargs.pop("tool_choice", None)
        if raw_tools:
            converted_tools = _convert_tools_to_anthropic(raw_tools)
            if converted_tools:
                call_kwargs["tools"] = converted_tools
                converted_choice = _convert_tool_choice_to_anthropic(raw_tool_choice)
                if converted_choice is not None:
                    call_kwargs["tool_choice"] = converted_choice

        create_params: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": api_messages,
            **call_kwargs,
        }
        if system_prompt:
            create_params["system"] = system_prompt

        t0 = time.monotonic()
        try:
            response = await client.messages.create(**create_params)
        except RateLimitError:
            logger.warning("llm.rate_limit", provider="anthropic", model=model)
            raise
        except APIError as exc:
            logger.error("llm.api_error", provider="anthropic", model=model, error=str(exc))
            raise

        latency_ms = (time.monotonic() - t0) * 1000
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        raw_blocks = getattr(response, "content", None)
        if isinstance(raw_blocks, (list, tuple)):
            for block in raw_blocks:
                is_dict = isinstance(block, dict)
                block_type = block.get("type") if is_dict else getattr(block, "type", None)
                if block_type == "tool_use":
                    tc_id = str((block.get("id") if is_dict else getattr(block, "id", "")) or "")
                    tc_name = str(
                        (block.get("name") if is_dict else getattr(block, "name", "")) or ""
                    )
                    tc_input = block.get("input") if is_dict else getattr(block, "input", {})
                    if not isinstance(tc_input, dict):
                        tc_input = {}
                    tool_calls.append(
                        ToolCall(
                            id=tc_id,
                            name=tc_name,
                            arguments=tc_input,
                            raw_arguments=json.dumps(tc_input),
                        )
                    )
                elif block_type == "text" or (
                    not isinstance(block_type, str)
                    and isinstance(
                        block.get("text") if is_dict else getattr(block, "text", None), str
                    )
                ):
                    txt = block.get("text") if is_dict else getattr(block, "text", None)
                    if isinstance(txt, str):
                        text_parts.append(txt)

        content = "".join(text_parts)
        usage = getattr(response, "usage", None)
        if isinstance(usage, dict):
            prompt_tokens = int(usage.get("input_tokens", 0) or 0)
            completion_tokens = int(usage.get("output_tokens", 0) or 0)
        elif usage is not None:
            raw_in = getattr(usage, "input_tokens", 0)
            raw_out = getattr(usage, "output_tokens", 0)
            prompt_tokens = raw_in if isinstance(raw_in, int) else 0
            completion_tokens = raw_out if isinstance(raw_out, int) else 0
        else:
            prompt_tokens = 0
            completion_tokens = 0

        cost = self._cost(model, prompt_tokens, completion_tokens)
        raw_stop = getattr(response, "stop_reason", None)
        stop_reason = raw_stop if isinstance(raw_stop, str) and raw_stop else None
        finish_reason = (
            "tool_calls"
            if (stop_reason == "tool_use" or (tool_calls and not stop_reason))
            else (stop_reason or "stop")
        )

        return LLMResponse(
            content=content,
            model=model,
            provider="anthropic",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
            cost_usd=cost,
            raw=response,
            tool_calls=tool_calls,
        )
