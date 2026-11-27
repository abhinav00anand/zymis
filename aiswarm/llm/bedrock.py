"""AWS Bedrock provider adapter."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import structlog

from aiswarm.llm.adapter import BaseLLMAdapter, LLMMessage, LLMResponse, ToolCall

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


def _convert_tools_to_bedrock(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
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


def _convert_tool_choice_to_bedrock(tool_choice: Any) -> dict[str, Any] | None:
    if tool_choice is None or tool_choice == "none":
        return None
    if tool_choice == "auto":
        return {"type": "auto"}
    if tool_choice == "required":
        return {"type": "any"}
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function" and isinstance(tool_choice.get("function"), dict):
            fn_name = tool_choice["function"].get("name")
            if fn_name:
                return {"type": "tool", "name": fn_name}
        elif tool_choice.get("type") in ("auto", "any", "tool"):
            return tool_choice
    return None


def _serialize_bedrock_messages(messages: list[LLMMessage]) -> tuple[str, list[dict[str, Any]]]:
    system_parts = [m.content for m in messages if m.role == "system" and m.content]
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
    return "\n".join(system_parts), api_messages


class BedrockAdapter(BaseLLMAdapter):
    """Adapter for AWS Bedrock — supports Claude on Bedrock."""

    provider_name = "bedrock"

    def __init__(
        self,
        region: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
    ) -> None:
        self._region = region or os.getenv("AWS_REGION", "us-east-1")
        self._access_key = access_key or os.getenv("AWS_ACCESS_KEY_ID", "")
        self._secret_key = secret_key or os.getenv("AWS_SECRET_ACCESS_KEY", "")
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import boto3

                self._client = boto3.client(
                    "bedrock-runtime",
                    region_name=self._region,
                    aws_access_key_id=self._access_key or None,
                    aws_secret_access_key=self._secret_key or None,
                )
            except ImportError as exc:
                raise ImportError("boto3 is required for Bedrock support") from exc
        return self._client

    def is_available(self) -> bool:
        return bool(self._access_key and self._secret_key)

    async def chat(
        self,
        messages: list[LLMMessage],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> LLMResponse:
        import asyncio

        client = self._get_client()
        system_prompt, api_messages = _serialize_bedrock_messages(messages)
        payload: dict[str, Any] = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system_prompt,
            "messages": api_messages,
        }

        raw_tools = kwargs.get("tools")
        raw_tool_choice = kwargs.get("tool_choice")
        if raw_tools and raw_tool_choice != "none":
            converted_tools = _convert_tools_to_bedrock(raw_tools)
            if converted_tools:
                payload["tools"] = converted_tools
                converted_choice = _convert_tool_choice_to_bedrock(raw_tool_choice)
                if converted_choice is not None:
                    payload["tool_choice"] = converted_choice

        body = json.dumps(payload)

        t0 = time.monotonic()
        try:
            # boto3 is synchronous — run in thread pool
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: client.invoke_model(modelId=model, body=body),
            )
        except Exception as exc:
            logger.error("llm.api_error", provider="bedrock", model=model, error=str(exc))
            raise

        latency_ms = (time.monotonic() - t0) * 1000
        body_json = json.loads(response["body"].read())
        raw_blocks = body_json.get("content") or []
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        if isinstance(raw_blocks, (list, tuple)):
            for block in raw_blocks:
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")
                if block_type == "tool_use":
                    tc_input = block.get("input")
                    if not isinstance(tc_input, dict):
                        tc_input = {}
                    tool_calls.append(
                        ToolCall(
                            id=str(block.get("id", "") or ""),
                            name=str(block.get("name", "") or ""),
                            arguments=tc_input,
                            raw_arguments=json.dumps(tc_input),
                        )
                    )
                elif block_type == "text" or ("type" not in block and "text" in block):
                    txt = block.get("text")
                    if isinstance(txt, str):
                        text_parts.append(txt)

        content = "".join(text_parts)
        usage = body_json.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        raw_in = usage.get("input_tokens", 0)
        raw_out = usage.get("output_tokens", 0)
        prompt_tokens = raw_in if isinstance(raw_in, int) and not isinstance(raw_in, bool) else 0
        completion_tokens = (
            raw_out if isinstance(raw_out, int) and not isinstance(raw_out, bool) else 0
        )
        stop_reason = body_json.get("stop_reason", "stop")
        finish_reason = (
            "tool_calls"
            if (stop_reason == "tool_use" or (tool_calls and not stop_reason))
            else (stop_reason or "stop")
        )

        return LLMResponse(
            content=content,
            model=model,
            provider="bedrock",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
            raw=body_json,
            tool_calls=tool_calls,
        )
