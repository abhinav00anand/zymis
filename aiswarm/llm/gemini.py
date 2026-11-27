"""Google Gemini provider adapter."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable, Mapping
from typing import Any

import structlog

from aiswarm.llm.adapter import BaseLLMAdapter, LLMMessage, LLMResponse, ToolCall

logger = structlog.get_logger(__name__)

_UNSUPPORTED_GEMINI_SCHEMA_KEYS = {"$schema", "additionalProperties", "default"}


def _sanitize_gemini_schema(schema: Any) -> Any:
    """Recursively strip JSON Schema keys unsupported by Google Gemini function declarations."""
    if isinstance(schema, dict):
        sanitized: dict[str, Any] = {}
        for k, v in schema.items():
            if k in _UNSUPPORTED_GEMINI_SCHEMA_KEYS:
                continue
            if k == "properties" and isinstance(v, dict):
                sanitized[k] = {
                    prop_name: _sanitize_gemini_schema(prop_schema)
                    for prop_name, prop_schema in v.items()
                }
            else:
                sanitized[k] = _sanitize_gemini_schema(v)
        return sanitized
    if isinstance(schema, list):
        return [_sanitize_gemini_schema(item) for item in schema]
    return schema


def _convert_tools_to_gemini(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI-style tool definitions to Gemini function_declarations."""
    declarations: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if "function_declarations" in tool:
            return tools
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            decl: dict[str, Any] = {
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
            }
            if fn.get("parameters") is not None:
                decl["parameters"] = _sanitize_gemini_schema(fn["parameters"])
            declarations.append(decl)
    return [{"function_declarations": declarations}] if declarations else []


def _convert_tool_choice_to_gemini(tool_choice: Any) -> dict[str, Any] | None:
    """Convert OpenAI tool_choice to Gemini tool_config."""
    if tool_choice is None:
        return None
    if tool_choice == "auto":
        return {"function_calling_config": {"mode": "AUTO"}}
    if tool_choice == "none":
        return {"function_calling_config": {"mode": "NONE"}}
    if tool_choice == "required":
        return {"function_calling_config": {"mode": "ANY"}}
    if isinstance(tool_choice, dict):
        if "function_calling_config" in tool_choice:
            return tool_choice
        if tool_choice.get("type") == "function" and isinstance(tool_choice.get("function"), dict):
            fn_name = tool_choice["function"].get("name")
            if fn_name:
                return {
                    "function_calling_config": {
                        "mode": "ANY",
                        "allowed_function_names": [fn_name],
                    }
                }
    return None


def _extract_tool_call_name_and_args(tc: Any) -> tuple[str, dict[str, Any]]:
    """Extract name and dict arguments from an outbound tool_call entry."""
    if isinstance(tc, ToolCall):
        return tc.name, dict(tc.arguments)
    if isinstance(tc, dict):
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name", "") or "")
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, dict):
            return name, raw_args
        if isinstance(raw_args, str) and raw_args.strip():
            try:
                loaded = json.loads(raw_args)
                return name, loaded if isinstance(loaded, dict) else {}
            except (json.JSONDecodeError, TypeError):
                return name, {}
        return name, {}
    return "", {}


def _coerce_gemini_value(value: Any) -> Any:
    """Recursively coerce protobuf MapComposite/RepeatedComposite values to JSON-safe Python types."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Mapping) or (hasattr(value, "items") and callable(value.items)):
        try:
            return {str(k): _coerce_gemini_value(v) for k, v in value.items()}
        except Exception:
            return {}
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, Iterable):
        try:
            return [_coerce_gemini_value(item) for item in value]
        except Exception:
            return []
    return value


def _coerce_mapping(raw_args: Any) -> dict[str, Any]:
    """Coerce Gemini function_call.args (dict, protobuf MapComposite, or JSON str) to dict."""
    if isinstance(raw_args, Mapping) or (hasattr(raw_args, "items") and callable(raw_args.items)):
        coerced = _coerce_gemini_value(raw_args)
        return coerced if isinstance(coerced, dict) else {}
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            loaded = json.loads(raw_args)
            return _coerce_gemini_value(loaded) if isinstance(loaded, dict) else {}
        except (json.JSONDecodeError, TypeError):
            return {}
    return {}


_COST_TABLE: dict[str, tuple[float, float]] = {
    "gemini-1.5-pro-002": (0.00125, 0.005),
    "gemini-1.5-flash-002": (0.000075, 0.0003),
    "gemini-1.5-pro": (0.00125, 0.005),
    "gemini-1.5-flash": (0.000075, 0.0003),
}


class GeminiAdapter(BaseLLMAdapter):
    """Adapter for Google Gemini models via google-generativeai SDK."""

    provider_name = "gemini"

    def __init__(self, api_key: str | None = None) -> None:
        self._key = api_key or os.getenv("GOOGLE_API_KEY", "")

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
        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise ImportError("google-generativeai is required for Gemini support") from exc

        genai.configure(api_key=self._key)
        system_parts = [m.content for m in messages if m.role == "system"]
        system_instruction = "\n\n".join(system_parts) if system_parts else None

        gen_model = genai.GenerativeModel(
            model_name=model,
            system_instruction=system_instruction,
        )

        contents: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                continue
            if m.role == "tool":
                fr_part = {
                    "function_response": {
                        "name": m.name or m.tool_call_id or "tool",
                        "response": {"result": m.content},
                    }
                }
                if (
                    contents
                    and contents[-1]["role"] == "user"
                    and isinstance(contents[-1].get("parts"), list)
                    and contents[-1]["parts"]
                    and isinstance(contents[-1]["parts"][0], dict)
                    and "function_response" in contents[-1]["parts"][0]
                ):
                    contents[-1]["parts"].append(fr_part)
                else:
                    contents.append({"role": "user", "parts": [fr_part]})
            elif m.role == "assistant" and m.tool_calls:
                parts: list[Any] = []
                if m.content:
                    parts.append(m.content)
                for tc in m.tool_calls:
                    fn_name, fn_args = _extract_tool_call_name_and_args(tc)
                    parts.append({"function_call": {"name": fn_name, "args": fn_args}})
                contents.append({"role": "model", "parts": parts})
            else:
                role = "user" if m.role == "user" else "model"
                contents.append({"role": role, "parts": [m.content]})

        if not contents:
            contents = [{"role": "user", "parts": ["Proceed with the requested task."]}]

        generation_config = genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

        gen_kwargs: dict[str, Any] = {
            "contents": contents,
            "generation_config": generation_config,
        }
        raw_tools = kwargs.get("tools")
        raw_tool_choice = kwargs.get("tool_choice")
        if raw_tools:
            gemini_tools = _convert_tools_to_gemini(raw_tools)
            if gemini_tools:
                gen_kwargs["tools"] = gemini_tools
                tool_config = _convert_tool_choice_to_gemini(raw_tool_choice)
                if tool_config is not None:
                    gen_kwargs["tool_config"] = tool_config

        t0 = time.monotonic()
        try:
            response = await gen_model.generate_content_async(**gen_kwargs)
        except Exception as exc:
            logger.error("llm.api_error", provider="gemini", model=model, error=str(exc))
            raise

        latency_ms = (time.monotonic() - t0) * 1000
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        candidates = getattr(response, "candidates", None)
        if isinstance(candidates, (list, tuple)):
            for cand in candidates:
                cand_content = (
                    cand.get("content")
                    if isinstance(cand, dict)
                    else getattr(cand, "content", None)
                )
                parts = (
                    (
                        cand_content.get("parts")
                        if isinstance(cand_content, dict)
                        else getattr(cand_content, "parts", None)
                    )
                    if cand_content is not None
                    else None
                )
                if not isinstance(parts, (list, tuple)):
                    continue
                for part in parts:
                    is_part_dict = isinstance(part, dict)
                    p_text = part.get("text") if is_part_dict else getattr(part, "text", None)
                    if isinstance(p_text, str) and p_text:
                        text_parts.append(p_text)
                    fc = (
                        part.get("function_call")
                        if is_part_dict
                        else getattr(part, "function_call", None)
                    )
                    if fc is not None:
                        is_fc_dict = isinstance(fc, dict)
                        fc_name = fc.get("name") if is_fc_dict else getattr(fc, "name", None)
                        if isinstance(fc_name, str) and fc_name:
                            raw_fc_args = (
                                fc.get("args") if is_fc_dict else getattr(fc, "args", None)
                            )
                            fc_args = _coerce_mapping(raw_fc_args)
                            raw_fc_id = fc.get("id") if is_fc_dict else getattr(fc, "id", None)
                            tc_id = (
                                str(raw_fc_id)
                                if isinstance(raw_fc_id, str) and raw_fc_id
                                else f"gemini_call_{len(tool_calls)}"
                            )
                            tool_calls.append(
                                ToolCall(
                                    id=tc_id,
                                    name=fc_name,
                                    arguments=fc_args,
                                    raw_arguments=json.dumps(fc_args),
                                )
                            )

        if text_parts:
            content = "".join(text_parts)
        else:
            try:
                raw_text = response.text
                content = raw_text if isinstance(raw_text, str) else ""
            except (ValueError, AttributeError):
                content = ""

        usage = getattr(response, "usage_metadata", None)
        if isinstance(usage, dict):
            raw_pt = usage.get("prompt_token_count", 0)
            raw_ct = usage.get("candidates_token_count", 0)
        elif usage is not None:
            raw_pt = getattr(usage, "prompt_token_count", 0)
            raw_ct = getattr(usage, "candidates_token_count", 0)
        else:
            raw_pt = 0
            raw_ct = 0
        prompt_tokens = raw_pt if isinstance(raw_pt, int) and not isinstance(raw_pt, bool) else 0
        completion_tokens = (
            raw_ct if isinstance(raw_ct, int) and not isinstance(raw_ct, bool) else 0
        )
        cost = self._cost(model, prompt_tokens, completion_tokens)
        finish_reason = "tool_calls" if tool_calls else "stop"

        return LLMResponse(
            content=content,
            model=model,
            provider="gemini",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
            cost_usd=cost,
            raw=response,
            tool_calls=tool_calls,
        )
