"""
Viento provider adapter — connects Zymis swarms to Viento
ultra-lightweight distributed edge AI inference runtime SDK and GPU compute mesh.

Upstream: https://github.com/abhinav00anand/viento
Enables Zymis agents (Coder, Planner, Critics, Boss) to route prompt workloads
directly to distributed edge LLMs via Viento P2P compute routing and low-latency
streaming token transport.
"""

from __future__ import annotations

import asyncio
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

# Optional native Viento SDK import
AsyncVientoClient = None
try:
    from viento.client.client import AsyncVientoClient
except ImportError:
    pass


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


def _serialize_messages(messages: list[LLMMessage]) -> list[dict[str, Any]]:
    """Serialize LLMMessage objects to OpenAI/Viento chat completion message dicts."""
    api_messages: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "assistant" and m.tool_calls:
            entry: dict[str, Any] = {
                "role": m.role,
                "content": m.content if m.content else None,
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


def _parse_tool_calls(message_obj: Any) -> list[ToolCall]:
    """Safely parse choice.message.tool_calls (attr objects or dicts) into ToolCall list."""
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
                            "viento.invalid_tool_call_arguments",
                            name=fn_name,
                            reason="non_dict_json",
                        )
                        parsed_args = {}
                except (json.JSONDecodeError, TypeError) as exc:
                    logger.warning(
                        "viento.invalid_tool_call_arguments",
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


def _sanitize_chat_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Strip None-valued tools/tool_choice and empty tools list before SDK dispatch."""
    call_kwargs = dict(kwargs)
    if call_kwargs.get("tools") is None or call_kwargs.get("tools") == []:
        call_kwargs.pop("tools", None)
        call_kwargs.pop("tool_choice", None)
    elif call_kwargs.get("tool_choice") is None:
        call_kwargs.pop("tool_choice", None)
    return call_kwargs


# Default cost table for Viento remote GPU edge inference (effectively zero or low cost)
_VIENTO_COST_TABLE: dict[str, tuple[float, float]] = {
    "viento/llama-3.1-70b": (0.0, 0.0),
    "viento/qwen2.5-coder-32b": (0.0, 0.0),
    "viento/codestral": (0.0, 0.0),
    "llama3.1:8b": (0.0, 0.0),
    "llama3:latest": (0.0, 0.0),
}


class VientoAdapter(BaseLLMAdapter):
    """
    Adapter for Viento Distributed Edge Inference Mesh (https://github.com/abhinav00anand/viento).

    Routes Zymis agent requests to decentralized edge nodes using P2P compute routing
    and low-latency streaming token transport.
    """

    provider_name = "viento"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        cost_table: dict[str, tuple[float, float]] | None = None,
        provider_name: str = "viento",
        node_id: str | None = None,
    ) -> None:
        self.provider_name = provider_name
        self._node_id = node_id or os.getenv("VIENTO_NODE_ID") or "edge-node-0"
        self._key = api_key or os.getenv("VIENTO_API_KEY") or "vnt_tmp_default_key"
        self._base_url = (
            base_url
            or os.getenv("VIENTO_API_URL")
            or os.getenv("VIENTO_BASE_URL")
            or "http://localhost:8000/v1"
        )
        if not self._base_url.endswith("/v1"):
            self._base_url = self._base_url.rstrip("/") + "/v1"

        self._timeout = timeout
        self._cost_table = cost_table or _VIENTO_COST_TABLE
        self._client: AsyncOpenAI | None = None
        self._viento_client: Any = None

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            _ensure_openai()
            if AsyncOpenAI is None:
                raise RuntimeError(
                    "openai package is required for Viento adapter. Run `pip install openai`."
                )
            headers = {
                "X-Viento-Node-Id": self._node_id,
                "X-Viento-Mesh-Routing": "p2p",
                "X-Viento-Transport": "stream",
            }
            self._client = AsyncOpenAI(
                api_key=self._key or "vnt_tmp_default_key",
                base_url=self._base_url,
                timeout=self._timeout,
                default_headers=headers,
            )
        return self._client

    def _get_viento_client(self) -> Any:
        """Native Viento SDK AsyncVientoClient when available."""
        if self._viento_client is None and AsyncVientoClient is not None:
            try:
                base = self._base_url
                if base.endswith("/v1"):
                    base = base[:-3]
                self._viento_client = AsyncVientoClient(
                    base_url=base,
                    api_key=self._key,
                    timeout=self._timeout,
                )
            except Exception:
                pass
        return self._viento_client

    def is_available(self) -> bool:
        """Return True if Viento API URL or valid key is configured."""
        placeholder_keys = {
            "vnt_tmp_default_key",
            "vnt_tmp_placeholder",
            "dummy",
            "",
            None,
        }
        # Explicit non-placeholder key passed to instance
        if self._key and self._key not in placeholder_keys:
            return True

        # Environment configuration
        has_env_key = (
            os.getenv("VIENTO_API_KEY") and os.getenv("VIENTO_API_KEY") not in placeholder_keys
        ) or (
            os.getenv("VIENTO_BOOTSTRAP_KEY")
            and os.getenv("VIENTO_BOOTSTRAP_KEY") not in placeholder_keys
        )
        has_env_url = bool(os.getenv("VIENTO_API_URL") or os.getenv("VIENTO_BASE_URL"))
        return bool(has_env_key or has_env_url)

    def _cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        inp_rate, out_rate = self._cost_table.get(model, (0.0, 0.0))
        return (prompt_tokens * inp_rate / 1000.0) + (completion_tokens * out_rate / 1000.0)

    async def chat(
        self,
        messages: list[LLMMessage],
        model: str = "viento/llama-3.1-70b",
        temperature: float = 0.2,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> LLMResponse:
        """Dispatch chat completion to remote Viento edge GPU node."""
        t0 = time.monotonic()
        api_messages = _serialize_messages(messages)
        call_kwargs = _sanitize_chat_kwargs(kwargs)
        call_kwargs.pop("stream", None)

        # 1. Try native AsyncVientoClient if available
        vclient = self._get_viento_client()
        if vclient is not None:
            try:
                vclient_kwargs = dict(call_kwargs)
                res = await vclient.chat_completion(
                    model=model,
                    messages=api_messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=False,
                    **vclient_kwargs,
                )
                latency_ms = (time.monotonic() - t0) * 1000
                choices = (
                    res.get("choices") if isinstance(res, dict) else getattr(res, "choices", [])
                )
                choice = choices[0]
                is_choice_dict = isinstance(choice, dict)
                msg = choice.get("message") if is_choice_dict else getattr(choice, "message", None)
                is_msg_dict = isinstance(msg, dict)
                raw_sdk_content = (
                    (msg.get("content") if is_msg_dict else getattr(msg, "content", None))
                    if msg is not None
                    else None
                )
                content = raw_sdk_content if isinstance(raw_sdk_content, str) else ""
                raw_finish_reason = (
                    choice.get("finish_reason")
                    if is_choice_dict
                    else getattr(choice, "finish_reason", None)
                )
                tool_calls = _parse_tool_calls(msg)
                finish_reason = raw_finish_reason or ("tool_calls" if tool_calls else "stop")

                if finish_reason == "tool_calls" and not tool_calls:
                    logger.warning("viento.sdk_missing_tool_calls_fallback", model=model)
                else:
                    usage = (
                        res.get("usage") if isinstance(res, dict) else getattr(res, "usage", None)
                    ) or {}
                    if isinstance(usage, dict):
                        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
                        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
                        total_tokens = int(
                            usage.get("total_tokens", prompt_tokens + completion_tokens) or 0
                        )
                    else:
                        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                        total_tokens = int(
                            getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or 0
                        )
                    cost = self._cost(model, prompt_tokens, completion_tokens)

                    logger.info(
                        "viento.sdk_completion_success",
                        provider=self.provider_name,
                        model=model,
                        latency_ms=round(latency_ms, 2),
                        tokens=total_tokens,
                    )

                    return LLMResponse(
                        content=content,
                        model=model,
                        provider=self.provider_name,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        finish_reason=finish_reason,
                        latency_ms=latency_ms,
                        cost_usd=cost,
                        raw=res,
                        tool_calls=tool_calls,
                    )
            except TypeError as exc:
                logger.warning("viento.sdk_kwargs_fallback_to_openai", error=str(exc))
            except Exception as exc:
                logger.warning("viento.sdk_fallback_to_openai", error=str(exc))

        # 2. Standard OpenAI-compatible edge mesh transport
        client = self._get_client()
        response = None
        max_attempts = 3

        for attempt in range(max_attempts):
            try:
                response = await client.chat.completions.create(
                    model=model,
                    messages=api_messages,  # type: ignore[arg-type]
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **call_kwargs,
                )
                break
            except RateLimitError:
                if attempt == max_attempts - 1:
                    logger.warning("viento.rate_limit", provider=self.provider_name, model=model)
                    raise
                await asyncio.sleep(2.0 * (attempt + 1))
            except APITimeoutError:
                if attempt == max_attempts - 1:
                    logger.error("viento.timeout", provider=self.provider_name, model=model)
                    raise
                await asyncio.sleep(2.0 * (attempt + 1))
            except APIError as exc:
                if "at capacity" in str(exc).lower() and attempt < max_attempts - 1:
                    logger.warning(
                        "viento.node_capacity_retry",
                        attempt=attempt + 1,
                        wait_s=2.0 * (attempt + 1),
                    )
                    await asyncio.sleep(2.0 * (attempt + 1))
                    continue
                logger.error(
                    "viento.api_error", provider=self.provider_name, model=model, error=str(exc)
                )
                raise

        if response is None:
            raise RuntimeError(
                f"{self.provider_name} completions returned no response for model {model}"
            )

        latency_ms = (time.monotonic() - t0) * 1000
        choice = response.choices[0]
        usage = getattr(response, "usage", None)

        if isinstance(usage, dict):
            raw_pt = usage.get("prompt_tokens", 0)
            raw_ct = usage.get("completion_tokens", 0)
            prompt_tokens = (
                raw_pt if isinstance(raw_pt, int) and not isinstance(raw_pt, bool) else 0
            )
            completion_tokens = (
                raw_ct if isinstance(raw_ct, int) and not isinstance(raw_ct, bool) else 0
            )
            raw_tt = usage.get("total_tokens", prompt_tokens + completion_tokens)
            total_tokens = (
                raw_tt
                if isinstance(raw_tt, int) and not isinstance(raw_tt, bool)
                else prompt_tokens + completion_tokens
            )
        elif usage is not None:
            raw_pt = getattr(usage, "prompt_tokens", 0)
            raw_ct = getattr(usage, "completion_tokens", 0)
            prompt_tokens = (
                raw_pt if isinstance(raw_pt, int) and not isinstance(raw_pt, bool) else 0
            )
            completion_tokens = (
                raw_ct if isinstance(raw_ct, int) and not isinstance(raw_ct, bool) else 0
            )
            raw_tt = getattr(usage, "total_tokens", prompt_tokens + completion_tokens)
            total_tokens = (
                raw_tt
                if isinstance(raw_tt, int) and not isinstance(raw_tt, bool)
                else prompt_tokens + completion_tokens
            )
        else:
            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0

        is_choice_dict = isinstance(choice, dict)
        msg = choice.get("message") if is_choice_dict else getattr(choice, "message", None)
        is_msg_dict = isinstance(msg, dict)
        raw_content = (
            (msg.get("content") if is_msg_dict else getattr(msg, "content", None))
            if msg is not None
            else None
        )
        content = raw_content if isinstance(raw_content, str) else ""
        tool_calls = _parse_tool_calls(msg)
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
        cost = self._cost(model, prompt_tokens, completion_tokens)

        logger.info(
            "viento.completion_success",
            provider=self.provider_name,
            model=model,
            latency_ms=round(latency_ms, 2),
            tokens=total_tokens,
        )

        return LLMResponse(
            content=content,
            model=model,
            provider=self.provider_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
            cost_usd=cost,
            raw=response,
            tool_calls=tool_calls,
        )


# Backward-compatible alias for any code still importing ZephyrAdapter
ZephyrAdapter = VientoAdapter
