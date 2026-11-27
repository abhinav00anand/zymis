"""Local model adapter."""

from __future__ import annotations

import json
import os
from typing import Any

from aiswarm.llm.adapter import LLMMessage, LLMResponse, ToolCall
from aiswarm.llm.ollama_manager import OllamaManager
from aiswarm.llm.openai import OpenAIAdapter
from aiswarm.security.audit import get_audit_ledger
from aiswarm.security.redaction import scrub
from aiswarm.utils.compat_log import get_logger

logger = get_logger(__name__)


def _scrub_dict_leaf(key: str, value: str) -> str:
    """Scrub a string value, also catching key=value secret patterns without over-redacting short IDs."""
    scrubbed = scrub(value)
    if scrubbed != value:
        return scrubbed
    if key and value and len(value.strip()) >= 16 and scrub(f"{key}={value}") != f"{key}={value}":
        return "***REDACTED***"
    return value


def _scrub_value(value: Any) -> Any:
    """Recursively scrub string leaves without mutating dict keys or JSON structure."""
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, dict):
        return {
            k: (_scrub_dict_leaf(str(k), v) if isinstance(v, str) else _scrub_value(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_scrub_value(item) for item in value]
    if isinstance(value, tuple):
        return [_scrub_value(item) for item in value]
    return value


def _scrub_json_or_text(raw: str) -> str:
    """Scrub secrets inside JSON strings at string leaves so JSON syntax remains valid."""
    if not raw:
        return raw
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return scrub(raw)
    return json.dumps(_scrub_value(parsed))


def _scrub_tool_calls(tool_calls: list[Any] | None) -> list[Any] | None:
    """Scrub secrets in tool call arguments while preserving IDs and tool names verbatim."""
    if tool_calls is None:
        return None
    scrubbed: list[Any] = []
    for tc in tool_calls:
        if isinstance(tc, ToolCall):
            scrubbed_args = _scrub_value(tc.arguments)
            scrubbed_raw = (
                _scrub_json_or_text(tc.raw_arguments)
                if isinstance(tc.raw_arguments, str) and tc.raw_arguments
                else tc.raw_arguments
            )
            scrubbed.append(
                ToolCall(
                    id=tc.id,
                    name=tc.name,
                    arguments=scrubbed_args if isinstance(scrubbed_args, dict) else {},
                    raw_arguments=scrubbed_raw if isinstance(scrubbed_raw, str) else "",
                )
            )
            continue
        if not isinstance(tc, dict):
            scrubbed.append(tc)
            continue
        tc_copy = dict(tc)
        fn = tc_copy.get("function")
        if isinstance(fn, dict):
            fn_copy = dict(fn)
            if "arguments" in fn_copy:
                args = fn_copy["arguments"]
                if isinstance(args, str):
                    fn_copy["arguments"] = _scrub_json_or_text(args)
                elif isinstance(args, (dict, list, tuple)):
                    fn_copy["arguments"] = _scrub_value(args)
            tc_copy["function"] = fn_copy
        elif "arguments" in tc_copy:
            args = tc_copy["arguments"]
            if isinstance(args, str):
                tc_copy["arguments"] = _scrub_json_or_text(args)
            elif isinstance(args, (dict, list, tuple)):
                tc_copy["arguments"] = _scrub_value(args)
        scrubbed.append(tc_copy)
    return scrubbed


class LocalModelAdapter(OpenAIAdapter):
    """
    Adapter for locally running models via Ollama or LM Studio.
    Enforces secret redaction on all input/output and records audit events.
    """

    provider_name = "local"

    def __init__(self, base_url: str | None = None, default_model: str | None = None) -> None:
        raw_url = base_url or os.getenv("LOCAL_MODEL_URL", "http://localhost:11434/v1")
        if not raw_url.endswith("/v1") and not raw_url.endswith("/v1/"):
            raw_url = f"{raw_url.rstrip('/')}/v1"

        super().__init__(
            api_key="ollama",  # Ollama does not require an API key
            base_url=raw_url,
            provider_name="local",
            cost_table={},  # Local execution is 0 cost
        )
        self.manager = OllamaManager(base_url=raw_url)
        self.default_model = default_model or os.getenv("OLLAMA_DEFAULT_MODEL", "llama3.2:3b")

    def is_available(self) -> bool:
        """Check if the local Ollama service is reachable and responsive."""
        return self.manager.is_service_running()

    async def chat(
        self,
        messages: list[LLMMessage],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> LLMResponse:
        """
        Send a chat request to local Ollama with secret scrubbing and audit logging.
        """
        target_model = model or self.default_model

        # 1. Scrub input messages for sensitive credentials (preserving tool metadata)
        sanitized_messages = [
            LLMMessage(
                role=m.role,
                content=(
                    scrub(m.content) if isinstance(m.content, str) and m.content else m.content
                ),
                tool_calls=_scrub_tool_calls(m.tool_calls),
                tool_call_id=m.tool_call_id,
                name=m.name,
            )
            for m in messages
        ]

        logger.info("local_adapter.chat_start", model=target_model, message_count=len(messages))

        try:
            response = await super().chat(
                messages=sanitized_messages,
                model=target_model,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )

            # 2. Scrub response content and tool_calls safely (MagicMock-safe)
            raw_resp_content = getattr(response, "content", "")
            response.content = (
                scrub(raw_resp_content)
                if isinstance(raw_resp_content, str) and raw_resp_content
                else ""
            )
            resp_tool_calls = getattr(response, "tool_calls", None)
            if isinstance(resp_tool_calls, list):
                for tc in resp_tool_calls:
                    tc_args = getattr(tc, "arguments", None)
                    if isinstance(tc_args, dict):
                        tc.arguments = _scrub_value(tc_args)
                    raw_args = getattr(tc, "raw_arguments", "")
                    if isinstance(raw_args, str) and raw_args:
                        tc.raw_arguments = _scrub_json_or_text(raw_args)

            # 3. Log audit event
            raw_pt = getattr(response, "prompt_tokens", 0)
            raw_ct = getattr(response, "completion_tokens", 0)
            raw_tt = getattr(response, "total_tokens", 0)
            audit = get_audit_ledger()
            await audit.record(
                event_type="OLLAMA_MODEL_EXECUTION",
                actor="local_model_adapter",
                action="chat_completion",
                outcome="SUCCESS",
                metadata={
                    "model": target_model,
                    "prompt_tokens": (
                        raw_pt if isinstance(raw_pt, int) and not isinstance(raw_pt, bool) else 0
                    ),
                    "completion_tokens": (
                        raw_ct if isinstance(raw_ct, int) and not isinstance(raw_ct, bool) else 0
                    ),
                    "total_tokens": (
                        raw_tt if isinstance(raw_tt, int) and not isinstance(raw_tt, bool) else 0
                    ),
                    "provider": self.provider_name,
                    "tool_call_count": len(resp_tool_calls)
                    if isinstance(resp_tool_calls, list)
                    else 0,
                },
            )

            return response

        except Exception as exc:
            logger.error("local_adapter.chat_failed", model=target_model, error=str(exc))
            audit = get_audit_ledger()
            await audit.record(
                event_type="OLLAMA_MODEL_EXECUTION",
                actor="local_model_adapter",
                action="chat_completion",
                outcome="FAILED",
                metadata={"model": target_model, "error": str(exc)},
            )
            raise
