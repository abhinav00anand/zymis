"""Unit tests for LLM tool-calling DTOs, adapters, router, and BaseAgent.call_llm."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from aiswarm.agents.base.agent import BaseAgent
from aiswarm.llm.adapter import LLMMessage, LLMResponse, ToolCall
from aiswarm.llm.anthropic import AnthropicAdapter
from aiswarm.llm.bedrock import BedrockAdapter
from aiswarm.llm.deepseek import DeepSeekAdapter
from aiswarm.llm.gemini import GeminiAdapter
from aiswarm.llm.local_models import LocalModelAdapter
from aiswarm.llm.openai import OpenAIAdapter
from aiswarm.llm.provider_router import ProviderRouter
from aiswarm.schemas.task import Task

SAMPLE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the workspace",
            "parameters": {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "README.md"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    }
]


class TestToolCallingDTOs:
    def test_tool_call_defaults(self) -> None:
        tc = ToolCall(id="call_1", name="read_file")
        assert tc.arguments == {}
        assert tc.raw_arguments == ""

    def test_llm_message_backward_compat_and_defaults(self) -> None:
        positional = LLMMessage("user", "hello")
        assert positional.role == "user"
        assert positional.content == "hello"
        assert positional.tool_calls is None
        assert positional.tool_call_id is None
        assert positional.name is None

        assistant_msg = LLMMessage(
            role="assistant",
            tool_calls=[
                {"id": "1", "type": "function", "function": {"name": "a", "arguments": "{}"}}
            ],
        )
        assert assistant_msg.content == ""
        assert assistant_msg.tool_calls is not None

    def test_llm_response_tool_calls_default_is_isolated(self) -> None:
        r1 = LLMResponse(
            content="hi",
            model="m",
            provider="p",
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            finish_reason="stop",
            latency_ms=1.0,
        )
        r2 = LLMResponse(
            content="hi",
            model="m",
            provider="p",
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            finish_reason="stop",
            latency_ms=1.0,
        )
        assert r1.tool_calls == []
        r1.tool_calls.append(ToolCall(id="x", name="y"))
        assert r2.tool_calls == []


class TestOpenAIAndDeepSeekToolCalling:
    @pytest.mark.asyncio
    async def test_openai_serializes_tools_and_parses_attr_and_malformed_tool_calls(self) -> None:
        adapter = OpenAIAdapter(api_key="sk-test")

        mock_tc_valid = SimpleNamespace(
            id="call_1",
            type="function",
            function=SimpleNamespace(name="read_file", arguments='{"path": "main.py"}'),
        )
        mock_tc_bad = SimpleNamespace(
            id="call_2",
            type="function",
            function=SimpleNamespace(name="edit_file", arguments="{not-json"),
        )
        mock_choice = SimpleNamespace(
            message=SimpleNamespace(content=None, tool_calls=[mock_tc_valid, mock_tc_bad]),
            finish_reason="tool_calls",
        )
        mock_usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        mock_response = SimpleNamespace(choices=[mock_choice], usage=mock_usage)
        mock_create = AsyncMock(return_value=mock_response)

        messages = [
            LLMMessage(role="system", content="Be concise"),
            LLMMessage(role="user", content="Read main.py"),
            LLMMessage(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "file_search", "arguments": {"pattern": "*.py"}},
                    }
                ],
            ),
            LLMMessage(role="tool", content="main.py", tool_call_id="call_0", name="file_search"),
        ]

        with patch.object(adapter, "_get_client") as mock_get_client:
            client_inst = MagicMock()
            client_inst.chat.completions.create = mock_create
            mock_get_client.return_value = client_inst

            res = await adapter.chat(
                messages=messages,
                model="gpt-4o",
                tools=SAMPLE_TOOLS,
                tool_choice="auto",
            )

        assert res.content == ""
        assert res.finish_reason == "tool_calls"
        assert len(res.tool_calls) == 2
        assert res.tool_calls[0] == ToolCall(
            id="call_1",
            name="read_file",
            arguments={"path": "main.py"},
            raw_arguments='{"path": "main.py"}',
        )
        assert res.tool_calls[1].id == "call_2"
        assert res.tool_calls[1].arguments == {}
        assert res.tool_calls[1].raw_arguments == "{not-json"

        sent = mock_create.call_args.kwargs
        assert sent["tools"] == SAMPLE_TOOLS
        assert sent["tool_choice"] == "auto"
        assert sent["messages"][2]["content"] is None
        assert (
            sent["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"pattern": "*.py"}'
        )
        assert sent["messages"][3] == {
            "role": "tool",
            "content": "main.py",
            "tool_call_id": "call_0",
            "name": "file_search",
        }

    @pytest.mark.asyncio
    async def test_openai_strips_none_and_empty_tools(self) -> None:
        adapter = OpenAIAdapter(api_key="sk-test")
        mock_choice = MagicMock()
        mock_choice.message.content = "ok"
        mock_choice.finish_reason = "stop"
        mock_response = MagicMock(choices=[mock_choice], usage=None)
        mock_create = AsyncMock(return_value=mock_response)

        with patch.object(adapter, "_get_client") as mock_get_client:
            client_inst = MagicMock()
            client_inst.chat.completions.create = mock_create
            mock_get_client.return_value = client_inst

            res = await adapter.chat(
                messages=[LLMMessage(role="user", content="hi")],
                model="gpt-4o",
                tools=[],
                tool_choice="auto",
            )

        assert res.content == "ok"
        assert res.tool_calls == []
        sent = mock_create.call_args.kwargs
        assert "tools" not in sent
        assert "tool_choice" not in sent

    @pytest.mark.asyncio
    async def test_deepseek_inherits_tool_calling(self) -> None:
        adapter = DeepSeekAdapter(api_key="ds-test")
        mock_choice = SimpleNamespace(
            message={
                "content": "",
                "tool_calls": [
                    {
                        "id": "ds_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "x.py"}'},
                    }
                ],
            },
            finish_reason="tool_calls",
        )
        mock_response = SimpleNamespace(
            choices=[mock_choice], usage=SimpleNamespace(prompt_tokens=3, completion_tokens=4)
        )
        mock_create = AsyncMock(return_value=mock_response)

        with patch.object(adapter, "_get_client") as mock_get_client:
            client_inst = MagicMock()
            client_inst.chat.completions.create = mock_create
            mock_get_client.return_value = client_inst

            res = await adapter.chat(
                messages=[LLMMessage(role="user", content="inspect x.py")],
                model="deepseek-chat",
                tools=SAMPLE_TOOLS,
            )

        assert res.provider == "deepseek"
        assert len(res.tool_calls) == 1
        assert res.tool_calls[0].name == "read_file"
        assert res.tool_calls[0].arguments == {"path": "x.py"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("adapter_factory", "model_name"),
        [
            (lambda: OpenAIAdapter(api_key="sk-test"), "gpt-4o"),
            (lambda: DeepSeekAdapter(api_key="ds-test"), "deepseek-chat"),
        ],
    )
    async def test_openai_and_deepseek_omit_empty_tool_calls_list(
        self, adapter_factory: Any, model_name: str
    ) -> None:
        adapter = adapter_factory()
        mock_choice = SimpleNamespace(
            message=SimpleNamespace(content="done", tool_calls=None),
            finish_reason="stop",
        )
        mock_response = SimpleNamespace(
            choices=[mock_choice],
            usage=SimpleNamespace(prompt_tokens=2, completion_tokens=3),
        )
        mock_create = AsyncMock(return_value=mock_response)

        with patch.object(adapter, "_get_client") as mock_get_client:
            client_inst = MagicMock()
            client_inst.chat.completions.create = mock_create
            mock_get_client.return_value = client_inst

            res = await adapter.chat(
                messages=[
                    LLMMessage(role="user", content="hi"),
                    LLMMessage(role="assistant", content="done", tool_calls=[]),
                ],
                model=model_name,
            )

        assert res.content == "done"
        sent_messages = mock_create.call_args.kwargs["messages"]
        assert "tool_calls" not in sent_messages[1]
        assert sent_messages[1] == {"role": "assistant", "content": "done"}


class TestLocalModelToolCallingScrubbing:
    @pytest.mark.asyncio
    async def test_local_adapter_preserves_and_json_scrubs_tool_calls(self) -> None:
        adapter = LocalModelAdapter()
        captured: dict[str, Any] = {}

        async def fake_super_chat(
            self: Any,
            messages: list[LLMMessage],
            model: str,
            temperature: float = 0.2,
            max_tokens: int = 4096,
            **kwargs: Any,
        ) -> LLMResponse:
            captured["messages"] = messages
            captured["kwargs"] = kwargs
            return LLMResponse(
                content="Done sk-ant-123456789012345678901234567890",
                model=model,
                provider="local",
                prompt_tokens=5,
                completion_tokens=5,
                total_tokens=10,
                finish_reason="tool_calls",
                latency_ms=1.0,
                tool_calls=[
                    ToolCall(
                        id="call_resp_1",
                        name="write_file",
                        arguments={
                            "path": "cfg.py",
                            "content": "token = 'ghp_123456789012345678901234567890123456'",
                        },
                        raw_arguments=json.dumps(
                            {
                                "path": "cfg.py",
                                "content": "token = 'ghp_123456789012345678901234567890123456'",
                            }
                        ),
                    )
                ],
            )

        in_messages = [
            LLMMessage(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": "call_in_1",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": json.dumps(
                                {
                                    "api_key": "12345678901234567890",
                                    "nested": [{"secret": "sk-12345678901234567890123456789012"}],
                                }
                            ),
                        },
                    }
                ],
            ),
            LLMMessage(
                role="tool",
                content="result sk-12345678901234567890123456789012",
                tool_call_id="call_in_1",
                name="edit_file",
            ),
        ]

        with patch("aiswarm.llm.openai.OpenAIAdapter.chat", new=fake_super_chat):
            res = await adapter.chat(messages=in_messages, model="llama3.2:3b", tools=SAMPLE_TOOLS)

        # Input tool metadata preserved and JSON arguments remain valid JSON
        sent_assistant, sent_tool = captured["messages"]
        assert sent_assistant.tool_calls is not None
        assert sent_assistant.tool_calls[0]["id"] == "call_in_1"
        assert sent_assistant.tool_calls[0]["function"]["name"] == "edit_file"
        parsed_in_args = json.loads(sent_assistant.tool_calls[0]["function"]["arguments"])
        assert "12345678901234567890" not in parsed_in_args["api_key"]
        assert "sk-1234567890" not in parsed_in_args["nested"][0]["secret"]
        assert sent_tool.tool_call_id == "call_in_1"
        assert sent_tool.name == "edit_file"
        assert "sk-1234567890" not in sent_tool.content
        assert captured["kwargs"]["tools"] == SAMPLE_TOOLS

        # Output tool_calls scrubbed without breaking JSON or mutating id/name
        assert "sk-ant-" not in res.content
        assert len(res.tool_calls) == 1
        assert res.tool_calls[0].id == "call_resp_1"
        assert res.tool_calls[0].name == "write_file"
        assert res.tool_calls[0].arguments["path"] == "cfg.py"
        assert "ghp_" not in res.tool_calls[0].arguments["content"]
        parsed_raw = json.loads(res.tool_calls[0].raw_arguments)
        assert "ghp_" not in parsed_raw["content"]

    @pytest.mark.asyncio
    async def test_local_adapter_handles_magicmock_response_without_list_tool_calls(self) -> None:
        adapter = LocalModelAdapter()
        mock_response = MagicMock()
        mock_response.content = "clean output"
        mock_response.prompt_tokens = 2
        mock_response.completion_tokens = 3
        mock_response.total_tokens = 5

        with patch("aiswarm.llm.openai.OpenAIAdapter.chat", return_value=mock_response):
            res = await adapter.chat(
                messages=[LLMMessage(role="user", content="hello")],
                model="llama3.2:3b",
            )
        assert res.content == "clean output"

    @pytest.mark.asyncio
    async def test_local_adapter_scrubs_outbound_toolcall_objects_without_mutation(self) -> None:
        adapter = LocalModelAdapter()
        captured: dict[str, Any] = {}

        async def fake_super_chat(
            self: Any,
            messages: list[LLMMessage],
            model: str,
            temperature: float = 0.2,
            max_tokens: int = 4096,
            **kwargs: Any,
        ) -> LLMResponse:
            captured["messages"] = messages
            return LLMResponse(
                content="ok",
                model=model,
                provider="local",
                prompt_tokens=1,
                completion_tokens=1,
                total_tokens=2,
                finish_reason="stop",
                latency_ms=1.0,
            )

        caller_tc = ToolCall(
            id="call_obj_1",
            name="write_file",
            arguments={
                "api_key": "secret123456789012345",
                "primary_key": "id",
                "sort_key": "name",
                "sk": "sk-12345678901234567890123456789012",
            },
            raw_arguments=json.dumps(
                {
                    "api_key": "secret123456789012345",
                    "primary_key": "id",
                    "sort_key": "name",
                }
            ),
        )
        msg = LLMMessage(role="assistant", content="", tool_calls=[caller_tc])  # type: ignore[list-item]

        with patch("aiswarm.llm.openai.OpenAIAdapter.chat", new=fake_super_chat):
            await adapter.chat(messages=[msg], model="llama3.2:3b")

        sent_tc = captured["messages"][0].tool_calls[0]
        assert isinstance(sent_tc, ToolCall)
        assert sent_tc is not caller_tc
        assert sent_tc.id == "call_obj_1"
        assert sent_tc.name == "write_file"
        assert sent_tc.arguments["api_key"] == "***REDACTED***"
        assert sent_tc.arguments["primary_key"] == "id"
        assert sent_tc.arguments["sort_key"] == "name"
        assert "sk-1234567890" not in sent_tc.arguments["sk"]
        parsed_raw = json.loads(sent_tc.raw_arguments)
        assert parsed_raw["api_key"] == "***REDACTED***"
        assert parsed_raw["primary_key"] == "id"
        # Caller's original ToolCall was never mutated
        assert caller_tc.arguments["api_key"] == "secret123456789012345"

    @pytest.mark.asyncio
    async def test_local_adapter_handles_bare_magicmock_response_without_typeerror(self) -> None:
        adapter = LocalModelAdapter()
        bare_mock = MagicMock()

        with patch("aiswarm.llm.openai.OpenAIAdapter.chat", return_value=bare_mock):
            res = await adapter.chat(
                messages=[LLMMessage(role="user", content="hello")],
                model="llama3.2:3b",
            )
        assert res.content == ""


class TestAnthropicToolCalling:
    @pytest.mark.asyncio
    async def test_anthropic_translates_tools_messages_and_parses_mixed_blocks(self) -> None:
        adapter = AnthropicAdapter(api_key="ant-test")

        thinking_block = SimpleNamespace(type="thinking", thinking="let me inspect")
        text_block = SimpleNamespace(type="text", text="Checking file.")
        tool_use_block = SimpleNamespace(
            type="tool_use",
            id="toolu_1",
            name="read_file",
            input={"path": "app.py"},
        )
        mock_response = SimpleNamespace(
            content=[thinking_block, text_block, tool_use_block],
            usage=SimpleNamespace(input_tokens=20, output_tokens=10),
            stop_reason="tool_use",
        )
        mock_create = AsyncMock(return_value=mock_response)

        messages = [
            LLMMessage(role="system", content="System rules"),
            LLMMessage(role="user", content="Read app.py"),
            LLMMessage(
                role="assistant",
                content="Calling tools",
                tool_calls=[
                    {
                        "id": "toolu_0",
                        "type": "function",
                        "function": {"name": "file_search", "arguments": '{"pattern": "*.py"}'},
                    }
                ],
            ),
            LLMMessage(role="tool", content="app.py", tool_call_id="toolu_0", name="file_search"),
            LLMMessage(role="tool", content="lib.py", tool_call_id="toolu_0b", name="file_search"),
        ]

        with patch.object(adapter, "_get_client") as mock_get_client:
            client_inst = MagicMock()
            client_inst.messages.create = mock_create
            mock_get_client.return_value = client_inst

            res = await adapter.chat(
                messages=messages,
                model="claude-3-5-sonnet-20241022",
                tools=SAMPLE_TOOLS,
                tool_choice={"type": "function", "function": {"name": "read_file"}},
                do_sample=False,
            )

        assert res.content == "Checking file."
        assert res.finish_reason == "tool_calls"
        assert len(res.tool_calls) == 1
        assert res.tool_calls[0].id == "toolu_1"
        assert res.tool_calls[0].name == "read_file"
        assert res.tool_calls[0].arguments == {"path": "app.py"}

        sent = mock_create.call_args.kwargs
        assert "do_sample" not in sent
        assert sent["system"] == "System rules"
        assert sent["tools"][0]["name"] == "read_file"
        assert "input_schema" in sent["tools"][0]
        assert sent["tool_choice"] == {"type": "tool", "name": "read_file"}

        # Consecutive tool messages merged into one alternating user turn
        api_msgs = sent["messages"]
        assert api_msgs[0] == {"role": "user", "content": "Read app.py"}
        assert api_msgs[1]["role"] == "assistant"
        assert api_msgs[1]["content"][1]["type"] == "tool_use"
        assert api_msgs[2]["role"] == "user"
        assert len(api_msgs[2]["content"]) == 2
        assert api_msgs[2]["content"][0]["type"] == "tool_result"
        assert api_msgs[2]["content"][1]["tool_use_id"] == "toolu_0b"

    @pytest.mark.asyncio
    async def test_anthropic_handles_empty_content_none_usage_and_mock_blocks(self) -> None:
        adapter = AnthropicAdapter(api_key="ant-test")
        mock_response = MagicMock()
        mock_response.content = []
        mock_response.usage = None
        mock_response.stop_reason = None
        mock_create = AsyncMock(return_value=mock_response)

        with patch.object(adapter, "_get_client") as mock_get_client:
            client_inst = MagicMock()
            client_inst.messages.create = mock_create
            mock_get_client.return_value = client_inst

            res = await adapter.chat(
                messages=[LLMMessage(role="user", content="hello")],
                model="claude-3-5-sonnet-20241022",
                tools=None,
                tool_choice=None,
            )

        assert res.content == ""
        assert res.tool_calls == []
        assert res.prompt_tokens == 0
        assert res.finish_reason == "stop"
        sent = mock_create.call_args.kwargs
        assert "system" not in sent
        assert "tools" not in sent
        assert "tool_choice" not in sent


class TestGeminiToolCalling:
    @pytest.mark.asyncio
    async def test_gemini_tools_schema_sanitization_and_function_call_valueerror(self) -> None:
        adapter = GeminiAdapter(api_key="gem-test")

        class FakeResponse:
            @property
            def text(self) -> str:
                raise ValueError("Cannot access .text when response contains function_call")

            candidates = [
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(
                                text=None,
                                function_call=SimpleNamespace(
                                    name="read_file",
                                    args={"path": "aiswarm/llm/adapter.py"},
                                ),
                            )
                        ]
                    )
                )
            ]
            usage_metadata = SimpleNamespace(prompt_token_count=12, candidates_token_count=6)

        mock_genai = MagicMock()
        mock_model = MagicMock()
        mock_model.generate_content_async = AsyncMock(return_value=FakeResponse())
        mock_genai.GenerativeModel.return_value = mock_model

        messages = [
            LLMMessage(role="user", content="Read adapter.py"),
            LLMMessage(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "file_search", "arguments": '{"pattern": "adapter*"}'},
                    }
                ],
            ),
            LLMMessage(
                role="tool", content="aiswarm/llm/adapter.py", tool_call_id="c1", name="file_search"
            ),
        ]

        with patch.dict("sys.modules", {"google.generativeai": mock_genai}):
            res = await adapter.chat(
                messages=messages,
                model="gemini-1.5-pro",
                tools=SAMPLE_TOOLS,
                tool_choice="required",
                do_sample=False,
            )

        assert res.content == ""
        assert res.finish_reason == "tool_calls"
        assert len(res.tool_calls) == 1
        assert res.tool_calls[0].name == "read_file"
        assert res.tool_calls[0].arguments == {"path": "aiswarm/llm/adapter.py"}

        call_kw = mock_model.generate_content_async.call_args.kwargs
        assert "do_sample" not in call_kw
        decl = call_kw["tools"][0]["function_declarations"][0]
        assert "$schema" not in decl["parameters"]
        assert "additionalProperties" not in decl["parameters"]
        assert "default" not in decl["parameters"]["properties"]["path"]
        assert call_kw["tool_config"] == {"function_calling_config": {"mode": "ANY"}}
        assert call_kw["contents"][1] == {
            "role": "model",
            "parts": [{"function_call": {"name": "file_search", "args": {"pattern": "adapter*"}}}],
        }
        assert call_kw["contents"][2] == {
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "name": "file_search",
                        "response": {"result": "aiswarm/llm/adapter.py"},
                    }
                }
            ],
        }

    @pytest.mark.asyncio
    async def test_gemini_nested_mapping_coercion_missing_usage_magicmock_and_tool_merging(
        self,
    ) -> None:
        adapter = GeminiAdapter(api_key="gem-test")

        class FakeRepeatedComposite:
            def __init__(self, items: list[Any]) -> None:
                self._items = items

            def __iter__(self) -> Any:
                return iter(self._items)

        class FakeMapComposite:
            def __init__(self, data: dict[str, Any]) -> None:
                self._data = data

            def items(self) -> Any:
                return self._data.items()

        nested_args = FakeMapComposite(
            {
                "path": "a.py",
                "options": FakeMapComposite({"recursive": True}),
                "tags": FakeRepeatedComposite(["unit", FakeMapComposite({"env": "ci"})]),
            }
        )
        # Response with missing usage_metadata attribute
        resp_no_usage = SimpleNamespace(
            text="unused",
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(
                                text=None,
                                function_call=SimpleNamespace(name="grep_search", args=nested_args),
                            )
                        ]
                    )
                )
            ],
        )

        mock_genai = MagicMock()
        mock_model = MagicMock()
        mock_model.generate_content_async = AsyncMock(return_value=resp_no_usage)
        mock_genai.GenerativeModel.return_value = mock_model

        tools_with_default_prop = [
            {
                "type": "function",
                "function": {
                    "name": "cfg_tool",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "default": {"type": "string", "default": "fallback"},
                        },
                    },
                },
            }
        ]
        messages = [
            LLMMessage(role="user", content="Run two tools"),
            LLMMessage(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "b.py"}'},
                    },
                ],
            ),
            LLMMessage(role="tool", content="A", tool_call_id="c1", name="read_file"),
            LLMMessage(role="tool", content="B", tool_call_id="c2", name="read_file"),
        ]

        with patch.dict("sys.modules", {"google.generativeai": mock_genai}):
            res = await adapter.chat(
                messages=messages,
                model="gemini-1.5-pro",
                tools=tools_with_default_prop,
            )

        assert res.prompt_tokens == 0
        assert res.completion_tokens == 0
        assert res.total_tokens == 0
        assert res.tool_calls[0].arguments == {
            "path": "a.py",
            "options": {"recursive": True},
            "tags": ["unit", {"env": "ci"}],
        }
        assert json.loads(res.tool_calls[0].raw_arguments) == res.tool_calls[0].arguments

        call_kw = mock_model.generate_content_async.call_args.kwargs
        # Property literally named "default" preserved; inner "default" keyword stripped
        props = call_kw["tools"][0]["function_declarations"][0]["parameters"]["properties"]
        assert "default" in props
        assert props["default"] == {"type": "string"}
        # Consecutive role="tool" messages merged into one "user" turn
        assert len(call_kw["contents"]) == 3
        assert call_kw["contents"][2]["role"] == "user"
        assert len(call_kw["contents"][2]["parts"]) == 2

        # Bare MagicMock response yields int tokens and no MagicMock leakage
        mock_model.generate_content_async = AsyncMock(return_value=MagicMock())
        with patch.dict("sys.modules", {"google.generativeai": mock_genai}):
            mock_res = await adapter.chat(
                messages=[LLMMessage(role="user", content="hi")],
                model="gemini-1.5-pro",
            )
        assert type(mock_res.prompt_tokens) is int
        assert type(mock_res.completion_tokens) is int
        assert type(mock_res.total_tokens) is int
        assert mock_res.total_tokens == 0


class TestBedrockToolCalling:
    @pytest.mark.asyncio
    async def test_bedrock_tool_use_and_empty_content(self) -> None:
        adapter = BedrockAdapter(access_key="ak", secret_key="sk")

        payload_bytes = json.dumps(
            {
                "content": [
                    {"type": "text", "text": "Inspecting now."},
                    {
                        "type": "tool_use",
                        "id": "b1",
                        "name": "read_file",
                        "input": {"path": "a.py"},
                    },
                ],
                "usage": {"input_tokens": 11, "output_tokens": 7},
                "stop_reason": "tool_use",
            }
        ).encode("utf-8")

        mock_body = MagicMock()
        mock_body.read.return_value = payload_bytes
        mock_client = MagicMock()
        mock_client.invoke_model.return_value = {"body": mock_body}

        messages = [
            LLMMessage(role="system", content="Sys"),
            LLMMessage(role="user", content="Read a.py"),
            LLMMessage(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": "b0",
                        "type": "function",
                        "function": {"name": "file_search", "arguments": '{"pattern": "a.py"}'},
                    }
                ],
            ),
            LLMMessage(role="tool", content="a.py", tool_call_id="b0", name="file_search"),
        ]

        with patch.object(adapter, "_get_client", return_value=mock_client):
            res = await adapter.chat(
                messages=messages,
                model="anthropic.claude-3-5-sonnet-20241022-v2:0",
                tools=SAMPLE_TOOLS,
                tool_choice="auto",
                do_sample=False,
            )

        assert res.content == "Inspecting now."
        assert res.finish_reason == "tool_calls"
        assert len(res.tool_calls) == 1
        assert res.tool_calls[0].id == "b1"
        assert res.tool_calls[0].arguments == {"path": "a.py"}

        sent_body = json.loads(mock_client.invoke_model.call_args.kwargs["body"])
        assert "do_sample" not in sent_body
        assert sent_body["tools"][0]["name"] == "read_file"
        assert sent_body["tool_choice"] == {"type": "auto"}
        assert sent_body["messages"][2]["role"] == "user"
        assert sent_body["messages"][2]["content"][0]["type"] == "tool_result"

        # Empty content: [] must not raise IndexError
        empty_body = MagicMock()
        empty_body.read.return_value = json.dumps(
            {"content": [], "usage": {}, "stop_reason": "stop"}
        ).encode("utf-8")
        mock_client.invoke_model.return_value = {"body": empty_body}
        with patch.object(adapter, "_get_client", return_value=mock_client):
            empty_res = await adapter.chat(
                messages=[LLMMessage(role="user", content="ping")],
                model="anthropic.claude-3-5-sonnet-20241022-v2:0",
            )
        assert empty_res.content == ""
        assert empty_res.tool_calls == []

    @pytest.mark.asyncio
    async def test_bedrock_handles_null_usage_safely(self) -> None:
        adapter = BedrockAdapter(access_key="ak", secret_key="sk")
        null_usage_body = MagicMock()
        null_usage_body.read.return_value = json.dumps(
            {"content": [], "usage": None, "stop_reason": "stop"}
        ).encode("utf-8")
        mock_client = MagicMock()
        mock_client.invoke_model.return_value = {"body": null_usage_body}

        with patch.object(adapter, "_get_client", return_value=mock_client):
            res = await adapter.chat(
                messages=[LLMMessage(role="user", content="ping")],
                model="anthropic.claude-3-5-sonnet-20241022-v2:0",
            )
        assert res.content == ""
        assert res.tool_calls == []
        assert res.prompt_tokens == 0
        assert res.completion_tokens == 0
        assert res.total_tokens == 0
        assert res.finish_reason == "stop"


class TestProviderRouterAndBaseAgentToolCalling:
    @pytest.mark.asyncio
    async def test_provider_router_forwards_tools_strips_none_and_isolates_do_sample(self) -> None:
        viento = MagicMock()
        viento.is_available.return_value = True
        viento.chat = AsyncMock(side_effect=RuntimeError("edge node busy"))

        openai = MagicMock()
        openai.is_available.return_value = True
        openai.chat = AsyncMock(
            return_value=LLMResponse(
                content="",
                model="gpt-4o",
                provider="openai",
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                finish_reason="tool_calls",
                latency_ms=2.0,
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "README.md"})],
            )
        )

        router = ProviderRouter(providers={"viento": viento, "openai": openai})

        with patch.dict(
            os.environ,
            {"VIENTO_API_KEY": "vnt_test_active", "ZYMIS_NOTEBOOK_MODE": "1"},
            clear=False,
        ):
            res = await router.chat(
                messages=[LLMMessage(role="user", content="read README.md")],
                model="gpt-4o",
                provider_preference=["openai"],
                tools=SAMPLE_TOOLS,
                tool_choice=None,
            )

        assert len(res.tool_calls) == 1
        # Viento was prioritized first because VIENTO_API_KEY is set
        viento.chat.assert_awaited_once()
        viento_kw = viento.chat.call_args.kwargs
        assert viento_kw["tools"] == SAMPLE_TOOLS
        assert "tool_choice" not in viento_kw
        assert viento_kw["do_sample"] is False

        # Fallback to openai succeeded cleanly
        openai.chat.assert_awaited_once()
        openai_kw = openai.chat.call_args.kwargs
        assert openai_kw["tools"] == SAMPLE_TOOLS
        assert "tool_choice" not in openai_kw

    @pytest.mark.asyncio
    async def test_provider_router_do_sample_does_not_leak_from_adapter_to_fallback(self) -> None:
        adapter_provider = MagicMock()
        adapter_provider.is_available.return_value = True
        adapter_provider.chat = AsyncMock(side_effect=RuntimeError("adapter down"))

        openai = MagicMock()
        openai.is_available.return_value = True
        openai.chat = AsyncMock(
            return_value=LLMResponse(
                content="ok",
                model="gpt-4o",
                provider="openai",
                prompt_tokens=1,
                completion_tokens=1,
                total_tokens=2,
                finish_reason="stop",
                latency_ms=1.0,
            )
        )

        router = ProviderRouter(providers={"adapter": adapter_provider, "openai": openai})
        with patch.dict(os.environ, {"ZYMIS_NOTEBOOK_MODE": "0"}, clear=False):
            await router.chat(
                messages=[LLMMessage(role="user", content="hi")],
                model="gpt-4o",
                provider_preference=["adapter", "openai"],
                tools=[],
                tool_choice="auto",
            )

        assert adapter_provider.chat.call_args.kwargs["do_sample"] is False
        assert "do_sample" not in openai.chat.call_args.kwargs
        assert "tools" not in openai.chat.call_args.kwargs
        assert "tool_choice" not in openai.chat.call_args.kwargs

    @pytest.mark.asyncio
    async def test_base_agent_call_llm_forwards_tools_and_records_task_metrics(self) -> None:
        class _DummyAgent(BaseAgent):
            role = "dummy"

            async def run(self, task: Task) -> Any:
                return None

        mock_router = MagicMock()
        mock_router.chat = AsyncMock(
            return_value=LLMResponse(
                content="",
                model="viento/llama-3.1-70b",
                provider="viento",
                prompt_tokens=40,
                completion_tokens=15,
                total_tokens=55,
                finish_reason="tool_calls",
                latency_ms=3.5,
                cost_usd=0.002,
                tool_calls=[ToolCall(id="call_9", name="grep_search", arguments={"query": "def "})],
            )
        )

        agent = _DummyAgent(
            router=mock_router, model="viento/llama-3.1-70b", provider_preference=["viento"]
        )
        task = Task(title="T", description="D", prompt="P")
        res = await agent.call_llm(
            messages=[LLMMessage(role="user", content="search")],
            task=task,
            tools=SAMPLE_TOOLS,
            tool_choice="auto",
        )

        assert len(res.tool_calls) == 1
        assert res.tool_calls[0].name == "grep_search"
        assert task.total_tokens_used == 55
        assert task.total_llm_calls == 1
        assert task.estimated_cost_usd == pytest.approx(0.002)
        sent_kw = mock_router.chat.call_args.kwargs
        assert sent_kw["tools"] == SAMPLE_TOOLS
        assert sent_kw["tool_choice"] == "auto"
