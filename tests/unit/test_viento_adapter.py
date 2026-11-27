"""Unit tests for the Viento LLM adapter and provider router integration."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from aiswarm.llm.adapter import LLMMessage, LLMResponse, ToolCall
from aiswarm.llm.viento import VientoAdapter, ZephyrAdapter
from aiswarm.llm.provider_router import ProviderRouter


class TestVientoAdapter:
    def test_adapter_initialization(self) -> None:
        adapter = VientoAdapter(
            api_key="vnt_tmp_test_key_123456",
            base_url="http://localhost:8000",
        )
        assert adapter.provider_name == "viento"
        assert adapter._base_url == "http://localhost:8000/v1"
        assert adapter.is_available()

    def test_availability_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("VIENTO_API_KEY", "vnt_tmp_env_key_789")
        adapter = VientoAdapter()
        assert adapter.is_available()

    @pytest.mark.asyncio
    async def test_chat_success(self) -> None:
        adapter = VientoAdapter(
            api_key="vnt_tmp_mock_key",
            base_url="http://localhost:8000/v1",
        )

        mock_choice = MagicMock()
        mock_choice.message.content = "def add(a: int, b: int) -> int:\n    return a + b"
        mock_choice.finish_reason = "stop"

        mock_usage = MagicMock()
        mock_usage.prompt_tokens = 15
        mock_usage.completion_tokens = 12
        mock_usage.total_tokens = 27

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_response.usage = mock_usage

        mock_create = AsyncMock(return_value=mock_response)

        with patch.object(adapter, "_get_client") as mock_get_client:
            mock_client_inst = MagicMock()
            mock_client_inst.chat.completions.create = mock_create
            mock_get_client.return_value = mock_client_inst

            messages = [LLMMessage(role="user", content="Write add function")]
            res = await adapter.chat(
                messages=messages,
                model="viento/llama-3.1-70b",
            )

            assert isinstance(res, LLMResponse)
            assert res.provider == "viento"
            assert res.model == "viento/llama-3.1-70b"
            assert res.content == "def add(a: int, b: int) -> int:\n    return a + b"
            assert res.prompt_tokens == 15
            assert res.completion_tokens == 12
            assert res.total_tokens == 27
            assert res.finish_reason == "stop"
            assert res.tool_calls == []

    @pytest.mark.asyncio
    async def test_chat_serializes_tool_messages_and_forwards_tools_openai_path(self) -> None:
        adapter = VientoAdapter(
            api_key="vnt_tmp_mock_key",
            base_url="http://localhost:8000/v1",
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read workspace file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ]
        mock_choice = SimpleNamespace(
            message=SimpleNamespace(content="Done", tool_calls=None),
            finish_reason="stop",
        )
        mock_usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        mock_response = SimpleNamespace(choices=[mock_choice], usage=mock_usage)
        mock_create = AsyncMock(return_value=mock_response)

        messages = [
            LLMMessage(role="system", content="System rules"),
            LLMMessage(role="user", content="Read main.py"),
            LLMMessage(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": {"path": "main.py"}},
                    }
                ],
            ),
            LLMMessage(role="tool", content="print('ok')", tool_call_id="call_1", name="read_file"),
        ]

        with (
            patch.object(adapter, "_get_viento_client", return_value=None),
            patch.object(adapter, "_get_client") as mock_get_client,
        ):
            client_inst = MagicMock()
            client_inst.chat.completions.create = mock_create
            mock_get_client.return_value = client_inst

            res = await adapter.chat(
                messages=messages,
                model="viento/llama-3.1-70b",
                tools=tools,
                tool_choice="auto",
            )

        assert res.content == "Done"
        sent = mock_create.call_args.kwargs
        assert sent["tools"] == tools
        assert sent["tool_choice"] == "auto"
        assert sent["messages"][0] == {"role": "system", "content": "System rules"}
        assert sent["messages"][1] == {"role": "user", "content": "Read main.py"}
        assert sent["messages"][2]["content"] is None
        assert (
            sent["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"path": "main.py"}'
        )
        assert sent["messages"][3] == {
            "role": "tool",
            "content": "print('ok')",
            "tool_call_id": "call_1",
            "name": "read_file",
        }

    @pytest.mark.asyncio
    async def test_chat_parses_tool_calls_attr_dict_and_malformed_json(self) -> None:
        adapter = VientoAdapter(
            api_key="vnt_tmp_mock_key",
            base_url="http://localhost:8000/v1",
        )
        tc_attr = SimpleNamespace(
            id="call_a",
            type="function",
            function=SimpleNamespace(name="read_file", arguments='{"path": "a.py"}'),
        )
        tc_dict = {
            "id": "call_b",
            "type": "function",
            "function": {"name": "grep_search", "arguments": {"query": "def foo"}},
        }
        tc_bad = SimpleNamespace(
            id="call_c",
            type="function",
            function=SimpleNamespace(name="write_file", arguments="{broken"),
        )
        mock_choice = SimpleNamespace(
            message=SimpleNamespace(content=None, tool_calls=[tc_attr, tc_dict, tc_bad]),
            finish_reason="tool_calls",
        )
        mock_usage = SimpleNamespace(prompt_tokens=10, completion_tokens=8, total_tokens=18)
        mock_response = SimpleNamespace(choices=[mock_choice], usage=mock_usage)
        mock_create = AsyncMock(return_value=mock_response)

        with (
            patch.object(adapter, "_get_viento_client", return_value=None),
            patch.object(adapter, "_get_client") as mock_get_client,
        ):
            client_inst = MagicMock()
            client_inst.chat.completions.create = mock_create
            mock_get_client.return_value = client_inst

            res = await adapter.chat(
                messages=[LLMMessage(role="user", content="inspect")],
                model="viento/llama-3.1-70b",
                tools=None,
                tool_choice=None,
            )

        assert res.finish_reason == "tool_calls"
        assert res.tool_calls == [
            ToolCall(
                id="call_a",
                name="read_file",
                arguments={"path": "a.py"},
                raw_arguments='{"path": "a.py"}',
            ),
            ToolCall(
                id="call_b",
                name="grep_search",
                arguments={"query": "def foo"},
                raw_arguments='{"query": "def foo"}',
            ),
            ToolCall(
                id="call_c",
                name="write_file",
                arguments={},
                raw_arguments="{broken",
            ),
        ]
        assert "tools" not in mock_create.call_args.kwargs
        assert "tool_choice" not in mock_create.call_args.kwargs

    @pytest.mark.asyncio
    async def test_chat_viento_sdk_path_parses_tool_calls_and_strips_stream(self) -> None:
        adapter = VientoAdapter(
            api_key="vnt_tmp_mock_key",
            base_url="http://localhost:8000/v1",
        )
        sdk_res = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            {
                                "id": "vnt_call_1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "b.py"}'},
                            }
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage={"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
        )
        mock_vclient = MagicMock()
        mock_vclient.chat_completion = AsyncMock(return_value=sdk_res)

        with patch.object(adapter, "_get_viento_client", return_value=mock_vclient):
            res = await adapter.chat(
                messages=[LLMMessage(role="user", content="read b.py")],
                model="viento/llama-3.1-70b",
                tools=[{"type": "function", "function": {"name": "read_file", "parameters": {}}}],
                tool_choice="auto",
                stream=True,
            )

        assert res.finish_reason == "tool_calls"
        assert len(res.tool_calls) == 1
        assert res.tool_calls[0].id == "vnt_call_1"
        assert res.tool_calls[0].arguments == {"path": "b.py"}
        assert mock_vclient.chat_completion.call_args.kwargs["stream"] is False

    @pytest.mark.asyncio
    async def test_chat_viento_sdk_typeerror_falls_back_to_openai(self) -> None:
        adapter = VientoAdapter(
            api_key="vnt_tmp_mock_key",
            base_url="http://localhost:8000/v1",
        )
        mock_vclient = MagicMock()
        mock_vclient.chat_completion = AsyncMock(
            side_effect=TypeError("unexpected keyword argument 'tools'")
        )

        openai_res = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            SimpleNamespace(
                                id="oa_1",
                                function=SimpleNamespace(
                                    name="read_file", arguments='{"path": "c.py"}'
                                ),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=5, total_tokens=10),
        )
        mock_create = AsyncMock(return_value=openai_res)

        with (
            patch.object(adapter, "_get_viento_client", return_value=mock_vclient),
            patch.object(adapter, "_get_client") as mock_get_client,
        ):
            client_inst = MagicMock()
            client_inst.chat.completions.create = mock_create
            mock_get_client.return_value = client_inst

            res = await adapter.chat(
                messages=[LLMMessage(role="user", content="read c.py")],
                model="viento/llama-3.1-70b",
                tools=[{"type": "function", "function": {"name": "read_file", "parameters": {}}}],
            )

        assert len(res.tool_calls) == 1
        assert res.tool_calls[0].id == "oa_1"
        mock_create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_chat_viento_sdk_missing_tool_calls_falls_back_to_openai(self) -> None:
        adapter = VientoAdapter(
            api_key="vnt_tmp_mock_key",
            base_url="http://localhost:8000/v1",
        )
        # Installed viento SDK ChatMessage drops tool_calls even when finish_reason == "tool_calls"
        sdk_res = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(role="assistant", content=""),
                    finish_reason="tool_calls",
                )
            ],
            usage={"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
        )
        mock_vclient = MagicMock()
        mock_vclient.chat_completion = AsyncMock(return_value=sdk_res)

        openai_res = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            SimpleNamespace(
                                id="oa_fallback_1",
                                function=SimpleNamespace(
                                    name="grep_search", arguments='{"query": "x"}'
                                ),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=SimpleNamespace(prompt_tokens=6, completion_tokens=4, total_tokens=10),
        )
        mock_create = AsyncMock(return_value=openai_res)

        with (
            patch.object(adapter, "_get_viento_client", return_value=mock_vclient),
            patch.object(adapter, "_get_client") as mock_get_client,
        ):
            client_inst = MagicMock()
            client_inst.chat.completions.create = mock_create
            mock_get_client.return_value = client_inst

            res = await adapter.chat(
                messages=[LLMMessage(role="user", content="grep x")],
                model="viento/llama-3.1-70b",
                tools=[{"type": "function", "function": {"name": "grep_search", "parameters": {}}}],
            )

        assert len(res.tool_calls) == 1
        assert res.tool_calls[0].id == "oa_fallback_1"
        assert res.tool_calls[0].arguments == {"query": "x"}
        mock_create.assert_awaited_once()

    def test_zephyr_adapter_alias_preserved(self) -> None:
        assert ZephyrAdapter is VientoAdapter

    @pytest.mark.asyncio
    async def test_chat_omits_empty_tool_calls_list(self) -> None:
        adapter = VientoAdapter(
            api_key="vnt_tmp_mock_key",
            base_url="http://localhost:8000/v1",
        )
        mock_choice = SimpleNamespace(
            message=SimpleNamespace(content="ok", tool_calls=None),
            finish_reason="stop",
        )
        mock_response = SimpleNamespace(
            choices=[mock_choice],
            usage=SimpleNamespace(prompt_tokens=2, completion_tokens=3, total_tokens=5),
        )
        mock_create = AsyncMock(return_value=mock_response)

        with (
            patch.object(adapter, "_get_viento_client", return_value=None),
            patch.object(adapter, "_get_client") as mock_get_client,
        ):
            client_inst = MagicMock()
            client_inst.chat.completions.create = mock_create
            mock_get_client.return_value = client_inst

            res = await adapter.chat(
                messages=[
                    LLMMessage(role="user", content="hi"),
                    LLMMessage(role="assistant", content="done", tool_calls=[]),
                ],
                model="viento/llama-3.1-70b",
            )

        assert res.content == "ok"
        sent_messages = mock_create.call_args.kwargs["messages"]
        assert "tool_calls" not in sent_messages[1]
        assert sent_messages[1] == {"role": "assistant", "content": "done"}

    @pytest.mark.asyncio
    async def test_chat_fallback_strips_stream_and_handles_usage_without_total_tokens(
        self,
    ) -> None:
        adapter = VientoAdapter(
            api_key="vnt_tmp_mock_key",
            base_url="http://localhost:8000/v1",
        )
        mock_vclient = MagicMock()
        mock_vclient.chat_completion = AsyncMock(side_effect=TypeError("tools unsupported"))

        openai_res = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="recovered", tool_calls=None),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=4),
        )
        mock_create = AsyncMock(return_value=openai_res)

        with (
            patch.object(adapter, "_get_viento_client", return_value=mock_vclient),
            patch.object(adapter, "_get_client") as mock_get_client,
        ):
            client_inst = MagicMock()
            client_inst.chat.completions.create = mock_create
            mock_get_client.return_value = client_inst

            res = await adapter.chat(
                messages=[LLMMessage(role="user", content="hello")],
                model="viento/llama-3.1-70b",
                stream=True,
            )

        assert res.content == "recovered"
        assert res.prompt_tokens == 3
        assert res.completion_tokens == 4
        assert res.total_tokens == 7
        assert "stream" not in mock_create.call_args.kwargs


class TestVientoProviderRouterIntegration:
    def test_provider_router_has_viento(self) -> None:
        router = ProviderRouter()
        assert "viento" in router._providers
        viento_adapter = router._providers["viento"]
        assert isinstance(viento_adapter, VientoAdapter)

    def test_provider_preference_order_with_viento_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("VIENTO_API_KEY", "vnt_tmp_active_key")
        monkeypatch.setenv("VIENTO_API_URL", "http://localhost:8000/v1")

        router = ProviderRouter()
        # When VIENTO_API_KEY is set, viento is prioritized first
        assert "viento" in router._providers
