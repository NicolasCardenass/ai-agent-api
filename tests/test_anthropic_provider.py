import asyncio
import json
from typing import Any

import anthropic
import httpx2 as httpx
import pytest

from agent_api.llm import LLMError, Message, ToolCall
from agent_api.llm.anthropic_provider import AnthropicProvider, to_anthropic_messages
from agent_api.tools.base import ToolSpec

TOOLS = [
    ToolSpec(
        name="get_weather",
        description="Weather for a place",
        parameters={"type": "object", "properties": {"location": {"type": "string"}}},
    )
]


def reply(content: list[dict[str, Any]], stop_reason: str = "end_turn") -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 310, "output_tokens": 45},
    }


def provider_with(response: Any) -> tuple[AnthropicProvider, list[dict[str, Any]]]:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return (
            response if isinstance(response, httpx.Response) else httpx.Response(200, json=response)
        )

    client = anthropic.AsyncAnthropic(
        api_key="test",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return AnthropicProvider(client, "claude-test", max_tokens=512), sent


def test_parses_text_and_tool_use() -> None:
    provider, sent = provider_with(
        reply(
            [
                {"type": "text", "text": "Let me check the forecast."},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_weather",
                    "input": {"location": "Lisbon"},
                },
            ],
            stop_reason="tool_use",
        )
    )
    response = asyncio.run(
        provider.complete(
            system="Be brief", messages=[Message.user("Weather in Lisbon?")], tools=TOOLS
        )
    )

    assert response.text == "Let me check the forecast."
    assert response.tool_calls == [
        ToolCall(id="toolu_1", name="get_weather", arguments={"location": "Lisbon"})
    ]
    assert (response.usage.input_tokens, response.usage.output_tokens) == (310, 45)

    request = sent[0]
    assert request["system"] == "Be brief"
    assert request["max_tokens"] == 512
    assert request["tools"] == [
        {
            "name": "get_weather",
            "description": "Weather for a place",
            "input_schema": {"type": "object", "properties": {"location": {"type": "string"}}},
        }
    ]


def test_omits_empty_system_and_tools() -> None:
    provider, sent = provider_with(reply([{"type": "text", "text": "Hi!"}]))
    response = asyncio.run(provider.complete(system="", messages=[Message.user("Hello")], tools=[]))
    assert response.text == "Hi!"
    assert "system" not in sent[0]
    assert "tools" not in sent[0]


def test_groups_consecutive_tool_results_in_one_user_message() -> None:
    calls = [
        ToolCall(id="toolu_1", name="get_weather", arguments={"location": "Lisbon"}),
        ToolCall(id="toolu_2", name="get_weather", arguments={"location": "Porto"}),
    ]
    payload = to_anthropic_messages(
        [
            Message.user("Lisbon or Porto?"),
            Message(role="assistant", content="Checking both.", tool_calls=calls),
            Message.tool_result("toolu_1", '{"temp": 18}'),
            Message.tool_result("toolu_2", "Service unavailable", is_error=True),
        ]
    )
    assert payload == [
        {"role": "user", "content": "Lisbon or Porto?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Checking both."},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_weather",
                    "input": {"location": "Lisbon"},
                },
                {
                    "type": "tool_use",
                    "id": "toolu_2",
                    "name": "get_weather",
                    "input": {"location": "Porto"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": '{"temp": 18}',
                    "is_error": False,
                },
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_2",
                    "content": "Service unavailable",
                    "is_error": True,
                },
            ],
        },
    ]


def test_wraps_api_errors() -> None:
    provider, _ = provider_with(
        httpx.Response(
            529,
            json={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
        )
    )
    with pytest.raises(LLMError, match="Anthropic request failed"):
        asyncio.run(provider.complete(system="", messages=[Message.user("hi")], tools=[]))
