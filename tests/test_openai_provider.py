import asyncio
import json
from typing import Any

import httpx2 as httpx
import openai
import pytest

from agent_api.llm import LLMError, Message, ToolCall
from agent_api.llm.openai_provider import OpenAIProvider, parse_arguments, to_openai_messages
from agent_api.tools.base import ToolSpec

TOOLS = [
    ToolSpec(
        name="calculator",
        description="Do math",
        parameters={"type": "object", "properties": {"expression": {"type": "string"}}},
    )
]


def completion(message: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1765000000,
        "model": "gpt-test",
        "choices": [
            {"index": 0, "message": {"role": "assistant", **message}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 18, "total_tokens": 138},
    }


def provider_with(reply: Any) -> tuple[OpenAIProvider, list[dict[str, Any]]]:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    client = openai.AsyncOpenAI(
        api_key="test",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return OpenAIProvider(client, "gpt-test", max_tokens=256), sent


def test_parses_tool_calls_and_usage() -> None:
    provider, sent = provider_with(
        completion(
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "calculator", "arguments": '{"expression": "6*7"}'},
                    }
                ],
            }
        )
    )
    response = asyncio.run(
        provider.complete(system="Be helpful", messages=[Message.user("6 times 7?")], tools=TOOLS)
    )

    assert response.text == ""
    assert response.tool_calls == [
        ToolCall(id="call_abc", name="calculator", arguments={"expression": "6*7"})
    ]
    assert (response.usage.input_tokens, response.usage.output_tokens) == (120, 18)

    request = sent[0]
    assert request["model"] == "gpt-test"
    assert request["max_completion_tokens"] == 256
    assert request["messages"][0] == {"role": "system", "content": "Be helpful"}
    assert request["tools"][0]["function"]["name"] == "calculator"


def test_returns_text_answers_without_tools() -> None:
    provider, sent = provider_with(completion({"content": "42"}))
    response = asyncio.run(provider.complete(system="", messages=[Message.user("?")], tools=[]))
    assert response.text == "42"
    assert "tools" not in sent[0]
    assert sent[0]["messages"] == [{"role": "user", "content": "?"}]


def test_converts_the_whole_conversation() -> None:
    call = ToolCall(id="call_1", name="calculator", arguments={"expression": "1+1"})
    payload = to_openai_messages(
        "",
        [
            Message.user("1+1?"),
            Message(role="assistant", tool_calls=[call]),
            Message.tool_result("call_1", '{"result": 2}'),
            Message(role="assistant", content="2"),
        ],
    )
    assert payload == [
        {"role": "user", "content": "1+1?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": '{"expression": "1+1"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"result": 2}'},
        {"role": "assistant", "content": "2"},
    ]


def test_wraps_api_errors() -> None:
    provider, _ = provider_with(
        httpx.Response(429, json={"error": {"message": "Rate limit reached"}})
    )
    with pytest.raises(LLMError, match="OpenAI request failed"):
        asyncio.run(provider.complete(system="", messages=[Message.user("hi")], tools=[]))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [('{"a": 1}', {"a": 1}), ("not json", {}), ("[1, 2]", {}), (None, {}), ("", {})],
)
def test_parse_arguments(raw: str | None, expected: dict[str, Any]) -> None:
    assert parse_arguments(raw) == expected
