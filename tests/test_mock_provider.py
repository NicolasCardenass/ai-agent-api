import asyncio
import json

import pytest

from agent_api.llm import LLMResponse, Message, MockProvider, ScriptedProvider, Usage
from agent_api.tools.base import ToolSpec

TOOLS = [
    ToolSpec(name=name, description="", parameters={})
    for name in ("calculator", "get_weather", "convert_currency", "notes")
]


def plan(question: str, tools: list[ToolSpec] = TOOLS) -> LLMResponse:
    return asyncio.run(
        MockProvider().complete(system="", messages=[Message.user(question)], tools=tools)
    )


@pytest.mark.parametrize(
    ("question", "tool", "arguments"),
    [
        ("What is (12.5 * 4) + 3?", "calculator", {"expression": "(12.5 * 4) + 3"}),
        ("how much is sqrt(144)", "calculator", {"expression": "sqrt(144)"}),
        (
            "What's the weather in Uberlândia, Brazil?",
            "get_weather",
            {"location": "Uberlândia, Brazil"},
        ),
        (
            "Convert 1,250 usd to brl please",
            "convert_currency",
            {"amount": 1250.0, "from_currency": "USD", "to_currency": "BRL"},
        ),
        (
            "Remember that the meeting moved to 3pm",
            "notes",
            {"action": "add", "content": "the meeting moved to 3pm"},
        ),
        ("list my notes", "notes", {"action": "list"}),
    ],
)
def test_plans_tool_calls(question: str, tool: str, arguments: dict[str, object]) -> None:
    response = plan(question)
    assert response.text == ""
    assert [(call.name, call.arguments) for call in response.tool_calls] == [(tool, arguments)]
    assert response.tool_calls[0].id.startswith("call_")


def test_explains_its_limits_for_other_questions() -> None:
    response = plan("Write me a poem about the sea")
    assert response.tool_calls == []
    assert "offline mock model" in response.text


def test_only_calls_available_tools() -> None:
    response = plan("What is 2 + 2?", tools=[])
    assert response.tool_calls == []


def test_answers_from_tool_results() -> None:
    call = plan("What is 6 * 7?").tool_calls[0]
    messages = [
        Message.user("What is 6 * 7?"),
        Message(role="assistant", tool_calls=[call]),
        Message.tool_result(call.id, json.dumps({"expression": "6 * 7", "result": 42})),
    ]
    response = asyncio.run(MockProvider().complete(system="", messages=messages, tools=TOOLS))
    assert response.text == "6 * 7 = 42."
    assert response.tool_calls == []
    assert response.usage.input_tokens > 0


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (
            {
                "amount": 10,
                "from": "USD",
                "to": "BRL",
                "rate": 5.4,
                "result": 54.0,
                "rate_date": "2026-12-04",
            },
            "10 USD is 54.00 BRL (rate 5.4 on 2026-12-04).",
        ),
        (
            {
                "location": "Lisbon, Portugal",
                "current": {"temperature_c": 15, "conditions": "clear sky", "feels_like_c": 14},
            },
            "In Lisbon, Portugal it's 15°C with clear sky (feels like 14°C).",
        ),
        ({"saved": {"id": 3}}, "Saved note #3."),
        ({"notes": [], "count": 0}, "You have no notes yet."),
        ({"notes": [{"id": 1, "content": "Buy milk"}], "count": 1}, "Your notes: #1 Buy milk."),
    ],
)
def test_describes_each_tool_result(output: dict[str, object], expected: str) -> None:
    messages = [Message.tool_result("call_x", json.dumps(output))]
    response = asyncio.run(MockProvider().complete(system="", messages=messages, tools=TOOLS))
    assert response.text == expected


def test_reports_tool_errors() -> None:
    messages = [Message.tool_result("call_x", "Division by zero", is_error=True)]
    response = asyncio.run(MockProvider().complete(system="", messages=messages, tools=TOOLS))
    assert response.text == "The tool reported an error: Division by zero"


def test_scripted_provider_replays_responses() -> None:
    provider = ScriptedProvider([LLMResponse(text="first"), LLMResponse(text="second")])

    def ask() -> LLMResponse:
        return asyncio.run(provider.complete(system="", messages=[Message.user("hi")], tools=[]))

    assert ask().text == "first"
    assert ask().text == "second"
    assert len(provider.calls) == 2
    with pytest.raises(AssertionError, match="ran out"):
        ask()


def test_usage_adds_up() -> None:
    total = Usage(input_tokens=10, output_tokens=2) + Usage(input_tokens=5, output_tokens=3)
    assert total == Usage(input_tokens=15, output_tokens=5)
