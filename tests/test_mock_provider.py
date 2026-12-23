import asyncio
import json

import pytest

from agent_api.llm import LLMResponse, Message, MockProvider, ScriptedProvider, Usage
from agent_api.tools.base import ToolSpec
from agent_api.tools.calculator import evaluate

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


@pytest.mark.parametrize(
    ("question", "result"),
    [
        ("What is 15% of 1280?", 192),
        ("Quanto é 15% de 1280?", 192),
        ("Quanto é 12,5% de 1.280,00?", 160),
        ("Quanto é 15% de 1.280?", 192),
        ("What is 15% of 1,280?", 192),
        # The rest of the expression counts too.
        ("What is 15% of 1280 + 10?", 202),
        ("What is 15% of (100 + 20)?", 18),
        ("What is 17 % 5?", 2),
        # Thousands and decimal separators in both formats.
        ("What is 2,500 * 3?", 7500),
        ("Quanto é 2,5 * 4?", 10),
        ("What is 1.250 * 2?", 2.5),
        ("What is 0.125 * 8?", 1),
    ],
)
def test_math_questions_reach_the_right_result(question: str, result: float) -> None:
    [call] = plan(question).tool_calls
    assert call.name == "calculator"
    assert evaluate(call.arguments["expression"]) == pytest.approx(result)


@pytest.mark.parametrize(
    ("question", "amount"),
    [
        ("Convert 1,250.50 USD to BRL", 1250.5),
        ("Convert 1.250,50 USD to BRL", 1250.5),
        ("Convert 12,50 USD to BRL", 12.5),
        ("Convert 1.5 USD to BRL", 1.5),
    ],
)
def test_reads_amounts_in_both_number_formats(question: str, amount: float) -> None:
    [call] = plan(question).tool_calls
    assert call.arguments["amount"] == amount


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("What is 2024-12-22 minus 5 days?", "2024-12-22 - 5 days = 2024-12-17."),
        ("Quanto é 2024-12-22 menos 5 dias?", "2024-12-22 - 5 days = 2024-12-17."),
        ("2024-12-30 + 5 days", "2024-12-30 + 5 days = 2025-01-04."),
        ("2024-03-01 minus 1 day", "2024-03-01 - 1 day = 2024-02-29."),  # leap year
        ("2023-03-01 minus 1 day", "2023-03-01 - 1 day = 2023-02-28."),
    ],
)
def test_shifts_dates(question: str, answer: str) -> None:
    response = plan(question)
    assert response.tool_calls == []
    assert response.text == answer


@pytest.mark.parametrize(
    "question",
    ["2024-02-30 minus 5 days", "0001-01-01 minus 5 days", "2024-12-22 plus 99999999999999 days"],
)
def test_reports_impossible_dates(question: str) -> None:
    assert "invalid or out of range" in plan(question).text


@pytest.mark.parametrize(
    "question",
    [
        "Is 2024-12-22 a Sunday?",
        "22/12/2024 menos 5 dias",
        "2024-12-22 minus 5 days plus 3 days",
        "How many days between 2024-12-17 and 2024-12-22?",
        "What is a 15% tip?",
        "How many covid-19 cases were there?",
        "Convert 1.2.3 USD to BRL",
    ],
)
def test_admits_what_it_does_not_understand(question: str) -> None:
    response = plan(question)
    assert response.tool_calls == []
    assert "offline mock model" in response.text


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
