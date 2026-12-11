import asyncio
import json
from pathlib import Path

import pytest

from agent_api.evaluation import (
    DEFAULT_SCENARIOS,
    Scenario,
    evaluate,
    format_report,
    load_scenarios,
    main,
)
from agent_api.llm import LLMResponse, MockProvider, ScriptedProvider, ToolCall


def test_bundled_scenarios_are_valid() -> None:
    scenarios = load_scenarios(DEFAULT_SCENARIOS)
    assert len(scenarios) >= 10
    assert len({s.id for s in scenarios}) == len(scenarios)


def test_scores_tools_arguments_and_answer() -> None:
    scenarios = [
        Scenario(
            id="fx",
            question="250 USD in BRL?",
            tools=["convert_currency"],
            arguments={"convert_currency": {"from_currency": "usd", "amount": 250}},
            answer_contains=["1350"],
        ),
        Scenario(id="chat", question="hello", tools=[]),
    ]
    provider = ScriptedProvider(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="convert_currency",
                        arguments={"amount": 250, "from_currency": "USD", "to_currency": "BRL"},
                    )
                ]
            ),
            LLMResponse(text="250 USD is 1,350.00 BRL."),
            LLMResponse(
                tool_calls=[ToolCall(id="c2", name="calculator", arguments={"expression": "1"})]
            ),
            LLMResponse(text="Hello!"),
        ]
    )
    report = asyncio.run(evaluate(provider, scenarios))

    fx, chat = report.results
    assert (fx.tools_ok, fx.arguments_ok, fx.answer_ok, fx.passed) == (True, True, True, True)
    assert fx.steps == 2
    # A tool call where none was expected fails tool selection.
    assert chat.called_tools == ["calculator"]
    assert not chat.tools_ok
    assert (report.tool_selection_accuracy, report.pass_rate) == (0.5, 0.5)


def test_mock_provider_baseline() -> None:
    report = asyncio.run(evaluate(MockProvider(), load_scenarios(DEFAULT_SCENARIOS)))
    assert report.provider == "mock"
    assert report.tool_selection_accuracy >= 0.7
    text = format_report(report)
    assert "Tool selection accuracy" in text
    assert "math-percent" in text


def test_cli_writes_a_json_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "report.json"
    assert main(["--output", str(output)]) == 0
    assert "Pass rate" in capsys.readouterr().out
    assert json.loads(output.read_text())["scenarios"] == len(load_scenarios(DEFAULT_SCENARIOS))
    assert main(["--min-pass-rate", "1.01"]) == 1
