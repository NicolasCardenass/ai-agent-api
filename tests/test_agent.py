import asyncio
import json

import pytest

from agent_api.agent import Agent, ModelStep, RunFinished, RunStarted, ToolStep
from agent_api.llm import (
    LLMError,
    LLMResponse,
    Message,
    MockProvider,
    ScriptedProvider,
    ToolCall,
    Usage,
)
from agent_api.tools import ToolRegistry
from agent_api.tools.calculator import CalculatorTool


def tools() -> ToolRegistry:
    return ToolRegistry([CalculatorTool()])


def calc(call_id: str, expression: str) -> ToolCall:
    return ToolCall(id=call_id, name="calculator", arguments={"expression": expression})


def test_runs_tools_and_answers_with_a_full_trace() -> None:
    provider = ScriptedProvider(
        [
            LLMResponse(
                text="Let me compute both.",
                tool_calls=[calc("c1", "1200 * 0.15"), calc("c2", "1/0")],
                usage=Usage(input_tokens=100, output_tokens=20),
            ),
            LLMResponse(
                text="15% of 1200 is 180.", usage=Usage(input_tokens=150, output_tokens=10)
            ),
        ]
    )
    result = asyncio.run(Agent(provider, tools()).run("What is 15% of 1200?"))

    assert result.status == "completed"
    assert result.answer == "15% of 1200 is 180."
    assert result.run_id.startswith("run_")
    assert result.usage == Usage(input_tokens=250, output_tokens=30)
    assert [(step.type, step.index) for step in result.steps] == [
        ("model_step", 1),
        ("tool_step", 2),
        ("tool_step", 3),
        ("model_step", 4),
    ]
    first_tool, second_tool = result.steps[1], result.steps[2]
    assert isinstance(first_tool, ToolStep)
    assert isinstance(second_tool, ToolStep)
    assert first_tool.result.output == {"expression": "1200 * 0.15", "result": 180}
    assert second_tool.result.error == "Division by zero"

    # The second model call saw both results, the failure flagged as an error.
    tool_messages = [m for m in provider.calls[1] if m.role == "tool"]
    assert [(m.tool_call_id, m.is_error) for m in tool_messages] == [("c1", False), ("c2", True)]
    assert json.loads(tool_messages[0].content)["result"] == 180


def test_stops_at_the_step_limit() -> None:
    looping = ScriptedProvider([LLMResponse(tool_calls=[calc(f"c{i}", "1+1")]) for i in range(3)])
    result = asyncio.run(Agent(looping, tools(), max_steps=3).run("loop"))
    assert result.status == "max_steps"
    assert "step limit" in result.answer
    assert len([s for s in result.steps if s.type == "model_step"]) == 3


def test_reports_provider_errors() -> None:
    class Broken:
        name = "broken"

        async def complete(self, **_: object) -> LLMResponse:
            raise LLMError("Rate limit reached")

    result = asyncio.run(Agent(Broken(), tools()).run("hi"))
    assert result.status == "error"
    assert result.error == "Rate limit reached"
    assert result.steps == []


def test_streams_events_in_order() -> None:
    async def collect() -> list[object]:
        agent = Agent(MockProvider(), tools())
        return [event async for event in agent.stream("What is 6 * 7?")]

    events = asyncio.run(collect())
    assert [type(event) for event in events] == [
        RunStarted,
        ModelStep,
        ToolStep,
        ModelStep,
        RunFinished,
    ]
    started, finished = events[0], events[-1]
    assert isinstance(started, RunStarted)
    assert started.tools == ["calculator"]
    assert isinstance(finished, RunFinished)
    assert finished.answer == "6 * 7 = 42."


def test_includes_history_and_the_date_in_the_system_prompt() -> None:
    sent: dict[str, object] = {}

    class Recorder:
        name = "recorder"

        async def complete(
            self, *, system: str, messages: list[Message], tools: object
        ) -> LLMResponse:
            sent["system"], sent["messages"] = system, list(messages)
            return LLMResponse(text="ok")

    history = [Message.user("Hi"), Message(role="assistant", content="Hello!")]
    asyncio.run(Agent(Recorder(), tools()).run("And now?", history=history))
    assert "Today is 20" in str(sent["system"])
    assert [m.content for m in sent["messages"]] == ["Hi", "Hello!", "And now?"]  # type: ignore[attr-defined]


@pytest.mark.parametrize("max_steps", [1, 2])
def test_mock_provider_end_to_end(max_steps: int) -> None:
    result = asyncio.run(Agent(MockProvider(), tools(), max_steps=max_steps).run("What is 2 ^ 10?"))
    if max_steps == 1:
        assert result.status == "max_steps"
    else:
        assert (result.status, result.answer) == ("completed", "2 ^ 10 = 1024.")
