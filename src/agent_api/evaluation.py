"""Evaluate how well a provider picks tools, on scripted scenarios.

Usage::

    uv run python -m agent_api.evaluation                    # mock provider, offline
    AGENT_API_LLM_PROVIDER=openai uv run python -m agent_api.evaluation --output report.json

Weather and currency tools answer from canned data (no network), and notes
use a temporary database, so runs are repeatable and only the model varies.
"""

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx2 as httpx
from pydantic import BaseModel, Field

from agent_api.agent import Agent, ModelStep, RunResult, ToolStep
from agent_api.config import Settings
from agent_api.llm.base import LLMProvider
from agent_api.llm.factory import build_provider
from agent_api.tools import ToolRegistry
from agent_api.tools.calculator import CalculatorTool
from agent_api.tools.currency import CurrencyTool
from agent_api.tools.notes import NotesTool, NoteStore
from agent_api.tools.weather import WeatherTool

DEFAULT_SCENARIOS = Path(__file__).resolve().parents[2] / "evals" / "scenarios.json"


class Scenario(BaseModel):
    id: str
    question: str
    tools: list[str] = Field(description="Tools expected to be called (in any order)")
    arguments: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="Per tool, arguments that must match"
    )
    answer_contains: list[str] = Field(default_factory=list)


class ScenarioResult(BaseModel):
    id: str
    question: str
    expected_tools: list[str]
    called_tools: list[str]
    tools_ok: bool
    arguments_ok: bool
    answer_ok: bool
    status: str
    answer: str
    steps: int
    input_tokens: int
    output_tokens: int
    duration_ms: int

    @property
    def passed(self) -> bool:
        return self.tools_ok and self.arguments_ok and self.answer_ok and self.status == "completed"


class Report(BaseModel):
    provider: str
    scenarios: int
    tool_selection_accuracy: float
    argument_accuracy: float
    answer_accuracy: float
    pass_rate: float
    mean_steps: float
    total_tokens: int
    median_duration_ms: float
    results: list[ScenarioResult]


def canned_http() -> httpx.AsyncClient:
    """Fixed weather and exchange-rate responses: 18 °C everywhere, 1 USD = 5.40 BRL."""

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host.startswith("geocoding"):
            name = request.url.params.get("name", "Somewhere")
            place = {"name": name, "latitude": 1.0, "longitude": 2.0, "country": "Testland"}
            return httpx.Response(200, json={"results": [place]})
        if host.startswith("api.open-meteo"):
            return httpx.Response(
                200,
                json={
                    "current": {
                        "time": "2026-12-11T12:00",
                        "temperature_2m": 18.0,
                        "apparent_temperature": 17.0,
                        "relative_humidity_2m": 60,
                        "wind_speed_10m": 10.0,
                        "weather_code": 1,
                    },
                    "daily": {},
                },
            )
        if host.startswith("api.frankfurter"):
            *_, base, quote = request.url.path.split("/")
            rate = 5.4 if (base, quote) == ("usd", "brl") else 1.0
            return httpx.Response(200, json={"date": "2026-12-10", "rate": rate})
        return httpx.Response(404)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _matches(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    def same(a: Any, b: Any) -> bool:
        if isinstance(a, str) and isinstance(b, str):
            return a.strip().lower() == b.strip().lower()
        if isinstance(a, int | float) and isinstance(b, int | float):
            return abs(a - b) < 1e-6
        return bool(a == b)

    return all(key in actual and same(value, actual[key]) for key, value in expected.items())


def score(scenario: Scenario, run: RunResult) -> ScenarioResult:
    tool_steps = [step for step in run.steps if isinstance(step, ToolStep)]
    called = sorted({step.name for step in tool_steps})
    arguments_ok = all(
        any(step.name == tool and _matches(expected, step.arguments) for step in tool_steps)
        for tool, expected in scenario.arguments.items()
    )
    normalized_answer = run.answer.replace(",", "")
    return ScenarioResult(
        id=scenario.id,
        question=scenario.question,
        expected_tools=sorted(scenario.tools),
        called_tools=called,
        tools_ok=called == sorted(scenario.tools),
        arguments_ok=arguments_ok,
        answer_ok=all(text in normalized_answer for text in scenario.answer_contains),
        status=run.status,
        answer=run.answer,
        steps=len([step for step in run.steps if isinstance(step, ModelStep)]),
        input_tokens=run.usage.input_tokens,
        output_tokens=run.usage.output_tokens,
        duration_ms=run.duration_ms,
    )


async def evaluate(provider: LLMProvider, scenarios: list[Scenario], max_steps: int = 6) -> Report:
    results: list[ScenarioResult] = []
    with tempfile.TemporaryDirectory() as tmp:
        notes = NoteStore(Path(tmp) / "notes.db")
        async with canned_http() as http:
            for scenario in scenarios:
                tools = ToolRegistry(
                    [CalculatorTool(), CurrencyTool(http), NotesTool(notes), WeatherTool(http)]
                )
                run = await Agent(provider, tools, max_steps=max_steps).run(scenario.question)
                results.append(score(scenario, run))

    def rate(flags: list[bool]) -> float:
        return round(sum(flags) / len(flags), 3) if flags else 0.0

    return Report(
        provider=provider.name,
        scenarios=len(results),
        tool_selection_accuracy=rate([r.tools_ok for r in results]),
        argument_accuracy=rate([r.arguments_ok for r in results]),
        answer_accuracy=rate([r.answer_ok for r in results]),
        pass_rate=rate([r.passed for r in results]),
        mean_steps=round(statistics.fmean(r.steps for r in results), 2) if results else 0.0,
        total_tokens=sum(r.input_tokens + r.output_tokens for r in results),
        median_duration_ms=statistics.median(r.duration_ms for r in results) if results else 0.0,
        results=results,
    )


def load_scenarios(path: Path) -> list[Scenario]:
    return [Scenario.model_validate(item) for item in json.loads(path.read_text(encoding="utf-8"))]


def _mark(ok: bool) -> str:
    return "✓" if ok else "✗"


def format_report(report: Report) -> str:
    lines = [f"Provider: {report.provider} · {report.scenarios} scenarios", ""]
    lines.append(f"{'scenario':<20} {'tools':<6} {'args':<6} {'answer':<7} called")
    for r in report.results:
        called = ", ".join(r.called_tools) or "—"
        marks = f"{_mark(r.tools_ok):<6} {_mark(r.arguments_ok):<6} {_mark(r.answer_ok):<7}"
        lines.append(f"{r.id:<20} {marks} {called}")
    lines += [
        "",
        f"Tool selection accuracy: {report.tool_selection_accuracy:.0%}",
        f"Argument accuracy:       {report.argument_accuracy:.0%}",
        f"Answer accuracy:         {report.answer_accuracy:.0%}",
        f"Pass rate:               {report.pass_rate:.0%}",
        f"Mean model calls:        {report.mean_steps}",
        f"Total tokens:            {report.total_tokens}",
        f"Median duration:         {report.median_duration_ms:.0f} ms",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--output", type=Path, help="Also write the full report as JSON")
    parser.add_argument("--min-pass-rate", type=float, default=0.0, help="Exit 1 below this rate")
    args = parser.parse_args(argv)

    provider = build_provider(Settings())
    report = asyncio.run(evaluate(provider, load_scenarios(args.scenarios)))
    print(format_report(report))
    if args.output:
        args.output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return 0 if report.pass_rate >= args.min_pass_rate else 1


if __name__ == "__main__":
    sys.exit(main())
