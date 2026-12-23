"""Providers that work without an API key: a rule-based planner and a scripted fake.

``MockProvider`` recognises a few request patterns (math, dates, weather,
currency, notes) so the API can be demoed and tested end to end offline. It is
not a language model: anything it doesn't recognise gets a short explanation,
which is better than a wrong answer from a half-understood question.
"""

import json
import re
from datetime import date, timedelta
from itertools import count
from typing import Any

from agent_api.llm.base import LLMResponse, Message, ToolCall, Usage
from agent_api.tools.base import ToolSpec

_ids = count(1)


def _call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=f"call_{next(_ids)}", name=name, arguments=arguments)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


_EXPRESSION = re.compile(r"(?:[\d.()+\-*/^%\s]|sqrt|log10|log|sin|cos|tan|pi)+")
# An operator between two operands, or a function call: "15%" or "-19" alone is not math.
_ARITHMETIC = re.compile(
    r"[\w)]\s*(?:\*\*|//|[+\-*/^%])\s*[\w(.+\-]|(?:sqrt|log10|log|sin|cos|tan)\s*\("
)
_PERCENT_OF = re.compile(
    r"%\s*(?:of|de|do|da)\s*(?=[\d(]|(?:sqrt|log10|log|sin|cos|tan)\s*\(|pi\b)", re.I
)
_FUNCTION_WITH_COMMA = re.compile(r"[a-zA-Z]\s*\([^)]*,")

_NUMBER = re.compile(r"\d[\d.,]*\d")
_ENGLISH_NUMBER = re.compile(r"[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_PORTUGUESE_NUMBER = re.compile(r"[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?")
_PORTUGUESE = re.compile(r"\b(?:quantos?|qual|converta|converter|para|mais|menos)\b|%\s*de\b", re.I)

_DATE = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}/\d{1,2}/\d{4}\b")
_DATE_SHIFT = re.compile(
    r"\b(\d{4}-\d{2}-\d{2})\s*(plus|mais|\+|minus|menos|-)\s*(\d+)\s*(?:days?|dias?)[\s?.!]*$", re.I
)
_WEATHER = re.compile(
    r"weather (?:in|for|at) ([\w\s,.'-]+?)(?:\?|$| today| tomorrow| this week)", re.I
)
_CURRENCY = re.compile(r"(?<![\d.,])(\d[\d.,]*)\s*([a-z]{3})\s+(?:to|in|into)\s+([a-z]{3})\b", re.I)
_REMEMBER = re.compile(r"(?:remember|note down|save a note)(?: that)?[:,]?\s+(.+)", re.I)
_LIST_NOTES = re.compile(
    r"\b(?:my notes|list (?:my )?notes|what did i (?:ask you to )?remember)\b", re.I
)


def _read_number(text: str, *, portuguese: bool) -> str | None:
    """Normalise "1,250.50" or "1.250,50" to "1250.50"; ``None`` if it is not a number.

    "1.250" is ambiguous, so the format of the question's language is tried first.
    """
    formats = [(_ENGLISH_NUMBER, ",", "."), (_PORTUGUESE_NUMBER, ".", ",")]
    for pattern, thousands, decimal in reversed(formats) if portuguese else formats:
        if pattern.fullmatch(text):
            return text.replace(thousands, "").replace(decimal, ".")
    return None


def _find_expression(question: str) -> str | None:
    """The arithmetic in a question, ready for the calculator."""
    if _DATE.search(question):
        return None  # 2024-12-22 is not a subtraction
    if not _FUNCTION_WITH_COMMA.search(question):  # in log(8, 2) the comma separates arguments
        portuguese = bool(_PORTUGUESE.search(question))
        question = _NUMBER.sub(
            lambda match: _read_number(match[0], portuguese=portuguese) or match[0], question
        )
    question = _PERCENT_OF.sub(" / 100 * ", question)
    expression = max(_EXPRESSION.findall(question), key=len, default="").strip(" ?.")
    return expression if _ARITHMETIC.search(expression) else None


def _shift_date(question: str) -> str | None:
    """Answer "2024-12-22 minus 5 days"."""
    match = _DATE_SHIFT.search(question)
    if not match:
        return None
    start, operator, days = match.groups()
    sign = "+" if operator.lower() in ("plus", "mais", "+") else "-"
    unit = "1 day" if days == "1" else f"{days} days"
    try:
        result = date.fromisoformat(start) + timedelta(days=int(f"{sign}{days}"))
    except (ValueError, OverflowError):
        return f"I can't work out {start} {sign} {unit}: the date is invalid or out of range."
    return f"{start} {sign} {unit} = {result.isoformat()}."


class MockProvider:
    """Deterministic, offline stand-in for an LLM with tool calling."""

    @property
    def name(self) -> str:
        return "mock"

    async def complete(
        self, *, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        available = {tool.name for tool in tools}
        prompt = sum(_estimate_tokens(m.content) for m in messages) + _estimate_tokens(system)

        # After tools ran, answer from their results.
        if messages and messages[-1].role == "tool":
            text = self._summarize(messages)
            return LLMResponse(
                text=text, usage=Usage(input_tokens=prompt, output_tokens=_estimate_tokens(text))
            )

        question = next((m.content for m in reversed(messages) if m.role == "user"), "")
        calls = [call for call in self._plan(question) if call.name in available]
        if calls:
            return LLMResponse(tool_calls=calls, usage=Usage(input_tokens=prompt, output_tokens=20))

        # No tool handles dates, so date shifts are answered here.
        text = _shift_date(question) or (
            "I'm the offline mock model, so I only understand a few requests: math "
            '("what is 12 * 7?"), dates ("2024-12-22 minus 5 days"), '
            'weather ("weather in Lisbon"), currency ("100 USD to BRL") '
            'and notes ("remember that...", "list my notes"). Configure OpenAI or Anthropic '
            "for real conversations."
        )
        return LLMResponse(
            text=text, usage=Usage(input_tokens=prompt, output_tokens=_estimate_tokens(text))
        )

    @staticmethod
    def _plan(question: str) -> list[ToolCall]:
        if match := _REMEMBER.search(question):
            return [_call("notes", action="add", content=match.group(1).strip())]
        if _LIST_NOTES.search(question):
            return [_call("notes", action="list")]
        if match := _WEATHER.search(question):
            return [_call("get_weather", location=match.group(1).strip())]
        if match := _CURRENCY.search(question):
            portuguese = bool(_PORTUGUESE.search(question))
            amount = _read_number(match.group(1), portuguese=portuguese)
            if amount is None:
                return []
            return [
                _call(
                    "convert_currency",
                    amount=float(amount),
                    from_currency=match.group(2).upper(),
                    to_currency=match.group(3).upper(),
                )
            ]
        if expression := _find_expression(question):
            return [_call("calculator", expression=expression)]
        return []

    @staticmethod
    def _summarize(messages: list[Message]) -> str:
        """Turn the tool results that follow the last assistant turn into a reply."""
        results: list[str] = []
        for message in reversed(messages):
            if message.role != "tool":
                break
            if message.is_error:
                results.append(f"The tool reported an error: {message.content}")
                continue
            results.append(_describe(json.loads(message.content)))
        return " ".join(reversed(results))


def _describe(output: Any) -> str:
    if not isinstance(output, dict):
        return f"Result: {output}"
    if "result" in output and "expression" in output:
        return f"{output['expression']} = {output['result']}."
    if "rate" in output:
        return (
            f"{output['amount']} {output['from']} is {output['result']:.2f} {output['to']} "
            f"(rate {output['rate']} on {output['rate_date']})."
        )
    if "current" in output:
        now = output["current"]
        return (
            f"In {output['location']} it's {now['temperature_c']}°C with {now['conditions']} "
            f"(feels like {now['feels_like_c']}°C)."
        )
    if "saved" in output:
        return f"Saved note #{output['saved']['id']}."
    if "notes" in output:
        if not output["notes"]:
            return "You have no notes yet."
        items = "; ".join(f"#{note['id']} {note['content']}" for note in output["notes"])
        return f"Your notes: {items}."
    return f"Result: {json.dumps(output)}"


class ScriptedProvider:
    """Returns pre-defined responses in order and records what it was sent. For tests."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Message]] = []

    @property
    def name(self) -> str:
        return "scripted"

    async def complete(
        self, *, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if not self._responses:
            raise AssertionError("ScriptedProvider ran out of responses")
        return self._responses.pop(0)
