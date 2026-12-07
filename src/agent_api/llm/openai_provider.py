"""OpenAI chat completions with function calling."""

import json
import logging
from typing import Any

import openai

from agent_api.llm.base import LLMError, LLMResponse, Message, ToolCall, Usage
from agent_api.tools.base import ToolSpec

logger = logging.getLogger(__name__)


def to_openai_messages(system: str, messages: list[Message]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
    for message in messages:
        if message.role == "tool":
            payload.append(
                {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
            )
        elif message.role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": message.content or None}
            if message.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                    }
                    for call in message.tool_calls
                ]
            payload.append(entry)
        else:
            payload.append({"role": "user", "content": message.content})
    return payload


def to_openai_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in tools
    ]


def parse_arguments(raw: str | None) -> dict[str, Any]:
    """Models occasionally emit invalid JSON; treat it as no arguments so validation explains."""
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        logger.warning("Model returned invalid JSON arguments: %r", raw)
        return {}
    return parsed if isinstance(parsed, dict) else {}


class OpenAIProvider:
    def __init__(self, client: openai.AsyncOpenAI, model: str, max_tokens: int = 1024) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    @property
    def name(self) -> str:
        return f"openai:{self._model}"

    async def complete(
        self, *, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        params: dict[str, Any] = {
            "model": self._model,
            "messages": to_openai_messages(system, messages),
            "max_completion_tokens": self._max_tokens,
        }
        if tools:
            params["tools"] = to_openai_tools(tools)
        try:
            response = await self._client.chat.completions.create(**params)
        except openai.OpenAIError as error:
            raise LLMError(f"OpenAI request failed: {error}") from error

        message = response.choices[0].message
        calls = [
            ToolCall(
                id=call.id,
                name=call.function.name,
                arguments=parse_arguments(call.function.arguments),
            )
            for call in message.tool_calls or []
            if call.type == "function"
        ]
        usage = response.usage
        return LLMResponse(
            text=message.content or "",
            tool_calls=calls,
            usage=Usage(
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else 0,
            ),
        )
