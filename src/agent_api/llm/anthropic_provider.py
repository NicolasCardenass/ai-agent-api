"""Anthropic Messages API with tool use."""

from typing import Any

import anthropic

from agent_api.llm.base import LLMError, LLMResponse, Message, ToolCall, Usage
from agent_api.tools.base import ToolSpec


def to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert to Anthropic's format.

    Assistant tool calls become ``tool_use`` blocks, and tool results are sent
    back as ``tool_result`` blocks inside a *user* message: consecutive results
    are grouped into one message, as the API expects.
    """
    payload: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id,
                "content": message.content,
                "is_error": message.is_error,
            }
            previous = payload[-1] if payload else None
            if previous and previous["role"] == "user" and isinstance(previous["content"], list):
                previous["content"].append(block)
            else:
                payload.append({"role": "user", "content": [block]})
        elif message.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if message.content:
                blocks.append({"type": "text", "text": message.content})
            blocks.extend(
                {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
                for call in message.tool_calls
            )
            payload.append({"role": "assistant", "content": blocks})
        else:
            payload.append({"role": "user", "content": message.content})
    return payload


def to_anthropic_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {"name": tool.name, "description": tool.description, "input_schema": tool.parameters}
        for tool in tools
    ]


class AnthropicProvider:
    def __init__(
        self, client: anthropic.AsyncAnthropic, model: str, max_tokens: int = 1024
    ) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    @property
    def name(self) -> str:
        return f"anthropic:{self._model}"

    async def complete(
        self, *, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        params: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": to_anthropic_messages(messages),
        }
        if system:
            params["system"] = system
        if tools:
            params["tools"] = to_anthropic_tools(tools)
        try:
            response = await self._client.messages.create(**params)
        except anthropic.AnthropicError as error:
            raise LLMError(f"Anthropic request failed: {error}") from error

        text = "".join(block.text for block in response.content if block.type == "text")
        calls = [
            ToolCall(id=block.id, name=block.name, arguments=dict(block.input))
            for block in response.content
            if block.type == "tool_use"
        ]
        return LLMResponse(
            text=text,
            tool_calls=calls,
            usage=Usage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            ),
        )
