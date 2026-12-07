"""Provider-neutral types for chatting with an LLM that can call tools.

The agent only talks to :class:`LLMProvider`; each vendor adapter translates
these types to and from its own API format.
"""

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from agent_api.tools.base import ToolSpec


class ToolCall(BaseModel):
    """A request from the model to run a tool."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    """One turn of the conversation.

    - ``user``: text from the person.
    - ``assistant``: text and/or tool calls from the model.
    - ``tool``: the result of one tool call, linked by ``tool_call_id``.
    """

    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    is_error: bool = False

    @classmethod
    def user(cls, content: str) -> "Message":
        return cls(role="user", content=content)

    @classmethod
    def tool_result(cls, call_id: str, content: str, *, is_error: bool = False) -> "Message":
        return cls(role="tool", content=content, tool_call_id=call_id, is_error=is_error)


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class LLMResponse(BaseModel):
    """The model's reply: final text, tool calls to run, or both."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)

    def as_message(self) -> Message:
        return Message(role="assistant", content=self.text, tool_calls=self.tool_calls)


class LLMError(Exception):
    """The provider could not produce a response (network, auth, rate limit...)."""


class LLMProvider(Protocol):
    @property
    def name(self) -> str:
        """Identifier shown in traces, e.g. ``openai:gpt-4o-mini``."""
        ...

    async def complete(
        self, *, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        """Send the conversation and tool definitions; return the model's next turn."""
        ...
