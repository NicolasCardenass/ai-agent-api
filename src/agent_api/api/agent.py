"""Agent endpoints."""

from collections.abc import AsyncIterator
from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent_api.agent import Agent, AgentEvent, RunResult
from agent_api.dependencies import get_agent, get_tools
from agent_api.llm.base import Message
from agent_api.tools import ToolRegistry, ToolSpec

router = APIRouter(tags=["agent"])


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class RunRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000, examples=["What is 15% of 1,280?"])
    history: list[HistoryMessage] = Field(
        default_factory=list,
        max_length=20,
        description="Earlier turns of the conversation, oldest first",
    )

    def history_messages(self) -> list[Message]:
        return [Message(role=turn.role, content=turn.content) for turn in self.history]


@router.post("/agent/run")
async def run_agent(body: RunRequest, agent: Annotated[Agent, Depends(get_agent)]) -> RunResult:
    """Run the agent to completion and return its answer with the full step trace."""
    return await agent.run(body.question, body.history_messages())


def format_sse(event: AgentEvent) -> str:
    """One Server-Sent Event: the event type as its name and the JSON payload as data."""
    return f"event: {event.type}\ndata: {event.model_dump_json()}\n\n"


@router.post(
    "/agent/stream",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}, "description": "Server-Sent Events"}},
)
async def stream_agent(
    body: RunRequest, agent: Annotated[Agent, Depends(get_agent)]
) -> StreamingResponse:
    """Run the agent and stream each step as it happens.

    Events: `run_started`, then `model_step` / `tool_step` as they complete, and finally
    `run_finished` with the answer.
    """

    async def events() -> AsyncIterator[str]:
        async for event in agent.stream(body.question, body.history_messages()):
            yield format_sse(event)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        # Disable caching and proxy buffering so events reach the client immediately.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/tools")
def list_tools(tools: Annotated[ToolRegistry, Depends(get_tools)]) -> list[ToolSpec]:
    """The tools the agent can use, with the JSON Schema of their arguments."""
    return tools.specs()
