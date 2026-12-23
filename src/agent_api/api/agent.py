"""Agent endpoints."""

import asyncio
from collections.abc import AsyncIterator
from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, StringConstraints

from agent_api.agent import (
    AgentEvent,
    ModelStep,
    RunFinished,
    RunResult,
    RunStarted,
    ToolStep,
)
from agent_api.auth import get_owner, rate_limited_owner
from agent_api.dependencies import Resources, build_tools, get_resources, make_agent
from agent_api.llm.base import Message
from agent_api.storage.runs import StoredRun, now
from agent_api.tools import ToolSpec

router = APIRouter(tags=["agent"])


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class RunRequest(BaseModel):
    # Surrounding spaces are removed first, so a blank question is rejected as empty.
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
    ] = Field(examples=["What is 15% of 1,280?"])
    history: list[HistoryMessage] = Field(
        default_factory=list,
        max_length=20,
        description="Earlier turns of the conversation, oldest first",
    )

    def history_messages(self) -> list[Message]:
        return [Message(role=turn.role, content=turn.content) for turn in self.history]


@router.post("/agent/run")
async def run_agent(
    body: RunRequest,
    owner: Annotated[str, Depends(rate_limited_owner)],
    resources: Annotated[Resources, Depends(get_resources)],
) -> RunResult:
    """Run the agent to completion and return its answer with the full step trace."""
    agent = make_agent(resources, owner)
    created_at = now()
    result = await agent.run(body.question, body.history_messages())
    record = StoredRun(
        **result.model_dump(),
        question=body.question,
        provider=agent.provider.name,
        created_at=created_at,
    )
    await asyncio.to_thread(resources.runs.save, owner, record)
    return result


def format_sse(event: AgentEvent) -> str:
    """One Server-Sent Event: the event type as its name and the JSON payload as data."""
    return f"event: {event.type}\ndata: {event.model_dump_json()}\n\n"


@router.post(
    "/agent/stream",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}, "description": "Server-Sent Events"}},
)
async def stream_agent(
    body: RunRequest,
    owner: Annotated[str, Depends(rate_limited_owner)],
    resources: Annotated[Resources, Depends(get_resources)],
) -> StreamingResponse:
    """Run the agent and stream each step as it happens.

    Events: `run_started`, then `model_step` / `tool_step` as they complete, and finally
    `run_finished` with the answer.
    """

    agent = make_agent(resources, owner)

    async def events() -> AsyncIterator[str]:
        created_at = now()
        provider = agent.provider.name
        steps: list[ModelStep | ToolStep] = []
        async for event in agent.stream(body.question, body.history_messages()):
            if isinstance(event, ModelStep | ToolStep):
                steps.append(event)
            elif isinstance(event, RunStarted):
                provider = event.provider
            elif isinstance(event, RunFinished):
                # Save before the last event so the run is in the history once the client sees it.
                record = StoredRun(
                    run_id=event.run_id,
                    question=body.question,
                    status=event.status,
                    answer=event.answer,
                    error=event.error,
                    provider=provider,
                    usage=event.usage,
                    duration_ms=event.duration_ms,
                    created_at=created_at,
                    steps=steps,
                )
                await asyncio.to_thread(resources.runs.save, owner, record)
            yield format_sse(event)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        # Disable caching and proxy buffering so events reach the client immediately.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/tools")
def list_tools(
    owner: Annotated[str, Depends(get_owner)],
    resources: Annotated[Resources, Depends(get_resources)],
) -> list[ToolSpec]:
    """The tools the agent can use, with the JSON Schema of their arguments."""
    return build_tools(resources, owner).specs()
