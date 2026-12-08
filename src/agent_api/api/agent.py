"""Agent endpoints."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from agent_api.agent import Agent, RunResult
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


@router.get("/tools")
def list_tools(tools: Annotated[ToolRegistry, Depends(get_tools)]) -> list[ToolSpec]:
    """The tools the agent can use, with the JSON Schema of their arguments."""
    return tools.specs()
