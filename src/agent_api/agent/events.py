"""Events emitted while the agent runs. They form the run's trace and are streamed to clients."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from agent_api.llm.base import ToolCall, Usage
from agent_api.tools.base import ToolResult

RunStatus = Literal["completed", "max_steps", "error"]


class RunStarted(BaseModel):
    type: Literal["run_started"] = "run_started"
    run_id: str
    question: str
    provider: str
    tools: list[str]


class ModelStep(BaseModel):
    """One call to the LLM: what it said and which tools it asked for."""

    type: Literal["model_step"] = "model_step"
    index: int
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    duration_ms: int


class ToolStep(BaseModel):
    """One tool execution and its result."""

    type: Literal["tool_step"] = "tool_step"
    index: int
    call_id: str
    name: str
    arguments: dict[str, Any]
    result: ToolResult
    duration_ms: int


class RunFinished(BaseModel):
    type: Literal["run_finished"] = "run_finished"
    run_id: str
    status: RunStatus
    answer: str
    error: str | None = None
    usage: Usage
    duration_ms: int


AgentEvent = Annotated[RunStarted | ModelStep | ToolStep | RunFinished, Field(discriminator="type")]
