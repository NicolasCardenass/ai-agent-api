"""The agent loop: ask the model, run the tools it requests, feed back the results, repeat."""

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

from pydantic import BaseModel

from agent_api.agent.events import (
    AgentEvent,
    ModelStep,
    RunFinished,
    RunStarted,
    RunStatus,
    ToolStep,
)
from agent_api.llm.base import LLMError, LLMProvider, Message, ToolCall, Usage
from agent_api.tools.base import ToolRegistry

SYSTEM_PROMPT = """\
You are a helpful assistant with access to tools. Today is {today}.
- Use the calculator for any arithmetic instead of computing in your head.
- Use the weather and currency tools for current data; never guess numbers.
- Use the notes tool when the user asks you to remember something or to recall it.
- If a tool returns an error, read it and fix the arguments or explain the problem.
- Answer concisely, in the language of the question."""

MAX_STEPS_ANSWER = (
    "I couldn't finish within the step limit. Try a simpler or more specific question."
)


class RunResult(BaseModel):
    """A complete run: the final event plus every step, in order."""

    run_id: str
    status: RunStatus
    answer: str
    error: str | None
    usage: Usage
    duration_ms: int
    steps: list[ModelStep | ToolStep]


def _elapsed_ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


class Agent:
    def __init__(
        self,
        provider: LLMProvider,
        tools: ToolRegistry,
        *,
        max_steps: int = 8,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.provider = provider
        self.tools = tools
        self.max_steps = max_steps
        self.system_prompt = system_prompt

    async def stream(
        self, question: str, history: list[Message] | None = None
    ) -> AsyncIterator[AgentEvent]:
        """Run the agent, yielding an event for every step as it happens."""
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        started = time.perf_counter()
        system = self.system_prompt.format(today=datetime.now(UTC).date().isoformat())
        messages = [*(history or []), Message.user(question)]
        specs = self.tools.specs()
        usage = Usage()
        index = 0

        yield RunStarted(
            run_id=run_id, question=question, provider=self.provider.name, tools=self.tools.names
        )

        def finish(status: RunStatus, answer: str, error: str | None = None) -> RunFinished:
            return RunFinished(
                run_id=run_id,
                status=status,
                answer=answer,
                error=error,
                usage=usage,
                duration_ms=_elapsed_ms(started),
            )

        for _ in range(self.max_steps):
            call_started = time.perf_counter()
            try:
                response = await self.provider.complete(
                    system=system, messages=messages, tools=specs
                )
            except LLMError as error:
                yield finish("error", "The language model is unavailable right now.", str(error))
                return

            usage += response.usage
            index += 1
            yield ModelStep(
                index=index,
                text=response.text,
                tool_calls=response.tool_calls,
                usage=response.usage,
                duration_ms=_elapsed_ms(call_started),
            )
            messages.append(response.as_message())

            if not response.tool_calls:
                yield finish("completed", response.text)
                return

            # Independent tool calls from the same turn run concurrently; results keep their order.
            for step in await asyncio.gather(
                *(self._run_tool(call) for call in response.tool_calls)
            ):
                index += 1
                step.index = index
                yield step
                messages.append(
                    Message.tool_result(
                        step.call_id,
                        json.dumps(step.result.output, ensure_ascii=False)
                        if step.result.ok
                        else step.result.error or "Tool failed",
                        is_error=not step.result.ok,
                    )
                )

        yield finish("max_steps", MAX_STEPS_ANSWER)

    async def run(self, question: str, history: list[Message] | None = None) -> RunResult:
        """Run the agent to completion and return the full trace."""
        steps: list[ModelStep | ToolStep] = []
        async for event in self.stream(question, history):
            if isinstance(event, ModelStep | ToolStep):
                steps.append(event)
            elif isinstance(event, RunFinished):
                return RunResult(
                    run_id=event.run_id,
                    status=event.status,
                    answer=event.answer,
                    error=event.error,
                    usage=event.usage,
                    duration_ms=event.duration_ms,
                    steps=steps,
                )
        raise RuntimeError("The agent stopped without finishing")  # pragma: no cover

    async def _run_tool(self, call: ToolCall) -> ToolStep:
        started = time.perf_counter()
        result = await self.tools.execute(call.name, call.arguments)
        return ToolStep(
            index=0,
            call_id=call.id,
            name=call.name,
            arguments=call.arguments,
            result=result,
            duration_ms=_elapsed_ms(started),
        )
