"""Tool interface and registry.

A tool is a typed async function the agent can call. Its arguments are a
Pydantic model, so the JSON Schema sent to the LLM and the validation of the
arguments the LLM sends back come from the same definition.
"""

import asyncio
import logging
from abc import ABC, abstractmethod
from typing import Any, ClassVar

from pydantic import BaseModel, JsonValue, ValidationError

logger = logging.getLogger(__name__)


class ToolSpec(BaseModel):
    """What the LLM sees: the tool's name, purpose and argument schema."""

    name: str
    description: str
    parameters: dict[str, Any]


class ToolResult(BaseModel):
    """Outcome of a tool call. Errors are results too: the agent reads them and can recover."""

    ok: bool
    output: JsonValue = None
    error: str | None = None

    @classmethod
    def success(cls, output: JsonValue) -> "ToolResult":
        return cls(ok=True, output=output)

    @classmethod
    def failure(cls, error: str) -> "ToolResult":
        return cls(ok=False, error=error)


class ToolError(Exception):
    """Raised by tools for expected failures; the message is shown to the model."""


class Tool[ArgsT: BaseModel](ABC):
    """Base class for tools. Subclasses set ``name``, ``description`` and ``args_model``."""

    name: ClassVar[str]
    description: ClassVar[str]
    args_model: type[ArgsT]

    @abstractmethod
    async def run(self, args: ArgsT) -> JsonValue:
        """Execute the tool. Raise :class:`ToolError` for failures the model should see."""

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=_clean_schema(self.args_model.model_json_schema()),
        )


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop Pydantic's auto-generated ``title`` keys: they cost tokens and add nothing."""
    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "title" and isinstance(value, str):
            continue
        if isinstance(value, dict):
            # "properties" maps field names to schemas, so a field named "title" must survive.
            if key == "properties":
                cleaned[key] = {name: _clean_schema(sub) for name, sub in value.items()}
            else:
                cleaned[key] = _clean_schema(value)
        elif isinstance(value, list):
            cleaned[key] = [_clean_schema(v) if isinstance(v, dict) else v for v in value]
        else:
            cleaned[key] = value
    return cleaned


def _describe_validation_error(error: ValidationError) -> str:
    problems = []
    for issue in error.errors():
        location = ".".join(str(part) for part in issue["loc"]) or "arguments"
        problems.append(f"{location}: {issue['msg']}")
    return "Invalid arguments — " + "; ".join(problems)


class ToolRegistry:
    """Holds the available tools and runs them safely."""

    def __init__(self, tools: list[Tool[Any]] | None = None, timeout_seconds: float = 10.0) -> None:
        self._tools: dict[str, Tool[Any]] = {}
        self.timeout_seconds = timeout_seconds
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool[Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"A tool named {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self) -> list[ToolSpec]:
        return [self._tools[name].spec() for name in self.names]

    async def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Validate the arguments and run the tool, never raising.

        Unknown tools, invalid arguments, timeouts and unexpected exceptions are
        all turned into failed results, so a bad tool call costs the agent one
        step instead of the whole run.
        """
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(self.names)
            return ToolResult.failure(f"Unknown tool {name!r}. Available tools: {available}")
        try:
            args = tool.args_model.model_validate(arguments)
        except ValidationError as error:
            return ToolResult.failure(_describe_validation_error(error))

        try:
            output = await asyncio.wait_for(tool.run(args), timeout=self.timeout_seconds)
        except ToolError as error:
            return ToolResult.failure(str(error))
        except TimeoutError:
            return ToolResult.failure(f"The tool timed out after {self.timeout_seconds:g} seconds")
        except Exception:
            logger.exception("Tool %s failed", name)
            return ToolResult.failure("The tool failed unexpectedly")
        return ToolResult.success(output)
