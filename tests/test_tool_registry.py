import asyncio
from typing import ClassVar

import pytest
from pydantic import BaseModel, Field, JsonValue

from agent_api.tools import Tool, ToolError, ToolRegistry, ToolResult


class GreetArgs(BaseModel):
    name: str = Field(description="Who to greet")
    title: str | None = Field(default=None, description="Optional honorific")
    times: int = Field(default=1, ge=1, le=3)


class GreetTool(Tool[GreetArgs]):
    name: ClassVar[str] = "greet"
    description: ClassVar[str] = "Greet someone."
    args_model = GreetArgs

    async def run(self, args: GreetArgs) -> JsonValue:
        who = f"{args.title} {args.name}" if args.title else args.name
        if who == "nobody":
            raise ToolError("There is nobody to greet")
        if who == "crash":
            raise RuntimeError("internal details that must not leak")
        return {"message": " ".join([f"Hello, {who}!"] * args.times)}


class SleepArgs(BaseModel):
    seconds: float


class SleepTool(Tool[SleepArgs]):
    name: ClassVar[str] = "sleep"
    description: ClassVar[str] = "Wait."
    args_model = SleepArgs

    async def run(self, args: SleepArgs) -> JsonValue:
        await asyncio.sleep(args.seconds)
        return "done"


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry([GreetTool(), SleepTool()], timeout_seconds=0.05)


def test_spec_exposes_a_clean_json_schema() -> None:
    spec = GreetTool().spec()
    assert spec.name == "greet"
    assert spec.parameters == {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Who to greet"},
            # A field called "title" is kept even though schema titles are dropped.
            "title": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "description": "Optional honorific",
            },
            "times": {"type": "integer", "default": 1, "minimum": 1, "maximum": 3},
        },
        "required": ["name"],
    }


def test_registry_lists_tools_in_order(registry: ToolRegistry) -> None:
    assert registry.names == ["greet", "sleep"]
    assert [spec.name for spec in registry.specs()] == ["greet", "sleep"]
    assert "greet" in registry
    assert "nope" not in registry


def test_duplicate_names_are_rejected(registry: ToolRegistry) -> None:
    with pytest.raises(ValueError, match="already registered"):
        registry.register(GreetTool())


def run(registry: ToolRegistry, name: str, arguments: dict[str, object]) -> ToolResult:
    return asyncio.run(registry.execute(name, arguments))


def test_successful_call(registry: ToolRegistry) -> None:
    result = run(registry, "greet", {"name": "Ana", "times": 2})
    assert result.ok
    assert result.output == {"message": "Hello, Ana! Hello, Ana!"}


@pytest.mark.parametrize(
    ("name", "arguments", "error"),
    [
        ("fly", {}, "Unknown tool 'fly'. Available tools: greet, sleep"),
        ("greet", {}, "Invalid arguments — name: Field required"),
        ("greet", {"name": "Ana", "times": 9}, "times: Input should be less than or equal to 3"),
        ("greet", {"name": "nobody"}, "There is nobody to greet"),
        ("greet", {"name": "crash"}, "The tool failed unexpectedly"),
        ("sleep", {"seconds": 1}, "The tool timed out after 0.05 seconds"),
    ],
)
def test_failures_become_results(
    registry: ToolRegistry, name: str, arguments: dict[str, object], error: str
) -> None:
    result = run(registry, name, arguments)
    assert not result.ok
    assert result.error is not None
    assert error in result.error
