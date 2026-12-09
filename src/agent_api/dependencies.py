"""Shared resources (LLM provider, HTTP client, note store) and per-request agents."""

from dataclasses import dataclass
from typing import Annotated

import httpx2 as httpx
from fastapi import Depends, Request

from agent_api.agent import Agent
from agent_api.config import Settings
from agent_api.llm.base import LLMProvider
from agent_api.storage.runs import RunStore
from agent_api.tools import ToolRegistry
from agent_api.tools.calculator import CalculatorTool
from agent_api.tools.currency import CurrencyTool
from agent_api.tools.notes import NotesTool, NoteStore
from agent_api.tools.weather import WeatherTool


@dataclass
class Resources:
    """Long-lived objects created at startup and shared by all requests."""

    settings: Settings
    provider: LLMProvider
    http: httpx.AsyncClient
    notes: NoteStore
    runs: RunStore


def get_resources(request: Request) -> Resources:
    resources: Resources = request.app.state.resources
    return resources


def build_tools(resources: Resources, owner: str = "default") -> ToolRegistry:
    return ToolRegistry(
        [
            CalculatorTool(),
            CurrencyTool(resources.http),
            NotesTool(resources.notes, owner=owner),
            WeatherTool(resources.http),
        ],
        timeout_seconds=resources.settings.tool_timeout_seconds,
    )


def get_tools(resources: Annotated[Resources, Depends(get_resources)]) -> ToolRegistry:
    return build_tools(resources)


def get_agent(
    resources: Annotated[Resources, Depends(get_resources)],
    tools: Annotated[ToolRegistry, Depends(get_tools)],
) -> Agent:
    return Agent(resources.provider, tools, max_steps=resources.settings.max_steps)
