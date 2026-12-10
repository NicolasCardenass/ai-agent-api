"""FastAPI application factory."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.resources import files

import httpx2 as httpx
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from agent_api import __version__
from agent_api.api import agent as agent_routes
from agent_api.api import runs as run_routes
from agent_api.config import Settings, get_settings
from agent_api.dependencies import Resources
from agent_api.llm.base import LLMProvider
from agent_api.llm.factory import build_provider
from agent_api.ratelimit import RateLimiter
from agent_api.storage.runs import RunStore
from agent_api.tools.notes import NoteStore


class Health(BaseModel):
    status: str
    version: str
    llm_provider: str


def create_app(settings: Settings | None = None, provider: LLMProvider | None = None) -> FastAPI:
    """Build the app. Tests can pass their own settings and LLM provider."""
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level)
    # Fail at startup, not on the first request, when the provider is misconfigured.
    llm = provider or build_provider(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with httpx.AsyncClient(
            timeout=settings.tool_timeout_seconds,
            headers={"User-Agent": f"ai-agent-api/{__version__}"},
        ) as http:
            app.state.resources = Resources(
                settings=settings,
                provider=llm,
                http=http,
                notes=NoteStore(settings.data_dir / "notes.db"),
                runs=RunStore(settings.data_dir / "runs.db"),
                limiter=RateLimiter(settings.rate_limit_per_minute),
            )
            yield

    app = FastAPI(
        title="AI Agent API",
        version=__version__,
        description="An LLM agent that plans, calls tools and streams every step.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )
    app.dependency_overrides[get_settings] = lambda: settings
    app.include_router(agent_routes.router)
    app.include_router(run_routes.router)

    playground = files("agent_api").joinpath("static/playground.html").read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def playground_page() -> str:
        """A small page to try the agent and watch each step stream in."""
        return playground

    @app.get("/health", tags=["meta"])
    def health(current: Settings = Depends(get_settings)) -> Health:  # noqa: B008
        """Liveness probe, also reporting which LLM provider is configured."""
        return Health(status="ok", version=__version__, llm_provider=llm.name)

    return app


def __getattr__(name: str) -> FastAPI:
    # `uvicorn agent_api.main:app` builds the app lazily, so importing this module
    # (e.g. in tests) doesn't require production settings.
    if name == "app":
        return create_app()
    raise AttributeError(name)
