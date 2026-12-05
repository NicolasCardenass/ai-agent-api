"""FastAPI application factory."""

import logging

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent_api import __version__
from agent_api.config import Settings, get_settings


class Health(BaseModel):
    status: str
    version: str
    llm_provider: str


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level)

    app = FastAPI(
        title="AI Agent API",
        version=__version__,
        description="An LLM agent that plans, calls tools and streams every step.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )
    app.dependency_overrides[get_settings] = lambda: settings

    @app.get("/health", tags=["meta"])
    def health(current: Settings = Depends(get_settings)) -> Health:  # noqa: B008
        """Liveness probe, also reporting which LLM provider is configured."""
        return Health(status="ok", version=__version__, llm_provider=current.llm_provider)

    return app


app = create_app()
