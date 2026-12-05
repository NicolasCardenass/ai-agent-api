"""Application settings loaded from environment variables (and an optional ``.env`` file)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["mock", "openai", "anthropic"]


class Settings(BaseSettings):
    """Runtime configuration.

    Every field can be set with an environment variable prefixed with
    ``AGENT_API_`` (e.g. ``AGENT_API_LLM_PROVIDER=openai``).
    """

    model_config = SettingsConfigDict(
        env_prefix="AGENT_API_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # General
    environment: Literal["development", "production", "test"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    data_dir: Path = Path("data")
    cors_origins: list[str] = ["http://localhost:8000"]

    # Agent
    max_steps: int = Field(default=8, ge=1, le=25, description="Model calls allowed per run")
    tool_timeout_seconds: float = Field(default=10.0, gt=0, le=60)

    # LLM providers
    llm_provider: LLMProvider = "mock"
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-haiku-4-5"


@lru_cache
def get_settings() -> Settings:
    """Settings singleton, overridable in tests with ``app.dependency_overrides``."""
    return Settings()
