import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from agent_api import __version__
from agent_api.config import Settings


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__, "llm_provider": "mock"}


def test_openapi_document(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    assert schema["info"]["title"] == "AI Agent API"
    assert "/health" in schema["paths"]


def test_settings_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_API_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("AGENT_API_MAX_STEPS", "3")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.llm_provider == "anthropic"
    assert settings.max_steps == 3


def test_settings_reject_invalid_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_API_MAX_STEPS", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_serves_the_playground(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "/agent/stream" in response.text
    assert "/" not in client.get("/openapi.json").json()["paths"]
