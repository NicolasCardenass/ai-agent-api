from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from agent_api.config import Settings
from agent_api.main import create_app
from agent_api.ratelimit import RateLimiter

KEYS = {"alice": "key-alice-123", "bob": "key-bob-456"}


@pytest.fixture
def secured(tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings.model_validate(
        {"data_dir": tmp_path, "api_keys": KEYS, "rate_limit_per_minute": 3}
    )
    with TestClient(create_app(settings)) as client:
        yield client


def as_user(name: str) -> dict[str, str]:
    return {"X-API-Key": KEYS[name]}


@pytest.mark.parametrize(
    ("method", "path"),
    [("POST", "/agent/run"), ("POST", "/agent/stream"), ("GET", "/runs"), ("GET", "/tools")],
)
def test_requires_a_valid_key(secured: TestClient, method: str, path: str) -> None:
    payload = {"question": "1+1?"} if method == "POST" else None
    missing = secured.request(method, path, json=payload)
    wrong = secured.request(method, path, json=payload, headers={"X-API-Key": "nope"})
    assert missing.status_code == wrong.status_code == 401
    assert missing.headers["www-authenticate"] == "Bearer"


def test_health_stays_public(secured: TestClient) -> None:
    assert secured.get("/health").status_code == 200


def test_accepts_bearer_tokens(secured: TestClient) -> None:
    response = secured.get("/tools", headers={"Authorization": f"Bearer {KEYS['bob']}"})
    assert response.status_code == 200


def test_each_client_sees_only_its_own_runs_and_notes(secured: TestClient) -> None:
    run = secured.post(
        "/agent/run", json={"question": "Remember that the code is 42"}, headers=as_user("alice")
    ).json()

    assert secured.get("/runs", headers=as_user("bob")).json()["total"] == 0
    assert secured.get(f"/runs/{run['run_id']}", headers=as_user("bob")).status_code == 404
    assert secured.get(f"/runs/{run['run_id']}", headers=as_user("alice")).status_code == 200

    bob_notes = secured.post(
        "/agent/run", json={"question": "list my notes"}, headers=as_user("bob")
    )
    assert bob_notes.json()["answer"] == "You have no notes yet."
    alice_notes = secured.post(
        "/agent/run", json={"question": "list my notes"}, headers=as_user("alice")
    )
    assert "the code is 42" in alice_notes.json()["answer"]


def test_rate_limits_runs_per_client(secured: TestClient) -> None:
    statuses = []
    for _ in range(4):
        response = secured.post("/agent/run", json={"question": "2+2?"}, headers=as_user("alice"))
        statuses.append(response.status_code)
    assert statuses == [200, 200, 200, 429]
    assert int(response.headers["retry-after"]) >= 1
    assert "3 runs per minute" in response.json()["detail"]

    # Limits are per client, and reading history doesn't count.
    ok = secured.post("/agent/run", json={"question": "2+2?"}, headers=as_user("bob"))
    assert ok.status_code == 200
    assert ok.headers["x-ratelimit-remaining"] == "2"
    assert secured.get("/runs", headers=as_user("alice")).status_code == 200


def test_production_requires_api_keys() -> None:
    with pytest.raises(ValidationError, match="AGENT_API_API_KEYS must be set in production"):
        Settings.model_validate({"environment": "production"})


def test_api_keys_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_API_API_KEYS", '{"web": "k_web"}')
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.api_keys["web"].get_secret_value() == "k_web"
    assert "k_web" not in repr(settings)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_rate_limiter_window_slides() -> None:
    clock = FakeClock()
    limiter = RateLimiter(limit=2, window_seconds=60, clock=clock)
    assert limiter.hit("a") is None
    clock.now += 30
    assert limiter.hit("a") is None
    assert limiter.hit("a") == 30  # oldest hit expires in 30 s
    assert limiter.remaining("a") == 0
    clock.now += 31
    assert limiter.hit("a") is None  # the first hit left the window
    assert limiter.hit("b") is None
