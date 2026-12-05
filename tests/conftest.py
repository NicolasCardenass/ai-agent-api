from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_api.config import Settings
from agent_api.main import create_app


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # _env_file=None ignores a developer's local .env during tests.
    return Settings(_env_file=None, environment="test", data_dir=tmp_path)  # type: ignore[call-arg]


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client
