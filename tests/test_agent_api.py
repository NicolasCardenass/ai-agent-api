from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_api.config import Settings
from agent_api.llm import LLMResponse, ScriptedProvider, ToolCall
from agent_api.main import create_app


@pytest.fixture
def scripted() -> ScriptedProvider:
    return ScriptedProvider(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1", name="notes", arguments={"action": "add", "content": "Buy milk"}
                    ),
                    ToolCall(id="c2", name="calculator", arguments={"expression": "3 * 4"}),
                ]
            ),
            LLMResponse(text="Saved, and 3 * 4 = 12."),
        ]
    )


@pytest.fixture
def scripted_client(settings: Settings, scripted: ScriptedProvider) -> Iterator[TestClient]:
    with TestClient(create_app(settings, provider=scripted)) as test_client:
        yield test_client


def test_runs_the_agent(
    scripted_client: TestClient, scripted: ScriptedProvider, settings: Settings
) -> None:
    response = scripted_client.post(
        "/agent/run",
        json={
            "question": "Note to buy milk, and what is 3 times 4?",
            "history": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
            ],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["answer"] == "Saved, and 3 * 4 = 12."
    assert [step["type"] for step in body["steps"]] == [
        "model_step",
        "tool_step",
        "tool_step",
        "model_step",
    ]
    assert body["steps"][1]["result"]["output"]["saved"]["content"] == "Buy milk"
    assert body["steps"][2]["result"]["output"]["result"] == 12

    assert [m.content for m in scripted.calls[0]] == [
        "Hi",
        "Hello!",
        "Note to buy milk, and what is 3 times 4?",
    ]
    assert (settings.data_dir / "notes.db").exists()


def test_mock_provider_answers_without_an_api_key(client: TestClient) -> None:
    body = client.post("/agent/run", json={"question": "What is (2 + 3) * 4?"}).json()
    assert body["answer"] == "(2 + 3) * 4 = 20."
    assert body["usage"]["input_tokens"] > 0


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": " \n\t "},
        {"question": "x" * 4001},
        {"question": "hi", "history": [{"role": "tool", "content": "x"}]},
    ],
)
def test_validates_the_request(client: TestClient, payload: dict[str, object]) -> None:
    assert client.post("/agent/run", json=payload).status_code == 422


def test_trims_the_question(client: TestClient) -> None:
    run = client.post("/agent/run", json={"question": "  What is 2 + 2?\n"}).json()
    assert client.get(f"/runs/{run['run_id']}").json()["question"] == "What is 2 + 2?"


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("What is 15% of 1280?", "15 / 100 * 1280 = 192."),
        ("Quanto é 15% de 1280?", "15 / 100 * 1280 = 192."),
        ("What is 2024-12-22 minus 5 days?", "2024-12-22 - 5 days = 2024-12-17."),
    ],
)
def test_mock_provider_answers_percentages_and_dates(
    client: TestClient, question: str, answer: str
) -> None:
    body = client.post("/agent/run", json={"question": question}).json()
    assert body["status"] == "completed"
    assert body["answer"] == answer


def test_lists_tools(client: TestClient) -> None:
    tools = client.get("/tools").json()
    assert [tool["name"] for tool in tools] == [
        "calculator",
        "convert_currency",
        "get_weather",
        "notes",
    ]
    assert tools[0]["parameters"]["required"] == ["expression"]


def test_misconfigured_provider_fails_at_startup(tmp_path: Path) -> None:
    from agent_api.llm.factory import ProviderConfigError

    settings = Settings.model_validate({"llm_provider": "openai", "data_dir": tmp_path})
    with pytest.raises(ProviderConfigError):
        create_app(settings)
