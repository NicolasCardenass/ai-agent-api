import json

from fastapi.testclient import TestClient


def test_runs_are_recorded_and_listed(client: TestClient) -> None:
    first = client.post("/agent/run", json={"question": "What is 2 + 2?"}).json()
    second = client.post("/agent/run", json={"question": "Write a haiku"}).json()

    page = client.get("/runs").json()
    assert page["total"] == 2
    assert [run["run_id"] for run in page["items"]] == [second["run_id"], first["run_id"]]
    summary = page["items"][1]
    assert summary["question"] == "What is 2 + 2?"
    assert summary["answer"] == "2 + 2 = 4."
    assert summary["provider"] == "mock"
    assert "steps" not in summary

    detail = client.get(f"/runs/{first['run_id']}").json()
    assert detail["steps"] == first["steps"]
    assert detail["usage"] == first["usage"]


def test_streamed_runs_are_recorded(client: TestClient) -> None:
    with client.stream("POST", "/agent/stream", json={"question": "What is 9 * 9?"}) as response:
        body = "".join(response.iter_text())
    finished = json.loads(body.strip().split("\n\n")[-1].split("data: ", 1)[1])

    run = client.get(f"/runs/{finished['run_id']}").json()
    assert run["answer"] == "9 * 9 = 81."
    assert [step["type"] for step in run["steps"]] == ["model_step", "tool_step", "model_step"]


def test_pagination_and_missing_runs(client: TestClient) -> None:
    for n in range(3):
        client.post("/agent/run", json={"question": f"What is {n} + 1?"})
    page = client.get("/runs", params={"limit": 2, "offset": 1}).json()
    assert page["total"] == 3
    assert [run["question"] for run in page["items"]] == ["What is 1 + 1?", "What is 0 + 1?"]

    assert client.get("/runs/run_missing").status_code == 404
    assert client.get("/runs", params={"limit": 0}).status_code == 422
