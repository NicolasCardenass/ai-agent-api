import json

from fastapi.testclient import TestClient


def parse_sse(text: str) -> list[tuple[str, dict[str, object]]]:
    events = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def test_streams_every_step(client: TestClient) -> None:
    with client.stream("POST", "/agent/stream", json={"question": "What is 7 * 8?"}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["cache-control"] == "no-cache"
        body = "".join(response.iter_text())

    events = parse_sse(body)
    assert [name for name, _ in events] == [
        "run_started",
        "model_step",
        "tool_step",
        "model_step",
        "run_finished",
    ]
    started, tool, finished = events[0][1], events[2][1], events[-1][1]
    assert started["tools"] == ["calculator", "convert_currency", "get_weather", "notes"]
    assert tool["result"] == {
        "ok": True,
        "output": {"expression": "7 * 8", "result": 56},
        "error": None,
    }
    assert finished["answer"] == "7 * 8 = 56."
    assert finished["run_id"] == started["run_id"]


def test_validates_before_streaming(client: TestClient) -> None:
    assert client.post("/agent/stream", json={"question": ""}).status_code == 422
