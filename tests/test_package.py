import agent_api


def test_exposes_version() -> None:
    assert agent_api.__version__ == "0.1.0"
