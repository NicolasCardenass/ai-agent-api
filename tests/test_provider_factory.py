import pytest

from agent_api.config import Settings
from agent_api.llm import MockProvider
from agent_api.llm.factory import ProviderConfigError, build_provider


def settings(**values: object) -> Settings:
    return Settings.model_validate(values)


def test_mock_is_the_default() -> None:
    assert isinstance(build_provider(settings()), MockProvider)


def test_openai_requires_a_key() -> None:
    with pytest.raises(ProviderConfigError, match="AGENT_API_OPENAI_API_KEY"):
        build_provider(settings(llm_provider="openai"))


def test_openai_provider_uses_the_configured_model() -> None:
    provider = build_provider(
        settings(llm_provider="openai", openai_api_key="sk-test", openai_model="gpt-test")
    )
    assert provider.name == "openai:gpt-test"


def test_anthropic_requires_a_key() -> None:
    with pytest.raises(ProviderConfigError, match="AGENT_API_ANTHROPIC_API_KEY"):
        build_provider(settings(llm_provider="anthropic"))


def test_anthropic_provider_uses_the_configured_model() -> None:
    provider = build_provider(
        settings(
            llm_provider="anthropic", anthropic_api_key="sk-ant-test", anthropic_model="claude-test"
        )
    )
    assert provider.name == "anthropic:claude-test"
