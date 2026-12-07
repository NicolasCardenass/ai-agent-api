"""Build the configured LLM provider from settings."""

import anthropic
import openai

from agent_api.config import Settings
from agent_api.llm.anthropic_provider import AnthropicProvider
from agent_api.llm.base import LLMProvider
from agent_api.llm.mock import MockProvider
from agent_api.llm.openai_provider import OpenAIProvider


class ProviderConfigError(ValueError):
    """The selected provider is missing required settings (usually an API key)."""


def build_provider(settings: Settings) -> LLMProvider:
    match settings.llm_provider:
        case "openai":
            if settings.openai_api_key is None:
                raise ProviderConfigError("Set AGENT_API_OPENAI_API_KEY to use the OpenAI provider")
            client = openai.AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())
            return OpenAIProvider(client, settings.openai_model)
        case "anthropic":
            if settings.anthropic_api_key is None:
                raise ProviderConfigError(
                    "Set AGENT_API_ANTHROPIC_API_KEY to use the Anthropic provider"
                )
            anthropic_client = anthropic.AsyncAnthropic(
                api_key=settings.anthropic_api_key.get_secret_value()
            )
            return AnthropicProvider(anthropic_client, settings.anthropic_model)
        case _:
            return MockProvider()
