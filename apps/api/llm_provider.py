from openai import OpenAI

from resume_screening.config import Settings
from resume_screening.services.llm_provider import (
    LLMProvider,
    LLMProviderError,
    OpenAIProvider,
)


def create_request_openai_provider(
    settings: Settings,
    api_key: str,
) -> LLMProvider:
    """Create a provider using only explicitly supplied credentials."""

    if settings.llm_provider != "openai":
        raise LLMProviderError(
            "OpenAI explanation processing is disabled."
        )

    api_key = api_key.strip()

    if not api_key:
        raise LLMProviderError(
            "A caller-supplied OpenAI API key is required."
        )

    try:
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.openai.com/v1",
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )

        return OpenAIProvider(client, settings)

    except Exception:
        raise LLMProviderError(
            "OpenAI provider initialization failed."
        ) from None
