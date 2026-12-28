from unittest.mock import Mock

import pytest

from apps.api.llm_provider import (
    create_request_openai_provider,
)
from resume_screening.config import Settings
from resume_screening.services.llm_provider import (
    LLMProviderError,
)


def make_settings() -> Settings:
    return Settings.model_validate(
        {"llm_provider": "openai"},
    )


def test_provider_uses_only_caller_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "private-owner-test-key",
    )

    client_factory = Mock()

    monkeypatch.setattr(
        "apps.api.llm_provider.OpenAI",
        client_factory,
    )

    settings = make_settings()

    provider = create_request_openai_provider(
        settings,
        "caller-test-key",
    )

    client_factory.assert_called_once_with(
        api_key="caller-test-key",
        base_url="https://api.openai.com/v1",
        timeout=settings.llm_timeout_seconds,
        max_retries=0,
    )

    provider.close()


@pytest.mark.parametrize("api_key", ["", " ", "\t"])
def test_missing_key_never_falls_back_to_owner_key(
    monkeypatch: pytest.MonkeyPatch,
    api_key: str,
) -> None:
    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "private-owner-test-key",
    )

    client_factory = Mock()

    monkeypatch.setattr(
        "apps.api.llm_provider.OpenAI",
        client_factory,
    )

    with pytest.raises(
        LLMProviderError,
        match="caller-supplied",
    ):
        create_request_openai_provider(
            make_settings(),
            api_key,
        )

    client_factory.assert_not_called()


@pytest.mark.parametrize("provider_name", ["disabled", "gemini"])
def test_non_openai_configuration_rejected(
    monkeypatch: pytest.MonkeyPatch,
    provider_name: str,
) -> None:
    settings = Settings.model_validate(
        {"llm_provider": provider_name},
    )

    client_factory = Mock()

    monkeypatch.setattr(
        "apps.api.llm_provider.OpenAI",
        client_factory,
    )

    with pytest.raises(LLMProviderError):
        create_request_openai_provider(
            settings,
            "caller-test-key",
        )

    client_factory.assert_not_called()


def test_initialization_error_does_not_expose_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client_factory = Mock(
        side_effect=RuntimeError("caller-test-key"),
    )

    monkeypatch.setattr(
        "apps.api.llm_provider.OpenAI",
        client_factory,
    )

    with pytest.raises(LLMProviderError) as error:
        create_request_openai_provider(
            make_settings(),
            "caller-test-key",
        )

    assert "caller-test-key" not in str(error.value)
    assert error.value.__suppress_context__


def test_environment_base_url_cannot_override_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "OPENAI_BASE_URL",
        "https://example.invalid",
    )

    client_factory = Mock()

    monkeypatch.setattr(
        "apps.api.llm_provider.OpenAI",
        client_factory,
    )

    provider = create_request_openai_provider(
        make_settings(),
        "caller-test-key",
    )

    assert (
        client_factory.call_args.kwargs["base_url"]
        == "https://api.openai.com/v1"
    )

    provider.close()
