from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from google.genai.interactions import Interaction

from resume_screening.config import Settings
from resume_screening.schemas.llm_assessment import (
    AssessmentResponse,
    ConditionResult,
)
from resume_screening.services.llm_provider import (
    GeminiProvider,
    LLMProviderError,
    OpenAIProvider,
    create_llm_provider,
)


@pytest.fixture
def assessment() -> AssessmentResponse:
    return AssessmentResponse(
        conditions=[
            ConditionResult(
                condition_id="c1",
                supporting_citations=[],
                contradicting_citations=[],
                related_insufficient_citations=[],
                explanation="Insufficient evidence.",
            )
        ]
    )


@pytest.fixture
def settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Settings:
    monkeypatch.chdir(tmp_path)

    return Settings(
        llm_openai_model="gpt-6.2-sol",
        llm_gemini_model="gemini-4-neon",
        llm_provider="disabled",
        llm_reasoning_effort="medium",
        llm_max_output_tokens=4096,
    )


def test_openai_success(
    settings: Settings,
    assessment: AssessmentResponse,
) -> None:
    client = Mock()

    client.responses.parse.return_value = SimpleNamespace(
        status="completed",
        model="gpt-6.2-sol",
        output_parsed=assessment,
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
            output_tokens_details=SimpleNamespace(
                reasoning_tokens=20,
            ),
        ),
    )

    provider = OpenAIProvider(client, settings)

    result = provider.assess("Synthetic assessment")

    assert result.provider == "openai"
    assert result.model == "gpt-6.2-sol"
    assert result.assessment == assessment
    assert result.input_tokens == 100
    assert result.output_tokens == 50
    assert result.reasoning_tokens == 20
    assert result.latency_seconds >= 0

    kwargs = client.responses.parse.call_args.kwargs

    assert kwargs["store"] is False
    assert kwargs["text_format"] is AssessmentResponse
    assert kwargs["reasoning"]["effort"] == "medium"


def test_gemini_success(
    settings: Settings,
    assessment: AssessmentResponse,
) -> None:
    client = Mock()

    client.interactions.create.return_value = Mock(
        spec=Interaction,
        status="completed",
        output_text=assessment.model_dump_json(),
        usage=SimpleNamespace(
            total_input_tokens=100,
            total_output_tokens=50,
            total_thought_tokens=20,
        ),
    )

    provider = GeminiProvider(client, settings)

    result = provider.assess("Synthetic assessment")

    assert result.provider == "gemini"
    assert result.model == "gemini-4-neon"
    assert result.assessment == assessment
    assert result.input_tokens == 100
    assert result.output_tokens == 70
    assert result.reasoning_tokens == 20
    assert result.latency_seconds >= 0

    kwargs = client.interactions.create.call_args.kwargs

    assert kwargs["store"] is False
    assert kwargs["generation_config"]["thinking_level"] == "medium"


def test_openai_incomplete_response(
    settings: Settings,
) -> None:
    client = Mock()

    client.responses.parse.return_value = SimpleNamespace(
        status="incomplete",
        output_parsed=None,
        usage=None,
    )

    provider = OpenAIProvider(client, settings)

    with pytest.raises(LLMProviderError):
        provider.assess("Synthetic assessment")


def test_gemini_incomplete_response(
    settings: Settings,
) -> None:
    client = Mock()

    client.interactions.create.return_value = Mock(
        spec=Interaction,
        status="incomplete",
        output_text=None,
        usage=None,
    )

    provider = GeminiProvider(client, settings)

    with pytest.raises(LLMProviderError):
        provider.assess("Synthetic assessment")


def test_gemini_invalid_json(
    settings: Settings,
) -> None:
    client = Mock()

    client.interactions.create.return_value = Mock(
        spec=Interaction,
        status="completed",
        output_text="Not valid JSON",
        usage=SimpleNamespace(
            total_input_tokens=100,
            total_output_tokens=50,
            total_thought_tokens=0,
        ),
    )

    provider = GeminiProvider(client, settings)

    with pytest.raises(LLMProviderError, match="invalid assessment"):
        provider.assess("Synthetic assessment")


def test_openai_api_failure(
    settings: Settings,
) -> None:
    client = Mock()
    client.responses.parse.side_effect = TimeoutError()

    provider = OpenAIProvider(client, settings)

    with pytest.raises(LLMProviderError):
        provider.assess("Synthetic assessment")


def test_gemini_api_failure(
    settings: Settings,
) -> None:
    client = Mock()
    client.interactions.create.side_effect = TimeoutError()

    provider = GeminiProvider(client, settings)

    with pytest.raises(LLMProviderError):
        provider.assess("Synthetic assessment")


def test_disabled_provider(
    settings: Settings,
) -> None:
    with pytest.raises(
        LLMProviderError,
        match="disabled",
    ):
        create_llm_provider(settings)


def test_missing_openai_key(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    configured = settings.model_copy(
        update={"llm_provider": "openai"}
    )

    with pytest.raises(
        LLMProviderError,
        match="OPENAI_API_KEY",
    ):
        create_llm_provider(configured)


def test_missing_gemini_key(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    configured = settings.model_copy(
        update={"llm_provider": "gemini"}
    )

    with pytest.raises(
        LLMProviderError,
        match="GEMINI_API_KEY",
    ):
        create_llm_provider(configured)


def test_openai_client_close(
    settings: Settings,
) -> None:
    client = Mock()

    provider = OpenAIProvider(client, settings)
    provider.close()

    client.close.assert_called_once()


def test_gemini_client_close(
    settings: Settings,
) -> None:
    client = Mock()

    provider = GeminiProvider(client, settings)
    provider.close()

    client.close.assert_called_once()


def test_gemini_unexpected_response_type(
    settings: Settings,
) -> None:
    client = Mock()
    client.interactions.create.return_value = object()

    provider = GeminiProvider(client, settings)

    with pytest.raises(
        LLMProviderError,
        match="unexpected streaming response",
    ):
        provider.assess("Synthetic assessment")
