import os
from dataclasses import dataclass
from time import perf_counter
from typing import Generic, Literal, Protocol, TypeVar

from google import genai
from google.genai import types
from google.genai.interactions import Interaction
from openai import OpenAI
from pydantic import BaseModel

from resume_screening.config import Settings
from resume_screening.schemas.llm_assessment import AssessmentResponse


class LLMProviderError(RuntimeError):
    """An LLM provider could not produce a valid response."""


ResponseT = TypeVar("ResponseT", bound=BaseModel)


@dataclass(frozen=True)
class LLMInferenceResult(Generic[ResponseT]):
    """Common inference result across supported providers."""

    provider: Literal["openai", "gemini"]
    model: str
    output: ResponseT

    input_tokens: int
    output_tokens: int
    reasoning_tokens: int

    latency_seconds: float

    @property
    def assessment(self) -> ResponseT:
        """Preserve the existing assessment interface."""

        return self.output


class LLMProvider(Protocol):
    """Common interface implemented by each provider."""

    def generate(
        self,
        prompt: str,
        schema: type[ResponseT],
    ) -> LLMInferenceResult[ResponseT]:
        ...

    def assess(
        self,
        prompt: str,
    ) -> LLMInferenceResult[AssessmentResponse]:
        ...

    def close(self) -> None:
        ...


class OpenAIProvider:
    """OpenAI Responses API adapter."""

    def __init__(
        self,
        client: OpenAI,
        settings: Settings,
    ) -> None:
        self.client = client
        self.settings = settings

    def assess(
        self,
        prompt: str,
    ) -> LLMInferenceResult[AssessmentResponse]:
        return self.generate(prompt, AssessmentResponse)

    def generate(
        self,
        prompt: str,
        schema: type[ResponseT],
    ) -> LLMInferenceResult[ResponseT]:
        start = perf_counter()

        try:
            response = self.client.responses.parse(
                model=self.settings.llm_openai_model,
                input=prompt,
                text_format=schema,
                reasoning={
                    "effort": self.settings.llm_reasoning_effort,
                },
                max_output_tokens=self.settings.llm_max_output_tokens,
                store=False,
            )
        except Exception as exc:
            raise LLMProviderError(
                f"OpenAI request failed: {type(exc).__name__}."
            ) from None

        output = response.output_parsed
        usage = response.usage

        if (
            response.status != "completed"
            or output is None
            or usage is None
        ):
            raise LLMProviderError(
                "OpenAI returned an incomplete or unavailable assessment."
            )

        return LLMInferenceResult(
            provider="openai",
            model=response.model,
            output=output,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            reasoning_tokens=usage.output_tokens_details.reasoning_tokens,
            latency_seconds=perf_counter() - start,
        )

    def close(self) -> None:
        self.client.close()


class GeminiProvider:
    """Google Gemini Interactions API adapter."""

    def __init__(
        self,
        client: genai.Client,
        settings: Settings,
    ) -> None:
        self.client = client
        self.settings = settings

    def assess(
        self,
        prompt: str,
    ) -> LLMInferenceResult[AssessmentResponse]:
        return self.generate(prompt, AssessmentResponse)

    def generate(
        self,
        prompt: str,
        schema: type[ResponseT],
    ) -> LLMInferenceResult[ResponseT]:
        start = perf_counter()

        try:
            interaction = self.client.interactions.create(
                model=self.settings.llm_gemini_model,
                input=prompt,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema.model_json_schema(),
                },
                generation_config={
                    "thinking_level": self.settings.llm_reasoning_effort,
                    "max_output_tokens": self.settings.llm_max_output_tokens,
                },
                stream=False,
                store=False,
            )
        except Exception as exc:
            raise LLMProviderError(
                f"Gemini request failed: {type(exc).__name__}."
            ) from None

        if not isinstance(interaction, Interaction):
            raise LLMProviderError(
                "Gemini returned an unexpected streaming response."
            )

        output_text = interaction.output_text
        usage = interaction.usage

        if (
            interaction.status != "completed"
            or not output_text
            or usage is None
            or usage.total_input_tokens is None
            or usage.total_output_tokens is None
        ):
            raise LLMProviderError(
                "Gemini returned an incomplete or unavailable assessment."
            )

        try:
            output = schema.model_validate_json(
                output_text
            )
        except ValueError:
            raise LLMProviderError(
                "Gemini returned an invalid assessment."
            ) from None

        reasoning_tokens = usage.total_thought_tokens or 0

        return LLMInferenceResult(
            provider="gemini",
            model=self.settings.llm_gemini_model,
            output=output,
            input_tokens=usage.total_input_tokens,
            output_tokens=usage.total_output_tokens + reasoning_tokens,
            reasoning_tokens=reasoning_tokens,
            latency_seconds=perf_counter() - start,
        )

    def close(self) -> None:
        self.client.close()


def create_llm_provider(settings: Settings) -> LLMProvider:
    """Create only the explicitly configured cloud provider."""

    if settings.llm_provider == "disabled":
        raise LLMProviderError("Cloud LLM inference is disabled.")

    if settings.llm_provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY")

        if not api_key or not api_key.strip():
            raise LLMProviderError("OPENAI_API_KEY is missing.")

        client = OpenAI(
            api_key=api_key,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )

        return OpenAIProvider(client, settings)

    if settings.llm_provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")

        if not api_key or not api_key.strip():
            raise LLMProviderError("GEMINI_API_KEY is missing.")

        gemini_client = genai.Client(
            api_key=api_key,
            vertexai=False,
            http_options=types.HttpOptions(
                timeout=settings.llm_timeout_seconds * 1000,
                retry_options=types.HttpRetryOptions(
                    attempts=1,
                ),
            ),
        )

        return GeminiProvider(gemini_client, settings)

    raise LLMProviderError("Unsupported LLM provider.")
