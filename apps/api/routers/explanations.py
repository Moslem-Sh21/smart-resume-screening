from typing import Annotated

from fastapi import APIRouter, HTTPException, Security
from fastapi.security import APIKeyHeader

from apps.api.explanation_schemas import (
    JobExplanationRequest,
    JobExplanationResponse,
    LLMCallUsage,
    RequirementExplanationResponse,
)
from apps.api.llm_provider import create_request_openai_provider
from resume_screening.config import get_settings
from resume_screening.schemas.llm_assessment import AssessmentResponse
from resume_screening.schemas.requirement_decomposition import (
    RequirementDecomposition,
)
from resume_screening.services.job_explanation import (
    explain_candidate_job,
    prepare_job,
    validate_job,
)
from resume_screening.services.llm_provider import (
    LLMInferenceResult,
    LLMProviderError,
)
from resume_screening.services.rag_context_builder import (
    RAGContextBuilder,
)

router = APIRouter(
    prefix="/rag",
    tags=["rag"],
)

openai_api_key = APIKeyHeader(
    name="X-OpenAI-API-Key",
    auto_error=False,
)


def build_usage(
    result: (
        LLMInferenceResult[AssessmentResponse]
        | LLMInferenceResult[RequirementDecomposition]
    ),
) -> LLMCallUsage:
    return LLMCallUsage(
        provider=result.provider,
        model=result.model,
        input_tokens=result.input_tokens,
        billable_output_tokens=result.output_tokens,
        reasoning_tokens=result.reasoning_tokens,
        latency_seconds=result.latency_seconds,
    )


@router.post(
    "/explain",
    response_model=JobExplanationResponse,
)
def explain_job(
    request: JobExplanationRequest,
    api_key: Annotated[
        str | None,
        Security(openai_api_key),
    ],
) -> JobExplanationResponse:
    settings = get_settings()

    if settings.llm_provider != "openai":
        raise HTTPException(
            status_code=503,
            detail="OpenAI explanation processing is disabled.",
        )

    if api_key is None or not api_key.strip():
        raise HTTPException(
            status_code=401,
            detail="A caller-supplied OpenAI API key is required.",
        )

    if not request.external_processing_authorized:
        raise HTTPException(
            status_code=403,
            detail="External LLM processing is not authorized.",
        )

    # Validate inputs and initialize retrieval before paid calls.
    try:
        validate_job(request.job)

        builder = RAGContextBuilder(request.candidate)

    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid candidate or job.",
        ) from None

    try:
        provider = create_request_openai_provider(
            settings,
            api_key,
        )

    except LLMProviderError:
        raise HTTPException(
            status_code=502,
            detail="Explanation provider initialization failed.",
        ) from None

    try:
        prepared = prepare_job(
            request.job,
            provider,
        )

        result = explain_candidate_job(
            request.candidate,
            request.job,
            prepared,
            provider,
            builder_factory=lambda _: builder,
        )

        explanations = [
            RequirementExplanationResponse(
                context=context,
                decomposition=plan.inference.output,
                execution_status=explanation.execution_status,
                assessment=explanation.assessment,
                summary=explanation.summary,
                decomposition_usage=build_usage(
                    plan.inference,
                ),
                assessment_usage=(
                    build_usage(explanation.inference)
                    if explanation.inference is not None
                    else None
                ),
            )
            for context, plan, explanation in zip(
                result.context.requirement_contexts,
                result.prepared.requirements,
                result.explanations,
                strict=True,
            )
        ]

        return JobExplanationResponse(
            matching=result.matching,
            explanations=explanations,
        )

    except (LLMProviderError, ValueError):
        raise HTTPException(
            status_code=502,
            detail="A valid grounded explanation could not be produced.",
        ) from None

    finally:
        provider.close()
