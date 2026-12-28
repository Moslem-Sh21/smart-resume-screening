from resume_screening.schemas.llm_assessment import AssessmentResponse
from resume_screening.schemas.rag_context import RequirementRAGContext
from resume_screening.services.rag_context_formatting import (
    resolve_context_citations,
)


def validate_assessment_response(
    context: RequirementRAGContext,
    expected_condition_ids: list[str],
    response: AssessmentResponse,
) -> None:
    """Validate an LLM response against its original input context."""

    if not expected_condition_ids:
        raise ValueError("Expected condition IDs must not be empty.")

    if any(not value.strip() for value in expected_condition_ids):
        raise ValueError("Expected condition IDs must not be blank.")

    if len(expected_condition_ids) != len(set(expected_condition_ids)):
        raise ValueError("Duplicate expected condition IDs.")

    # Revalidate in case a model was modified after construction.
    response = AssessmentResponse.model_validate(
        response.model_dump()
    )

    actual_condition_ids = [
        condition.condition_id
        for condition in response.conditions
    ]

    if set(actual_condition_ids) != set(expected_condition_ids):
        raise ValueError("Response condition IDs do not match the input.")

    for condition in response.conditions:
        citations = condition.all_citations()

        sources = resolve_context_citations(
            context,
            [
                citation.evidence_id
                for citation in citations
            ],
        )

        for citation, source in zip(citations, sources, strict=True):
            if citation.quote not in source.text:
                raise ValueError(
                    f"Quotation not found in evidence: "
                    f"{citation.evidence_id}"
                )
