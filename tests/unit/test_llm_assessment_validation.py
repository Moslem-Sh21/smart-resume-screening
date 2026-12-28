import pytest
from pydantic import ValidationError

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobRequirement
from resume_screening.schemas.llm_assessment import (
    AssessmentResponse,
    Citation,
    ConditionResult,
)
from resume_screening.schemas.rag_context import RequirementRAGContext
from resume_screening.schemas.retrieval import RetrievalHit
from resume_screening.services.llm_assessment_validation import (
    validate_assessment_response,
)


@pytest.fixture
def context() -> RequirementRAGContext:
    requirement = JobRequirement(
        requirement_id="req-001",
        description="Python development experience.",
        category="skill",
        importance="required",
    )

    return RequirementRAGContext(
        candidate_id="candidate-001",
        job_id="job-001",
        requirement=requirement,
        retrieval_method="hybrid_rrf",
        query_text=requirement.description,
        evidence=[
            RetrievalHit(
                evidence=CandidateEvidence(
                    evidence_id="ev-001",
                    section="experience",
                    text="Developed Python APIs using FastAPI.",
                    page=1,
                ),
                score=0.0327,
                rank=1,
            ),
        ],
        retrieved_count=1,
        max_evidence_chars=1000,
    )


def make_condition(
    condition_id: str = "c1",
    citations: list[Citation] | None = None,
) -> ConditionResult:
    return ConditionResult(
        condition_id=condition_id,
        supporting_citations=citations or [],
        contradicting_citations=[],
        related_insufficient_citations=[],
        explanation="Assessment of the provided evidence.",
    )


def test_valid_grounded_response(
    context: RequirementRAGContext,
) -> None:
    response = AssessmentResponse(
        conditions=[
            make_condition(
                citations=[
                    Citation(
                        evidence_id="ev-001",
                        quote="Developed Python APIs",
                    )
                ]
            )
        ]
    )

    validate_assessment_response(context, ["c1"], response)


@pytest.mark.parametrize(
    "evidence_id",
    ["", "   "],
)
def test_blank_evidence_id(evidence_id: str) -> None:
    with pytest.raises(ValidationError):
        Citation(
            evidence_id=evidence_id,
            quote="Python",
        )


@pytest.mark.parametrize("quote", ["", "   "])
def test_blank_quotation(quote: str) -> None:
    with pytest.raises(ValidationError):
        Citation(
            evidence_id="ev-001",
            quote=quote,
        )


def test_unknown_evidence(
    context: RequirementRAGContext,
) -> None:
    response = AssessmentResponse(
        conditions=[
            make_condition(
                citations=[
                    Citation(
                        evidence_id="ev-999",
                        quote="Python",
                    )
                ]
            )
        ]
    )

    with pytest.raises(ValueError, match="Citation not found"):
        validate_assessment_response(context, ["c1"], response)


def test_fabricated_quotation(
    context: RequirementRAGContext,
) -> None:
    response = AssessmentResponse(
        conditions=[
            make_condition(
                citations=[
                    Citation(
                        evidence_id="ev-001",
                        quote="Five years of Python development",
                    )
                ]
            )
        ]
    )

    with pytest.raises(ValueError, match="Quotation not found"):
        validate_assessment_response(context, ["c1"], response)


def test_missing_condition(
    context: RequirementRAGContext,
) -> None:
    response = AssessmentResponse(
        conditions=[make_condition()]
    )

    with pytest.raises(ValueError, match="condition IDs"):
        validate_assessment_response(
            context,
            ["c1", "c2"],
            response,
        )


def test_unexpected_condition(
    context: RequirementRAGContext,
) -> None:
    response = AssessmentResponse(
        conditions=[make_condition("c2")]
    )

    with pytest.raises(ValueError, match="condition IDs"):
        validate_assessment_response(
            context,
            ["c1"],
            response,
        )


def test_duplicate_conditions() -> None:
    with pytest.raises(ValidationError, match="Duplicate condition"):
        AssessmentResponse(
            conditions=[
                make_condition(),
                make_condition(),
            ]
        )


def test_duplicate_citation_relationships() -> None:
    citation = Citation(
        evidence_id="ev-001",
        quote="Python",
    )

    with pytest.raises(ValidationError, match="Duplicate evidence"):
        ConditionResult(
            condition_id="c1",
            supporting_citations=[citation],
            contradicting_citations=[citation],
            related_insufficient_citations=[],
            explanation="Conflicting relationships.",
        )


def test_empty_citations_allowed(
    context: RequirementRAGContext,
) -> None:
    response = AssessmentResponse(
        conditions=[make_condition()]
    )

    validate_assessment_response(context, ["c1"], response)


def test_same_evidence_for_different_conditions(
    context: RequirementRAGContext,
) -> None:
    citation = Citation(
        evidence_id="ev-001",
        quote="Python",
    )

    response = AssessmentResponse(
        conditions=[
            make_condition("c1", [citation]),
            make_condition("c2", [citation]),
        ]
    )

    validate_assessment_response(
        context,
        ["c1", "c2"],
        response,
    )


def test_empty_response_rejected() -> None:
    with pytest.raises(ValidationError):
        AssessmentResponse(conditions=[])


def test_extra_fields_rejected() -> None:
    with pytest.raises(ValidationError):
        Citation.model_validate({
            "evidence_id": "ev-001",
            "quote": "Python",
            "unexpected_field": "invalid",
        })
