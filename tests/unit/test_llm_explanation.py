import json
from typing import TypeVar
from unittest.mock import Mock

import pytest
from pydantic import BaseModel

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobRequirement
from resume_screening.schemas.llm_assessment import (
    AssessmentResponse,
    Citation,
    ConditionResult,
)
from resume_screening.schemas.rag_context import RequirementRAGContext
from resume_screening.schemas.requirement_decomposition import (
    RequirementCondition,
    RequirementDecomposition,
)
from resume_screening.schemas.retrieval import RetrievalHit
from resume_screening.services.llm_explanation import (
    PreparedRequirement,
    explain_requirement,
    prepare_requirement,
)
from resume_screening.services.llm_provider import (
    LLMInferenceResult,
    LLMProvider,
    LLMProviderError,
)

ResponseT = TypeVar("ResponseT", bound=BaseModel)


def make_inference(
    output: ResponseT,
) -> LLMInferenceResult[ResponseT]:
    return LLMInferenceResult(
        provider="openai",
        model="synthetic-test-model",
        output=output,
        input_tokens=100,
        output_tokens=50,
        reasoning_tokens=0,
        latency_seconds=0.2,
    )


def make_assessment(
    evidence_id: str = "ev-001",
    quote: str = "Developed Python APIs as a software engineer.",
) -> AssessmentResponse:
    return AssessmentResponse(
        conditions=[
            ConditionResult(
                condition_id="c1",
                supporting_citations=[
                    Citation(
                        evidence_id=evidence_id,
                        quote=quote,
                    )
                ],
                contradicting_citations=[],
                related_insufficient_citations=[],
                explanation="Professional Python development is supported.",
            ),
            ConditionResult(
                condition_id="c2",
                supporting_citations=[],
                contradicting_citations=[],
                related_insufficient_citations=[
                    Citation(
                        evidence_id="ev-002",
                        quote="Completed an introductory AWS workshop.",
                    )
                ],
                explanation="AWS training does not establish professional experience.",
            ),
        ]
    )


@pytest.fixture
def context() -> RequirementRAGContext:
    requirement = JobRequirement(
        requirement_id="req-001",
        description=(
            "Professional Python development experience and "
            "professional AWS development experience."
        ),
        category="skill",
        importance="required",
        normalized_skills=["Python", "AWS"],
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
                    text="Developed Python APIs as a software engineer.",
                    page=1,
                ),
                score=0.03,
                rank=1,
            ),
            RetrievalHit(
                evidence=CandidateEvidence(
                    evidence_id="ev-002",
                    section="other",
                    text="Completed an introductory AWS workshop.",
                    page=2,
                ),
                score=0.02,
                rank=2,
            ),
        ],
        retrieved_count=2,
        max_evidence_chars=1000,
    )


@pytest.fixture
def provider() -> Mock:
    provider = Mock(spec=LLMProvider)

    decomposition = RequirementDecomposition(
        status="proposed",
        conditions=[
            RequirementCondition(
                condition_id="c1",
                description="Professional Python development experience",
                source_quote="Professional Python development experience",
            ),
            RequirementCondition(
                condition_id="c2",
                description="Professional AWS development experience",
                source_quote="professional AWS development experience",
            ),
        ],
        alternative_groups=[["c1", "c2"]],
        reason="Both conditions are required.",
    )

    provider.generate.return_value = make_inference(
        decomposition
    )

    provider.assess.return_value = make_inference(
        make_assessment()
    )

    return provider


@pytest.fixture
def prepared(
    context: RequirementRAGContext,
    provider: Mock,
) -> PreparedRequirement:
    return prepare_requirement(
        context.job_id,
        context.requirement,
        provider,
    )


def test_integrated_assessment(
    context: RequirementRAGContext,
    prepared: PreparedRequirement,
    provider: Mock,
) -> None:
    result = explain_requirement(
        context,
        prepared,
        provider,
    )

    assert result.execution_status == "assessed"
    assert result.context_status == "evidence_available"
    assert result.summary.status == "partially_supported"
    assert result.candidate_id == context.candidate_id
    assert result.requirement_id == "req-001"
    assert result.assessment is not None
    assert result.inference is not None
    assert result.inference.input_tokens == 100

    provider.generate.assert_called_once()
    provider.assess.assert_called_once()


def test_prompt_contains_only_required_context_data(
    context: RequirementRAGContext,
    prepared: PreparedRequirement,
    provider: Mock,
) -> None:
    explain_requirement(
        context,
        prepared,
        provider,
    )

    prompt = provider.assess.call_args.args[0]
    payload = json.loads(prompt.split("\nDATA:\n", 1)[1])

    assert len(payload["conditions"]) == 2
    assert len(payload["evidence"]) == 2
    assert payload["evidence"][0]["text"] == (
        context.evidence[0].evidence.text
    )

    assert "candidate_id" not in payload
    assert "job_id" not in payload
    assert "score" not in payload["evidence"][0]
    assert "rank" not in payload["evidence"][0]


def test_prepared_requirement_is_reused(
    context: RequirementRAGContext,
    prepared: PreparedRequirement,
    provider: Mock,
) -> None:
    second_context = context.model_copy(
        update={"candidate_id": "candidate-002"}
    )

    first = explain_requirement(
        context,
        prepared,
        provider,
    )

    second = explain_requirement(
        second_context,
        prepared,
        provider,
    )

    assert first.candidate_id != second.candidate_id

    provider.generate.assert_called_once()
    assert provider.assess.call_count == 2


@pytest.mark.parametrize(
    ("retrieved_count", "budget_omitted_count", "expected_status"),
    [
        (0, 0, "no_retrieved_evidence"),
        (2, 2, "no_evidence_within_budget"),
    ],
)
def test_empty_context_skips_llm(
    context: RequirementRAGContext,
    prepared: PreparedRequirement,
    provider: Mock,
    retrieved_count: int,
    budget_omitted_count: int,
    expected_status: str,
) -> None:
    empty = RequirementRAGContext(
        candidate_id=context.candidate_id,
        job_id=context.job_id,
        requirement=context.requirement,
        retrieval_method=context.retrieval_method,
        query_text=context.query_text,
        evidence=[],
        retrieved_count=retrieved_count,
        budget_omitted_count=budget_omitted_count,
        max_evidence_chars=1000,
    )

    result = explain_requirement(
        empty,
        prepared,
        provider,
    )

    assert result.execution_status == "no_evidence"
    assert result.context_status == expected_status
    assert result.summary.status == "insufficient_evidence"
    assert result.inference is None

    provider.assess.assert_not_called()


def test_ambiguous_requirement_skips_assessment(
    context: RequirementRAGContext,
    provider: Mock,
) -> None:
    provider.generate.return_value = make_inference(
        RequirementDecomposition(
            status="needs_review",
            conditions=[],
            alternative_groups=[],
            reason="The requirement is ambiguous.",
        )
    )

    prepared = prepare_requirement(
        context.job_id,
        context.requirement,
        provider,
    )

    result = explain_requirement(
        context,
        prepared,
        provider,
    )

    assert result.execution_status == "needs_review"
    assert result.summary.status == "needs_review"
    assert result.assessment is None
    assert result.inference is None

    provider.assess.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "job_id",
        "requirement_id",
        "description",
        "importance",
    ],
)
def test_mismatched_requirement_is_rejected(
    context: RequirementRAGContext,
    prepared: PreparedRequirement,
    provider: Mock,
    field: str,
) -> None:
    changed = context.model_copy(deep=True)

    if field == "job_id":
        changed.job_id = "another-job"

    elif field == "requirement_id":
        changed.requirement.requirement_id = "another-requirement"

    elif field == "description":
        changed.requirement.description += " Also requires SQL."

    else:
        changed.requirement.importance = "preferred"

    with pytest.raises(ValueError):
        explain_requirement(
            changed,
            prepared,
            provider,
        )

    provider.assess.assert_not_called()


@pytest.mark.parametrize(
    ("evidence_id", "quote"),
    [
        (
            "unknown-evidence",
            "Developed Python APIs as a software engineer.",
        ),
        (
            "ev-001",
            "Developed AWS applications for five years.",
        ),
    ],
)
def test_invalid_citations_are_rejected(
    context: RequirementRAGContext,
    prepared: PreparedRequirement,
    provider: Mock,
    evidence_id: str,
    quote: str,
) -> None:
    provider.assess.return_value = make_inference(
        make_assessment(evidence_id, quote)
    )

    with pytest.raises(ValueError):
        explain_requirement(
            context,
            prepared,
            provider,
        )


def test_missing_condition_is_rejected(
    context: RequirementRAGContext,
    prepared: PreparedRequirement,
    provider: Mock,
) -> None:
    response = make_assessment()

    provider.assess.return_value = make_inference(
        AssessmentResponse(
            conditions=response.conditions[:1]
        )
    )

    with pytest.raises(ValueError):
        explain_requirement(
            context,
            prepared,
            provider,
        )


def test_provider_failure_is_not_hidden(
    context: RequirementRAGContext,
    prepared: PreparedRequirement,
    provider: Mock,
) -> None:
    provider.assess.side_effect = LLMProviderError(
        "Synthetic provider failure."
    )

    with pytest.raises(
        LLMProviderError,
        match="Synthetic provider failure",
    ):
        explain_requirement(
            context,
            prepared,
            provider,
        )


def test_invalid_context_is_rejected_before_inference(
    context: RequirementRAGContext,
    prepared: PreparedRequirement,
    provider: Mock,
) -> None:
    invalid = context.model_copy(
        update={"retrieved_count": 100}
    )

    with pytest.raises(ValueError):
        explain_requirement(
            invalid,
            prepared,
            provider,
        )

    provider.assess.assert_not_called()


def test_modified_decomposition_is_rejected(
    context: RequirementRAGContext,
    prepared: PreparedRequirement,
    provider: Mock,
) -> None:
    conditions = prepared.inference.output.conditions
    conditions.append(conditions[0])

    with pytest.raises(
        ValueError,
        match="Prepared decomposition was modified",
    ):
        explain_requirement(
            context,
            prepared,
            provider,
        )

    provider.assess.assert_not_called()


def test_blank_job_id_is_rejected(
    context: RequirementRAGContext,
    provider: Mock,
) -> None:
    with pytest.raises(ValueError):
        prepare_requirement(
            " ",
            context.requirement,
            provider,
        )

    provider.generate.assert_not_called()
