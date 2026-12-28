from dataclasses import replace
from unittest.mock import Mock

import pytest

from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobProfile, JobRequirement
from resume_screening.schemas.llm_assessment import (
    AssessmentResponse,
    Citation,
    ConditionResult,
)
from resume_screening.schemas.requirement_decomposition import (
    RequirementCondition,
    RequirementDecomposition,
)
from resume_screening.schemas.retrieval import (
    RequirementRetrievalResult,
    RetrievalHit,
)
from resume_screening.services.job_explanation import (
    explain_candidate_job,
    prepare_job,
)
from resume_screening.services.llm_provider import (
    LLMInferenceResult,
    LLMProvider,
    LLMProviderError,
)
from resume_screening.services.matcher import match_job
from resume_screening.services.rag_context_builder import (
    RAGContextBuilder,
)

PYTHON_EVIDENCE = "Developed Python applications professionally."


class StaticRetriever:
    """Controlled retrieval without loading embedding models."""

    def __init__(
        self,
        evidence: list[CandidateEvidence],
    ) -> None:
        self.evidence = evidence

    def retrieve(
        self,
        requirement: JobRequirement,
        top_k: int = 5,
    ) -> RequirementRetrievalResult:
        return RequirementRetrievalResult(
            requirement_id=requirement.requirement_id,
            query_text=requirement.description,
            hits=[
                RetrievalHit(
                    evidence=evidence,
                    score=0.03,
                    rank=index,
                )
                for index, evidence in enumerate(
                    self.evidence[:top_k],
                    start=1,
                )
            ],
        )


def make_builder(
    candidate: CandidateProfile,
) -> RAGContextBuilder:
    return RAGContextBuilder(
        candidate,
        retriever_factory=StaticRetriever,
        retrieval_method="synthetic_test",
    )


def make_job() -> JobProfile:
    return JobProfile(
        job_id="job-001",
        title="Software Engineer",
        requirements=[
            JobRequirement(
                requirement_id="req-001",
                description=(
                    "Professional Python development experience."
                ),
                category="skill",
                importance="required",
                normalized_skills=["Python"],
            ),
            JobRequirement(
                requirement_id="req-002",
                description=(
                    "Professional AWS development experience."
                ),
                category="skill",
                importance="required",
                normalized_skills=["AWS"],
            ),
        ],
    )


def make_candidate() -> CandidateProfile:
    return CandidateProfile(
        candidate_id="candidate-001",
        skills=["Python"],
        evidence=[
            CandidateEvidence(
                evidence_id="ev-001",
                section="experience",
                text=PYTHON_EVIDENCE,
            ),
        ],
    )


def make_decomposition(
    requirement: JobRequirement,
) -> LLMInferenceResult[RequirementDecomposition]:
    return LLMInferenceResult(
        provider="openai",
        model="mock-model",
        output=RequirementDecomposition(
            status="proposed",
            conditions=[
                RequirementCondition(
                    condition_id="c1",
                    description=requirement.description,
                    source_quote=requirement.description,
                ),
            ],
            alternative_groups=[["c1"]],
            reason="Single explicit requirement.",
        ),
        input_tokens=100,
        output_tokens=50,
        reasoning_tokens=0,
        latency_seconds=0.1,
    )


def make_assessment(
    *,
    supported: bool,
) -> LLMInferenceResult[AssessmentResponse]:
    citations = [
        Citation(
            evidence_id="ev-001",
            quote=PYTHON_EVIDENCE,
        ),
    ] if supported else []

    return LLMInferenceResult(
        provider="openai",
        model="mock-model",
        output=AssessmentResponse(
            conditions=[
                ConditionResult(
                    condition_id="c1",
                    supporting_citations=citations,
                    contradicting_citations=[],
                    related_insufficient_citations=[],
                    explanation=(
                        "Python development is documented."
                        if supported
                        else "No supporting evidence is available."
                    ),
                ),
            ],
        ),
        input_tokens=100,
        output_tokens=50,
        reasoning_tokens=0,
        latency_seconds=0.1,
    )


def make_provider(job: JobProfile) -> Mock:
    provider = Mock(spec=LLMProvider)

    provider.generate.side_effect = [
        make_decomposition(requirement)
        for requirement in job.requirements
    ]

    provider.assess.side_effect = [
        make_assessment(supported=True),
        make_assessment(supported=False),
    ]

    return provider


def test_complete_job_explanation() -> None:
    job = make_job()
    candidate = make_candidate()
    provider = make_provider(job)

    prepared = prepare_job(job, provider)

    builder_factory = Mock(side_effect=make_builder)

    result = explain_candidate_job(
        candidate,
        job,
        prepared,
        provider,
        builder_factory=builder_factory,
    )

    assert result.matching == match_job(candidate, job)
    assert result.matching.overall_score == 0.5

    assert len(result.explanations) == 2

    assert result.explanations[0].summary.status == "supported"

    assert (
        result.explanations[1].summary.status
        == "insufficient_evidence"
    )

    assert provider.generate.call_count == 2
    assert provider.assess.call_count == 2

    assert builder_factory.call_count == 1


def test_reuse_prepared_job_across_candidates() -> None:
    job = make_job()
    provider = make_provider(job)

    prepared = prepare_job(job, provider)

    first = explain_candidate_job(
        make_candidate(),
        job,
        prepared,
        provider,
        builder_factory=make_builder,
    )

    second = explain_candidate_job(
        CandidateProfile(candidate_id="candidate-002"),
        job,
        prepared,
        provider,
        builder_factory=make_builder,
    )

    assert len(first.explanations) == 2
    assert len(second.explanations) == 2

    assert all(
        explanation.execution_status == "no_evidence"
        for explanation in second.explanations
    )

    assert all(
        explanation.summary.status == "insufficient_evidence"
        for explanation in second.explanations
    )

    # Job decomposition was not repeated.
    assert provider.generate.call_count == 2

    # Empty evidence did not trigger assessment calls.
    assert provider.assess.call_count == 2


def test_duplicate_requirements_rejected_before_inference() -> None:
    job = make_job()

    job.requirements.append(
        job.requirements[0].model_copy(deep=True),
    )

    provider = Mock(spec=LLMProvider)

    with pytest.raises(ValueError, match="Duplicate"):
        prepare_job(job, provider)

    provider.generate.assert_not_called()


def test_changed_job_rejected_before_assessment() -> None:
    job = make_job()
    provider = make_provider(job)

    prepared = prepare_job(job, provider)

    job.requirements[0].description = "Java development."

    with pytest.raises(ValueError, match="Prepared job differs"):
        explain_candidate_job(
            make_candidate(),
            job,
            prepared,
            provider,
            builder_factory=make_builder,
        )

    provider.assess.assert_not_called()


def test_reordered_preparation_rejected() -> None:
    job = make_job()
    provider = make_provider(job)

    prepared = prepare_job(job, provider)

    invalid_prepared = replace(
        prepared,
        requirements=tuple(
            reversed(prepared.requirements),
        ),
    )

    with pytest.raises(
        ValueError,
        match="Prepared requirement mismatch",
    ):
        explain_candidate_job(
            make_candidate(),
            job,
            invalid_prepared,
            provider,
            builder_factory=make_builder,
        )

    provider.assess.assert_not_called()


def test_provider_failure_is_not_insufficient_evidence() -> None:
    job = make_job()
    provider = make_provider(job)

    prepared = prepare_job(job, provider)

    provider.assess.side_effect = LLMProviderError(
        "Provider unavailable.",
    )

    with pytest.raises(LLMProviderError):
        explain_candidate_job(
            make_candidate(),
            job,
            prepared,
            provider,
            builder_factory=make_builder,
        )

    assert provider.assess.call_count == 1
