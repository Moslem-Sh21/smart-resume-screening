import json

import pytest

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobRequirement
from resume_screening.schemas.rag_context import RequirementRAGContext
from resume_screening.schemas.retrieval import RetrievalHit
from resume_screening.services.rag_context_formatting import (
    format_requirement_context,
    resolve_context_citations,
)


@pytest.fixture
def context() -> RequirementRAGContext:
    requirement = JobRequirement(
        requirement_id="req-001",
        description="Python and machine learning experience.",
        category="skill",
        importance="required",
        normalized_skills=["Python", "Machine Learning"],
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
            RetrievalHit(
                evidence=CandidateEvidence(
                    evidence_id="ev-003",
                    section="projects",
                    text="Trained neural networks using PyTorch.",
                    page=2,
                ),
                score=0.0158,
                rank=3,
            ),
        ],
        retrieved_count=3,
        budget_omitted_count=1,
        max_evidence_chars=1000,
    )


def test_format_preserves_requirement(
    context: RequirementRAGContext,
) -> None:
    payload = json.loads(
        format_requirement_context(context)
    )

    assert payload["requirement"] == (
        context.requirement.model_dump(mode="json")
    )

    assert payload["evidence_status"] == (
        "evidence_available"
    )


def test_format_preserves_original_evidence(
    context: RequirementRAGContext,
) -> None:
    payload = json.loads(
        format_requirement_context(context)
    )

    assert payload["evidence"] == [
        hit.evidence.model_dump(mode="json")
        for hit in context.evidence
    ]


def test_format_excludes_internal_metadata(
    context: RequirementRAGContext,
) -> None:
    payload = json.loads(
        format_requirement_context(context)
    )

    assert set(payload) == {
        "requirement",
        "evidence_status",
        "evidence",
    }

    for evidence in payload["evidence"]:
        assert "score" not in evidence
        assert "rank" not in evidence

    assert "candidate_id" not in payload
    assert "job_id" not in payload


def test_format_preserves_unicode_and_line_breaks(
    context: RequirementRAGContext,
) -> None:
    original = (
        'Developed APIs — including "Python" services.\n'
        "Deployment and monitoring."
    )

    context.evidence[0].evidence.text = original

    payload = json.loads(
        format_requirement_context(context)
    )

    assert payload["evidence"][0]["text"] == original


def test_format_empty_retrieval(
    context: RequirementRAGContext,
) -> None:
    empty = RequirementRAGContext(
        candidate_id=context.candidate_id,
        job_id=context.job_id,
        requirement=context.requirement,
        retrieval_method=context.retrieval_method,
        query_text=context.query_text,
        retrieved_count=0,
        max_evidence_chars=1000,
    )

    payload = json.loads(
        format_requirement_context(empty)
    )

    assert payload["evidence"] == []
    assert payload["evidence_status"] == (
        "no_retrieved_evidence"
    )


def test_format_empty_budget(
    context: RequirementRAGContext,
) -> None:
    empty = RequirementRAGContext(
        candidate_id=context.candidate_id,
        job_id=context.job_id,
        requirement=context.requirement,
        retrieval_method=context.retrieval_method,
        query_text=context.query_text,
        retrieved_count=3,
        budget_omitted_count=3,
        max_evidence_chars=1,
    )

    payload = json.loads(
        format_requirement_context(empty)
    )

    assert payload["evidence"] == []
    assert payload["evidence_status"] == (
        "no_evidence_within_budget"
    )


def test_resolve_valid_citations(
    context: RequirementRAGContext,
) -> None:
    resolved = resolve_context_citations(
        context,
        ["ev-001", "ev-003"],
    )

    assert resolved == [
        context.evidence[0].evidence,
        context.evidence[1].evidence,
    ]


def test_citation_order_is_preserved(
    context: RequirementRAGContext,
) -> None:
    resolved = resolve_context_citations(
        context,
        ["ev-003", "ev-001"],
    )

    assert [
        item.evidence_id
        for item in resolved
    ] == ["ev-003", "ev-001"]


@pytest.mark.parametrize(
    "evidence_id",
    [
        "ev-002",
        "unknown-evidence",
        "EV-001",
    ],
)
def test_unavailable_citations_are_rejected(
    context: RequirementRAGContext,
    evidence_id: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="Citation not found",
    ):
        resolve_context_citations(
            context,
            [evidence_id],
        )


@pytest.mark.parametrize(
    "evidence_id",
    ["", "   "],
)
def test_blank_citations_are_rejected(
    context: RequirementRAGContext,
    evidence_id: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="Citation evidence ID must not be blank",
    ):
        resolve_context_citations(
            context,
            [evidence_id],
        )


def test_duplicate_citations_are_rejected(
    context: RequirementRAGContext,
) -> None:
    with pytest.raises(
        ValueError,
        match="Duplicate citation evidence ID",
    ):
        resolve_context_citations(
            context,
            ["ev-001", "ev-001"],
        )


def test_empty_citations_are_allowed(
    context: RequirementRAGContext,
) -> None:
    assert resolve_context_citations(
        context,
        [],
    ) == []


def test_resolved_citation_does_not_modify_context(
    context: RequirementRAGContext,
) -> None:
    original = context.evidence[0].evidence.text

    resolved = resolve_context_citations(
        context,
        ["ev-001"],
    )

    resolved[0].text = "Modified citation."

    assert (
        context.evidence[0].evidence.text
        == original
    )


def test_duplicate_context_ids_are_rejected(
    context: RequirementRAGContext,
) -> None:
    context.evidence.append(
        context.evidence[0]
    )

    with pytest.raises(
        ValueError,
        match="Duplicate evidence IDs in requirement context",
    ):
        resolve_context_citations(
            context,
            ["ev-001"],
        )
