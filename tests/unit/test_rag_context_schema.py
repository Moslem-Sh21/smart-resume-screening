import pytest
from pydantic import ValidationError

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobRequirement
from resume_screening.schemas.rag_context import (
    JobRAGContext,
    RequirementRAGContext,
)
from resume_screening.schemas.retrieval import RetrievalHit


def make_hit(
    evidence_id: str = "ev-001",
    text: str = "Developed Python APIs.",
    rank: int = 1,
    score: float = 0.0327,
) -> RetrievalHit:
    return RetrievalHit(
        evidence=CandidateEvidence(
            evidence_id=evidence_id,
            section="experience",
            text=text,
            page=1,
        ),
        score=score,
        rank=rank,
    )


def make_context(
    evidence: list[RetrievalHit] | None = None,
    *,
    retrieved_count: int | None = None,
    duplicate_count: int = 0,
    budget_omitted_count: int = 0,
    max_evidence_chars: int = 1000,
    candidate_id: str = "candidate-001",
    job_id: str = "job-001",
    requirement_id: str = "req-001",
) -> RequirementRAGContext:
    hits = evidence if evidence is not None else []

    requirement = JobRequirement(
        requirement_id=requirement_id,
        description="Python development experience.",
        category="skill",
        importance="required",
    )

    return RequirementRAGContext(
        candidate_id=candidate_id,
        job_id=job_id,
        requirement=requirement,
        retrieval_method="hybrid_rrf",
        query_text=requirement.description,
        evidence=hits,
        retrieved_count=(
            retrieved_count
            if retrieved_count is not None
            else len(hits) + duplicate_count + budget_omitted_count
        ),
        duplicate_count=duplicate_count,
        budget_omitted_count=budget_omitted_count,
        max_evidence_chars=max_evidence_chars,
    )


def make_job_context(
    contexts: list[RequirementRAGContext],
) -> JobRAGContext:
    return JobRAGContext(
        candidate_id="candidate-001",
        job_id="job-001",
        job_title="ML Engineer",
        requirement_contexts=contexts,
    )


def test_valid_requirement_context() -> None:
    hit = make_hit()

    context = make_context([hit])

    assert context.status == "evidence_available"
    assert context.retrieved_count == 1
    assert context.evidence == [hit]

    assert context.used_evidence_chars == len(
        hit.evidence.text
    )

    assert context.evidence[0].evidence.page == 1
    assert context.evidence[0].rank == 1
    assert context.evidence[0].score == 0.0327


def test_no_retrieved_evidence() -> None:
    context = make_context()

    assert context.status == "no_retrieved_evidence"
    assert context.evidence == []
    assert context.retrieved_count == 0
    assert context.used_evidence_chars == 0


def test_no_evidence_within_budget() -> None:
    context = make_context(
        retrieved_count=2,
        budget_omitted_count=2,
        max_evidence_chars=10,
    )

    assert context.status == "no_evidence_within_budget"
    assert context.evidence == []
    assert context.used_evidence_chars == 0


def test_original_retrieval_ranks_are_preserved() -> None:
    context = make_context(
        [
            make_hit("ev-001", rank=1),
            make_hit("ev-003", rank=3),
        ],
        retrieved_count=3,
        budget_omitted_count=1,
    )

    assert [
        hit.rank for hit in context.evidence
    ] == [1, 3]


def test_exact_budget_boundary() -> None:
    hit = make_hit()

    context = make_context(
        [hit],
        max_evidence_chars=len(hit.evidence.text),
    )

    assert (
        context.used_evidence_chars
        == context.max_evidence_chars
    )


def test_evidence_exceeds_budget() -> None:
    hit = make_hit()

    with pytest.raises(
        ValidationError,
        match="Evidence exceeds the context budget",
    ):
        make_context(
            [hit],
            max_evidence_chars=len(hit.evidence.text) - 1,
        )


def test_zero_context_budget_is_invalid() -> None:
    with pytest.raises(ValidationError):
        make_context(max_evidence_chars=0)


@pytest.mark.parametrize(
    "retrieved_count",
    [0, 2, 3],
)
def test_inconsistent_evidence_counts(
    retrieved_count: int,
) -> None:
    with pytest.raises(
        ValidationError,
        match="Inconsistent evidence counts",
    ):
        make_context(
            [make_hit()],
            retrieved_count=retrieved_count,
        )


def test_duplicate_evidence_counts_are_supported() -> None:
    context = make_context(
        [make_hit()],
        retrieved_count=3,
        duplicate_count=1,
        budget_omitted_count=1,
    )

    assert context.duplicate_count == 1
    assert context.budget_omitted_count == 1
    assert context.retrieved_count == 3


def test_all_retrieved_passages_cannot_be_duplicates() -> None:
    with pytest.raises(
        ValidationError,
        match="At least one retrieved passage must be unique",
    ):
        make_context(
            retrieved_count=2,
            duplicate_count=2,
        )


def test_duplicate_context_evidence_ids() -> None:
    with pytest.raises(
        ValidationError,
        match="Duplicate context evidence IDs",
    ):
        make_context(
            [
                make_hit("ev-001", rank=1),
                make_hit("ev-001", rank=2),
            ],
        )


@pytest.mark.parametrize(
    "ranks",
    [(2, 1), (1, 1)],
)
def test_invalid_retrieval_order(
    ranks: tuple[int, int],
) -> None:
    with pytest.raises(
        ValidationError,
        match="Context evidence must preserve retrieval order",
    ):
        make_context(
            [
                make_hit("ev-001", rank=ranks[0]),
                make_hit("ev-002", rank=ranks[1]),
            ]
        )


def test_rank_exceeds_retrieved_count() -> None:
    with pytest.raises(
        ValidationError,
        match="Invalid original retrieval rank",
    ):
        make_context(
            [make_hit(rank=2)],
            retrieved_count=1,
        )


def test_non_finite_retrieval_score() -> None:
    hit = make_hit(score=float("inf"))

    with pytest.raises(
        ValidationError,
        match="Retrieval score must be finite",
    ):
        make_context([hit])


def test_blank_evidence_text() -> None:
    hit = make_hit(text="   ")

    with pytest.raises(
        ValidationError,
        match="Evidence text must not be blank",
    ):
        make_context([hit])


def test_blank_evidence_id() -> None:
    hit = make_hit(evidence_id="   ")

    with pytest.raises(
        ValidationError,
        match="Evidence ID must not be blank",
    ):
        make_context([hit])


@pytest.mark.parametrize(
    "field",
    [
        "candidate_id",
        "job_id",
        "retrieval_method",
        "query_text",
    ],
)
def test_blank_context_fields(field: str) -> None:
    data = make_context().model_dump()

    data[field] = "   "

    with pytest.raises(
        ValidationError,
        match="Context identifiers and text must not be blank",
    ):
        RequirementRAGContext.model_validate(data)


def test_context_serialization() -> None:
    context = make_context([make_hit()])

    data = context.model_dump()

    assert data["status"] == "evidence_available"

    assert data["used_evidence_chars"] == (
        context.used_evidence_chars
    )

    restored = RequirementRAGContext.model_validate_json(
        context.model_dump_json()
    )

    assert restored == context


def test_empty_job_context() -> None:
    job_context = make_job_context([])

    assert job_context.requirement_contexts == []
    assert job_context.total_evidence_chars == 0


def test_job_context_with_multiple_requirements() -> None:
    first = make_context(
        [make_hit("ev-001")],
        requirement_id="req-001",
    )

    second = make_context(
        [make_hit("ev-002")],
        requirement_id="req-002",
    )

    job_context = make_job_context(
        [first, second]
    )

    assert len(job_context.requirement_contexts) == 2

    assert job_context.total_evidence_chars == (
        first.used_evidence_chars
        + second.used_evidence_chars
    )


def test_candidate_id_mismatch() -> None:
    context = make_context(
        candidate_id="candidate-002"
    )

    with pytest.raises(
        ValidationError,
        match="Candidate ID mismatch",
    ):
        make_job_context([context])


def test_job_id_mismatch() -> None:
    context = make_context(
        job_id="job-002",
    )

    with pytest.raises(
        ValidationError,
        match="Job ID mismatch",
    ):
        make_job_context([context])


def test_duplicate_requirement_context() -> None:
    context = make_context()

    with pytest.raises(
        ValidationError,
        match="Duplicate requirement context",
    ):
        make_job_context(
            [context, context]
        )


def test_same_evidence_can_support_multiple_requirements() -> None:
    hit = make_hit()

    first = make_context(
        [hit],
        requirement_id="req-001",
    )

    second = make_context(
        [hit],
        requirement_id="req-002",
    )

    job_context = make_job_context(
        [first, second]
    )

    assert len(job_context.requirement_contexts) == 2

    assert job_context.total_evidence_chars == (
        2 * len(hit.evidence.text)
    )


def test_inconsistent_evidence_across_requirements() -> None:
    first = make_context(
        [
            make_hit(
                "ev-001",
                "Developed Python APIs.",
            ),
        ],
        requirement_id="req-001",
    )

    second = make_context(
        [
            make_hit(
                "ev-001",
                "Managed financial records.",
            ),
        ],
        requirement_id="req-002",
    )

    with pytest.raises(
        ValidationError,
        match="Inconsistent evidence for the same evidence ID",
    ):
        make_job_context(
            [first, second]
        )


def test_job_context_serialization() -> None:
    context = make_job_context(
        [make_context([make_hit()])]
    )

    restored = JobRAGContext.model_validate_json(
        context.model_dump_json()
    )

    assert restored == context
