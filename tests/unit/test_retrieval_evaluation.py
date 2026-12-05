import pytest

from resume_screening.schemas.evidence import (
    CandidateEvidence,
)
from resume_screening.schemas.retrieval import (
    RequirementRetrievalResult,
    RetrievalHit,
)
from resume_screening.schemas.retrieval_evaluation import (
    RetrievalBenchmarkCase,
)
from resume_screening.services.retrieval_evaluation import (
    evaluate_requirement_retrieval,
    evaluate_retrieval_results,
)


def make_hit(
    evidence_id: str,
    rank: int,
) -> RetrievalHit:
    return RetrievalHit(
        evidence=CandidateEvidence(
            evidence_id=evidence_id,
            section="experience",
            text=f"Evidence {evidence_id}",
        ),
        score=float(10 - rank),
        rank=rank,
    )


def test_precision_recall_and_rr_at_k() -> None:
    result = RequirementRetrievalResult(
        requirement_id="req-001",
        query_text="Python PyTorch",
        hits=[
            make_hit("ev-001", 1),
            make_hit("ev-003", 2),
            make_hit("ev-004", 3),
        ],
    )

    benchmark = RetrievalBenchmarkCase(
        requirement_id="req-001",
        relevant_evidence_ids=[
            "ev-001",
            "ev-004",
        ],
    )

    metrics = (
        evaluate_requirement_retrieval(
            result=result,
            benchmark=benchmark,
            k=3,
        )
    )

    assert metrics.precision_at_k == pytest.approx(
        2 / 3
    )

    assert metrics.recall_at_k == 1.0

    assert (
        metrics.reciprocal_rank_at_k
        == 1.0
    )


def test_reciprocal_rank_uses_first_relevant_hit() -> None:
    result = RequirementRetrievalResult(
        requirement_id="req-001",
        query_text="PyTorch",
        hits=[
            make_hit("ev-009", 1),
            make_hit("ev-001", 2),
            make_hit("ev-004", 3),
        ],
    )

    benchmark = RetrievalBenchmarkCase(
        requirement_id="req-001",
        relevant_evidence_ids=[
            "ev-001",
            "ev-004",
        ],
    )

    metrics = (
        evaluate_requirement_retrieval(
            result=result,
            benchmark=benchmark,
            k=3,
        )
    )

    assert (
        metrics.reciprocal_rank_at_k
        == 0.5
    )


def test_relevant_hit_beyond_k_is_not_counted() -> None:
    result = RequirementRetrievalResult(
        requirement_id="req-001",
        query_text="Docker",
        hits=[
            make_hit("ev-009", 1),
            make_hit("ev-008", 2),
            make_hit("ev-001", 3),
        ],
    )

    benchmark = RetrievalBenchmarkCase(
        requirement_id="req-001",
        relevant_evidence_ids=[
            "ev-001",
        ],
    )

    metrics = (
        evaluate_requirement_retrieval(
            result=result,
            benchmark=benchmark,
            k=2,
        )
    )

    assert metrics.precision_at_k == 0
    assert metrics.recall_at_k == 0

    assert (
        metrics.reciprocal_rank_at_k
        == 0
    )


def test_precision_uses_k_as_denominator() -> None:
    result = RequirementRetrievalResult(
        requirement_id="req-001",
        query_text="Python",
        hits=[
            make_hit("ev-001", 1),
        ],
    )

    benchmark = RetrievalBenchmarkCase(
        requirement_id="req-001",
        relevant_evidence_ids=[
            "ev-001",
        ],
    )

    metrics = (
        evaluate_requirement_retrieval(
            result=result,
            benchmark=benchmark,
            k=5,
        )
    )

    assert metrics.precision_at_k == 0.2
    assert metrics.recall_at_k == 1.0


def test_requirement_ids_must_match() -> None:
    result = RequirementRetrievalResult(
        requirement_id="req-001",
        query_text="Python",
    )

    benchmark = RetrievalBenchmarkCase(
        requirement_id="req-002",
        relevant_evidence_ids=[
            "ev-001",
        ],
    )

    with pytest.raises(
        ValueError,
        match="requirement IDs must match",
    ):
        evaluate_requirement_retrieval(
            result=result,
            benchmark=benchmark,
            k=3,
        )


def test_aggregate_retrieval_metrics() -> None:
    results = [
        RequirementRetrievalResult(
            requirement_id="req-001",
            query_text="Python",
            hits=[
                make_hit("ev-001", 1),
            ],
        ),
        RequirementRetrievalResult(
            requirement_id="req-002",
            query_text="Docker",
            hits=[
                make_hit("ev-009", 1),
                make_hit("ev-002", 2),
            ],
        ),
    ]

    benchmarks = [
        RetrievalBenchmarkCase(
            requirement_id="req-001",
            relevant_evidence_ids=[
                "ev-001",
            ],
        ),
        RetrievalBenchmarkCase(
            requirement_id="req-002",
            relevant_evidence_ids=[
                "ev-002",
            ],
        ),
    ]

    summary = evaluate_retrieval_results(
        results=results,
        benchmarks=benchmarks,
        k=2,
    )

    assert summary.evaluated_requirements == 2

    assert (
        summary.mean_precision_at_k
        == 0.5
    )

    assert (
        summary.mean_recall_at_k
        == 1.0
    )

    assert (
        summary.mean_reciprocal_rank_at_k
        == 0.75
    )


def test_empty_benchmark_returns_empty_summary() -> None:
    summary = evaluate_retrieval_results(
        results=[],
        benchmarks=[],
        k=3,
    )

    assert summary.evaluated_requirements == 0

    assert (
        summary.mean_precision_at_k
        is None
    )

    assert (
        summary.mean_recall_at_k
        is None
    )

    assert (
        summary.mean_reciprocal_rank_at_k
        is None
    )
