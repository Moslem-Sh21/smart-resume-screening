import numpy as np
import pytest
from numpy.typing import NDArray

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.graded_retrieval_evaluation import (
    GradedRetrievalBenchmarkCase,
)
from resume_screening.schemas.job import JobRequirement
from resume_screening.schemas.retrieval import (
    RequirementRetrievalResult,
    RetrievalHit,
)
from resume_screening.services.nli_benchmark_runner import (
    ScoredBenchmarkRun,
    collect_scored_cases,
    evaluate_threshold,
)
from resume_screening.services.requirement_benchmark import (
    BenchmarkItem,
)
from resume_screening.services.requirement_benchmark_runner import (
    run_requirement_benchmark,
)


class FakeRetriever:
    def __init__(
        self,
        evidence: list[CandidateEvidence],
        query_calls: list[tuple[str, int]],
    ) -> None:
        self.evidence = evidence
        self.query_calls = query_calls

    def retrieve(
        self,
        requirement: JobRequirement,
        top_k: int = 5,
    ) -> RequirementRetrievalResult:
        self.query_calls.append(
            (requirement.requirement_id, top_k)
        )

        return RequirementRetrievalResult(
            requirement_id=requirement.requirement_id,
            query_text=requirement.description,
            hits=[
                RetrievalHit(
                    evidence=evidence,
                    score=1.0,
                    rank=rank,
                )
                for rank, evidence in enumerate(
                    self.evidence[:top_k],
                    start=1,
                )
            ],
        )


class TestHarness:
    __test__ = False

    def __init__(self) -> None:
        self.factory_calls = 0
        self.query_calls: list[tuple[str, int]] = []
        self.scorer_calls: list[list[tuple[str, str]]] = []

    def factory(
        self,
        evidence: list[CandidateEvidence],
    ) -> FakeRetriever:
        self.factory_calls += 1

        return FakeRetriever(
            evidence,
            self.query_calls,
        )

    def scorer(
        self,
        pairs: list[tuple[str, str]],
    ) -> NDArray[np.float32]:
        self.scorer_calls.append(list(pairs))

        scores = []

        for premise, hypothesis in pairs:
            if hypothesis == "Python development":
                if premise == "Developed Python scripts.":
                    scores.append([0.875, 0.125, 0.0])
                elif premise == "Built backend services.":
                    scores.append([0.125, 0.875, 0.0])
                else:
                    scores.append([0.0, 1.0, 0.0])
            else:
                scores.append([0.0625, 0.9375, 0.0])

        return np.asarray(scores, dtype=np.float32)


@pytest.fixture
def items() -> list[BenchmarkItem]:
    evidence = [
        CandidateEvidence(
            evidence_id="ev-001",
            section="experience",
            text="Developed Python scripts.",
        ),
        CandidateEvidence(
            evidence_id="ev-002",
            section="experience",
            text="Built backend services.",
        ),
        CandidateEvidence(
            evidence_id="ev-003",
            section="experience",
            text="Managed accounting records.",
        ),
    ]

    python_requirement = JobRequirement(
        requirement_id="req-001",
        description="Python development",
        category="skill",
        importance="required",
    )

    aws_requirement = JobRequirement(
        requirement_id="req-002",
        description="AWS development",
        category="skill",
        importance="required",
    )

    return [
        BenchmarkItem(
            case=GradedRetrievalBenchmarkCase(
                candidate_id="candidate-001",
                job_id="job-001",
                requirement_id="req-001",
                grades={
                    "ev-001": 3,
                    "ev-002": 2,
                    "ev-003": 0,
                },
            ),
            requirement=python_requirement,
            evidence=evidence,
        ),
        BenchmarkItem(
            case=GradedRetrievalBenchmarkCase(
                candidate_id="candidate-001",
                job_id="job-001",
                requirement_id="req-002",
                grades={
                    "ev-001": 0,
                    "ev-002": 0,
                    "ev-003": 0,
                },
            ),
            requirement=aws_requirement,
            evidence=evidence,
        ),
    ]


@pytest.fixture
def harness() -> TestHarness:
    return TestHarness()


@pytest.fixture
def scored_run(
    items: list[BenchmarkItem],
    harness: TestHarness,
) -> ScoredBenchmarkRun:
    return collect_scored_cases(
        items,
        harness.factory,
        scorer=harness.scorer,
        verification_depth=5,
    )


def test_collect_scored_cases(
    scored_run: ScoredBenchmarkRun,
    harness: TestHarness,
) -> None:
    assert len(scored_run.cases) == 2
    assert scored_run.verification_depth == 5

    assert harness.factory_calls == 1

    assert harness.query_calls == [
        ("req-001", 5),
        ("req-002", 5),
    ]

    assert len(harness.scorer_calls) == 2
    assert len(harness.scorer_calls[0]) == 3
    assert len(harness.scorer_calls[1]) == 3

    assert scored_run.index_build_seconds >= 0
    assert scored_run.hybrid_query_seconds >= 0
    assert scored_run.verification_seconds >= 0


def test_premise_hypothesis_order(
    scored_run: ScoredBenchmarkRun,
    harness: TestHarness,
) -> None:
    assert len(scored_run.cases) == 2

    assert harness.scorer_calls[0][0] == (
        "Developed Python scripts.",
        "Python development",
    )


def test_threshold_zero_matches_baseline(
    items: list[BenchmarkItem],
    scored_run: ScoredBenchmarkRun,
) -> None:
    harness = TestHarness()

    baseline = run_requirement_benchmark(
        items,
        retriever_factory=harness.factory,
        cutoffs=(1, 3, 5),
    )

    result = evaluate_threshold(
        scored_run,
        threshold=0.0,
    )

    assert result.retrieval.summaries == baseline.summaries

    assert (
        result.retrieval.strict_summaries
        == baseline.strict_summaries
    )

    assert (
        result.retrieval.case_metrics
        == baseline.case_metrics
    )


def test_primary_verification_metrics(
    scored_run: ScoredBenchmarkRun,
) -> None:
    result = evaluate_threshold(
        scored_run,
        threshold=0.5,
    )

    metrics = result.primary_verification

    assert metrics.true_positive == 1
    assert metrics.false_positive == 0
    assert metrics.true_negative == 4
    assert metrics.false_negative == 1

    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.f1 == pytest.approx(2 / 3)


def test_strict_verification_metrics(
    scored_run: ScoredBenchmarkRun,
) -> None:
    result = evaluate_threshold(
        scored_run,
        threshold=0.5,
    )

    metrics = result.strict_verification

    assert metrics.true_positive == 1
    assert metrics.false_positive == 0
    assert metrics.true_negative == 5
    assert metrics.false_negative == 0

    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.f1 == pytest.approx(1.0)


def test_unsupported_return_rate(
    scored_run: ScoredBenchmarkRun,
) -> None:
    baseline = evaluate_threshold(
        scored_run,
        threshold=0.0,
    )

    verified = evaluate_threshold(
        scored_run,
        threshold=0.5,
    )

    assert (
        baseline.retrieval.summaries[3].unsupported_return_rate
        == 1.0
    )

    assert (
        verified.retrieval.summaries[3].unsupported_return_rate
        == 0.0
    )


def test_recall_tradeoff(
    scored_run: ScoredBenchmarkRun,
) -> None:
    baseline = evaluate_threshold(
        scored_run,
        threshold=0.0,
    )

    verified = evaluate_threshold(
        scored_run,
        threshold=0.5,
    )

    assert (
        baseline.retrieval.summaries[3].mean_recall_at_k
        == 1.0
    )

    assert (
        verified.retrieval.summaries[3].mean_recall_at_k
        == 0.5
    )


def test_all_evidence_rejected(
    scored_run: ScoredBenchmarkRun,
) -> None:
    result = evaluate_threshold(
        scored_run,
        threshold=1.0,
    )

    metrics = result.primary_verification
    summary = result.retrieval.summaries[3]

    assert metrics.true_positive == 0
    assert metrics.false_positive == 0
    assert metrics.false_negative == 2

    assert metrics.precision is None
    assert metrics.recall == 0.0
    assert metrics.f1 == 0.0

    assert summary.unsupported_return_rate == 0.0
    assert summary.missed_support_rate == 1.0
    assert summary.mean_returned_count == 0.0


def test_threshold_boundary_is_inclusive(
    scored_run: ScoredBenchmarkRun,
) -> None:
    result = evaluate_threshold(
        scored_run,
        threshold=0.875,
    )

    assert result.primary_verification.true_positive == 1


def test_threshold_sweep_reuses_scores(
    scored_run: ScoredBenchmarkRun,
    harness: TestHarness,
) -> None:
    for threshold in (0.0, 0.1, 0.3, 0.5, 0.9, 1.0):
        evaluate_threshold(
            scored_run,
            threshold=threshold,
        )

    assert harness.factory_calls == 1
    assert len(harness.query_calls) == 2
    assert len(harness.scorer_calls) == 2


def test_verification_metrics_use_retrieved_pool(
    items: list[BenchmarkItem],
    harness: TestHarness,
) -> None:
    scored_run = collect_scored_cases(
        items,
        harness.factory,
        scorer=harness.scorer,
        verification_depth=1,
    )

    result = evaluate_threshold(
        scored_run,
        threshold=0.0,
        cutoffs=(1,),
    )

    assert result.primary_verification.true_positive == 1
    assert result.primary_verification.false_positive == 1
    assert result.primary_verification.false_negative == 0

    assert result.primary_verification.recall == 1.0
    assert result.retrieval.summaries[1].mean_recall_at_k == 0.5


def test_custom_formatters(
    items: list[BenchmarkItem],
    harness: TestHarness,
) -> None:
    collect_scored_cases(
        items,
        harness.factory,
        scorer=harness.scorer,
        premise_formatter=lambda evidence: (
            f"Resume: {evidence.text}"
        ),
        hypothesis_formatter=lambda requirement: (
            f"Requirement: {requirement.description}"
        ),
    )

    assert harness.scorer_calls[0][0] == (
        "Resume: Developed Python scripts.",
        "Requirement: Python development",
    )


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_threshold(
    scored_run: ScoredBenchmarkRun,
    threshold: float,
) -> None:
    with pytest.raises(ValueError):
        evaluate_threshold(
            scored_run,
            threshold=threshold,
        )


@pytest.mark.parametrize(
    "cutoffs",
    [(), (0,), (1, 1), (6,)],
)
def test_invalid_cutoffs(
    scored_run: ScoredBenchmarkRun,
    cutoffs: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError):
        evaluate_threshold(
            scored_run,
            threshold=0.5,
            cutoffs=cutoffs,
        )


def test_empty_benchmark(
    harness: TestHarness,
) -> None:
    with pytest.raises(ValueError):
        collect_scored_cases(
            [],
            harness.factory,
            scorer=harness.scorer,
        )


def test_duplicate_benchmark_case(
    items: list[BenchmarkItem],
    harness: TestHarness,
) -> None:
    with pytest.raises(ValueError):
        collect_scored_cases(
            [items[0], items[0]],
            harness.factory,
            scorer=harness.scorer,
        )


def test_invalid_verification_depth(
    items: list[BenchmarkItem],
    harness: TestHarness,
) -> None:
    with pytest.raises(ValueError):
        collect_scored_cases(
            items,
            harness.factory,
            scorer=harness.scorer,
            verification_depth=0,
        )
