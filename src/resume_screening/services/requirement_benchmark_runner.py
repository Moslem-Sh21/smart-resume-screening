from collections.abc import Callable
from dataclasses import dataclass
from math import comb
from statistics import mean
from time import perf_counter
from typing import Protocol

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.graded_retrieval_evaluation import (
    GradedRetrievalBenchmarkCase,
    GradedRetrievalMetrics,
    RelevanceGrade,
)
from resume_screening.schemas.job import JobRequirement
from resume_screening.schemas.retrieval import RequirementRetrievalResult
from resume_screening.services.graded_metric_aggregation import (
    GradedEvaluationSummary,
    aggregate_graded_metrics,
)
from resume_screening.services.graded_retrieval_evaluation import (
    evaluate_graded_ranking,
    expected_random_metrics,
)
from resume_screening.services.requirement_benchmark import BenchmarkItem


class EvidenceRetriever(Protocol):
    def retrieve(
        self,
        requirement: JobRequirement,
        top_k: int = 5,
    ) -> RequirementRetrievalResult:
        ...


RetrieverFactory = Callable[
    [list[CandidateEvidence]],
    EvidenceRetriever,
]


@dataclass
class BenchmarkRun:
    summaries: dict[int, GradedEvaluationSummary]
    strict_summaries: dict[int, GradedEvaluationSummary]

    case_metrics: dict[int, list[GradedRetrievalMetrics]]

    index_build_seconds: float | None
    mean_query_latency_ms: float | None
    total_query_seconds: float | None


def make_strict_case(
    case: GradedRetrievalBenchmarkCase,
) -> GradedRetrievalBenchmarkCase:
    grades: dict[str, RelevanceGrade] = {}

    for evidence_id, grade in case.grades.items():
        grades[evidence_id] = 3 if grade == 3 else 0

    return GradedRetrievalBenchmarkCase(
        candidate_id=case.candidate_id,
        job_id=case.job_id,
        requirement_id=case.requirement_id,
        grades=grades,
    )


def summarize_metrics(
    metrics: list[GradedRetrievalMetrics],
    k: int,
    analytical_random: bool = False,
) -> GradedEvaluationSummary:
    summary = aggregate_graded_metrics(metrics, k)

    if analytical_random:
        miss_probabilities: list[float] = []

        for item in metrics:
            n = item.available_evidence
            r = item.relevant_evidence

            if r == 0:
                continue

            m = min(k, n)

            probability = comb(n - r, m) / comb(n, m)

            miss_probabilities.append(probability)

        summary.missed_support_rate = (
            mean(miss_probabilities)
            if miss_probabilities
            else None
        )

    return summary


def run_requirement_benchmark(
    items: list[BenchmarkItem],
    retriever_factory: RetrieverFactory | None = None,
    cutoffs: tuple[int, ...] = (1, 3, 5),
) -> BenchmarkRun:
    if not items:
        raise ValueError("Benchmark must not be empty.")

    if not cutoffs or any(k < 1 for k in cutoffs):
        raise ValueError("Invalid retrieval cutoffs.")

    if len(set(cutoffs)) != len(cutoffs):
        raise ValueError("Duplicate retrieval cutoffs.")

    max_k = max(cutoffs)
    analytical_random = retriever_factory is None

    metrics: dict[int, list[GradedRetrievalMetrics]] = {
        k: [] for k in cutoffs
    }

    strict_metrics: dict[int, list[GradedRetrievalMetrics]] = {
        k: [] for k in cutoffs
    }

    retrievers: dict[str, EvidenceRetriever] = {}

    indexed_evidence: dict[
        str, list[CandidateEvidence]
    ] = {}

    index_seconds = 0.0
    query_seconds: list[float] = []

    for item in items:
        candidate_id = item.case.candidate_id

        strict_case = make_strict_case(item.case)

        if retriever_factory is None:
            for k in cutoffs:
                metrics[k].append(
                    expected_random_metrics(item.case, k)
                )

                strict_metrics[k].append(
                    expected_random_metrics(strict_case, k)
                )

            continue

        if candidate_id not in retrievers:
            start = perf_counter()

            retrievers[candidate_id] = retriever_factory(
                item.evidence
            )

            index_seconds += perf_counter() - start

            indexed_evidence[candidate_id] = item.evidence

        elif indexed_evidence[candidate_id] != item.evidence:
            raise ValueError("Inconsistent candidate evidence.")

        retriever = retrievers[candidate_id]

        start = perf_counter()

        result = retriever.retrieve(
            item.requirement,
            top_k=max_k,
        )

        query_seconds.append(
            perf_counter() - start
        )

        if result.requirement_id != item.case.requirement_id:
            raise ValueError("Retrieval requirement ID mismatch.")

        if len(result.hits) > max_k:
            raise ValueError("Retriever exceeded requested cutoff.")

        retrieved_ids = [
            hit.evidence.evidence_id
            for hit in result.hits
        ]

        for k in cutoffs:
            metrics[k].append(
                evaluate_graded_ranking(
                    item.case,
                    retrieved_ids,
                    k,
                )
            )

            strict_metrics[k].append(
                evaluate_graded_ranking(
                    strict_case,
                    retrieved_ids,
                    k,
                )
            )

    return BenchmarkRun(
        summaries={
            k: summarize_metrics(
                metrics[k], k, analytical_random
            )
            for k in cutoffs
        },
        strict_summaries={
            k: summarize_metrics(
                strict_metrics[k], k, analytical_random
            )
            for k in cutoffs
        },
        case_metrics=metrics,
        index_build_seconds=(
            index_seconds
            if retriever_factory is not None
            else None
        ),
        mean_query_latency_ms=(
            mean(query_seconds) * 1000
            if query_seconds
            else None
        ),
        total_query_seconds=(
            sum(query_seconds)
            if query_seconds
            else None
        ),
    )
