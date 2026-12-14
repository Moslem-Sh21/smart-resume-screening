from dataclasses import dataclass
from statistics import mean

from resume_screening.schemas.graded_retrieval_evaluation import (
    GradedRetrievalMetrics,
)


@dataclass
class GradedEvaluationSummary:
    k: int

    total_cases: int
    cases_with_support: int
    cases_without_support: int

    mean_precision_at_k: float | None
    mean_recall_at_k: float | None
    mean_reciprocal_rank_at_k: float | None
    mean_ndcg_at_k: float | None

    mean_returned_count: float | None

    unsupported_return_rate: float | None
    mean_unsupported_returned_count: float | None

    missed_support_rate: float | None


def mean_or_none(
    values: list[float],
) -> float | None:
    return mean(values) if values else None


def aggregate_graded_metrics(
    metrics: list[GradedRetrievalMetrics],
    k: int,
) -> GradedEvaluationSummary:
    if k < 1:
        raise ValueError("k must be at least 1.")

    if any(item.k != k for item in metrics):
        raise ValueError("Inconsistent retrieval cutoffs.")

    keys = {
        (
            item.candidate_id,
            item.job_id,
            item.requirement_id,
        )
        for item in metrics
    }

    if len(keys) != len(metrics):
        raise ValueError("Duplicate evaluation cases.")

    supported = [
        item
        for item in metrics
        if item.relevant_evidence > 0
    ]

    unsupported = [
        item
        for item in metrics
        if item.relevant_evidence == 0
    ]

    unsupported_return_rate = (
        sum(
            item.returned_count > 0
            for item in unsupported
        ) / len(unsupported)
        if unsupported
        else None
    )

    missed_support_rate = (
        sum(
            item.recall_at_k == 0
            for item in supported
        ) / len(supported)
        if supported
        else None
    )

    return GradedEvaluationSummary(
        k=k,
        total_cases=len(metrics),
        cases_with_support=len(supported),
        cases_without_support=len(unsupported),
        mean_precision_at_k=mean_or_none([
            item.precision_at_k
            for item in supported
        ]),
        mean_recall_at_k=mean_or_none([
            item.recall_at_k
            for item in supported
            if item.recall_at_k is not None
        ]),
        mean_reciprocal_rank_at_k=mean_or_none([
            item.reciprocal_rank_at_k
            for item in supported
        ]),
        mean_ndcg_at_k=mean_or_none([
            item.ndcg_at_k
            for item in supported
            if item.ndcg_at_k is not None
        ]),
        mean_returned_count=mean_or_none([
            float(item.returned_count)
            for item in metrics
        ]),
        unsupported_return_rate=unsupported_return_rate,
        mean_unsupported_returned_count=mean_or_none([
            float(item.returned_count)
            for item in unsupported
        ]),
        missed_support_rate=missed_support_rate,
    )
