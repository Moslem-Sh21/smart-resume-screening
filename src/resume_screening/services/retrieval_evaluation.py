from resume_screening.schemas.retrieval import (
    RequirementRetrievalResult,
)
from resume_screening.schemas.retrieval_evaluation import (
    RequirementRetrievalMetrics,
    RetrievalBenchmarkCase,
    RetrievalEvaluationSummary,
)


def evaluate_requirement_retrieval(
    result: RequirementRetrievalResult,
    benchmark: RetrievalBenchmarkCase,
    k: int,
) -> RequirementRetrievalMetrics:
    if k < 1:
        raise ValueError(
            "k must be at least 1."
        )

    if (
        result.requirement_id
        != benchmark.requirement_id
    ):
        raise ValueError(
            "Result and benchmark requirement IDs "
            "must match."
        )

    relevant_ids = set(
        benchmark.relevant_evidence_ids
    )

    top_hits = result.hits[:k]

    retrieved_ids = [
        hit.evidence.evidence_id
        for hit in top_hits
    ]

    relevant_retrieved = sum(
        evidence_id in relevant_ids
        for evidence_id in retrieved_ids
    )

    precision_at_k = (
        relevant_retrieved / k
    )

    recall_at_k = (
        relevant_retrieved
        / len(relevant_ids)
    )

    reciprocal_rank_at_k = 0.0

    for rank, evidence_id in enumerate(
        retrieved_ids,
        start=1,
    ):
        if evidence_id in relevant_ids:
            reciprocal_rank_at_k = (
                1.0 / rank
            )
            break

    return RequirementRetrievalMetrics(
        requirement_id=result.requirement_id,
        k=k,
        precision_at_k=precision_at_k,
        recall_at_k=recall_at_k,
        reciprocal_rank_at_k=(
            reciprocal_rank_at_k
        ),
    )


def evaluate_retrieval_results(
    results: list[
        RequirementRetrievalResult
    ],
    benchmarks: list[
        RetrievalBenchmarkCase
    ],
    k: int,
) -> RetrievalEvaluationSummary:
    if k < 1:
        raise ValueError(
            "k must be at least 1."
        )

    results_by_requirement = {
        result.requirement_id: result
        for result in results
    }

    requirement_metrics: list[
        RequirementRetrievalMetrics
    ] = []

    for benchmark in benchmarks:
        result = results_by_requirement.get(
            benchmark.requirement_id
        )

        if result is None:
            raise ValueError(
                "Missing retrieval result for "
                f"{benchmark.requirement_id}."
            )

        metrics = (
            evaluate_requirement_retrieval(
                result=result,
                benchmark=benchmark,
                k=k,
            )
        )

        requirement_metrics.append(
            metrics
        )

    if not requirement_metrics:
        return RetrievalEvaluationSummary(
            k=k,
            evaluated_requirements=0,
        )

    count = len(
        requirement_metrics
    )

    mean_precision = sum(
        metric.precision_at_k
        for metric in requirement_metrics
    ) / count

    mean_recall = sum(
        metric.recall_at_k
        for metric in requirement_metrics
    ) / count

    mean_reciprocal_rank = sum(
        metric.reciprocal_rank_at_k
        for metric in requirement_metrics
    ) / count

    return RetrievalEvaluationSummary(
        k=k,
        evaluated_requirements=count,
        mean_precision_at_k=mean_precision,
        mean_recall_at_k=mean_recall,
        mean_reciprocal_rank_at_k=(
            mean_reciprocal_rank
        ),
        requirement_metrics=(
            requirement_metrics
        ),
    )
