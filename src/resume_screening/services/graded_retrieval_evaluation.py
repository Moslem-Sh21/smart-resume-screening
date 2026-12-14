from math import comb, fsum, log2

from resume_screening.schemas.graded_retrieval_evaluation import (
    GradedRetrievalBenchmarkCase,
    GradedRetrievalMetrics,
)

RELEVANCE_THRESHOLD = 2

GRADE_GAINS = {
    0: 0,
    1: 0,
    2: 1,
    3: 3,
}


def discounted_cumulative_gain(
    grades: list[int],
    k: int,
) -> float:
    if k < 1:
        raise ValueError("k must be at least 1.")

    if any(grade not in GRADE_GAINS for grade in grades):
        raise ValueError("Invalid relevance grade.")

    return fsum(
        GRADE_GAINS[grade] / log2(rank + 1)
        for rank, grade in enumerate(
            grades[:k],
            start=1,
        )
    )


def evaluate_graded_ranking(
    case: GradedRetrievalBenchmarkCase,
    retrieved_ids: list[str],
    k: int,
) -> GradedRetrievalMetrics:
    if k < 1:
        raise ValueError("k must be at least 1.")

    if len(retrieved_ids) != len(set(retrieved_ids)):
        raise ValueError("Duplicate retrieved evidence IDs.")

    unknown_ids = set(retrieved_ids) - set(case.grades)

    if unknown_ids:
        raise ValueError(
            f"Unknown evidence IDs: {sorted(unknown_ids)}"
        )

    top_ids = retrieved_ids[:k]

    retrieved_grades = [
        case.grades[evidence_id]
        for evidence_id in top_ids
    ]

    all_grades: list[int] = [
        grade for grade in case.grades.values()
    ]

    relevant_count = sum(
        grade >= RELEVANCE_THRESHOLD
        for grade in all_grades
    )

    relevant_retrieved = sum(
        grade >= RELEVANCE_THRESHOLD
        for grade in retrieved_grades
    )

    precision = relevant_retrieved / k

    recall = (
        relevant_retrieved / relevant_count
        if relevant_count
        else None
    )

    reciprocal_rank = next(
        (
            1.0 / rank
            for rank, grade in enumerate(
                retrieved_grades,
                start=1,
            )
            if grade >= RELEVANCE_THRESHOLD
        ),
        0.0,
    )

    dcg = discounted_cumulative_gain(
        retrieved_grades,
        k,
    )

    ideal_dcg = discounted_cumulative_gain(
        sorted(all_grades, reverse=True),
        k,
    )

    ndcg = dcg / ideal_dcg if ideal_dcg else None

    return GradedRetrievalMetrics(
        candidate_id=case.candidate_id,
        job_id=case.job_id,
        requirement_id=case.requirement_id,
        k=k,
        available_evidence=len(all_grades),
        relevant_evidence=relevant_count,
        returned_count=len(top_ids),
        precision_at_k=precision,
        recall_at_k=recall,
        reciprocal_rank_at_k=reciprocal_rank,
        ndcg_at_k=ndcg,
    )


def expected_random_metrics(
    case: GradedRetrievalBenchmarkCase,
    k: int,
) -> GradedRetrievalMetrics:
    if k < 1:
        raise ValueError("k must be at least 1.")

    grades: list[int] = [
        grade for grade in case.grades.values()
    ]

    n = len(grades)

    r = sum(
        grade >= RELEVANCE_THRESHOLD
        for grade in grades
    )

    m = min(k, n)

    expected_hits = m * r / n

    precision = expected_hits / k

    recall = (
        expected_hits / r
        if r
        else None
    )

    reciprocal_rank = 0.0

    if r:
        denominator = comb(n, r)

        reciprocal_rank = fsum(
            comb(n - rank, r - 1)
            / denominator
            / rank
            for rank in range(1, m + 1)
        )

    mean_gain = fsum(
        GRADE_GAINS[grade]
        for grade in grades
    ) / n

    expected_dcg = mean_gain * fsum(
        1.0 / log2(rank + 1)
        for rank in range(1, m + 1)
    )

    ideal_dcg = discounted_cumulative_gain(
        sorted(grades, reverse=True),
        k,
    )

    ndcg = (
        min(1.0, expected_dcg / ideal_dcg)
        if ideal_dcg
        else None
    )

    return GradedRetrievalMetrics(
        candidate_id=case.candidate_id,
        job_id=case.job_id,
        requirement_id=case.requirement_id,
        k=k,
        available_evidence=n,
        relevant_evidence=r,
        returned_count=m,
        precision_at_k=precision,
        recall_at_k=recall,
        reciprocal_rank_at_k=reciprocal_rank,
        ndcg_at_k=ndcg,
    )
