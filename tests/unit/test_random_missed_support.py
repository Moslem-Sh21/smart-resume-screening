from itertools import permutations

import pytest

from resume_screening.schemas.graded_retrieval_evaluation import (
    GradedRetrievalBenchmarkCase,
)
from resume_screening.services.graded_retrieval_evaluation import (
    evaluate_graded_ranking,
    expected_random_metrics,
)
from resume_screening.services.requirement_benchmark_runner import (
    summarize_metrics,
)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_random_missed_support_probability(k: int) -> None:
    case = GradedRetrievalBenchmarkCase(
        candidate_id="C01",
        job_id="J01",
        requirement_id="r1",
        grades={
            "e1": 3,
            "e2": 0,
            "e3": 1,
            "e4": 0,
        },
    )

    analytical = summarize_metrics(
        [expected_random_metrics(case, k)],
        k=k,
        analytical_random=True,
    )

    rankings = list(permutations(case.grades))

    missed = 0

    for ranking in rankings:
        result = evaluate_graded_ranking(
            case,
            list(ranking),
            k,
        )

        if result.recall_at_k == 0:
            missed += 1

    expected = missed / len(rankings)

    assert analytical.missed_support_rate == pytest.approx(
        expected
    )
