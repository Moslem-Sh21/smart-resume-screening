from itertools import permutations
from math import log2
from statistics import mean

import pytest

from resume_screening.schemas.graded_retrieval_evaluation import (
    GradedRetrievalBenchmarkCase,
)
from resume_screening.services.graded_retrieval_evaluation import (
    discounted_cumulative_gain,
    evaluate_graded_ranking,
    expected_random_metrics,
)


def make_case() -> GradedRetrievalBenchmarkCase:
    return GradedRetrievalBenchmarkCase(
        candidate_id="C01",
        job_id="J01",
        requirement_id="req-001",
        grades={
            "e1": 3,
            "e2": 2,
            "e3": 1,
            "e4": 0,
        },
    )


def test_dcg_gain_mapping() -> None:
    result = discounted_cumulative_gain(
        [3, 2, 1, 0],
        k=4,
    )

    assert result == pytest.approx(
        3 + 1 / log2(3)
    )


def test_ideal_ranking() -> None:
    result = evaluate_graded_ranking(
        make_case(),
        ["e1", "e2", "e3", "e4"],
        k=3,
    )

    assert result.precision_at_k == pytest.approx(2 / 3)
    assert result.recall_at_k == 1.0
    assert result.reciprocal_rank_at_k == 1.0
    assert result.ndcg_at_k == 1.0


def test_partial_evidence_ranked_first() -> None:
    result = evaluate_graded_ranking(
        make_case(),
        ["e2", "e1"],
        k=2,
    )

    expected = (
        1 + 3 / log2(3)
    ) / (
        3 + 1 / log2(3)
    )

    assert result.precision_at_k == 1.0
    assert result.recall_at_k == 1.0
    assert result.ndcg_at_k == pytest.approx(expected)


def test_reciprocal_rank() -> None:
    result = evaluate_graded_ranking(
        make_case(),
        ["e3", "e4", "e1", "e2"],
        k=3,
    )

    assert result.reciprocal_rank_at_k == pytest.approx(
        1 / 3
    )


def test_related_evidence_has_no_gain() -> None:
    result = evaluate_graded_ranking(
        make_case(),
        ["e3"],
        k=1,
    )

    assert result.precision_at_k == 0
    assert result.recall_at_k == 0
    assert result.reciprocal_rank_at_k == 0
    assert result.ndcg_at_k == 0


def test_no_supporting_evidence() -> None:
    case = GradedRetrievalBenchmarkCase(
        candidate_id="C01",
        job_id="J01",
        requirement_id="req-001",
        grades={"e1": 0, "e2": 1},
    )

    result = evaluate_graded_ranking(
        case,
        ["e1", "e2"],
        k=3,
    )

    assert result.precision_at_k == 0
    assert result.recall_at_k is None
    assert result.reciprocal_rank_at_k == 0
    assert result.ndcg_at_k is None
    assert result.returned_count == 2


def test_empty_retrieval() -> None:
    result = evaluate_graded_ranking(
        make_case(),
        [],
        k=3,
    )

    assert result.precision_at_k == 0
    assert result.recall_at_k == 0
    assert result.reciprocal_rank_at_k == 0
    assert result.ndcg_at_k == 0
    assert result.returned_count == 0


def test_k_exceeds_available_evidence() -> None:
    result = evaluate_graded_ranking(
        make_case(),
        ["e1", "e2", "e3", "e4"],
        k=5,
    )

    assert result.precision_at_k == pytest.approx(2 / 5)
    assert result.recall_at_k == 1.0
    assert result.ndcg_at_k == 1.0
    assert result.returned_count == 4


def test_duplicate_ids_rejected() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_graded_ranking(
            make_case(),
            ["e1", "e1"],
            k=2,
        )


def test_unknown_ids_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown"):
        evaluate_graded_ranking(
            make_case(),
            ["unknown"],
            k=1,
        )


def test_invalid_k_rejected() -> None:
    with pytest.raises(ValueError):
        evaluate_graded_ranking(
            make_case(),
            [],
            k=0,
        )

    with pytest.raises(ValueError):
        expected_random_metrics(
            make_case(),
            k=0,
        )


def test_invalid_dcg_grade_rejected() -> None:
    with pytest.raises(ValueError):
        discounted_cumulative_gain(
            [4],
            k=1,
        )


def test_random_precision_and_recall() -> None:
    result = expected_random_metrics(
        make_case(),
        k=3,
    )

    assert result.precision_at_k == pytest.approx(0.5)
    assert result.recall_at_k == pytest.approx(0.75)
    assert result.returned_count == 3


def test_random_k_exceeds_corpus_size() -> None:
    result = expected_random_metrics(
        make_case(),
        k=5,
    )

    assert result.precision_at_k == pytest.approx(0.4)
    assert result.recall_at_k == 1.0
    assert result.returned_count == 4


def test_random_no_supporting_evidence() -> None:
    case = GradedRetrievalBenchmarkCase(
        candidate_id="C01",
        job_id="J01",
        requirement_id="req-001",
        grades={"e1": 1, "e2": 0},
    )

    result = expected_random_metrics(
        case,
        k=3,
    )

    assert result.precision_at_k == 0
    assert result.recall_at_k is None
    assert result.reciprocal_rank_at_k == 0
    assert result.ndcg_at_k is None


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_analytical_random_matches_all_permutations(
    k: int,
) -> None:
    case = make_case()

    analytical = expected_random_metrics(
        case,
        k=k,
    )

    exhaustive = [
        evaluate_graded_ranking(
            case,
            list(ranking),
            k=k,
        )
        for ranking in permutations(case.grades)
    ]

    assert analytical.precision_at_k == pytest.approx(
        mean(
            item.precision_at_k
            for item in exhaustive
        )
    )

    assert analytical.recall_at_k == pytest.approx(
        mean(
            item.recall_at_k
            for item in exhaustive
            if item.recall_at_k is not None
        )
    )

    assert analytical.reciprocal_rank_at_k == pytest.approx(
        mean(
            item.reciprocal_rank_at_k
            for item in exhaustive
        )
    )

    assert analytical.ndcg_at_k == pytest.approx(
        mean(
            item.ndcg_at_k
            for item in exhaustive
            if item.ndcg_at_k is not None
        )
    )
