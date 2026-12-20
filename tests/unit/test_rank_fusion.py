import pytest

from resume_screening.services.rank_fusion import (
    reciprocal_rank_fusion,
)


def test_overlapping_rankings() -> None:
    rankings = [
        ["A", "C", "B"],
        ["B", "A", "D"],
    ]

    result = reciprocal_rank_fusion(rankings)

    assert [item[0] for item in result] == [
        "A", "B", "C", "D"
    ]

    scores = dict(result)

    assert scores["A"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["B"] == pytest.approx(1 / 63 + 1 / 61)
    assert scores["C"] == pytest.approx(1 / 62)
    assert scores["D"] == pytest.approx(1 / 63)


def test_identical_rankings() -> None:
    result = reciprocal_rank_fusion([
        ["A", "B"],
        ["A", "B"],
    ])

    assert result[0][0] == "A"
    assert result[0][1] == pytest.approx(2 / 61)


def test_disjoint_rankings() -> None:
    result = reciprocal_rank_fusion([
        ["A", "B"],
        ["C", "D"],
    ])

    assert [item[0] for item in result] == [
        "A", "C", "B", "D"
    ]


def test_empty_rankings() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_one_empty_ranking() -> None:
    result = reciprocal_rank_fusion([
        [],
        ["A", "B"],
    ])

    assert result == [
        ("A", 1 / 61),
        ("B", 1 / 62),
    ]


def test_deterministic_tie_breaking() -> None:
    result = reciprocal_rank_fusion([
        ["B"],
        ["A"],
    ])

    assert result == [
        ("A", 1 / 61),
        ("B", 1 / 61),
    ]


def test_custom_fusion_constant() -> None:
    result = reciprocal_rank_fusion(
        [["A"], ["A"]],
        fusion_constant=10,
    )

    assert result[0][1] == pytest.approx(2 / 11)


def test_invalid_fusion_constant() -> None:
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion(
            [["A"]],
            fusion_constant=0,
        )


def test_duplicate_evidence_rejected() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        reciprocal_rank_fusion([
            ["A", "A"],
        ])


def test_retriever_order_independence() -> None:
    first = ["A", "B", "C"]
    second = ["C", "A", "D"]

    assert reciprocal_rank_fusion([
        first, second
    ]) == reciprocal_rank_fusion([
        second, first
    ])


def test_input_not_modified() -> None:
    rankings = [
        ["A", "B"],
        ["B", "C"],
    ]

    reciprocal_rank_fusion(rankings)

    assert rankings == [
        ["A", "B"],
        ["B", "C"],
    ]
