import pytest

from resume_screening.services.ranking_evaluation import (
    spearman_rank_correlation,
)


def test_identical_rankings() -> None:
    score = spearman_rank_correlation(
        [1, 2, 3, 4, 5],
        [1, 2, 3, 4, 5],
    )

    assert score == pytest.approx(1.0)


def test_reversed_rankings() -> None:
    score = spearman_rank_correlation(
        [1, 2, 3, 4, 5],
        [5, 4, 3, 2, 1],
    )

    assert score == pytest.approx(-1.0)


def test_adjacent_items_swapped() -> None:
    score = spearman_rank_correlation(
        [1, 2, 3, 4, 5],
        [1, 3, 2, 4, 5],
    )

    assert score == pytest.approx(0.9)


def test_nonsequential_item_ids() -> None:
    score = spearman_rank_correlation(
        [8, 37, 90, 207, 499],
        [8, 90, 37, 207, 499],
    )

    assert score == pytest.approx(0.9)


def test_duplicate_items_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="must not contain duplicates",
    ):
        spearman_rank_correlation(
            [1, 2, 3, 4, 5],
            [1, 5, 2, 1, 4],
        )


def test_different_items_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="must contain the same items",
    ):
        spearman_rank_correlation(
            [1, 2, 3],
            [1, 2, 4],
        )


def test_different_lengths_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="must have equal lengths",
    ):
        spearman_rank_correlation(
            [1, 2, 3],
            [1, 2],
        )


def test_single_item_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="At least two",
    ):
        spearman_rank_correlation(
            [1],
            [1],
        )
