def spearman_rank_correlation(
    first_ranking: list[int],
    second_ranking: list[int],
) -> float:
    n = len(first_ranking)

    if n < 2:
        raise ValueError(
            "At least two ranked items are required."
        )

    if len(second_ranking) != n:
        raise ValueError(
            "Rankings must have equal lengths."
        )

    first_items = set(first_ranking)
    second_items = set(second_ranking)

    if (
        len(first_items) != n
        or len(second_items) != n
    ):
        raise ValueError(
            "Rankings must not contain duplicates."
        )

    if first_items != second_items:
        raise ValueError(
            "Rankings must contain the same items."
        )

    first_positions = {
        item: rank
        for rank, item in enumerate(
            first_ranking,
            start=1,
        )
    }

    second_positions = {
        item: rank
        for rank, item in enumerate(
            second_ranking,
            start=1,
        )
    }

    squared_difference_sum = sum(
        (
            first_positions[item]
            - second_positions[item]
        ) ** 2
        for item in first_items
    )

    return 1.0 - (
        6 * squared_difference_sum
        / (n * (n**2 - 1))
    )
