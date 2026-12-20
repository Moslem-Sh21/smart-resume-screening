from math import fsum


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    fusion_constant: int = 60,
) -> list[tuple[str, float]]:
    """Combine ranked evidence IDs using reciprocal rank fusion."""

    if fusion_constant < 1:
        raise ValueError("Fusion constant must be positive.")

    contributions: dict[str, list[float]] = {}

    for ranking in rankings:
        seen: set[str] = set()

        for rank, evidence_id in enumerate(ranking, start=1):
            # Prevent duplicate contributions from one retriever.
            if evidence_id in seen:
                raise ValueError("Duplicate evidence ID in ranking.")

            seen.add(evidence_id)

            if evidence_id not in contributions:
                contributions[evidence_id] = []

            score = 1.0 / (fusion_constant + rank)

            contributions[evidence_id].append(score)

    # Combine contributions from different retrievers.
    fused_scores = [
        (evidence_id, fsum(scores))
        for evidence_id, scores in contributions.items()
    ]

    # Sort by descending score, then evidence ID for ties.
    return sorted(
        fused_scores,
        key=lambda item: (-item[1], item[0]),
    )
