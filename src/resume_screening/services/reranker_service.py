from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import CrossEncoder
from torch.nn import Identity

from resume_screening.config import Settings, get_settings


@lru_cache(maxsize=2)
def get_reranker_model(
    model_name: str,
    device: str,
) -> CrossEncoder:
    return CrossEncoder(
        model_name,
        device=None if device == "auto" else device,
        activation_fn=Identity(),
    )


def score_pairs(
    pairs: list[tuple[str, str]],
    settings: Settings | None = None,
) -> NDArray[np.float32]:
    """Return one raw relevance score for each text pair."""

    if not pairs:
        return np.empty(0, dtype=np.float32)

    for query, passage in pairs:
        if not query.strip() or not passage.strip():
            raise ValueError(
                "Query and passage must not be empty."
            )

    settings = settings or get_settings()

    model = get_reranker_model(
        settings.reranker_model,
        settings.reranker_device,
    )

    predictions = model.predict(
        pairs,
        batch_size=settings.reranker_batch_size,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    scores = np.asarray(
        predictions,
        dtype=np.float32,
    )

    if scores.shape != (len(pairs),):
        raise ValueError(
            "Invalid reranker output shape."
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            "Reranker scores contain non-finite values."
        )

    return scores
