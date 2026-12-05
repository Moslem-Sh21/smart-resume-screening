from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

from resume_screening.config import Settings, get_settings


@lru_cache(maxsize=2)
def get_embedding_model(
    model_name: str,
    device: str,
) -> SentenceTransformer:
    return SentenceTransformer(
        model_name,
        device=None if device == "auto" else device,
    )


def embed_texts(
    texts: list[str],
    settings: Settings | None = None,
) -> NDArray[np.float32]:
    if not texts:
        return np.empty(
            (0, 0),
            dtype=np.float32,
        )

    if any(not text.strip() for text in texts):
        raise ValueError(
            "Embedding texts must not be empty."
        )

    settings = settings or get_settings()

    model = get_embedding_model(
        settings.embedding_model,
        settings.embedding_device,
    )

    embeddings = model.encode(
        texts,
        batch_size=settings.embedding_batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    vectors = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    if (
        vectors.ndim != 2
        or vectors.shape[0] != len(texts)
        or vectors.shape[1] == 0
    ):
        raise ValueError(
            "Invalid embedding output shape."
        )

    if not np.isfinite(vectors).all():
        raise ValueError(
            "Embeddings contain non-finite values."
        )

    return vectors
