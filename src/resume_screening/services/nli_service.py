from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import CrossEncoder
from torch.nn import Identity

from resume_screening.config import Settings, get_settings

NLI_LABELS = (
    "entailment",
    "neutral",
    "contradiction",
)


@lru_cache(maxsize=1)
def get_nli_model(
    model_name: str,
    device: str,
    max_length: int,
) -> CrossEncoder:
    """Load and cache a pretrained NLI model."""
    model = CrossEncoder(
        model_name,
        device=None if device == "auto" else device,
        max_length=max_length,
        activation_fn=Identity(),
        model_kwargs={"use_safetensors": True},
    )

    model.float()

    return model


def get_label_indices(
    model: CrossEncoder,
) -> list[int]:
    """Resolve model-specific labels into canonical NLI order."""
    config = model.config

    if config is None or not config.id2label:
        raise ValueError(
            "NLI model does not provide a label mapping."
        )

    labels = {
        int(index): str(label).strip().lower()
        for index, label in config.id2label.items()
    }

    if (
        set(labels) != {0, 1, 2}
        or set(labels.values()) != set(NLI_LABELS)
    ):
        raise ValueError(
            "Invalid NLI label mapping."
        )

    label_ids = {
        label: index
        for index, label in labels.items()
    }

    return [
        label_ids[label]
        for label in NLI_LABELS
    ]


def score_nli_pairs(
    pairs: list[tuple[str, str]],
    settings: Settings | None = None,
) -> NDArray[np.float32]:
    """Return scores in entailment, neutral, contradiction order."""
    if not pairs:
        return np.empty((0, 3), dtype=np.float32)

    for premise, hypothesis in pairs:
        if not premise.strip() or not hypothesis.strip():
            raise ValueError(
                "Premise and hypothesis must not be empty."
            )

    settings = settings or get_settings()

    model = get_nli_model(
        settings.nli_model,
        settings.nli_device,
        settings.nli_max_length,
    )

    label_indices = get_label_indices(model)

    predictions = model.predict(
        pairs,
        batch_size=settings.nli_batch_size,
        apply_softmax=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    scores = np.asarray(
        predictions,
        dtype=np.float32,
    )

    if scores.shape != (len(pairs), 3):
        raise ValueError(
            "Invalid NLI output shape."
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            "NLI scores contain non-finite values."
        )

    if np.any(scores < 0.0) or np.any(scores > 1.0):
        raise ValueError(
            "NLI scores must be between zero and one."
        )

    if not np.allclose(
        scores.sum(axis=1),
        1.0,
        atol=1e-6,
        rtol=0.0,
    ):
        raise ValueError(
            "NLI scores must sum to one."
        )

    return scores[:, label_indices]
