import numpy as np
import pytest
from numpy.typing import NDArray

from resume_screening.config import Settings
from resume_screening.services import embedding_service


class FakeModel:
    def __init__(
        self,
        output: NDArray[np.float32],
    ) -> None:
        self.output = output
        self.options: dict[str, object] = {}

    def encode(
        self,
        texts: list[str],
        **kwargs: object,
    ) -> NDArray[np.float32]:
        self.options = kwargs
        return self.output


def test_empty_input() -> None:
    result = embedding_service.embed_texts([])

    assert result.shape == (0, 0)
    assert result.dtype == np.float32


def test_blank_text() -> None:
    with pytest.raises(ValueError):
        embedding_service.embed_texts(["   "])


def test_embedding_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeModel(
        np.array(
            [[1.0, 0.0], [0.0, 1.0]],
            dtype=np.float32,
        )
    )

    monkeypatch.setattr(
        embedding_service,
        "get_embedding_model",
        lambda name, device: model,
    )

    settings = Settings(
        embedding_model="test-model",
        embedding_device="cpu",
        embedding_batch_size=2,
    )

    result = embedding_service.embed_texts(
        ["Python", "Docker"],
        settings=settings,
    )

    assert result.shape == (2, 2)
    assert result.dtype == np.float32

    assert model.options["batch_size"] == 2
    assert model.options["normalize_embeddings"] is True
    assert model.options["convert_to_numpy"] is True


@pytest.mark.parametrize(
    "output",
    [
        np.array([1.0, 0.0], dtype=np.float32),
        np.empty((1, 0), dtype=np.float32),
        np.array([[np.nan, 0.0]], dtype=np.float32),
    ],
)
def test_invalid_embedding_output(
    monkeypatch: pytest.MonkeyPatch,
    output: NDArray[np.float32],
) -> None:
    model = FakeModel(output)

    monkeypatch.setattr(
        embedding_service,
        "get_embedding_model",
        lambda name, device: model,
    )

    with pytest.raises(ValueError):
        embedding_service.embed_texts(["Python"])


def test_model_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str | None]] = []

    def fake_loader(
        model_name: str,
        device: str | None,
    ) -> FakeModel:
        calls.append((model_name, device))

        return FakeModel(
            np.array([[1.0]], dtype=np.float32)
        )

    monkeypatch.setattr(
        embedding_service,
        "SentenceTransformer",
        fake_loader,
    )

    embedding_service.get_embedding_model.cache_clear()

    try:
        first = embedding_service.get_embedding_model(
            "test-model", "cpu"
        )

        second = embedding_service.get_embedding_model(
            "test-model", "cpu"
        )

        assert first is second
        assert len(calls) == 1

    finally:
        embedding_service.get_embedding_model.cache_clear()
