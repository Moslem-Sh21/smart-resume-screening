import numpy as np
import pytest
from numpy.typing import NDArray
from torch.nn import Identity

from resume_screening.config import Settings
from resume_screening.services import reranker_service


class FakeModel:
    def __init__(
        self,
        output: NDArray[np.float32],
    ) -> None:
        self.output = output
        self.pairs: list[tuple[str, str]] = []
        self.options: dict[str, object] = {}

    def predict(
        self,
        pairs: list[tuple[str, str]],
        **kwargs: object,
    ) -> NDArray[np.float32]:
        self.pairs = pairs
        self.options = kwargs

        return self.output


def test_empty_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_load(
        name: str,
        device: str,
    ) -> FakeModel:
        pytest.fail("Model should not be loaded.")

    monkeypatch.setattr(
        reranker_service,
        "get_reranker_model",
        unexpected_load,
    )

    result = reranker_service.score_pairs([])

    assert result.shape == (0,)
    assert result.dtype == np.float32


@pytest.mark.parametrize(
    "pairs",
    [
        [("", "Python development")],
        [("   ", "Python development")],
        [("Python", "")],
        [("Python", "   ")],
    ],
)
def test_blank_input(
    pairs: list[tuple[str, str]],
) -> None:
    with pytest.raises(
        ValueError,
        match="must not be empty",
    ):
        reranker_service.score_pairs(pairs)


def test_scoring_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeModel(
        np.array([3.5, -2.0], dtype=np.float32)
    )

    calls: list[tuple[str, str]] = []

    def fake_loader(
        name: str,
        device: str,
    ) -> FakeModel:
        calls.append((name, device))
        return model

    monkeypatch.setattr(
        reranker_service,
        "get_reranker_model",
        fake_loader,
    )

    settings = Settings(
        reranker_model="test-reranker",
        reranker_device="cpu",
        reranker_batch_size=2,
    )

    pairs = [
        ("Python", "Developed Python applications"),
        ("Python", "Managed accounting records"),
    ]

    scores = reranker_service.score_pairs(
        pairs,
        settings=settings,
    )

    assert calls == [("test-reranker", "cpu")]
    assert scores.shape == (2,)
    assert scores.dtype == np.float32

    np.testing.assert_array_equal(
        scores,
        np.array([3.5, -2.0], dtype=np.float32),
    )

    assert model.pairs == pairs
    assert model.options["batch_size"] == 2
    assert model.options["convert_to_numpy"] is True
    assert model.options["show_progress_bar"] is False


@pytest.mark.parametrize(
    "output",
    [
        np.array([], dtype=np.float32),
        np.array([1.0, 2.0], dtype=np.float32),
        np.array([[1.0]], dtype=np.float32),
    ],
)
def test_invalid_output_shape(
    monkeypatch: pytest.MonkeyPatch,
    output: NDArray[np.float32],
) -> None:
    model = FakeModel(output)

    monkeypatch.setattr(
        reranker_service,
        "get_reranker_model",
        lambda name, device: model,
    )

    with pytest.raises(
        ValueError,
        match="Invalid reranker output shape",
    ):
        reranker_service.score_pairs(
            [("Python", "Python development")]
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_scores(
    monkeypatch: pytest.MonkeyPatch,
    value: float,
) -> None:
    model = FakeModel(
        np.array([value], dtype=np.float32)
    )

    monkeypatch.setattr(
        reranker_service,
        "get_reranker_model",
        lambda name, device: model,
    )

    with pytest.raises(
        ValueError,
        match="non-finite values",
    ):
        reranker_service.score_pairs(
            [("Python", "Python development")]
        )


def test_model_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str | None]] = []

    def fake_loader(
        model_name: str,
        device: str | None = None,
        activation_fn: object = None,
    ) -> FakeModel:
        calls.append((model_name, device))

        assert isinstance(activation_fn, Identity)

        return FakeModel(
            np.array([1.0], dtype=np.float32)
        )

    monkeypatch.setattr(
        reranker_service,
        "CrossEncoder",
        fake_loader,
    )

    reranker_service.get_reranker_model.cache_clear()

    try:
        first = reranker_service.get_reranker_model(
            "test-model",
            "cpu",
        )

        second = reranker_service.get_reranker_model(
            "test-model",
            "cpu",
        )

        assert first is second
        assert len(calls) == 1

        cache_info = (
            reranker_service.get_reranker_model.cache_info()
        )

        assert cache_info.hits == 1
        assert cache_info.misses == 1

    finally:
        reranker_service.get_reranker_model.cache_clear()


def test_automatic_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str | None] = []

    def fake_loader(
        model_name: str,
        device: str | None = None,
        activation_fn: object = None,
    ) -> FakeModel:
        calls.append(device)

        return FakeModel(
            np.array([1.0], dtype=np.float32)
        )

    monkeypatch.setattr(
        reranker_service,
        "CrossEncoder",
        fake_loader,
    )

    reranker_service.get_reranker_model.cache_clear()

    try:
        reranker_service.get_reranker_model(
            "test-model",
            "auto",
        )

        assert calls == [None]

    finally:
        reranker_service.get_reranker_model.cache_clear()
