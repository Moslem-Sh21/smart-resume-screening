from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import NDArray
from torch.nn import Identity

from resume_screening.config import Settings
from resume_screening.services import nli_service


class FakeModel:
    def __init__(
        self,
        output: NDArray[np.float32],
        labels: dict[int, str] | None = None,
    ) -> None:
        self.output = output

        self.config: SimpleNamespace | None = SimpleNamespace(
            id2label=labels if labels is not None else {
                0: "contradiction",
                1: "entailment",
                2: "neutral",
            }
        )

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

    def float(self) -> "FakeModel":
        return self


def test_empty_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_load(*args: object) -> FakeModel:
        pytest.fail("Model should not be loaded.")

    monkeypatch.setattr(
        nli_service,
        "get_nli_model",
        unexpected_load,
    )

    result = nli_service.score_nli_pairs([])

    assert result.shape == (0, 3)
    assert result.dtype == np.float32


@pytest.mark.parametrize(
    "pairs",
    [
        [("", "Python experience")],
        [("   ", "Python experience")],
        [("Developed Python APIs", "")],
        [("Developed Python APIs", "   ")],
    ],
)
def test_blank_input(
    pairs: list[tuple[str, str]],
) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        nli_service.score_nli_pairs(pairs)


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        (
            {0: "contradiction", 1: "entailment", 2: "neutral"},
            [[0.7, 0.2, 0.1]],
        ),
        (
            {0: "entailment", 1: "neutral", 2: "contradiction"},
            [[0.1, 0.7, 0.2]],
        ),
        (
            {0: " CONTRADICTION ", 1: "ENTAILMENT", 2: "Neutral"},
            [[0.7, 0.2, 0.1]],
        ),
    ],
)
def test_label_mapping(
    monkeypatch: pytest.MonkeyPatch,
    labels: dict[int, str],
    expected: list[list[float]],
) -> None:
    model = FakeModel(
        np.array([[0.1, 0.7, 0.2]], dtype=np.float32),
        labels,
    )

    monkeypatch.setattr(
        nli_service,
        "get_nli_model",
        lambda *args: model,
    )

    result = nli_service.score_nli_pairs(
        [("Developed Python APIs", "Python experience")]
    )

    np.testing.assert_allclose(
        result,
        np.array(expected, dtype=np.float32),
    )

    assert result.dtype == np.float32


@pytest.mark.parametrize(
    "labels",
    [
        {0: "entailment", 1: "neutral"},
        {0: "entailment", 1: "neutral", 2: "unknown"},
        {0: "entailment", 1: "neutral", 2: "neutral"},
        {1: "entailment", 2: "neutral", 3: "contradiction"},
    ],
)
def test_invalid_label_mapping(
    monkeypatch: pytest.MonkeyPatch,
    labels: dict[int, str],
) -> None:
    model = FakeModel(
        np.array([[0.5, 0.3, 0.2]], dtype=np.float32),
        labels,
    )

    monkeypatch.setattr(
        nli_service,
        "get_nli_model",
        lambda *args: model,
    )

    with pytest.raises(ValueError, match="Invalid NLI label mapping"):
        nli_service.score_nli_pairs([("Evidence", "Requirement")])


def test_missing_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeModel(
        np.array([[0.5, 0.3, 0.2]], dtype=np.float32)
    )

    model.config = None

    monkeypatch.setattr(
        nli_service,
        "get_nli_model",
        lambda *args: model,
    )

    with pytest.raises(ValueError, match="label mapping"):
        nli_service.score_nli_pairs([("Evidence", "Requirement")])


def test_missing_label_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeModel(
        np.array([[0.5, 0.3, 0.2]], dtype=np.float32)
    )

    model.config = SimpleNamespace(id2label=None)

    monkeypatch.setattr(
        nli_service,
        "get_nli_model",
        lambda *args: model,
    )

    with pytest.raises(ValueError, match="label mapping"):
        nli_service.score_nli_pairs([("Evidence", "Requirement")])


def test_batch_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeModel(
        np.array(
            [
                [0.1, 0.7, 0.2],
                [0.6, 0.1, 0.3],
            ],
            dtype=np.float32,
        )
    )

    calls: list[tuple[str, str, int]] = []

    def fake_loader(
        name: str,
        device: str,
        max_length: int,
    ) -> FakeModel:
        calls.append((name, device, max_length))
        return model

    monkeypatch.setattr(
        nli_service,
        "get_nli_model",
        fake_loader,
    )

    settings = Settings(
        nli_model="test-nli",
        nli_device="cpu",
        nli_batch_size=2,
        nli_max_length=256,
    )

    pairs = [
        ("Developed Python APIs", "Python experience"),
        ("Managed financial records", "Python experience"),
    ]

    result = nli_service.score_nli_pairs(
        pairs,
        settings=settings,
    )

    expected = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.1, 0.3, 0.6],
        ],
        dtype=np.float32,
    )

    assert calls == [("test-nli", "cpu", 256)]
    assert model.pairs == pairs
    assert model.options["batch_size"] == 2
    assert model.options["apply_softmax"] is True
    assert model.options["convert_to_numpy"] is True
    assert model.options["show_progress_bar"] is False

    assert result.shape == (2, 3)
    assert result.dtype == np.float32

    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "output",
    [
        np.empty((0, 3), dtype=np.float32),
        np.array([0.5, 0.3, 0.2], dtype=np.float32),
        np.array([[0.5, 0.5]], dtype=np.float32),
        np.array(
            [[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]],
            dtype=np.float32,
        ),
    ],
)
def test_invalid_output_shape(
    monkeypatch: pytest.MonkeyPatch,
    output: NDArray[np.float32],
) -> None:
    monkeypatch.setattr(
        nli_service,
        "get_nli_model",
        lambda *args: FakeModel(output),
    )

    with pytest.raises(ValueError, match="Invalid NLI output shape"):
        nli_service.score_nli_pairs([("Evidence", "Requirement")])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_scores(
    monkeypatch: pytest.MonkeyPatch,
    value: float,
) -> None:
    output = np.array(
        [[value, 0.5, 0.5]],
        dtype=np.float32,
    )

    monkeypatch.setattr(
        nli_service,
        "get_nli_model",
        lambda *args: FakeModel(output),
    )

    with pytest.raises(ValueError, match="non-finite"):
        nli_service.score_nli_pairs([("Evidence", "Requirement")])


@pytest.mark.parametrize(
    "output",
    [
        np.array([[-0.1, 0.5, 0.6]], dtype=np.float32),
        np.array([[1.1, 0.0, 0.0]], dtype=np.float32),
    ],
)
def test_invalid_probability_range(
    monkeypatch: pytest.MonkeyPatch,
    output: NDArray[np.float32],
) -> None:
    monkeypatch.setattr(
        nli_service,
        "get_nli_model",
        lambda *args: FakeModel(output),
    )

    with pytest.raises(ValueError, match="between zero and one"):
        nli_service.score_nli_pairs([("Evidence", "Requirement")])


def test_invalid_probability_sum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = np.array(
        [[0.2, 0.2, 0.2]],
        dtype=np.float32,
    )

    monkeypatch.setattr(
        nli_service,
        "get_nli_model",
        lambda *args: FakeModel(output),
    )

    with pytest.raises(ValueError, match="sum to one"):
        nli_service.score_nli_pairs([("Evidence", "Requirement")])


def test_model_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_constructor(
        model_name: str,
        **kwargs: object,
    ) -> FakeModel:
        calls.append(kwargs)

        assert model_name == "test-model"
        assert isinstance(kwargs["activation_fn"], Identity)
        assert kwargs["model_kwargs"] == {
            "use_safetensors": True
        }

        return FakeModel(
            np.array([[0.1, 0.7, 0.2]], dtype=np.float32)
        )

    monkeypatch.setattr(
        nli_service,
        "CrossEncoder",
        fake_constructor,
    )

    nli_service.get_nli_model.cache_clear()

    try:
        first = nli_service.get_nli_model(
            "test-model", "cpu", 512
        )

        second = nli_service.get_nli_model(
            "test-model", "cpu", 512
        )

        assert first is second
        assert len(calls) == 1

        info = nli_service.get_nli_model.cache_info()

        assert info.hits == 1
        assert info.misses == 1

        third = nli_service.get_nli_model(
            "test-model", "cpu", 256
        )

        assert third is not first
        assert len(calls) == 2
        assert calls[1]["max_length"] == 256

        assert nli_service.get_nli_model.cache_info().currsize == 1

    finally:
        nli_service.get_nli_model.cache_clear()


def test_automatic_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    def fake_constructor(
        model_name: str,
        **kwargs: object,
    ) -> FakeModel:
        calls.append(kwargs["device"])

        return FakeModel(
            np.array([[0.1, 0.7, 0.2]], dtype=np.float32)
        )

    monkeypatch.setattr(
        nli_service,
        "CrossEncoder",
        fake_constructor,
    )

    nli_service.get_nli_model.cache_clear()

    try:
        nli_service.get_nli_model(
            "test-model", "auto", 512
        )

        assert calls == [None]

    finally:
        nli_service.get_nli_model.cache_clear()
