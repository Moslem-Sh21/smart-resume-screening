from resume_screening.services.retrieval_text import (
    tokenize_retrieval_text,
)


def test_tokenizer_normalizes_case() -> None:
    tokens = tokenize_retrieval_text(
        "Python PYTORCH Machine Learning"
    )

    assert tokens == [
        "python",
        "pytorch",
        "machine",
        "learning",
    ]


def test_tokenizer_removes_punctuation() -> None:
    tokens = tokenize_retrieval_text(
        "Built models for fraud detection, analytics, and risk."
    )

    assert tokens == [
        "built",
        "models",
        "for",
        "fraud",
        "detection",
        "analytics",
        "and",
        "risk",
    ]


def test_tokenizer_splits_hyphenated_terms() -> None:
    tokens = tokenize_retrieval_text(
        "Retrieval-Augmented Generation"
    )

    assert tokens == [
        "retrieval",
        "augmented",
        "generation",
    ]


def test_tokenizer_preserves_cpp_and_csharp() -> None:
    tokens = tokenize_retrieval_text(
        "Experience with C++ and C#."
    )

    assert tokens == [
        "experience",
        "with",
        "c++",
        "and",
        "c#",
    ]


def test_tokenizer_handles_empty_text() -> None:
    assert tokenize_retrieval_text("") == []


def test_tokenizer_is_deterministic() -> None:
    text = "Python, PyTorch, and MLflow."

    first = tokenize_retrieval_text(text)
    second = tokenize_retrieval_text(text)

    assert first == second
