import pytest

from resume_screening.services.evidence_chunker import (
    chunk_candidate_evidence,
    split_into_paragraphs,
    split_long_paragraph,
)


def test_paragraph_splitting() -> None:
    text = (
        "Built machine learning\n"
        "models using Python.\n\n"
        "Developed SQL pipelines."
    )

    assert split_into_paragraphs(text) == [
        "Built machine learning models using Python.",
        "Developed SQL pipelines.",
    ]


def test_short_paragraph() -> None:
    text = "Developed machine learning models."

    assert split_long_paragraph(
        text, max_words=60
    ) == [text]


def test_long_paragraph() -> None:
    text = (
        "Python supports data analysis. "
        "Spark processes distributed data. "
        "Docker simplifies application deployment."
    )

    assert split_long_paragraph(
        text, max_words=8
    ) == [
        (
            "Python supports data analysis. "
            "Spark processes distributed data."
        ),
        "Docker simplifies application deployment.",
    ]


def test_long_sentence_is_preserved() -> None:
    text = (
        "Built large distributed machine learning "
        "systems using Python and Spark."
    )

    assert split_long_paragraph(
        text, max_words=5
    ) == [text]


def test_evidence_creation() -> None:
    evidence = chunk_candidate_evidence(
        candidate_id="C01",
        text="Python experience.\n\nSQL experience.",
    )

    assert len(evidence) == 2
    assert evidence[0].text == "Python experience."
    assert evidence[1].text == "SQL experience."
    assert evidence[0].section == "unstructured"
    assert evidence[0].page is None

    assert evidence[0].evidence_id.startswith(
        "C01-ev-001-"
    )


def test_deterministic_ids() -> None:
    first = chunk_candidate_evidence(
        "C01", "Python experience."
    )

    second = chunk_candidate_evidence(
        "C01", "Python experience."
    )

    assert first == second


def test_changed_text_changes_id() -> None:
    first = chunk_candidate_evidence(
        "C01", "Python experience."
    )

    second = chunk_candidate_evidence(
        "C01", "Spark experience."
    )

    assert (
        first[0].evidence_id
        != second[0].evidence_id
    )


def test_different_candidates_have_different_ids() -> None:
    first = chunk_candidate_evidence(
        "C01", "Python experience."
    )

    second = chunk_candidate_evidence(
        "C02", "Python experience."
    )

    assert (
        first[0].evidence_id
        != second[0].evidence_id
    )


def test_repeated_passages_have_unique_ids() -> None:
    evidence = chunk_candidate_evidence(
        "C01",
        "Python experience.\n\nPython experience.",
    )

    assert len(evidence) == 2

    assert (
        evidence[0].evidence_id
        != evidence[1].evidence_id
    )


def test_empty_document() -> None:
    assert chunk_candidate_evidence(
        "C01", " \n "
    ) == []


def test_invalid_candidate_id() -> None:
    with pytest.raises(ValueError):
        chunk_candidate_evidence(
            "", "Python experience."
        )


def test_invalid_max_words() -> None:
    with pytest.raises(ValueError):
        chunk_candidate_evidence(
            "C01",
            "Python experience.",
            max_words=0,
        )
