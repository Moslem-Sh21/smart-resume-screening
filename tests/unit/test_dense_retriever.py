import numpy as np
import pytest
from numpy.typing import NDArray

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobRequirement
from resume_screening.services.dense_retriever import (
    DenseEvidenceRetriever,
)


def fake_embedder(
    texts: list[str],
) -> NDArray[np.float32]:
    vectors = {
        "Machine learning": [1.0, 0.0],
        "Predictive modeling": [0.8, 0.6],
        "Accounting": [0.0, 1.0],
        "Opposite direction": [-1.0, 0.0],
        "ML experience": [1.0, 0.0],
    }

    return np.asarray(
        [vectors[text] for text in texts],
        dtype=np.float32,
    )


@pytest.fixture
def evidence() -> list[CandidateEvidence]:
    return [
        CandidateEvidence(
            evidence_id="ev-001",
            section="experience",
            text="Accounting",
        ),
        CandidateEvidence(
            evidence_id="ev-002",
            section="experience",
            text="Predictive modeling",
        ),
        CandidateEvidence(
            evidence_id="ev-003",
            section="experience",
            text="Machine learning",
        ),
        CandidateEvidence(
            evidence_id="ev-004",
            section="experience",
            text="Opposite direction",
        ),
    ]


def make_requirement() -> JobRequirement:
    return JobRequirement(
        requirement_id="req-001",
        description="ML experience",
        category="skill",
        importance="required",
    )


def test_semantic_ranking(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = DenseEvidenceRetriever(
        evidence,
        embedder=fake_embedder,
    )

    result = retriever.retrieve(make_requirement())

    assert [
        hit.evidence.evidence_id
        for hit in result.hits
    ] == [
        "ev-003",
        "ev-002",
        "ev-001",
        "ev-004",
    ]


def test_transformed_scores(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = DenseEvidenceRetriever(
        evidence,
        embedder=fake_embedder,
    )

    result = retriever.retrieve(make_requirement())

    assert [
        hit.score for hit in result.hits
    ] == pytest.approx(
        [1.0, 0.9, 0.5, 0.0]
    )


def test_top_k(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = DenseEvidenceRetriever(
        evidence,
        embedder=fake_embedder,
    )

    result = retriever.retrieve(
        make_requirement(),
        top_k=2,
    )

    assert len(result.hits) == 2
    assert [hit.rank for hit in result.hits] == [1, 2]


def test_empty_evidence() -> None:
    retriever = DenseEvidenceRetriever(
        [],
        embedder=fake_embedder,
    )

    result = retriever.retrieve(make_requirement())

    assert result.hits == []


def test_invalid_top_k() -> None:
    retriever = DenseEvidenceRetriever(
        [],
        embedder=fake_embedder,
    )

    with pytest.raises(ValueError):
        retriever.retrieve(
            make_requirement(),
            top_k=0,
        )


def test_deterministic_tie_breaking() -> None:
    evidence = [
        CandidateEvidence(
            evidence_id="ev-002",
            section="experience",
            text="Machine learning",
        ),
        CandidateEvidence(
            evidence_id="ev-001",
            section="experience",
            text="Machine learning",
        ),
    ]

    retriever = DenseEvidenceRetriever(
        evidence,
        embedder=fake_embedder,
    )

    result = retriever.retrieve(make_requirement())

    assert [
        hit.evidence.evidence_id
        for hit in result.hits
    ] == ["ev-001", "ev-002"]


def test_evidence_embeddings_are_reused(
    evidence: list[CandidateEvidence],
) -> None:
    calls: list[list[str]] = []

    def tracking_embedder(
        texts: list[str],
    ) -> NDArray[np.float32]:
        calls.append(texts)
        return fake_embedder(texts)

    retriever = DenseEvidenceRetriever(
        evidence,
        embedder=tracking_embedder,
    )

    retriever.retrieve(make_requirement())
    retriever.retrieve(make_requirement())

    assert len(calls) == 3
    assert len(calls[0]) == len(evidence)
    assert calls[1] == ["ML experience"]
    assert calls[2] == ["ML experience"]
