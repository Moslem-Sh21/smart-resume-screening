import numpy as np
import pytest
from numpy.typing import NDArray

from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobProfile, JobRequirement
from resume_screening.services.hybrid_retriever import (
    HybridEvidenceRetriever,
    retrieve_job_evidence_hybrid,
)


def fake_embedder(
    texts: list[str],
) -> NDArray[np.float32]:
    vectors = {
        "Python scripting": [0.6, 0.8],
        "Built backend services": [1.0, 0.0],
        "Accounting records": [0.0, 1.0],
        "Python": [1.0, 0.0],
        "Python accounting": [1.0, 0.0],
        "Machine learning": [1.0, 0.0],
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
            text="Python scripting",
        ),
        CandidateEvidence(
            evidence_id="ev-002",
            section="projects",
            text="Built backend services",
        ),
        CandidateEvidence(
            evidence_id="ev-003",
            section="experience",
            text="Accounting records",
        ),
    ]


def make_requirement(
    description: str = "Python",
) -> JobRequirement:
    return JobRequirement(
        requirement_id="req-001",
        description=description,
        category="skill",
        importance="required",
    )


def test_hybrid_ranking(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = HybridEvidenceRetriever(
        evidence,
        embedder=fake_embedder,
    )

    result = retriever.retrieve(make_requirement())

    assert [
        hit.evidence.evidence_id for hit in result.hits
    ] == ["ev-001", "ev-002", "ev-003"]

    assert [
        hit.rank for hit in result.hits
    ] == [1, 2, 3]

    assert result.requirement_id == "req-001"
    assert result.query_text == "Python"


def test_rrf_scores(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = HybridEvidenceRetriever(
        evidence,
        embedder=fake_embedder,
    )

    result = retriever.retrieve(make_requirement())

    assert [hit.score for hit in result.hits] == pytest.approx(
        [
            1 / 61 + 1 / 62,
            1 / 61,
            1 / 63,
        ]
    )


def test_custom_fusion_constant(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = HybridEvidenceRetriever(
        evidence,
        fusion_constant=10,
        embedder=fake_embedder,
    )

    result = retriever.retrieve(make_requirement())

    assert result.hits[0].score == pytest.approx(
        1 / 11 + 1 / 12
    )


def test_top_k_and_prefix_consistency(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = HybridEvidenceRetriever(
        evidence,
        embedder=fake_embedder,
    )

    first = retriever.retrieve(
        make_requirement(),
        top_k=1,
    )

    full = retriever.retrieve(
        make_requirement(),
        top_k=5,
    )

    assert len(first.hits) == 1
    assert first.hits == full.hits[:1]
    assert len(full.hits) == 3


def test_dense_retrieval_depth(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = HybridEvidenceRetriever(
        evidence,
        bm25_depth=1,
        dense_depth=1,
        embedder=fake_embedder,
    )

    result = retriever.retrieve(make_requirement())

    # Disjoint results with equal RRF scores.
    assert [
        hit.evidence.evidence_id for hit in result.hits
    ] == ["ev-001", "ev-002"]

    assert result.hits[0].score == result.hits[1].score


def test_bm25_retrieval_depth(
    evidence: list[CandidateEvidence],
) -> None:
    shallow = HybridEvidenceRetriever(
        evidence,
        bm25_depth=1,
        dense_depth=1,
        embedder=fake_embedder,
    )

    deeper = HybridEvidenceRetriever(
        evidence,
        bm25_depth=2,
        dense_depth=1,
        embedder=fake_embedder,
    )

    requirement = make_requirement("Python accounting")

    assert len(shallow.retrieve(requirement).hits) == 2
    assert len(deeper.retrieve(requirement).hits) == 3


def test_no_lexical_matches(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = HybridEvidenceRetriever(
        evidence,
        embedder=fake_embedder,
    )

    result = retriever.retrieve(
        make_requirement("Machine learning")
    )

    assert [
        hit.evidence.evidence_id for hit in result.hits
    ] == ["ev-002", "ev-001", "ev-003"]

    assert result.hits[0].score == pytest.approx(1 / 61)


def test_empty_evidence() -> None:
    retriever = HybridEvidenceRetriever(
        [],
        embedder=fake_embedder,
    )

    result = retriever.retrieve(make_requirement())

    assert result.hits == []


def test_duplicate_evidence_ids(
    evidence: list[CandidateEvidence],
) -> None:
    with pytest.raises(ValueError, match="Duplicate evidence IDs"):
        HybridEvidenceRetriever(
            evidence + [evidence[0]],
            embedder=fake_embedder,
        )


@pytest.mark.parametrize(
    ("fusion_constant", "bm25_depth", "dense_depth"),
    [
        (0, 20, 20),
        (60, 0, 20),
        (60, 20, 0),
        (-1, 20, 20),
        (60, -1, 20),
        (60, 20, -1),
    ],
)
def test_invalid_configuration(
    fusion_constant: int,
    bm25_depth: int,
    dense_depth: int,
) -> None:
    with pytest.raises(ValueError):
        HybridEvidenceRetriever(
            [],
            fusion_constant=fusion_constant,
            bm25_depth=bm25_depth,
            dense_depth=dense_depth,
            embedder=fake_embedder,
        )


def test_invalid_top_k() -> None:
    retriever = HybridEvidenceRetriever(
        [],
        embedder=fake_embedder,
    )

    with pytest.raises(ValueError):
        retriever.retrieve(make_requirement(), top_k=0)


def test_empty_query() -> None:
    retriever = HybridEvidenceRetriever(
        [],
        embedder=fake_embedder,
    )

    with pytest.raises(ValueError):
        retriever.retrieve(make_requirement("   "))


def test_job_retrieval_reuses_embeddings(
    evidence: list[CandidateEvidence],
) -> None:
    calls: list[list[str]] = []

    def tracking_embedder(
        texts: list[str],
    ) -> NDArray[np.float32]:
        calls.append(texts)
        return fake_embedder(texts)

    candidate = CandidateProfile(
        candidate_id="candidate-001",
        evidence=evidence,
    )

    job = JobProfile(
        job_id="job-001",
        title="Software Engineer",
        requirements=[
            make_requirement(),
            JobRequirement(
                requirement_id="req-002",
                description="Machine learning",
                category="skill",
                importance="preferred",
            ),
        ],
    )

    result = retrieve_job_evidence_hybrid(
        candidate,
        job,
        top_k=2,
        embedder=tracking_embedder,
    )

    assert result.candidate_id == "candidate-001"
    assert result.job_id == "job-001"
    assert len(result.requirement_results) == 2

    assert [
        item.requirement_id
        for item in result.requirement_results
    ] == ["req-001", "req-002"]

    assert len(calls) == 3
    assert calls[0] == [item.text for item in evidence]
    assert calls[1] == ["Python"]
    assert calls[2] == ["Machine learning"]
