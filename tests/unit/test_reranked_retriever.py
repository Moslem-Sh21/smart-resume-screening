import numpy as np
import pytest
from numpy.typing import NDArray

from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobProfile, JobRequirement
from resume_screening.services.reranked_retriever import (
    RerankedEvidenceRetriever,
    retrieve_job_evidence_reranked,
    sigmoid_score,
)


def fake_embedder(
    texts: list[str],
) -> NDArray[np.float32]:
    vectors = {
        "Python scripting": [0.6, 0.8],
        "Built backend services": [1.0, 0.0],
        "Accounting records": [0.0, 1.0],
        "Python": [1.0, 0.0],
        "Machine learning": [1.0, 0.0],
    }

    return np.asarray(
        [vectors[text] for text in texts],
        dtype=np.float32,
    )


def fake_scorer(
    pairs: list[tuple[str, str]],
) -> NDArray[np.float32]:
    scores = {
        "Python scripting": 0.0,
        "Built backend services": 3.0,
        "Accounting records": -2.0,
    }

    return np.asarray(
        [scores[passage] for _, passage in pairs],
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


def test_reranking(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = RerankedEvidenceRetriever(
        evidence,
        embedder=fake_embedder,
        scorer=fake_scorer,
    )

    result = retriever.retrieve(
        make_requirement(),
        top_k=3,
    )

    assert [
        hit.evidence.evidence_id for hit in result.hits
    ] == ["ev-002", "ev-001", "ev-003"]

    assert [
        hit.rank for hit in result.hits
    ] == [1, 2, 3]

    assert result.requirement_id == "req-001"
    assert result.query_text == "Python"

    assert result.hits[0].evidence == evidence[1]


def test_transformed_scores(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = RerankedEvidenceRetriever(
        evidence,
        embedder=fake_embedder,
        scorer=fake_scorer,
    )

    result = retriever.retrieve(
        make_requirement(),
        top_k=3,
    )

    assert [hit.score for hit in result.hits] == pytest.approx(
        [0.952574, 0.5, 0.119203]
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, 0.5),
        (1000.0, 1.0),
        (-1000.0, 0.0),
    ],
)
def test_stable_sigmoid(
    value: float,
    expected: float,
) -> None:
    assert sigmoid_score(value) == pytest.approx(expected)


def test_reranking_depth(
    evidence: list[CandidateEvidence],
) -> None:
    calls: list[list[tuple[str, str]]] = []

    def tracking_scorer(
        pairs: list[tuple[str, str]],
    ) -> NDArray[np.float32]:
        calls.append(pairs)

        return fake_scorer(pairs)

    retriever = RerankedEvidenceRetriever(
        evidence,
        rerank_depth=2,
        embedder=fake_embedder,
        scorer=tracking_scorer,
    )

    result = retriever.retrieve(
        make_requirement(),
        top_k=1,
    )

    assert len(calls) == 1

    assert calls[0] == [
        ("Python", "Python scripting"),
        ("Python", "Built backend services"),
    ]

    assert len(result.hits) == 1

    assert result.hits[0].evidence.evidence_id == "ev-002"


def test_prefix_consistency(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = RerankedEvidenceRetriever(
        evidence,
        rerank_depth=3,
        embedder=fake_embedder,
        scorer=fake_scorer,
    )

    first = retriever.retrieve(
        make_requirement(),
        top_k=1,
    )

    full = retriever.retrieve(
        make_requirement(),
        top_k=3,
    )

    assert first.hits == full.hits[:1]


def test_fewer_available_passages(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = RerankedEvidenceRetriever(
        evidence,
        rerank_depth=10,
        embedder=fake_embedder,
        scorer=fake_scorer,
    )

    result = retriever.retrieve(
        make_requirement(),
        top_k=5,
    )

    assert len(result.hits) == 3


def test_deterministic_tie_breaking(
    evidence: list[CandidateEvidence],
) -> None:
    def equal_scores(
        pairs: list[tuple[str, str]],
    ) -> NDArray[np.float32]:
        return np.ones(
            len(pairs),
            dtype=np.float32,
        )

    retriever = RerankedEvidenceRetriever(
        evidence,
        embedder=fake_embedder,
        scorer=equal_scores,
    )

    result = retriever.retrieve(
        make_requirement("Machine learning"),
        top_k=3,
    )

    assert [
        hit.evidence.evidence_id for hit in result.hits
    ] == ["ev-001", "ev-002", "ev-003"]


def test_empty_evidence() -> None:
    def unexpected_scorer(
        pairs: list[tuple[str, str]],
    ) -> NDArray[np.float32]:
        pytest.fail(
            "Scorer should not be called for empty evidence."
        )

    retriever = RerankedEvidenceRetriever(
        [],
        embedder=fake_embedder,
        scorer=unexpected_scorer,
    )

    result = retriever.retrieve(
        make_requirement(),
    )

    assert result.hits == []


@pytest.mark.parametrize(
    "depth",
    [0, -1],
)
def test_invalid_rerank_depth(
    depth: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="rerank_depth must be at least 1",
    ):
        RerankedEvidenceRetriever(
            [],
            rerank_depth=depth,
            embedder=fake_embedder,
            scorer=fake_scorer,
        )


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 4],
)
def test_invalid_top_k(
    evidence: list[CandidateEvidence],
    top_k: int,
) -> None:
    retriever = RerankedEvidenceRetriever(
        evidence,
        rerank_depth=3,
        embedder=fake_embedder,
        scorer=fake_scorer,
    )

    with pytest.raises(ValueError):
        retriever.retrieve(
            make_requirement(),
            top_k=top_k,
        )


@pytest.mark.parametrize(
    "output",
    [
        np.array([1.0], dtype=np.float32),
        np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        np.array([1.0, np.nan, 2.0], dtype=np.float32),
        np.array([1.0, np.inf, 2.0], dtype=np.float32),
    ],
)
def test_invalid_scorer_output(
    evidence: list[CandidateEvidence],
    output: NDArray[np.float32],
) -> None:
    def invalid_scorer(
        pairs: list[tuple[str, str]],
    ) -> NDArray[np.float32]:
        return output

    retriever = RerankedEvidenceRetriever(
        evidence,
        embedder=fake_embedder,
        scorer=invalid_scorer,
    )

    with pytest.raises(ValueError):
        retriever.retrieve(
            make_requirement(),
        )


def test_job_retrieval_reuses_embeddings(
    evidence: list[CandidateEvidence],
) -> None:
    embedding_calls: list[list[str]] = []
    scoring_calls: list[list[tuple[str, str]]] = []

    def tracking_embedder(
        texts: list[str],
    ) -> NDArray[np.float32]:
        embedding_calls.append(texts)

        return fake_embedder(texts)

    def tracking_scorer(
        pairs: list[tuple[str, str]],
    ) -> NDArray[np.float32]:
        scoring_calls.append(pairs)

        return fake_scorer(pairs)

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

    result = retrieve_job_evidence_reranked(
        candidate,
        job,
        top_k=2,
        embedder=tracking_embedder,
        scorer=tracking_scorer,
    )

    assert result.candidate_id == "candidate-001"
    assert result.job_id == "job-001"

    assert [
        item.requirement_id
        for item in result.requirement_results
    ] == ["req-001", "req-002"]

    assert len(embedding_calls) == 3
    assert embedding_calls[0] == [
        item.text for item in evidence
    ]

    assert embedding_calls[1] == ["Python"]
    assert embedding_calls[2] == ["Machine learning"]

    assert len(scoring_calls) == 2

    assert all(
        query == "Python"
        for query, _ in scoring_calls[0]
    )

    assert all(
        query == "Machine learning"
        for query, _ in scoring_calls[1]
    )

    for requirement_result in result.requirement_results:
        assert len(requirement_result.hits) == 2
