import numpy as np
import pytest
from numpy.typing import NDArray

from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobProfile, JobRequirement
from resume_screening.services.evidence_verifier import (
    filter_verified_evidence,
)
from resume_screening.services.hybrid_retriever import (
    HybridEvidenceRetriever,
)
from resume_screening.services.nli_input import (
    contextualized_evidence_premise,
    contextualized_requirement_hypothesis,
    raw_requirement_hypothesis,
)
from resume_screening.services.verified_retriever import (
    VerifiedEvidenceRetriever,
    retrieve_job_evidence_verified,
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
        "Python scripting": [0.125, 0.750, 0.125],
        "Built backend services": [0.875, 0.125, 0.000],
        "Accounting records": [0.000, 0.875, 0.125],
    }

    return np.asarray(
        [scores[premise] for premise, _ in pairs],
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
    requirement_id: str = "req-001",
) -> JobRequirement:
    return JobRequirement(
        requirement_id=requirement_id,
        description=description,
        category="skill",
        importance="required",
    )


def test_zero_threshold_matches_hybrid(
    evidence: list[CandidateEvidence],
) -> None:
    hybrid = HybridEvidenceRetriever(
        evidence,
        fusion_constant=60,
        bm25_depth=3,
        dense_depth=3,
        embedder=fake_embedder,
    )

    retriever = VerifiedEvidenceRetriever(
        evidence,
        entailment_threshold=0.0,
        embedder=fake_embedder,
        scorer=fake_scorer,
    )

    requirement = make_requirement()

    assert retriever.retrieve(
        requirement,
        top_k=3,
    ) == hybrid.retrieve(
        requirement,
        top_k=3,
    )


def test_evidence_filtering(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = VerifiedEvidenceRetriever(
        evidence,
        entailment_threshold=0.5,
        embedder=fake_embedder,
        scorer=fake_scorer,
    )

    result = retriever.retrieve(
        make_requirement(),
        top_k=3,
    )

    assert len(result.hits) == 1

    assert result.hits[0].evidence.evidence_id == "ev-002"
    assert result.hits[0].rank == 1
    assert result.query_text == "Python"
    assert result.requirement_id == "req-001"


def test_preserve_hybrid_score(
    evidence: list[CandidateEvidence],
) -> None:
    hybrid = HybridEvidenceRetriever(
        evidence,
        embedder=fake_embedder,
    )

    retriever = VerifiedEvidenceRetriever(
        evidence,
        entailment_threshold=0.5,
        embedder=fake_embedder,
        scorer=fake_scorer,
    )

    baseline = hybrid.retrieve(make_requirement())

    result = retriever.retrieve(make_requirement())

    original = next(
        hit
        for hit in baseline.hits
        if hit.evidence.evidence_id == "ev-002"
    )

    assert result.hits[0].evidence == original.evidence
    assert result.hits[0].score == original.score


def test_verification_depth(
    evidence: list[CandidateEvidence],
) -> None:
    calls: list[list[tuple[str, str]]] = []

    def tracking_scorer(
        pairs: list[tuple[str, str]],
    ) -> NDArray[np.float32]:
        calls.append(pairs)
        return fake_scorer(pairs)

    retriever = VerifiedEvidenceRetriever(
        evidence,
        entailment_threshold=0.5,
        verification_depth=2,
        embedder=fake_embedder,
        scorer=tracking_scorer,
    )

    result = retriever.retrieve(
        make_requirement(),
        top_k=1,
    )

    assert len(calls) == 1

    assert calls[0] == [
        ("Python scripting", "Python"),
        ("Built backend services", "Python"),
    ]

    assert result.hits[0].evidence.evidence_id == "ev-002"


def test_score_retrieval_reusable(
    evidence: list[CandidateEvidence],
) -> None:
    calls: list[int] = []

    def tracking_scorer(
        pairs: list[tuple[str, str]],
    ) -> NDArray[np.float32]:
        calls.append(len(pairs))
        return fake_scorer(pairs)

    retriever = VerifiedEvidenceRetriever(
        evidence,
        entailment_threshold=0.5,
        embedder=fake_embedder,
        scorer=tracking_scorer,
    )

    scored = retriever.score_retrieval(
        make_requirement()
    )

    assert len(scored.scores) == 3

    counts = [
        len(
            filter_verified_evidence(
                scored,
                entailment_threshold=threshold,
            ).hits
        )
        for threshold in [0.0, 0.5, 1.0]
    ]

    assert counts == [3, 1, 0]
    assert calls == [3]


def test_all_evidence_rejected(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = VerifiedEvidenceRetriever(
        evidence,
        entailment_threshold=1.0,
        embedder=fake_embedder,
        scorer=fake_scorer,
    )

    result = retriever.retrieve(make_requirement())

    assert result.hits == []


def test_empty_evidence() -> None:
    def unexpected_scorer(
        pairs: list[tuple[str, str]],
    ) -> NDArray[np.float32]:
        pytest.fail("Scorer must not run for empty evidence.")

    retriever = VerifiedEvidenceRetriever(
        [],
        entailment_threshold=0.5,
        embedder=fake_embedder,
        scorer=unexpected_scorer,
    )

    result = retriever.retrieve(make_requirement())

    assert result.hits == []


def test_fewer_available_passages(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = VerifiedEvidenceRetriever(
        evidence,
        entailment_threshold=0.0,
        verification_depth=5,
        embedder=fake_embedder,
        scorer=fake_scorer,
    )

    result = retriever.retrieve(
        make_requirement(),
        top_k=5,
    )

    assert len(result.hits) == 3


def test_prefix_consistency(
    evidence: list[CandidateEvidence],
) -> None:
    retriever = VerifiedEvidenceRetriever(
        evidence,
        entailment_threshold=0.0,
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


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, np.nan, np.inf, -np.inf],
)
def test_invalid_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="Entailment threshold"):
        VerifiedEvidenceRetriever(
            [],
            entailment_threshold=threshold,
            embedder=fake_embedder,
            scorer=fake_scorer,
        )


@pytest.mark.parametrize("depth", [0, -1])
def test_invalid_verification_depth(depth: int) -> None:
    with pytest.raises(ValueError, match="verification_depth"):
        VerifiedEvidenceRetriever(
            [],
            entailment_threshold=0.5,
            verification_depth=depth,
            embedder=fake_embedder,
            scorer=fake_scorer,
        )


@pytest.mark.parametrize("top_k", [0, -1, 4])
def test_invalid_top_k(
    evidence: list[CandidateEvidence],
    top_k: int,
) -> None:
    retriever = VerifiedEvidenceRetriever(
        evidence,
        entailment_threshold=0.5,
        verification_depth=3,
        embedder=fake_embedder,
        scorer=fake_scorer,
    )

    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve(
            make_requirement(),
            top_k=top_k,
        )


@pytest.mark.parametrize(
    "description",
    [
        "2+ years of experience with Python",
        "Proficient in SQL",
        "Experience with Django or Flask",
        "Experience with Google Cloud Platform will be an advantage",
    ],
)
def test_hypothesis_formatting(description: str) -> None:
    requirement = make_requirement(description)

    original = requirement.model_copy(deep=True)

    assert raw_requirement_hypothesis(
        requirement
    ) == description

    assert contextualized_requirement_hypothesis(
        requirement
    ) == (
        f"The candidate meets this requirement: {description}"
    )

    assert requirement == original


def test_contextualized_premise_preserves_text() -> None:
    item = CandidateEvidence(
        evidence_id="ev-001",
        section="experience",
        text="Developed Python APIs.\nDeployed using Docker.",
    )

    original = item.model_copy(deep=True)

    premise = contextualized_evidence_premise(item)

    assert premise == (
        "Resume excerpt for the candidate:\n"
        "Developed Python APIs.\nDeployed using Docker."
    )

    assert item == original


def test_blank_requirement() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        raw_requirement_hypothesis(
            make_requirement("   ")
        )


def test_blank_evidence() -> None:
    item = CandidateEvidence(
        evidence_id="ev-001",
        section="experience",
        text="   ",
    )

    with pytest.raises(ValueError, match="must not be empty"):
        contextualized_evidence_premise(item)


def test_custom_formatters(
    evidence: list[CandidateEvidence],
) -> None:
    captured: list[tuple[str, str]] = []

    def tracking_scorer(
        pairs: list[tuple[str, str]],
    ) -> NDArray[np.float32]:
        captured.extend(pairs)

        return np.tile(
            np.array(
                [[0.75, 0.20, 0.05]],
                dtype=np.float32,
            ),
            (len(pairs), 1),
        )

    retriever = VerifiedEvidenceRetriever(
        evidence,
        entailment_threshold=0.5,
        embedder=fake_embedder,
        scorer=tracking_scorer,
        premise_formatter=contextualized_evidence_premise,
        hypothesis_formatter=contextualized_requirement_hypothesis,
    )

    result = retriever.retrieve(
        make_requirement(),
        top_k=3,
    )

    assert len(captured) == 3

    assert captured[0] == (
        "Resume excerpt for the candidate:\nPython scripting",
        "The candidate meets this requirement: Python",
    )

    assert result.hits[0].evidence.text == "Python scripting"
    assert result.query_text == "Python"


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
            make_requirement(
                "Machine learning",
                requirement_id="req-002",
            ),
        ],
    )

    result = retrieve_job_evidence_verified(
        candidate,
        job,
        top_k=3,
        entailment_threshold=0.5,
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

    for requirement_result in result.requirement_results:
        assert len(requirement_result.hits) == 1
        assert requirement_result.hits[0].evidence.evidence_id == "ev-002"
