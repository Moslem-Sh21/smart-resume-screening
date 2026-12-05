import pytest

from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import (
    JobProfile,
    JobRequirement,
)
from resume_screening.services.bm25_retriever import (
    BM25EvidenceRetriever,
    retrieve_job_evidence,
)


def make_requirement(
    description: str,
) -> JobRequirement:
    return JobRequirement(
        requirement_id="req-001",
        description=description,
        category="skill",
        importance="required",
    )


def test_exact_lexical_overlap_ranks_first() -> None:
    evidence = [
        CandidateEvidence(
            evidence_id="ev-001",
            section="experience",
            text=(
                "Built machine learning models "
                "for fraud detection using Python."
            ),
        ),
        CandidateEvidence(
            evidence_id="ev-002",
            section="experience",
            text=(
                "Managed PostgreSQL database "
                "migrations and schemas."
            ),
        ),
        CandidateEvidence(
            evidence_id="ev-003",
            section="research",
            text=(
                "Presented research findings "
                "to technical stakeholders."
            ),
        ),
    ]

    retriever = BM25EvidenceRetriever(
        evidence
    )

    result = retriever.retrieve(
        make_requirement(
            "Experience building machine learning "
            "models using Python."
        )
    )

    assert result.hits

    assert (
        result.hits[0].evidence.evidence_id
        == "ev-001"
    )

    assert result.hits[0].rank == 1
    assert result.hits[0].score > 0


def test_stronger_overlap_ranks_first() -> None:
    evidence = [
        CandidateEvidence(
            evidence_id="ev-001",
            section="experience",
            text=(
                "Developed Python machine learning "
                "models for fraud detection."
            ),
        ),
        CandidateEvidence(
            evidence_id="ev-002",
            section="experience",
            text="Developed Python APIs.",
        ),
    ]

    retriever = BM25EvidenceRetriever(
        evidence
    )

    result = retriever.retrieve(
        make_requirement(
            "Python machine learning models"
        )
    )

    assert len(result.hits) == 2

    assert (
        result.hits[0].evidence.evidence_id
        == "ev-001"
    )

    assert (
        result.hits[0].score
        > result.hits[1].score
    )


def test_top_k_limits_results() -> None:
    evidence = [
        CandidateEvidence(
            evidence_id="ev-001",
            section="experience",
            text="Python machine learning.",
        ),
        CandidateEvidence(
            evidence_id="ev-002",
            section="projects",
            text="Python model development.",
        ),
        CandidateEvidence(
            evidence_id="ev-003",
            section="research",
            text="Python research models.",
        ),
    ]

    retriever = BM25EvidenceRetriever(
        evidence
    )

    result = retriever.retrieve(
        make_requirement("Python models"),
        top_k=1,
    )

    assert len(result.hits) == 1
    assert result.hits[0].rank == 1


def test_empty_evidence_returns_no_hits() -> None:
    retriever = BM25EvidenceRetriever([])

    result = retriever.retrieve(
        make_requirement(
            "Python machine learning"
        )
    )

    assert result.hits == []


def test_no_lexical_overlap_returns_no_hits() -> None:
    evidence = [
        CandidateEvidence(
            evidence_id="ev-001",
            section="education",
            text=(
                "Bachelor degree in engineering."
            ),
        )
    ]

    retriever = BM25EvidenceRetriever(
        evidence
    )

    result = retriever.retrieve(
        make_requirement(
            "Kubernetes container orchestration"
        )
    )

    assert result.hits == []


def test_invalid_top_k_raises_error() -> None:
    retriever = BM25EvidenceRetriever([])

    with pytest.raises(
        ValueError,
        match="top_k must be at least 1",
    ):
        retriever.retrieve(
            make_requirement("Python"),
            top_k=0,
        )


def test_job_retrieval_searches_each_requirement() -> None:
    candidate = CandidateProfile(
        candidate_id="candidate-001",
        evidence=[
            CandidateEvidence(
                evidence_id="ev-001",
                section="experience",
                text=(
                    "Built machine learning models "
                    "using Python and PyTorch."
                ),
            ),
            CandidateEvidence(
                evidence_id="ev-002",
                section="projects",
                text=(
                    "Deployed APIs using Docker "
                    "and FastAPI."
                ),
            ),
        ],
    )

    job = JobProfile(
        job_id="job-001",
        title="Machine Learning Scientist",
        requirements=[
            JobRequirement(
                requirement_id="req-001",
                description=(
                    "Experience with Python "
                    "and PyTorch."
                ),
                category="skill",
                importance="required",
            ),
            JobRequirement(
                requirement_id="req-002",
                description=(
                    "Experience deploying "
                    "applications with Docker."
                ),
                category="skill",
                importance="preferred",
            ),
        ],
    )

    result = retrieve_job_evidence(
        candidate,
        job,
        top_k=2,
    )

    assert result.candidate_id == "candidate-001"
    assert result.job_id == "job-001"

    assert len(
        result.requirement_results
    ) == 2

    first_result = (
        result.requirement_results[0]
    )

    second_result = (
        result.requirement_results[1]
    )

    assert (
        first_result.requirement_id
        == "req-001"
    )

    assert (
        first_result.hits[0]
        .evidence.evidence_id
        == "ev-001"
    )

    assert (
        second_result.requirement_id
        == "req-002"
    )

    assert (
        second_result.hits[0]
        .evidence.evidence_id
        == "ev-002"
    )


def test_job_retrieval_handles_no_requirements() -> None:
    candidate = CandidateProfile(
        candidate_id="candidate-001",
    )

    job = JobProfile(
        job_id="job-001",
        title="Machine Learning Scientist",
    )

    result = retrieve_job_evidence(
        candidate,
        job,
    )

    assert result.candidate_id == "candidate-001"
    assert result.job_id == "job-001"

    assert result.requirement_results == []


def test_job_retrieval_handles_candidate_without_evidence() -> None:
    candidate = CandidateProfile(
        candidate_id="candidate-001",
    )

    job = JobProfile(
        job_id="job-001",
        title="Machine Learning Scientist",
        requirements=[
            JobRequirement(
                requirement_id="req-001",
                description="Python experience",
                category="skill",
                importance="required",
            ),
        ],
    )

    result = retrieve_job_evidence(
        candidate,
        job,
    )

    assert len(
        result.requirement_results
    ) == 1

    assert (
        result.requirement_results[0].hits
        == []
    )
