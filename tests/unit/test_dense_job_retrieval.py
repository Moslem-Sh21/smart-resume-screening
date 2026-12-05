import numpy as np
from numpy.typing import NDArray

from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobProfile, JobRequirement
from resume_screening.services.dense_retriever import (
    retrieve_job_evidence_dense,
)


def fake_embedder(
    texts: list[str],
) -> NDArray[np.float32]:
    vectors = {
        "Predictive modeling": [1.0, 0.0],
        "Container deployment": [0.0, 1.0],
        "Machine learning": [1.0, 0.0],
        "Docker experience": [0.0, 1.0],
    }

    return np.asarray(
        [vectors[text] for text in texts],
        dtype=np.float32,
    )


def test_dense_job_retrieval() -> None:
    candidate = CandidateProfile(
        candidate_id="candidate-001",
        evidence=[
            CandidateEvidence(
                evidence_id="ev-001",
                section="experience",
                text="Predictive modeling",
            ),
            CandidateEvidence(
                evidence_id="ev-002",
                section="experience",
                text="Container deployment",
            ),
        ],
    )

    job = JobProfile(
        job_id="job-001",
        title="ML Engineer",
        requirements=[
            JobRequirement(
                requirement_id="req-001",
                description="Machine learning",
                category="skill",
                importance="required",
            ),
            JobRequirement(
                requirement_id="req-002",
                description="Docker experience",
                category="skill",
                importance="preferred",
            ),
        ],
    )

    result = retrieve_job_evidence_dense(
        candidate,
        job,
        top_k=1,
        embedder=fake_embedder,
    )

    assert result.candidate_id == "candidate-001"
    assert result.job_id == "job-001"

    assert [
        item.hits[0].evidence.evidence_id
        for item in result.requirement_results
    ] == ["ev-001", "ev-002"]


def test_dense_job_without_evidence() -> None:
    candidate = CandidateProfile(
        candidate_id="candidate-001",
    )

    job = JobProfile(
        job_id="job-001",
        title="ML Engineer",
        requirements=[
            JobRequirement(
                requirement_id="req-001",
                description="Machine learning",
                category="skill",
                importance="required",
            ),
        ],
    )

    result = retrieve_job_evidence_dense(
        candidate,
        job,
        embedder=fake_embedder,
    )

    assert result.requirement_results[0].hits == []
