import pytest
from pydantic import ValidationError

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.retrieval import (
    RequirementRetrievalResult,
    RetrievalHit,
)


def test_retrieval_hit_contains_evidence_score_and_rank() -> None:
    evidence = CandidateEvidence(
        evidence_id="ev-001",
        section="experience",
        text=(
            "Built machine learning models "
            "for fraud detection."
        ),
        page=1,
    )

    hit = RetrievalHit(
        evidence=evidence,
        score=4.25,
        rank=1,
    )

    assert hit.evidence.evidence_id == "ev-001"
    assert hit.score == 4.25
    assert hit.rank == 1


def test_requirement_retrieval_result_supports_ranked_hits() -> None:
    result = RequirementRetrievalResult(
        requirement_id="req-001",
        query_text=(
            "Experience building machine learning models"
        ),
        hits=[
            RetrievalHit(
                evidence=CandidateEvidence(
                    evidence_id="ev-001",
                    section="experience",
                    text=(
                        "Built machine learning models "
                        "for fraud detection."
                    ),
                ),
                score=5.0,
                rank=1,
            ),
            RetrievalHit(
                evidence=CandidateEvidence(
                    evidence_id="ev-002",
                    section="projects",
                    text=(
                        "Developed predictive models "
                        "for customer analytics."
                    ),
                ),
                score=2.5,
                rank=2,
            ),
        ],
    )

    assert result.requirement_id == "req-001"
    assert len(result.hits) == 2
    assert result.hits[0].rank == 1
    assert result.hits[1].rank == 2


def test_requirement_retrieval_result_can_have_no_hits() -> None:
    result = RequirementRetrievalResult(
        requirement_id="req-002",
        query_text="AWS experience",
    )

    assert result.hits == []


def test_retrieval_rank_must_start_at_one() -> None:
    evidence = CandidateEvidence(
        evidence_id="ev-001",
        section="experience",
        text="Python development.",
    )

    with pytest.raises(ValidationError):
        RetrievalHit(
            evidence=evidence,
            score=1.0,
            rank=0,
        )


def test_retrieval_score_cannot_be_negative() -> None:
    evidence = CandidateEvidence(
        evidence_id="ev-001",
        section="experience",
        text="Python development.",
    )

    with pytest.raises(ValidationError):
        RetrievalHit(
            evidence=evidence,
            score=-1.0,
            rank=1,
        )
