from pydantic import BaseModel, Field

from resume_screening.schemas.evidence import CandidateEvidence


class RetrievalHit(BaseModel):
    evidence: CandidateEvidence

    score: float = Field(
        ge=0,
    )

    rank: int = Field(
        ge=1,
    )


class RequirementRetrievalResult(BaseModel):
    requirement_id: str = Field(
        min_length=1,
    )

    query_text: str = Field(
        min_length=1,
    )

    hits: list[RetrievalHit] = Field(
        default_factory=list,
    )


class JobRetrievalResult(BaseModel):
    candidate_id: str = Field(
        min_length=1,
    )

    job_id: str = Field(
        min_length=1,
    )

    requirement_results: list[
        RequirementRetrievalResult
    ] = Field(
        default_factory=list,
    )
