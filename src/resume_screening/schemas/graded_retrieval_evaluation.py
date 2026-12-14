from typing import Literal

from pydantic import BaseModel, Field

RelevanceGrade = Literal[0, 1, 2, 3]


class GradedRetrievalBenchmarkCase(BaseModel):
    candidate_id: str = Field(min_length=1)
    job_id: str = Field(min_length=1)
    requirement_id: str = Field(min_length=1)

    grades: dict[str, RelevanceGrade] = Field(
        min_length=1,
    )


class GradedRetrievalMetrics(BaseModel):
    candidate_id: str
    job_id: str
    requirement_id: str

    k: int = Field(ge=1)
    available_evidence: int = Field(ge=1)
    relevant_evidence: int = Field(ge=0)
    returned_count: int = Field(ge=0)

    precision_at_k: float = Field(ge=0, le=1)

    recall_at_k: float | None = Field(
        default=None, ge=0, le=1,
    )

    reciprocal_rank_at_k: float = Field(
        ge=0, le=1,
    )

    ndcg_at_k: float | None = Field(
        default=None, ge=0, le=1,
    )
