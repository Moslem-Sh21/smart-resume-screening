from pydantic import BaseModel, Field


class RetrievalBenchmarkCase(BaseModel):
    requirement_id: str = Field(
        min_length=1,
    )

    relevant_evidence_ids: list[str] = Field(
        min_length=1,
    )


class RequirementRetrievalMetrics(BaseModel):
    requirement_id: str = Field(
        min_length=1,
    )

    k: int = Field(
        ge=1,
    )

    precision_at_k: float = Field(
        ge=0,
        le=1,
    )

    recall_at_k: float = Field(
        ge=0,
        le=1,
    )

    reciprocal_rank_at_k: float = Field(
        ge=0,
        le=1,
    )


class RetrievalEvaluationSummary(BaseModel):
    k: int = Field(
        ge=1,
    )

    evaluated_requirements: int = Field(
        ge=0,
    )

    mean_precision_at_k: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    mean_recall_at_k: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    mean_reciprocal_rank_at_k: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    requirement_metrics: list[
        RequirementRetrievalMetrics
    ] = Field(
        default_factory=list,
    )
