from typing import Literal

from pydantic import BaseModel, ConfigDict

ConditionStatus = Literal[
    "supported",
    "contradicted",
    "conflicting_evidence",
    "insufficient_evidence",
]

GroupStatus = Literal[
    "supported",
    "partially_supported",
    "contradicted",
    "conflicting_evidence",
    "insufficient_evidence",
]

RequirementStatus = Literal[
    "supported",
    "partially_supported",
    "contradicted",
    "conflicting_evidence",
    "insufficient_evidence",
    "needs_review",
]


class ConditionAssessmentSummary(BaseModel):
    """Derived assessment of one condition."""

    model_config = ConfigDict(extra="forbid")

    condition_id: str
    status: ConditionStatus


class AlternativeAssessmentSummary(BaseModel):
    """Derived assessment of one AND group."""

    model_config = ConfigDict(extra="forbid")

    condition_ids: list[str]
    status: GroupStatus


class RequirementAssessmentSummary(BaseModel):
    """Deterministically aggregated requirement assessment."""

    model_config = ConfigDict(extra="forbid")

    status: RequirementStatus

    conditions: list[ConditionAssessmentSummary]
    alternatives: list[AlternativeAssessmentSummary]

    has_conflicting_evidence: bool
