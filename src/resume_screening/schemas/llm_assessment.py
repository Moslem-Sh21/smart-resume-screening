from typing import Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class Citation(BaseModel):
    """An exact quotation from an existing evidence passage."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    quote: str

    @field_validator("evidence_id", "quote")
    @classmethod
    def validate_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Citation fields must not be blank.")

        return value


class ConditionResult(BaseModel):
    """Evidence relationships for one requirement condition."""

    model_config = ConfigDict(extra="forbid")

    condition_id: str

    supporting_citations: list[Citation]
    contradicting_citations: list[Citation]
    related_insufficient_citations: list[Citation]

    explanation: str

    @field_validator("condition_id", "explanation")
    @classmethod
    def validate_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Condition fields must not be blank.")

        return value

    def all_citations(self) -> list[Citation]:
        return (
            self.supporting_citations
            + self.contradicting_citations
            + self.related_insufficient_citations
        )

    @model_validator(mode="after")
    def validate_citation_relationships(self) -> Self:
        evidence_ids = [
            citation.evidence_id
            for citation in self.all_citations()
        ]

        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError(
                "Duplicate evidence IDs within a condition."
            )

        return self


class AssessmentResponse(BaseModel):
    """Provider-independent structured LLM response."""

    model_config = ConfigDict(extra="forbid")

    conditions: list[ConditionResult]

    @model_validator(mode="after")
    def validate_conditions(self) -> Self:
        if not self.conditions:
            raise ValueError(
                "At least one condition is required."
            )

        condition_ids = [
            condition.condition_id
            for condition in self.conditions
        ]

        if len(condition_ids) != len(set(condition_ids)):
            raise ValueError("Duplicate condition IDs.")

        return self
