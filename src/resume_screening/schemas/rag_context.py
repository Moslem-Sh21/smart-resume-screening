from math import isfinite
from typing import Literal, Self

from pydantic import (
    BaseModel,
    Field,
    computed_field,
    model_validator,
)

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobRequirement
from resume_screening.schemas.retrieval import RetrievalHit

ContextStatus = Literal[
    "evidence_available",
    "no_retrieved_evidence",
    "no_evidence_within_budget",
]


class RequirementRAGContext(BaseModel):
    """Structured evidence context for one job requirement."""

    candidate_id: str = Field(min_length=1)
    job_id: str = Field(min_length=1)

    requirement: JobRequirement

    retrieval_method: str = Field(min_length=1)
    query_text: str = Field(min_length=1)

    evidence: list[RetrievalHit] = Field(
        default_factory=list,
    )

    retrieved_count: int = Field(ge=0)
    duplicate_count: int = Field(default=0, ge=0)
    budget_omitted_count: int = Field(default=0, ge=0)

    max_evidence_chars: int = Field(ge=1)

    @computed_field
    @property
    def used_evidence_chars(self) -> int:
        return sum(
            len(hit.evidence.text)
            for hit in self.evidence
        )

    @computed_field
    @property
    def status(self) -> ContextStatus:
        if self.evidence:
            return "evidence_available"

        if self.retrieved_count == 0:
            return "no_retrieved_evidence"

        return "no_evidence_within_budget"

    @model_validator(mode="after")
    def validate_context(self) -> Self:
        if any(
            not value.strip()
            for value in (
                self.candidate_id,
                self.job_id,
                self.retrieval_method,
                self.query_text,
                self.requirement.requirement_id,
                self.requirement.description,
            )
        ):
            raise ValueError(
                "Context identifiers and text must not be blank."
            )

        accounted_count = (
            len(self.evidence)
            + self.duplicate_count
            + self.budget_omitted_count
        )

        if accounted_count != self.retrieved_count:
            raise ValueError(
                "Inconsistent evidence counts."
            )

        if (
            self.retrieved_count > 0
            and self.duplicate_count >= self.retrieved_count
        ):
            raise ValueError(
                "At least one retrieved passage must be unique."
            )

        if self.used_evidence_chars > self.max_evidence_chars:
            raise ValueError(
                "Evidence exceeds the context budget."
            )

        evidence_ids = [
            hit.evidence.evidence_id
            for hit in self.evidence
        ]

        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError(
                "Duplicate context evidence IDs."
            )

        ranks = [
            hit.rank
            for hit in self.evidence
        ]

        if (
            ranks != sorted(ranks)
            or len(ranks) != len(set(ranks))
        ):
            raise ValueError(
                "Context evidence must preserve retrieval order."
            )

        if any(
            rank > self.retrieved_count
            for rank in ranks
        ):
            raise ValueError(
                "Invalid original retrieval rank."
            )

        for hit in self.evidence:
            if not hit.evidence.evidence_id.strip():
                raise ValueError(
                    "Evidence ID must not be blank."
                )

            if not hit.evidence.text.strip():
                raise ValueError(
                    "Evidence text must not be blank."
                )

            if not isfinite(hit.score):
                raise ValueError(
                    "Retrieval score must be finite."
                )

        return self


class JobRAGContext(BaseModel):
    """Requirement-level contexts for one candidate-job pair."""

    candidate_id: str = Field(min_length=1)
    job_id: str = Field(min_length=1)
    job_title: str = Field(min_length=1)

    requirement_contexts: list[RequirementRAGContext] = Field(
        default_factory=list,
    )

    @computed_field
    @property
    def total_evidence_chars(self) -> int:
        return sum(
            context.used_evidence_chars
            for context in self.requirement_contexts
        )

    @model_validator(mode="after")
    def validate_contexts(self) -> Self:
        if any(
            not value.strip()
            for value in (
                self.candidate_id,
                self.job_id,
                self.job_title,
            )
        ):
            raise ValueError(
                "Job context identifiers and title must not be blank."
            )

        requirement_ids: set[str] = set()

        evidence_by_id: dict[str, CandidateEvidence] = {}

        for context in self.requirement_contexts:
            if context.candidate_id != self.candidate_id:
                raise ValueError(
                    "Candidate ID mismatch in requirement context."
                )

            if context.job_id != self.job_id:
                raise ValueError(
                    "Job ID mismatch in requirement context."
                )

            requirement_id = (
                context.requirement.requirement_id
            )

            if requirement_id in requirement_ids:
                raise ValueError(
                    "Duplicate requirement context."
                )

            requirement_ids.add(requirement_id)

            for hit in context.evidence:
                evidence_id = hit.evidence.evidence_id

                previous = evidence_by_id.get(evidence_id)

                if previous is not None and previous != hit.evidence:
                    raise ValueError(
                        "Inconsistent evidence for the same evidence ID."
                    )

                evidence_by_id[evidence_id] = hit.evidence

        return self
