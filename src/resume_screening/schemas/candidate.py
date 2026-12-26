from datetime import date
from math import isclose
from typing import Self

from pydantic import BaseModel, Field, model_validator

from resume_screening.schemas.evidence import CandidateEvidence


class CandidateIdentity(BaseModel):
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    links: list[str] = Field(default_factory=list)


class EmploymentPeriod(BaseModel):
    """Month-resolution employment interval."""

    start_month: date
    end_month: date

    @property
    def months(self) -> int:
        return (
            (self.end_month.year - self.start_month.year) * 12
            + self.end_month.month
            - self.start_month.month
        )

    @property
    def years(self) -> float:
        return self.months / 12

    @model_validator(mode="after")
    def validate_period(self) -> Self:
        if self.start_month.day != 1 or self.end_month.day != 1:
            raise ValueError("Employment dates must represent month boundaries.")

        if not 1 <= self.months <= 720:
            raise ValueError("Employment period must be between 1 and 720 months.")

        return self


class CandidateExperience(BaseModel):
    title: str = Field(min_length=1)
    company: str | None = None
    date_range: str | None = None
    years: float | None = Field(default=None, ge=0, le=60)
    employment_period: EmploymentPeriod | None = None
    skills: list[str] = Field(default_factory=list)
    highlights: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


    @model_validator(mode="after")
    def validate_employment_duration(self) -> Self:
        if self.employment_period is None:
            return self

        calculated_years = self.employment_period.years

        if self.years is None:
            self.years = calculated_years

        elif not isclose(
            self.years,
            calculated_years,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "Employment duration conflicts with the employment period."
            )

        return self


class CandidateEducation(BaseModel):
    degree: str = Field(min_length=1)
    field_of_study: str | None = None
    institution: str | None = None
    date_range: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class CandidateProfile(BaseModel):
    candidate_id: str = Field(min_length=1)

    identity: CandidateIdentity = Field(default_factory=CandidateIdentity)

    skills: list[str] = Field(default_factory=list)
    experiences: list[CandidateExperience] = Field(default_factory=list)
    education: list[CandidateEducation] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)

    evidence: list[CandidateEvidence] = Field(default_factory=list)
