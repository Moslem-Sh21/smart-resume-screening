from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class RequirementCondition(BaseModel):
    """An individual condition from a job requirement."""

    model_config = ConfigDict(extra="forbid")

    condition_id: str
    description: str
    source_quote: str

    @field_validator(
        "condition_id",
        "description",
        "source_quote",
    )
    @classmethod
    def validate_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(
                "Condition fields must not be blank."
            )

        return value


class RequirementDecomposition(BaseModel):
    """Proposed Boolean decomposition of a requirement."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["proposed", "needs_review"]

    conditions: list[RequirementCondition]
    alternative_groups: list[list[str]]

    reason: str

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Reason must not be blank.")

        return value

    @model_validator(mode="after")
    def validate_decomposition(self) -> Self:

        if self.status == "needs_review":
            if self.conditions or self.alternative_groups:
                raise ValueError(
                    "Review-required decompositions must not "
                    "contain executable conditions."
                )

            return self

        if not self.conditions or not self.alternative_groups:
            raise ValueError(
                "Conditions and alternative groups are required."
            )

        if len(self.conditions) > 12:
            raise ValueError("Too many conditions.")

        if len(self.alternative_groups) > 16:
            raise ValueError("Too many alternative groups.")

        condition_ids = [
            condition.condition_id
            for condition in self.conditions
        ]

        valid_ids = set(condition_ids)

        if len(condition_ids) != len(valid_ids):
            raise ValueError("Duplicate condition IDs.")

        used_ids: set[str] = set()
        seen_groups: set[frozenset[str]] = set()

        for group in self.alternative_groups:

            if not group:
                raise ValueError(
                    "Alternative groups must not be empty."
                )

            group_ids = set(group)

            if len(group_ids) != len(group):
                raise ValueError(
                    "Duplicate IDs within an alternative group."
                )

            if not group_ids.issubset(valid_ids):
                raise ValueError(
                    "Unknown condition ID in alternative group."
                )

            frozen_group = frozenset(group_ids)

            if frozen_group in seen_groups:
                raise ValueError("Duplicate alternative groups.")

            seen_groups.add(frozen_group)
            used_ids.update(group_ids)

        if used_ids != valid_ids:
            raise ValueError("Unused conditions are not allowed.")

        return self
