import json

import pytest
from pydantic import ValidationError

from resume_screening.schemas.job import JobRequirement
from resume_screening.schemas.requirement_decomposition import (
    RequirementCondition,
    RequirementDecomposition,
)
from resume_screening.services.requirement_decomposition import (
    build_decomposition_prompt,
    validate_decomposition,
)


def make_condition(
    condition_id: str,
    description: str,
) -> RequirementCondition:
    return RequirementCondition(
        condition_id=condition_id,
        description=description,
        source_quote=description,
    )


@pytest.fixture
def conditions() -> list[RequirementCondition]:
    return [
        make_condition("c1", "Python"),
        make_condition("c2", "Java"),
        make_condition("c3", "SQL"),
    ]


@pytest.fixture
def requirement() -> JobRequirement:
    return JobRequirement(
        requirement_id="req-001",
        description="Python or Java, together with SQL.",
        category="skill",
        importance="required",
    )


def test_single_condition(
    conditions: list[RequirementCondition],
) -> None:
    decomposition = RequirementDecomposition(
        status="proposed",
        conditions=conditions[:1],
        alternative_groups=[["c1"]],
        reason="Single condition.",
    )

    assert len(decomposition.conditions) == 1


def test_and_conditions(
    conditions: list[RequirementCondition],
) -> None:
    decomposition = RequirementDecomposition(
        status="proposed",
        conditions=conditions[:2],
        alternative_groups=[["c1", "c2"]],
        reason="Both conditions are required.",
    )

    assert decomposition.alternative_groups == [["c1", "c2"]]


def test_or_conditions(
    conditions: list[RequirementCondition],
) -> None:
    decomposition = RequirementDecomposition(
        status="proposed",
        conditions=conditions[:2],
        alternative_groups=[["c1"], ["c2"]],
        reason="Either condition is sufficient.",
    )

    assert len(decomposition.alternative_groups) == 2


def test_mixed_logic(
    conditions: list[RequirementCondition],
    requirement: JobRequirement,
) -> None:
    decomposition = RequirementDecomposition(
        status="proposed",
        conditions=conditions,
        alternative_groups=[
            ["c1", "c3"],
            ["c2", "c3"],
        ],
        reason="Python or Java, with SQL.",
    )

    validate_decomposition(requirement, decomposition)


def test_review_required() -> None:
    decomposition = RequirementDecomposition(
        status="needs_review",
        conditions=[],
        alternative_groups=[],
        reason="The duration scope is ambiguous.",
    )

    assert decomposition.status == "needs_review"


@pytest.mark.parametrize(
    "groups",
    [
        [],
        [[]],
        [["c1", "c1", "c2", "c3"]],
        [["c1", "c2", "c4"]],
        [["c1"]],
        [
            ["c1", "c2", "c3"],
            ["c3", "c2", "c1"],
        ],
    ],
)
def test_invalid_groups(
    conditions: list[RequirementCondition],
    groups: list[list[str]],
) -> None:
    with pytest.raises(ValidationError):
        RequirementDecomposition(
            status="proposed",
            conditions=conditions,
            alternative_groups=groups,
            reason="Invalid decomposition.",
        )


def test_duplicate_condition_ids(
    conditions: list[RequirementCondition],
) -> None:
    with pytest.raises(
        ValidationError,
        match="Duplicate condition IDs",
    ):
        RequirementDecomposition(
            status="proposed",
            conditions=[
                conditions[0],
                conditions[0],
            ],
            alternative_groups=[["c1"]],
            reason="Duplicate ID.",
        )


def test_review_required_with_conditions(
    conditions: list[RequirementCondition],
) -> None:
    with pytest.raises(ValidationError):
        RequirementDecomposition(
            status="needs_review",
            conditions=conditions,
            alternative_groups=[["c1", "c2", "c3"]],
            reason="Ambiguous requirement.",
        )


def test_fabricated_source_quote(
    requirement: JobRequirement,
) -> None:
    decomposition = RequirementDecomposition(
        status="proposed",
        conditions=[
            make_condition("c1", "Kubernetes"),
        ],
        alternative_groups=[["c1"]],
        reason="Fabricated requirement.",
    )

    with pytest.raises(
        ValueError,
        match="Condition quotation not found",
    ):
        validate_decomposition(requirement, decomposition)


def test_prompt_preserves_original_requirement(
    requirement: JobRequirement,
) -> None:
    prompt = build_decomposition_prompt(requirement)

    payload = json.loads(prompt.split("\n\n")[-1])

    assert payload["requirement"] == requirement.description


def test_blank_condition() -> None:
    with pytest.raises(ValidationError):
        make_condition("c1", "   ")


def test_blank_requirement() -> None:
    requirement = JobRequirement(
        requirement_id="req-001",
        description="   ",
        category="skill",
        importance="required",
    )

    with pytest.raises(ValueError):
        build_decomposition_prompt(requirement)
