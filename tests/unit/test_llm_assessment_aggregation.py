import pytest

from resume_screening.schemas.llm_assessment import (
    AssessmentResponse,
    Citation,
    ConditionResult,
)
from resume_screening.schemas.llm_assessment_summary import (
    ConditionStatus,
    GroupStatus,
    RequirementStatus,
)
from resume_screening.schemas.requirement_decomposition import (
    RequirementCondition,
    RequirementDecomposition,
)
from resume_screening.services.llm_assessment_aggregation import (
    aggregate_and_group,
    aggregate_or_groups,
    aggregate_requirement_assessment,
)


def make_decomposition(
    groups: list[list[str]],
) -> RequirementDecomposition:

    condition_ids = dict.fromkeys(
        condition_id
        for group in groups
        for condition_id in group
    )

    return RequirementDecomposition(
        status="proposed",
        conditions=[
            RequirementCondition(
                condition_id=condition_id,
                description=condition_id,
                source_quote=condition_id,
            )
            for condition_id in condition_ids
        ],
        alternative_groups=groups,
        reason="Synthetic logical decomposition.",
    )


def make_assessment(
    statuses: dict[str, ConditionStatus],
) -> AssessmentResponse:

    conditions = []

    for condition_id, status in statuses.items():

        support = []
        contradiction = []

        if status in ("supported", "conflicting_evidence"):
            support.append(
                Citation(
                    evidence_id=f"{condition_id}-support",
                    quote="Supporting evidence.",
                )
            )

        if status in ("contradicted", "conflicting_evidence"):
            contradiction.append(
                Citation(
                    evidence_id=f"{condition_id}-contradiction",
                    quote="Contradicting evidence.",
                )
            )

        conditions.append(
            ConditionResult(
                condition_id=condition_id,
                supporting_citations=support,
                contradicting_citations=contradiction,
                related_insufficient_citations=[],
                explanation="Synthetic condition assessment.",
            )
        )

    return AssessmentResponse(
        conditions=conditions,
    )


@pytest.mark.parametrize(
    "groups,statuses,expected",
    [
        (
            [["c1"]],
            {"c1": "supported"},
            "supported",
        ),
        (
            [["c1"]],
            {"c1": "insufficient_evidence"},
            "insufficient_evidence",
        ),
        (
            [["c1"]],
            {"c1": "contradicted"},
            "contradicted",
        ),
        (
            [["c1"]],
            {"c1": "conflicting_evidence"},
            "conflicting_evidence",
        ),
        (
            [["c1", "c2"]],
            {"c1": "supported", "c2": "supported"},
            "supported",
        ),
        (
            [["c1", "c2"]],
            {"c1": "supported", "c2": "insufficient_evidence"},
            "partially_supported",
        ),
        (
            [["c1", "c2"]],
            {"c1": "supported", "c2": "contradicted"},
            "contradicted",
        ),
        (
            [["c1", "c2"]],
            {"c1": "conflicting_evidence", "c2": "insufficient_evidence"},
            "conflicting_evidence",
        ),
        (
            [["c1", "c2"]],
            {"c1": "conflicting_evidence", "c2": "contradicted"},
            "contradicted",
        ),
        (
            [["c1"], ["c2"]],
            {"c1": "supported", "c2": "contradicted"},
            "supported",
        ),
        (
            [["c1"], ["c2"]],
            {"c1": "supported", "c2": "conflicting_evidence"},
            "supported",
        ),
        (
            [["c1"], ["c2"]],
            {"c1": "contradicted", "c2": "contradicted"},
            "contradicted",
        ),
        (
            [["c1"], ["c2"]],
            {"c1": "contradicted", "c2": "insufficient_evidence"},
            "insufficient_evidence",
        ),
        (
            [["c1"], ["c2"]],
            {"c1": "conflicting_evidence", "c2": "insufficient_evidence"},
            "conflicting_evidence",
        ),
        (
            [["c1", "c3"], ["c2", "c3"]],
            {
                "c1": "contradicted",
                "c2": "supported",
                "c3": "supported",
            },
            "supported",
        ),
        (
            [["c1", "c3"], ["c2", "c3"]],
            {
                "c1": "supported",
                "c2": "contradicted",
                "c3": "insufficient_evidence",
            },
            "partially_supported",
        ),
        (
            [["c1", "c3"], ["c2", "c3"]],
            {
                "c1": "supported",
                "c2": "conflicting_evidence",
                "c3": "contradicted",
            },
            "contradicted",
        ),
        (
            [["c1", "c2"], ["c3"]],
            {
                "c1": "supported",
                "c2": "contradicted",
                "c3": "insufficient_evidence",
            },
            "insufficient_evidence",
        ),
    ],
)
def test_requirement_aggregation(
    groups: list[list[str]],
    statuses: dict[str, ConditionStatus],
    expected: RequirementStatus,
) -> None:

    decomposition = make_decomposition(groups)

    assessment = make_assessment(statuses)

    summary = aggregate_requirement_assessment(
        decomposition,
        assessment,
    )

    assert summary.status == expected

    assert summary.has_conflicting_evidence == (
        "conflicting_evidence" in statuses.values()
    )

    assert {
        condition.condition_id: condition.status
        for condition in summary.conditions
    } == statuses


@pytest.fixture
def ambiguous_plan() -> RequirementDecomposition:
    return RequirementDecomposition(
        status="needs_review",
        conditions=[],
        alternative_groups=[],
        reason="Ambiguous AND/OR logic.",
    )


def test_needs_review(
    ambiguous_plan: RequirementDecomposition,
) -> None:
    summary = aggregate_requirement_assessment(
        ambiguous_plan,
        None,
    )

    assert summary.status == "needs_review"
    assert summary.conditions == []
    assert summary.alternatives == []


def test_assessment_for_ambiguous_plan(
    ambiguous_plan: RequirementDecomposition,
) -> None:
    with pytest.raises(ValueError):
        aggregate_requirement_assessment(
            ambiguous_plan,
            make_assessment({"c1": "supported"}),
        )


def test_missing_assessment() -> None:
    with pytest.raises(ValueError):
        aggregate_requirement_assessment(
            make_decomposition([["c1"]]),
            None,
        )


@pytest.mark.parametrize(
    "statuses",
    [
        {"c1": "supported"},
        {
            "c1": "supported",
            "c2": "supported",
            "c3": "supported",
        },
    ],
)
def test_condition_mismatch(
    statuses: dict[str, ConditionStatus],
) -> None:
    with pytest.raises(
        ValueError,
        match="condition IDs do not match",
    ):
        aggregate_requirement_assessment(
            make_decomposition([["c1", "c2"]]),
            make_assessment(statuses),
        )


def test_alternative_group_details() -> None:
    summary = aggregate_requirement_assessment(
        make_decomposition(
            [["c1", "c2"], ["c3"]]
        ),
        make_assessment({
            "c1": "supported",
            "c2": "insufficient_evidence",
            "c3": "contradicted",
        }),
    )

    expected: list[GroupStatus] = [
        "partially_supported",
        "contradicted",
    ]

    assert [
        group.status
        for group in summary.alternatives
    ] == expected


def test_empty_and_group() -> None:
    with pytest.raises(ValueError):
        aggregate_and_group([])


def test_empty_or_groups() -> None:
    with pytest.raises(ValueError):
        aggregate_or_groups([])
