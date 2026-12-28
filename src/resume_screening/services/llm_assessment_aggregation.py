from resume_screening.schemas.llm_assessment import (
    AssessmentResponse,
    ConditionResult,
)
from resume_screening.schemas.llm_assessment_summary import (
    AlternativeAssessmentSummary,
    ConditionAssessmentSummary,
    ConditionStatus,
    GroupStatus,
    RequirementAssessmentSummary,
    RequirementStatus,
)
from resume_screening.schemas.requirement_decomposition import (
    RequirementDecomposition,
)


def assess_condition(
    condition: ConditionResult,
) -> ConditionStatus:
    """Derive condition status from evidence relationships."""

    support = bool(condition.supporting_citations)

    contradiction = bool(
        condition.contradicting_citations
    )

    if support and contradiction:
        return "conflicting_evidence"

    if contradiction:
        return "contradicted"

    if support:
        return "supported"

    return "insufficient_evidence"


def aggregate_and_group(
    statuses: list[ConditionStatus],
) -> GroupStatus:
    """Aggregate conditions connected by AND."""

    if not statuses:
        raise ValueError("AND group must not be empty.")

    if all(status == "supported" for status in statuses):
        return "supported"

    if "contradicted" in statuses:
        return "contradicted"

    if "conflicting_evidence" in statuses:
        return "conflicting_evidence"

    if "supported" in statuses:
        return "partially_supported"

    return "insufficient_evidence"


def aggregate_or_groups(
    statuses: list[GroupStatus],
) -> RequirementStatus:
    """Aggregate alternative groups connected by OR."""

    if not statuses:
        raise ValueError("Alternative groups must not be empty.")

    if "supported" in statuses:
        return "supported"

    if all(status == "contradicted" for status in statuses):
        return "contradicted"

    if "conflicting_evidence" in statuses:
        return "conflicting_evidence"

    if "partially_supported" in statuses:
        return "partially_supported"

    return "insufficient_evidence"


def aggregate_requirement_assessment(
    decomposition: RequirementDecomposition,
    assessment: AssessmentResponse | None,
) -> RequirementAssessmentSummary:
    """Aggregate a previously grounded evidence assessment."""

    decomposition = RequirementDecomposition.model_validate(
        decomposition.model_dump()
    )

    if decomposition.status == "needs_review":

        if assessment is not None:
            raise ValueError(
                "Cannot aggregate an assessment for an "
                "ambiguous decomposition."
            )

        return RequirementAssessmentSummary(
            status="needs_review",
            conditions=[],
            alternatives=[],
            has_conflicting_evidence=False,
        )

    if assessment is None:
        raise ValueError(
            "An assessment is required for a proposed decomposition."
        )

    assessment = AssessmentResponse.model_validate(
        assessment.model_dump()
    )

    expected_ids = {
        condition.condition_id
        for condition in decomposition.conditions
    }

    actual_ids = {
        condition.condition_id
        for condition in assessment.conditions
    }

    if expected_ids != actual_ids:
        raise ValueError(
            "Assessment condition IDs do not match decomposition."
        )

    statuses: dict[str, ConditionStatus] = {
        condition.condition_id: assess_condition(condition)
        for condition in assessment.conditions
    }

    condition_summaries = [
        ConditionAssessmentSummary(
            condition_id=condition.condition_id,
            status=statuses[condition.condition_id],
        )
        for condition in decomposition.conditions
    ]

    alternatives = [
        AlternativeAssessmentSummary(
            condition_ids=group,
            status=aggregate_and_group(
                [statuses[condition_id] for condition_id in group]
            ),
        )
        for group in decomposition.alternative_groups
    ]

    overall_status = aggregate_or_groups(
        [group.status for group in alternatives]
    )

    return RequirementAssessmentSummary(
        status=overall_status,
        conditions=condition_summaries,
        alternatives=alternatives,
        has_conflicting_evidence=(
            "conflicting_evidence" in statuses.values()
        ),
    )
