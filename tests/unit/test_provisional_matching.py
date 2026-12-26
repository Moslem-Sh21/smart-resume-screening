import pytest

from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.job import JobProfile
from resume_screening.services.candidate_extractor import (
    extract_candidate_profile,
)
from resume_screening.services.job_extractor import (
    extract_job_profile,
)
from resume_screening.services.matcher import match_job


def make_candidate() -> CandidateProfile:
    return extract_candidate_profile(
        candidate_id="candidate-001",
        markdown="""
# Work Experience
Software Engineer | Company A | Jan 2020 - Jan 2026
- Developed Python APIs.
- Deployed applications using Docker.
""",
    )


def make_job(description: str) -> JobProfile:
    return extract_job_profile(
        job_id="job-001",
        title="Software Engineer",
        job_description=description,
    )


def test_unknown_durations_do_not_hide_assessed_score() -> None:
    candidate = make_candidate()

    job = make_job(
        """
## Required Qualifications

- Python skills.
- AWS skills.
- 3+ years of Python experience.
- 5+ years of software engineering experience.
"""
    )

    result = match_job(candidate, job)

    assert result.overall_score == 0.5
    assert result.required_score == 0.5
    assert result.overall_score_status == "provisional"
    assert result.required_assessment_coverage == 0.5

    assert result.assessed_requirements == 2
    assert result.unknown_requirements == 2

    unknown_matches = [
        match
        for match in result.requirement_matches
        if match.duration_status == "unknown"
    ]

    assert len(unknown_matches) == 2

    assert result.unassessed_required_requirement_ids == [
        match.requirement_id
        for match in unknown_matches
    ]

    for match in unknown_matches:
        assert match.score is None
        assert match.observed_years is None

    assert unknown_matches[0].duration_scope == "skill_specific"
    assert unknown_matches[1].duration_scope == "unspecified"

    assert (
        unknown_matches[0].estimated_relevant_employment_years
        == 6.0
    )


def test_zero_score_can_still_be_provisional() -> None:
    job = make_job(
        """
## Required Qualifications

- AWS skills.
- 3+ years of Python experience.
"""
    )

    result = match_job(make_candidate(), job)

    assert result.overall_score == 0.0
    assert result.overall_score_status == "provisional"
    assert result.required_assessment_coverage == 0.5


def test_unassessed_required_uses_no_preferred_fallback() -> None:
    job = make_job(
        """
## Required Qualifications

- 3+ years of Python experience.

## Preferred Qualifications

- Docker skills.
"""
    )

    result = match_job(make_candidate(), job)

    assert result.overall_score is None
    assert result.required_score is None
    assert result.preferred_score == 1.0

    assert result.overall_score_status == "unavailable"
    assert result.required_assessment_coverage == 0.0


def test_fully_assessed_required_scores_are_complete() -> None:
    job = make_job(
        """
## Required Qualifications

- Python skills.
- AWS skills.
"""
    )

    result = match_job(make_candidate(), job)

    assert result.overall_score == 0.5
    assert result.overall_score_status == "complete"
    assert result.required_assessment_coverage == 1.0
    assert not result.unassessed_required_requirement_ids


def test_general_employment_duration_is_still_assessable() -> None:
    job = make_job(
        """
## Required Qualifications

- 5+ years of professional experience.
"""
    )

    result = match_job(make_candidate(), job)

    assert result.overall_score == 1.0
    assert result.overall_score_status == "complete"
    assert result.required_assessment_coverage == 1.0
    assert result.requirement_matches[0].observed_years == 6.0


@pytest.mark.parametrize(
    ("requirements", "expected_status"),
    [
        (
            "- Docker skills.",
            "complete",
        ),
        (
            "- Docker skills.\n- Excellent communication.",
            "provisional",
        ),
    ],
)
def test_preferred_only_job(
    requirements: str,
    expected_status: str,
) -> None:
    job = make_job(
        f"## Preferred Qualifications\n\n{requirements}"
    )

    result = match_job(make_candidate(), job)

    assert result.overall_score == 1.0
    assert result.overall_score_status == expected_status
    assert result.required_assessment_coverage is None
    assert not result.unassessed_required_requirement_ids


def test_empty_job_has_no_score() -> None:
    job = JobProfile(
        job_id="job-001",
        title="Software Engineer",
    )

    result = match_job(make_candidate(), job)

    assert result.overall_score is None
    assert result.overall_score_status == "unavailable"
    assert result.required_assessment_coverage is None
