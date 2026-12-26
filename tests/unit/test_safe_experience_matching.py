from datetime import date

import pytest

from resume_screening.schemas.candidate import (
    CandidateExperience,
    CandidateProfile,
    EmploymentPeriod,
)
from resume_screening.schemas.job import (
    JobProfile,
    JobRequirement,
)
from resume_screening.services.candidate_extractor import (
    extract_candidate_profile,
)
from resume_screening.services.matcher import (
    match_job,
    match_requirement,
    match_requirement_years,
)


def make_experience(
    start: int,
    end: int,
    skills: list[str],
) -> CandidateExperience:
    return CandidateExperience(
        title="Engineer",
        skills=skills,
        employment_period=EmploymentPeriod(
            start_month=date(start, 1, 1),
            end_month=date(end, 1, 1),
        ),
    )


def make_requirement(
    description: str = "5+ years of work experience.",
    minimum_years: float = 5,
    skills: list[str] | None = None,
) -> JobRequirement:
    return JobRequirement(
        requirement_id="req-001",
        description=description,
        category="experience",
        importance="required",
        minimum_years=minimum_years,
        normalized_skills=skills or [],
    )


def test_overlapping_general_employment_is_merged() -> None:
    candidate = CandidateProfile(
        candidate_id="candidate-001",
        experiences=[
            make_experience(2020, 2024, ["Python"]),
            make_experience(2022, 2025, ["SQL"]),
        ],
    )

    result = match_requirement_years(
        candidate,
        make_requirement(),
    )

    assert result.observed_years == 5.0
    assert result.status == "matched"
    assert result.score == 1.0


def test_overlapping_dates_cannot_inflate_score() -> None:
    candidate = CandidateProfile(
        candidate_id="candidate-001",
        experiences=[
            make_experience(2020, 2024, ["Python"]),
            make_experience(2022, 2025, ["SQL"]),
        ],
    )

    result = match_requirement_years(
        candidate,
        make_requirement(
            description="6 years of work experience.",
            minimum_years=6,
        ),
    )

    assert result.observed_years == 5.0
    assert result.status == "partial"
    assert result.score == pytest.approx(5 / 6)


def test_undated_roles_do_not_inflate_general_duration() -> None:
    candidate = CandidateProfile(
        candidate_id="candidate-001",
        experiences=[
            CandidateExperience(title="Engineer", years=3),
            CandidateExperience(title="Engineer", years=4),
        ],
    )

    result = match_requirement_years(
        candidate,
        make_requirement(),
    )

    assert result.observed_years == 4.0
    assert result.status == "unknown"
    assert result.score is None


def test_relevant_role_duration_is_not_skill_duration() -> None:
    candidate = CandidateProfile(
        candidate_id="candidate-001",
        experiences=[
            make_experience(2020, 2025, ["Python"]),
        ],
    )

    result = match_requirement_years(
        candidate,
        make_requirement(
            description="5 years of Python experience.",
            skills=["Python"],
        ),
    )

    assert result.observed_years is None
    assert result.estimated_relevant_employment_years == 5.0
    assert result.duration_scope == "skill_specific"
    assert result.duration_status == "unknown"
    assert result.score is None


def test_separate_skills_do_not_form_combined_duration() -> None:
    candidate = CandidateProfile(
        candidate_id="candidate-001",
        experiences=[
            make_experience(2020, 2024, ["Python"]),
            make_experience(2024, 2026, ["AWS"]),
        ],
    )

    result = match_requirement_years(
        candidate,
        make_requirement(
            description="5 years of Python and AWS experience.",
            skills=["Python", "AWS"],
        ),
    )

    assert result.observed_years is None
    assert result.estimated_relevant_employment_years is None
    assert result.status == "unknown"


def test_unrecognized_domain_does_not_count_all_employment() -> None:
    candidate = CandidateProfile(
        candidate_id="candidate-001",
        experiences=[
            make_experience(2020, 2025, ["Python"]),
        ],
    )

    result = match_requirement_years(
        candidate,
        make_requirement(
            description="5 years of aviation experience.",
        ),
    )

    assert result.duration_scope == "unspecified"
    assert result.status == "unknown"
    assert result.observed_years is None
    assert result.estimated_relevant_employment_years is None


def test_unknown_duration_does_not_receive_full_credit() -> None:
    candidate = CandidateProfile(
        candidate_id="candidate-001",
        experiences=[
            make_experience(2020, 2025, ["Python"]),
        ],
    )

    result = match_requirement(
        candidate,
        make_requirement(
            description="5 years of Python experience.",
            skills=["Python"],
        ),
    )

    assert result.matched_skills == ["Python"]
    assert result.status == "partial"
    assert result.score is None
    assert result.duration_status == "unknown"


def test_unknown_required_duration_defers_overall_score() -> None:
    candidate = CandidateProfile(
        candidate_id="candidate-001",
        skills=["Python", "Docker"],
        experiences=[
            make_experience(2020, 2025, ["Python"]),
        ],
    )

    job = JobProfile(
        job_id="job-001",
        title="Engineer",
        requirements=[
            make_requirement(
                description="5 years of Python experience.",
                skills=["Python"],
            ),
            JobRequirement(
                requirement_id="req-002",
                description="Docker preferred.",
                category="skill",
                importance="preferred",
                normalized_skills=["Docker"],
            ),
        ],
    )

    result = match_job(candidate, job)

    assert result.preferred_score == 1.0
    assert result.overall_score is None
    assert result.unknown_requirements == 1


def test_extracted_resume_supports_general_duration_matching() -> None:
    candidate = extract_candidate_profile(
        candidate_id="candidate-001",
        markdown="""
# Work Experience
Software Engineer | Company A | Jan 2020 - Jan 2024
- Developed Python APIs using FastAPI.
Data Engineer | Company B | Jan 2022 - Jan 2025
- Developed SQL pipelines.
""",
        as_of=date(2026, 12, 1),
    )

    result = match_requirement(
        candidate,
        make_requirement(),
    )

    assert result.observed_years == 5.0
    assert result.status == "matched"
    assert result.evidence_ids

    available_ids = {
        item.evidence_id
        for item in candidate.evidence
    }

    assert set(result.evidence_ids).issubset(available_ids)


def test_known_duration_can_satisfy_minimum_despite_missing_job() -> None:
    candidate = CandidateProfile(
        candidate_id="candidate-001",
        experiences=[
            make_experience(2020, 2025, ["Python"]),
            CandidateExperience(title="Engineer"),
        ],
    )

    result = match_requirement_years(
        candidate,
        make_requirement(),
    )

    assert result.observed_years == 5.0
    assert result.status == "matched"
    assert result.score == 1.0
