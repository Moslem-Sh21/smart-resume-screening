from datetime import date

import pytest
from pydantic import ValidationError

from resume_screening.schemas.candidate import (
    CandidateExperience,
    EmploymentPeriod,
)
from resume_screening.services.candidate_extractor import (
    extract_candidate_profile,
    extract_experiences,
)
from resume_screening.services.experience_dates import (
    parse_employment_period,
)

AS_OF = date(2026, 12, 1)


@pytest.mark.parametrize(
    ("date_range", "expected_months"),
    [
        ("Jan 2020 - Jan 2024", 48),
        ("February 2020 - March 2021", 13),
        ("Sep 2022 - Sep 2023", 12),
        ("Sept 2022 - September 2023", 12),
        ("Jan 2020 – Jan 2022", 24),
        ("Jan 2020 — Jan 2023", 36),
        ("Jan 2020 to Jan 2021", 12),
        ("Jan 2026 - Present", 11),
        ("Jan 2026 - Current", 11),
        ("Nov 2025 - Feb 2026", 3),
    ],
)
def test_valid_employment_period(
    date_range: str,
    expected_months: int,
) -> None:
    period = parse_employment_period(
        date_range,
        as_of=AS_OF,
    )

    assert period is not None
    assert period.months == expected_months
    assert period.years == pytest.approx(
        expected_months / 12
    )


@pytest.mark.parametrize(
    "date_range",
    [
        "",
        "Unknown",
        "2020 - 2024",
        "Jan 2020",
        "Jan 2020 - Jan 2020",
        "Jan 2024 - Jan 2020",
        "Jan 2027 - Present",
        "Jan 2025 - Jan 2027",
        "InvalidMonth 2020 - Jan 2024",
    ],
)
def test_invalid_or_ambiguous_period(
    date_range: str,
) -> None:
    assert parse_employment_period(
        date_range,
        as_of=AS_OF,
    ) is None


def test_period_preserves_month_boundaries() -> None:
    period = parse_employment_period(
        "Jan 2020 - Jun 2023",
        as_of=AS_OF,
    )

    assert period is not None
    assert period.start_month == date(2020, 1, 1)
    assert period.end_month == date(2023, 6, 1)


def test_present_uses_explicit_reference_date() -> None:
    period = parse_employment_period(
        "Jan 2024 - Present",
        as_of=date(2025, 7, 15),
    )

    assert period is not None
    assert period.end_month == date(2025, 7, 1)
    assert period.months == 18


def test_experience_derives_years_from_period() -> None:
    experience = CandidateExperience(
        title="Software Engineer",
        employment_period=EmploymentPeriod(
            start_month=date(2020, 1, 1),
            end_month=date(2024, 1, 1),
        ),
    )

    assert experience.years == 4.0


def test_inconsistent_duration_is_rejected() -> None:
    with pytest.raises(ValidationError):
        CandidateExperience(
            title="Software Engineer",
            years=10.0,
            employment_period=EmploymentPeriod(
                start_month=date(2020, 1, 1),
                end_month=date(2024, 1, 1),
            ),
        )


def test_legacy_explicit_duration_is_preserved() -> None:
    experience = CandidateExperience(
        title="Software Engineer",
        years=3.0,
    )

    assert experience.years == 3.0
    assert experience.employment_period is None


def test_extraction_calculates_employment_duration() -> None:
    experiences = extract_experiences(
        """
Software Engineer | Example Company | Jan 2020 - Jan 2024
- Developed Python APIs.
""",
        as_of=AS_OF,
    )

    assert len(experiences) == 1
    assert experiences[0].years == 4.0
    assert experiences[0].employment_period is not None
    assert experiences[0].date_range == "Jan 2020 - Jan 2024"


def test_extraction_preserves_unknown_duration() -> None:
    experiences = extract_experiences(
        """
Software Engineer | Example Company | 2020 - 2024
- Developed Python APIs.
""",
        as_of=AS_OF,
    )

    assert len(experiences) == 1
    assert experiences[0].years is None
    assert experiences[0].employment_period is None


def test_candidate_profile_contains_employment_duration() -> None:
    candidate = extract_candidate_profile(
        candidate_id="candidate-001",
        markdown="""
# Skills

Python, Docker

# Work Experience

Software Engineer | Example Company | Jan 2020 - Jan 2024

- Developed Python APIs.
- Deployed applications using Docker.
""",
        as_of=AS_OF,
    )

    assert len(candidate.experiences) == 1
    assert candidate.experiences[0].years == 4.0
    assert candidate.experiences[0].employment_period is not None
    assert len(candidate.evidence) > 0
