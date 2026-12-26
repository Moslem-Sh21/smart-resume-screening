from datetime import date

from resume_screening.schemas.candidate import (
    CandidateExperience,
    EmploymentPeriod,
)
from resume_screening.services.experience_duration import (
    merge_employment_months,
    summarize_employment_duration,
)


def make_period(
    start_year: int,
    end_year: int,
) -> EmploymentPeriod:
    return EmploymentPeriod(
        start_month=date(start_year, 1, 1),
        end_month=date(end_year, 1, 1),
    )


def test_overlapping_periods_are_not_double_counted() -> None:
    periods = [
        make_period(2020, 2024),
        make_period(2022, 2025),
    ]

    assert merge_employment_months(periods) == 60


def test_non_overlapping_periods_are_added() -> None:
    periods = [
        make_period(2018, 2020),
        make_period(2022, 2025),
    ]

    assert merge_employment_months(periods) == 60


def test_adjacent_periods_are_merged() -> None:
    periods = [
        make_period(2020, 2022),
        make_period(2022, 2025),
    ]

    assert merge_employment_months(periods) == 60


def test_nested_period_is_not_counted_twice() -> None:
    periods = [
        make_period(2020, 2025),
        make_period(2021, 2023),
    ]

    assert merge_employment_months(periods) == 60


def test_identical_periods_are_not_counted_twice() -> None:
    periods = [
        make_period(2020, 2025),
        make_period(2020, 2025),
    ]

    assert merge_employment_months(periods) == 60


def test_unsorted_periods_produce_correct_result() -> None:
    periods = [
        make_period(2023, 2025),
        make_period(2020, 2022),
        make_period(2021, 2024),
    ]

    assert merge_employment_months(periods) == 60


def test_empty_periods() -> None:
    assert merge_employment_months([]) == 0


def test_summary_uses_unique_calendar_months() -> None:
    experiences = [
        CandidateExperience(
            title="Software Engineer",
            employment_period=make_period(2020, 2024),
        ),
        CandidateExperience(
            title="Data Engineer",
            employment_period=make_period(2022, 2025),
        ),
    ]

    summary = summarize_employment_duration(experiences)

    assert summary.calendar_months == 60
    assert summary.calendar_years == 5.0
    assert summary.known_years_lower_bound == 5.0
    assert not summary.has_missing_duration
    assert not summary.has_uncertain_overlap


def test_undated_durations_are_not_added() -> None:
    experiences = [
        CandidateExperience(
            title="Software Engineer",
            years=3,
        ),
        CandidateExperience(
            title="Data Engineer",
            years=4,
        ),
    ]

    summary = summarize_employment_duration(experiences)

    assert summary.calendar_months is None
    assert summary.longest_reported_years == 4.0
    assert summary.known_years_lower_bound == 4.0
    assert summary.has_uncertain_overlap


def test_dated_and_undated_durations_are_not_added() -> None:
    experiences = [
        CandidateExperience(
            title="Software Engineer",
            employment_period=make_period(2020, 2024),
        ),
        CandidateExperience(
            title="Data Engineer",
            years=3,
        ),
    ]

    summary = summarize_employment_duration(experiences)

    assert summary.calendar_years == 4.0
    assert summary.longest_reported_years == 3.0
    assert summary.known_years_lower_bound == 4.0
    assert summary.has_uncertain_overlap


def test_missing_duration_preserves_uncertainty() -> None:
    experiences = [
        CandidateExperience(
            title="Software Engineer",
            years=3,
        ),
        CandidateExperience(
            title="Data Engineer",
        ),
    ]

    summary = summarize_employment_duration(experiences)

    assert summary.known_years_lower_bound == 3.0
    assert summary.has_missing_duration


def test_all_missing_durations_remain_unknown() -> None:
    summary = summarize_employment_duration(
        [
            CandidateExperience(
                title="Software Engineer",
            ),
        ]
    )

    assert summary.calendar_months is None
    assert summary.known_years_lower_bound is None
    assert summary.has_missing_duration


def test_empty_experiences_remain_unknown() -> None:
    summary = summarize_employment_duration([])

    assert summary.known_years_lower_bound is None


def test_explicit_zero_duration_is_not_missing() -> None:
    summary = summarize_employment_duration(
        [
            CandidateExperience(
                title="Intern",
                years=0,
            ),
        ]
    )

    assert summary.known_years_lower_bound == 0.0
    assert not summary.has_missing_duration
