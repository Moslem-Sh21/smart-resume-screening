from collections.abc import Sequence
from dataclasses import dataclass

from resume_screening.schemas.candidate import (
    CandidateExperience,
    EmploymentPeriod,
)


@dataclass(frozen=True)
class EmploymentDurationSummary:
    calendar_months: int | None
    longest_reported_years: float | None
    has_missing_duration: bool
    reported_duration_count: int

    @property
    def calendar_years(self) -> float | None:
        if self.calendar_months is None:
            return None

        return self.calendar_months / 12

    @property
    def known_years_lower_bound(self) -> float | None:
        known: list[float] = []

        calendar_years = self.calendar_years

        if calendar_years is not None:
            known.append(calendar_years)

        if self.longest_reported_years is not None:
            known.append(self.longest_reported_years)

        return max(known) if known else None

    @property
    def has_uncertain_overlap(self) -> bool:
        return (
            self.reported_duration_count > 1
            or (
                self.reported_duration_count > 0
                and self.calendar_months is not None
            )
        )


def merge_employment_months(
    periods: Sequence[EmploymentPeriod],
) -> int:
    intervals = sorted(
        (
            period.start_month.year * 12
            + period.start_month.month - 1,
            period.end_month.year * 12
            + period.end_month.month - 1,
        )
        for period in periods
    )

    if not intervals:
        return 0

    current_start, current_end = intervals[0]
    total_months = 0

    for start, end in intervals[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total_months += current_end - current_start
            current_start = start
            current_end = end

    total_months += current_end - current_start

    return total_months


def summarize_employment_duration(
    experiences: Sequence[CandidateExperience],
) -> EmploymentDurationSummary:
    periods: list[EmploymentPeriod] = []
    reported_years: list[float] = []
    has_missing_duration = False

    for experience in experiences:
        if experience.employment_period is not None:
            periods.append(experience.employment_period)

        elif experience.years is not None:
            reported_years.append(experience.years)

        else:
            has_missing_duration = True

    return EmploymentDurationSummary(
        calendar_months=(
            merge_employment_months(periods)
            if periods
            else None
        ),
        longest_reported_years=(
            max(reported_years)
            if reported_years
            else None
        ),
        has_missing_duration=has_missing_duration,
        reported_duration_count=len(reported_years),
    )
