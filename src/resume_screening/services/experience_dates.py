import re
from datetime import date

from resume_screening.schemas.candidate import EmploymentPeriod

MONTH_NUMBERS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

MONTH_PATTERN = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
    r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|"
    r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)

MONTH_YEAR_PATTERN = rf"{MONTH_PATTERN}\s+(?:19|20)\d{{2}}"

EMPLOYMENT_RANGE_PATTERN = re.compile(
    rf"(?P<start>{MONTH_YEAR_PATTERN})"
    rf"\s*(?:-|–|—|to)\s*"
    rf"(?P<end>{MONTH_YEAR_PATTERN}|Present|Current)",
    re.IGNORECASE,
)


def parse_month_year(value: str) -> date:
    month, year = value.split()

    return date(
        int(year),
        MONTH_NUMBERS[month[:3].lower()],
        1,
    )


def parse_employment_period(
    date_range: str | None,
    *,
    as_of: date | None = None,
) -> EmploymentPeriod | None:
    """Calculate a month-resolution interval without inventing missing dates."""
    if not date_range:
        return None

    match = EMPLOYMENT_RANGE_PATTERN.fullmatch(
        date_range.strip()
    )

    if match is None:
        return None

    reference_date = as_of or date.today()

    reference_month = reference_date.replace(day=1)

    start_month = parse_month_year(
        match.group("start")
    )

    end_text = match.group("end")

    if end_text.casefold() in {"present", "current"}:
        end_month = reference_month
    else:
        end_month = parse_month_year(end_text)

    months = (
        (end_month.year - start_month.year) * 12
        + end_month.month
        - start_month.month
    )

    if not 1 <= months <= 720:
        return None

    if end_month > reference_month:
        return None

    return EmploymentPeriod(
        start_month=start_month,
        end_month=end_month,
    )
