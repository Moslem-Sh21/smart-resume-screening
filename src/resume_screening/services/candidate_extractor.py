import html
import re
from collections import defaultdict
from datetime import date

from resume_screening.schemas import (
    CandidateEducation,
    CandidateExperience,
    CandidateIdentity,
    CandidateProfile,
)
from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.services.evidence_chunker import (
    chunk_candidate_evidence,
)
from resume_screening.services.experience_dates import (
    parse_employment_period,
)
from resume_screening.services.job_extractor import (
    SKILL_ALIASES,
    extract_explicit_skills,
)

MARKDOWN_HEADING_PATTERN = re.compile(r"^#{1,6}\s+(.+?)\s*$")

EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

PHONE_PATTERN = re.compile(
    r"(?<!\d)"
    r"(?:\+?1[\s.-]?)?"
    r"(?:\(\d{3}\)|\d{3})"
    r"[\s.-]\d{3}[\s.-]\d{4}"
    r"(?!\d)"
)

URL_PATTERN = re.compile(r"https?://[^\s|]+")


SECTION_ALIASES = {
    "summary": "summary",
    "professional summary": "summary",
    "profile": "summary",
    "core expertise": "skills",
    "technical skills": "skills",
    "skills": "skills",
    "professional experience": "experience",
    "work experience": "experience",
    "experience": "experience",
    "employment history": "experience",
    "education": "education",
    "academic background": "education",
    "certifications": "certifications",
    "certificates": "certifications",
    "licenses & certifications": "certifications",
    "independent project": "other",
    "independent projects": "other",
    "projects": "other",
    "selected publications": "other",
    "publications": "other",
    "awards": "other",
}


SKILL_CATEGORY_LABELS = (
    "Technical Skills",
    "Core Expertise",
    "Programming & Data",
    "Programming & Data Processing",
    "Machine Learning & Statistics",
    "NLP & Generative AI",
    "Generative AI & LLMs",
    "Frameworks",
    "Frameworks & Libraries",
    "ML Engineering & APIs",
    "Cloud & ML Engineering",
    "Cloud & High-Performance Computing",
    "Data Visualization",
)


SKILL_CATEGORY_PATTERN = re.compile(
    r"(?i)(?:"
    + "|".join(
        re.escape(label)
        for label in SKILL_CATEGORY_LABELS
    )
    + r")\s*:"
)

SKILL_SPLIT_PATTERN = re.compile(r"[,|\n]+")


def normalize_heading(heading: str) -> str:
    return " ".join(heading.lower().split())


def split_resume_sections(markdown: str) -> dict[str, str]:
    section_lines: dict[str, list[str]] = defaultdict(list)
    current_section = "preamble"

    for line in markdown.splitlines():
        heading_match = MARKDOWN_HEADING_PATTERN.match(line.strip())

        if heading_match:
            heading = normalize_heading(heading_match.group(1))
            detected_section = SECTION_ALIASES.get(heading)

            if detected_section is not None:
                current_section = detected_section
                continue

        section_lines[current_section].append(line)

    return {
        section: "\n".join(lines).strip()
        for section, lines in section_lines.items()
        if "\n".join(lines).strip()
    }


def extract_candidate_identity(summary: str) -> CandidateIdentity:
    name: str | None = None

    for line in summary.splitlines():
        heading_match = MARKDOWN_HEADING_PATTERN.match(line.strip())

        if heading_match:
            candidate_name = heading_match.group(1).strip()

            if normalize_heading(candidate_name) not in SECTION_ALIASES:
                name = candidate_name
                break

    email_match = EMAIL_PATTERN.search(summary)
    phone_match = PHONE_PATTERN.search(summary)

    links = [
        url.rstrip(".,);]")
        for url in URL_PATTERN.findall(summary)
    ]

    return CandidateIdentity(
        name=name,
        email=email_match.group(0) if email_match else None,
        phone=phone_match.group(0) if phone_match else None,
        links=list(dict.fromkeys(links)),
    )


def normalize_skill(skill: str) -> str:
    return " ".join(
        skill.strip(" -*#•\t").split()
    )


def extract_skills(skills_section: str) -> list[str]:
    cleaned_section = html.unescape(skills_section)

    cleaned_section = SKILL_CATEGORY_PATTERN.sub(
        "\n",
        cleaned_section,
    )

    raw_skills = SKILL_SPLIT_PATTERN.split(cleaned_section)

    skills: list[str] = []
    seen: set[str] = set()

    for raw_skill in raw_skills:
        skill = normalize_skill(raw_skill)

        if not skill:
            continue

        comparison_key = skill.casefold()

        if comparison_key in seen:
            continue

        seen.add(comparison_key)
        skills.append(skill)

    return skills


MONTH_PATTERN = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
    r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|"
    r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)

DATE_TOKEN_PATTERN = rf"(?:{MONTH_PATTERN}\s+)?(?:19|20)\d{{2}}"

DATE_RANGE_PATTERN = re.compile(
    rf"\b{DATE_TOKEN_PATTERN}"
    rf"\s*(?:-|–|—|to)\s*"
    rf"(?:Present|Current|{DATE_TOKEN_PATTERN})\b",
    re.IGNORECASE,
)

MARKDOWN_HEADING_PREFIX_PATTERN = re.compile(r"^#{1,6}\s+")


def clean_experience_line(line: str) -> str:
    cleaned = html.unescape(line.strip())

    return MARKDOWN_HEADING_PREFIX_PATTERN.sub(
        "",
        cleaned,
    ).strip()


def is_experience_header(line: str) -> bool:
    cleaned = clean_experience_line(line)

    if cleaned.startswith(("-", "*", "•")):
        return False

    parts = [
        part.strip()
        for part in cleaned.split("|")
    ]

    if len(parts) < 3:
        return False

    return DATE_RANGE_PATTERN.search(parts[-1]) is not None


EMPLOYMENT_CLAUSE_PATTERN = re.compile(
    r";\s*|(?<=[.!?])\s+"
    r"|,?\s+(?:but|however|whereas)\s+"
    r"|\s+(?=without\s+(?:using|working\s+with)\b)",
    re.IGNORECASE,
)

EMPLOYMENT_SKILL_ALIAS_PATTERN = "|".join(
    re.escape(alias)
    for aliases in SKILL_ALIASES.values()
    for alias in aliases
)

NON_AFFIRMATIVE_SKILL_PATTERN = re.compile(
    r"\b(?:"
    r"no\s+(?:(?:prior|professional|hands-on)\s+)?"
    r"(?:experience|knowledge|exposure|familiarity)\b"
    r"|no\s+(?:(?:prior|professional|hands-on)\s+)?"
    rf"(?:{EMPLOYMENT_SKILL_ALIAS_PATTERN})\s+experience\b"
    r"|(?:never|not|did\s+not|have\s+not|has\s+not)\s+"
    r"(?:use[ds]?|work(?:ed)?\s+with|develop(?:ed)?|"
    r"implement(?:ed)?|deploy(?:ed)?|learn(?:ed)?|"
    r"familiar\s+with|experienced\s+with)\b"
    r"|unfamiliar\s+with\b"
    r"|lack(?:s|ed|ing)?\s+(?:of\s+)?"
    r"(?:experience|knowledge|exposure)\b"
    r"|without\s+(?:using|working\s+with|experience|knowledge)\b"
    r"|(?:planning|planned|plan|want(?:s|ed)?|hope(?:s|d)?)\s+to\s+"
    r"(?:learn|use|study|adopt|explore)\b"
    r"|(?:will|would)\s+(?:learn|use|study|adopt|explore)\b"
    r"|currently\s+learning\b|learning\s+to\s+(?:use|program)\b"
    r"|(?:completed|finished|attended|took|enrolled\s+in|"
    r"participated\s+in)\s+(?:[\w+#.-]+\s+){0,6}"
    r"(?:courses?|workshops?|tutorials?)"
    r"(?=\s+(?:in|on|about|at|for|during|last)\b|[.!?]?\s*$)"
    r")",
    re.IGNORECASE,
)


def extract_employment_skills(
    title: str,
    highlights: list[str],
) -> list[str]:
    skills: list[str] = []
    seen: set[str] = set()

    for source in [title, *highlights]:
        if EMAIL_PATTERN.search(source):
            continue

        if PHONE_PATTERN.search(source):
            continue

        if URL_PATTERN.search(source):
            continue

        for clause in EMPLOYMENT_CLAUSE_PATTERN.split(source):
            if NON_AFFIRMATIVE_SKILL_PATTERN.search(clause):
                continue

            for skill in extract_explicit_skills(clause):
                key = skill.casefold()

                if key not in seen:
                    skills.append(skill)
                    seen.add(key)

    return skills


def split_employment_blocks(
    experience_section: str,
) -> list[tuple[bool, str]]:
    blocks: list[tuple[bool, str]] = []
    current_lines: list[str] = []
    assigned = False

    for line in experience_section.splitlines():
        cleaned = clean_experience_line(line)

        recognized = (
            is_experience_header(line)
            and bool(cleaned.split("|")[0].strip())
        )

        ambiguous = (
            not cleaned.startswith(("-", "*", "•"))
            and (
                MARKDOWN_HEADING_PATTERN.match(
                    line.strip()
                ) is not None
                or cleaned.count("|") >= 2
            )
        )

        if recognized or ambiguous:
            if any(item.strip() for item in current_lines):
                blocks.append(
                    (assigned, "\n".join(current_lines).strip())
                )

            current_lines = []
            assigned = recognized

        current_lines.append(line)

    if any(item.strip() for item in current_lines):
        blocks.append(
            (assigned, "\n".join(current_lines).strip())
        )

    return blocks


def extract_experiences(
    experience_section: str,
    *,
    as_of: date | None = None,
) -> list[CandidateExperience]:
    experiences: list[CandidateExperience] = []

    for assigned, block in split_employment_blocks(
        experience_section
    ):
        if not assigned:
            continue

        lines = block.splitlines()

        header = clean_experience_line(lines[0])

        parts = [
            part.strip()
            for part in header.split("|")
        ]

        highlights: list[str] = []

        for line in lines[1:]:
            stripped = line.strip()

            if stripped.startswith(("- ", "* ", "• ")):
                highlight = html.unescape(
                    stripped[2:].strip()
                )

                if highlight:
                    highlights.append(highlight)

        experiences.append(
            CandidateExperience(
                title=parts[0],
                company=parts[1] or None,
                date_range=parts[-1],
                employment_period=parse_employment_period(
                    parts[-1],
                    as_of=as_of,
                ),
                highlights=highlights,
                skills=extract_employment_skills(
                    parts[0],
                    highlights,
                ),
            )
        )

    return experiences


DEGREE_MARKER_PATTERN = re.compile(
    r"(?i)(?<!\w)(?:"
    r"Ph\.?D\.?"
    r"|M\.?Sc\.?"
    r"|B\.?Sc\.?"
    r"|M\.?Eng\.?"
    r"|B\.?Eng\.?"
    r"|MBA\b"
    r"|Master(?:'s)?\b"
    r"|Bachelor(?:'s)?\b"
    r")"
)

SINGLE_DATE_PATTERN = re.compile(
    rf"\b{DATE_TOKEN_PATTERN}\b",
    re.IGNORECASE,
)


def split_education_entries(
    education_section: str,
) -> list[str]:
    entries: list[str] = []

    for line in education_section.splitlines():
        cleaned_line = html.unescape(
            MARKDOWN_HEADING_PREFIX_PATTERN.sub(
                "",
                line.strip(),
            )
        )

        if not cleaned_line:
            continue

        degree_matches = list(
            DEGREE_MARKER_PATTERN.finditer(cleaned_line)
        )

        if not degree_matches:
            continue

        for index, match in enumerate(degree_matches):
            start = match.start()

            if index + 1 < len(degree_matches):
                end = degree_matches[index + 1].start()
            else:
                end = len(cleaned_line)

            entry = cleaned_line[start:end].strip()

            if entry:
                entries.append(entry)

    return entries


def split_degree_and_field(
    degree_text: str,
) -> tuple[str, str | None]:
    parts = re.split(
        r"\s+in\s+",
        degree_text.strip(),
        maxsplit=1,
        flags=re.IGNORECASE,
    )

    degree = parts[0].strip()

    if len(parts) == 1:
        return degree, None

    field_of_study = parts[1].strip()

    return degree, field_of_study or None


def extract_education(
    education_section: str,
) -> list[CandidateEducation]:
    education_entries: list[CandidateEducation] = []

    for entry in split_education_entries(
        education_section
    ):
        parts = [
            part.strip()
            for part in entry.split("|")
        ]

        if len(parts) < 2:
            continue

        degree, field_of_study = split_degree_and_field(
            parts[0]
        )

        institution = parts[1] or None

        date_range: str | None = None

        if len(parts) >= 3:
            date_text = parts[-1]

            range_match = DATE_RANGE_PATTERN.search(
                date_text
            )

            if range_match:
                date_range = range_match.group(0)
            else:
                single_date_match = SINGLE_DATE_PATTERN.search(
                    date_text
                )

                if single_date_match:
                    date_range = single_date_match.group(0)

        education_entries.append(
            CandidateEducation(
                degree=degree,
                field_of_study=field_of_study,
                institution=institution,
                date_range=date_range,
            )
        )

    return education_entries


def extract_certifications(
    certifications_section: str,
) -> list[str]:
    certifications: list[str] = []
    seen: set[str] = set()

    for line in certifications_section.splitlines():
        certification = html.unescape(line.strip())

        certification = MARKDOWN_HEADING_PREFIX_PATTERN.sub(
            "",
            certification,
        ).strip()

        certification = certification.lstrip("-*• ").strip()

        if not certification:
            continue

        comparison_key = certification.casefold()

        if comparison_key in seen:
            continue

        seen.add(comparison_key)
        certifications.append(certification)

    return certifications


EVIDENCE_SECTIONS = frozenset({
    "skills",
    "experience",
    "education",
    "certifications",
    "other",
})


def filter_resume_evidence_text(
    source_text: str,
    identity: CandidateIdentity,
) -> str:
    retained_lines: list[str] = []

    for line in source_text.splitlines():
        decoded = html.unescape(line)

        if EMAIL_PATTERN.search(decoded):
            continue

        if PHONE_PATTERN.search(decoded):
            continue

        if any(
            link in decoded
            for link in identity.links
            if link
        ):
            continue

        if (
            identity.name
            and normalize_heading(
                clean_experience_line(decoded)
            ) == normalize_heading(identity.name)
        ):
            continue

        retained_lines.append(line)

    return "\n".join(retained_lines)


def extract_resume_evidence(
    candidate_id: str,
    sections: dict[str, str],
    identity: CandidateIdentity,
    *,
    experiences: list[CandidateExperience] | None = None,
) -> list[CandidateEvidence]:
    evidence: list[CandidateEvidence] = []
    experience_index = 0

    for section, source_text in sections.items():
        if section not in EVIDENCE_SECTIONS:
            continue

        blocks = (
            split_employment_blocks(source_text)
            if section == "experience"
            else [(False, source_text)]
        )

        for assigned, block in blocks:
            filtered_text = filter_resume_evidence_text(
                block,
                identity,
            )

            block_evidence = chunk_candidate_evidence(
                candidate_id=candidate_id,
                text=filtered_text,
                section=section,
                start_index=len(evidence) + 1,
            )

            evidence.extend(block_evidence)

            if assigned and experiences is not None:
                if experience_index >= len(experiences):
                    raise ValueError(
                        "Employment evidence association mismatch."
                    )

                experiences[experience_index].evidence_ids = [
                    item.evidence_id
                    for item in block_evidence
                ]

                experience_index += 1

    if (
        experiences is not None
        and experience_index != len(experiences)
    ):
        raise ValueError(
            "Employment evidence association mismatch."
        )

    return evidence


def extract_candidate_profile(
    candidate_id: str,
    markdown: str,
    *,
    as_of: date | None = None,
) -> CandidateProfile:
    sections = split_resume_sections(markdown)

    identity_source = (
        sections.get("summary")
        or sections.get("preamble")
        or ""
    )

    identity = extract_candidate_identity(identity_source)

    experiences = extract_experiences(
        sections.get("experience", ""),
        as_of=as_of,
    )

    evidence = extract_resume_evidence(
        candidate_id,
        sections,
        identity,
        experiences=experiences,
    )

    return CandidateProfile(
        candidate_id=candidate_id,
        identity=identity,
        evidence=evidence,
        skills=extract_skills(
            sections.get("skills", "")
        ),
        experiences=experiences,
        education=extract_education(
            sections.get("education", "")
        ),
        certifications=extract_certifications(
            sections.get("certifications", "")
        ),
    )
