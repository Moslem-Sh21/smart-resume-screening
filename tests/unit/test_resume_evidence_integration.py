import pytest

from resume_screening.services.candidate_extractor import (
    extract_candidate_profile,
)
from resume_screening.services.evidence_chunker import (
    chunk_candidate_evidence,
)

RESUME_MARKDOWN = """
## SUMMARY

## Jane Doe

jane@example.com | (613) 555-1234

## TECHNICAL SKILLS

Python, SQL, Docker

## PROFESSIONAL EXPERIENCE

Software Engineer | Example Corp | Jan 2020 - Jan 2024

- Developed Python APIs using FastAPI.

## EDUCATION

B.Sc. in Computer Science | Example University | 2016 - 2020

## CERTIFICATIONS

AWS Certified Developer

## PROJECTS

Built a machine learning prediction service.
"""


def test_extracted_candidate_has_evidence() -> None:
    candidate = extract_candidate_profile(
        "candidate-001",
        RESUME_MARKDOWN,
    )

    assert candidate.evidence

    sections = {
        item.section for item in candidate.evidence
    }

    assert sections == {
        "skills",
        "experience",
        "education",
        "certifications",
        "other",
    }

    assert any(
        "Developed Python APIs using FastAPI." in item.text
        for item in candidate.evidence
    )


def test_evidence_ids_are_unique() -> None:
    candidate = extract_candidate_profile(
        "candidate-001",
        RESUME_MARKDOWN,
    )

    ids = [item.evidence_id for item in candidate.evidence]

    assert len(ids) == len(set(ids))


def test_evidence_generation_is_deterministic() -> None:
    first = extract_candidate_profile(
        "candidate-001",
        RESUME_MARKDOWN,
    )

    second = extract_candidate_profile(
        "candidate-001",
        RESUME_MARKDOWN,
    )

    assert first.evidence == second.evidence


def test_different_candidates_have_separate_evidence_ids() -> None:
    first = extract_candidate_profile(
        "candidate-001",
        RESUME_MARKDOWN,
    )

    second = extract_candidate_profile(
        "candidate-002",
        RESUME_MARKDOWN,
    )

    first_ids = {
        item.evidence_id for item in first.evidence
    }

    second_ids = {
        item.evidence_id for item in second.evidence
    }

    assert first_ids.isdisjoint(second_ids)


def test_evidence_excludes_candidate_identity() -> None:
    candidate = extract_candidate_profile(
        "candidate-001",
        RESUME_MARKDOWN,
    )

    combined = " ".join(
        item.text for item in candidate.evidence
    )

    assert "Jane Doe" not in combined
    assert "jane@example.com" not in combined
    assert "(613) 555-1234" not in combined


def test_contact_line_inside_technical_section_is_excluded() -> None:
    candidate = extract_candidate_profile(
        "candidate-001",
        """
## SKILLS

Python, Docker

Contact: jane@example.com
""",
    )

    assert candidate.evidence

    combined = " ".join(
        item.text for item in candidate.evidence
    )

    assert "Python" in combined
    assert "jane@example.com" not in combined


def test_missing_technical_sections_produce_empty_evidence() -> None:
    candidate = extract_candidate_profile(
        "candidate-001",
        "## SUMMARY\n\nJane Doe\n\njane@example.com",
    )

    assert candidate.evidence == []


def test_page_numbers_are_not_invented() -> None:
    candidate = extract_candidate_profile(
        "candidate-001",
        RESUME_MARKDOWN,
    )

    assert candidate.evidence

    assert all(
        item.page is None for item in candidate.evidence
    )


def test_identical_text_in_different_sections_has_unique_ids() -> None:
    candidate = extract_candidate_profile(
        "candidate-001",
        """
## SKILLS

Python

## PROJECTS

Python
""",
    )

    assert len(candidate.evidence) == 2

    assert (
        candidate.evidence[0].evidence_id
        != candidate.evidence[1].evidence_id
    )


def test_chunker_supports_section_and_start_index() -> None:
    evidence = chunk_candidate_evidence(
        candidate_id="candidate-001",
        text="Python development.",
        section="experience",
        start_index=5,
    )

    assert evidence[0].section == "experience"

    assert evidence[0].evidence_id.startswith(
        "candidate-001-ev-005-"
    )


def test_chunker_rejects_blank_section() -> None:
    with pytest.raises(ValueError):
        chunk_candidate_evidence(
            "candidate-001",
            "Python",
            section=" ",
        )


def test_chunker_rejects_invalid_start_index() -> None:
    with pytest.raises(ValueError):
        chunk_candidate_evidence(
            "candidate-001",
            "Python",
            start_index=0,
        )
