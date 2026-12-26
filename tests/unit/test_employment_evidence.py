from datetime import date

from resume_screening.services.candidate_extractor import (
    extract_candidate_profile,
    extract_employment_skills,
    extract_experiences,
)

AS_OF = date(2026, 12, 1)


def test_skills_are_assigned_to_individual_employments() -> None:
    experiences = extract_experiences(
        """
Software Engineer | Company A | Jan 2020 - Jan 2024
- Developed Python APIs using FastAPI.
Data Engineer | Company B | Jan 2024 - Jan 2026
- Developed SQL pipelines using Spark.
""",
        as_of=AS_OF,
    )

    assert len(experiences) == 2

    assert set(experiences[0].skills) == {
        "Python",
        "FastAPI",
    }

    assert set(experiences[1].skills) == {
        "SQL",
        "Spark",
    }

    assert experiences[0].years == 4.0
    assert experiences[1].years == 2.0


def test_global_skills_are_not_copied_into_employments() -> None:
    candidate = extract_candidate_profile(
        candidate_id="candidate-001",
        markdown="""
# Skills
Python, AWS, Docker

# Work Experience
Software Engineer | Company A | Jan 2020 - Jan 2024
- Developed Python applications.
""",
        as_of=AS_OF,
    )

    assert candidate.skills == ["Python", "AWS", "Docker"]
    assert candidate.experiences[0].skills == ["Python"]


def test_negative_and_future_skill_mentions_are_excluded() -> None:
    skills = extract_employment_skills(
        "Software Engineer",
        [
            "Developed Python applications.",
            "No experience with AWS.",
            "Never used Docker.",
            "Planning to learn Kubernetes.",
            "Completed a TensorFlow workshop.",
        ],
    )

    assert skills == ["Python"]


def test_skill_names_respect_word_boundaries() -> None:
    skills = extract_employment_skills(
        "Software Engineer",
        [
            "Developed JavaScript applications.",
            "Maintained GitHub repositories.",
            "Managed PostgreSQL databases.",
        ],
    )

    assert set(skills) == {
        "JavaScript",
        "PostgreSQL",
    }


def test_skills_are_deduplicated() -> None:
    skills = extract_employment_skills(
        "Python Engineer",
        [
            "Developed Python applications.",
            "Maintained PYTHON services.",
        ],
    )

    assert skills == ["Python"]


def test_evidence_is_linked_to_correct_employment() -> None:
    candidate = extract_candidate_profile(
        candidate_id="candidate-001",
        markdown="""
# Work Experience
Software Engineer | Company A | Jan 2020 - Jan 2024
- Developed Python APIs.
Data Engineer | Company B | Jan 2024 - Jan 2026
- Developed SQL pipelines.
""",
        as_of=AS_OF,
    )

    first, second = candidate.experiences

    assert first.evidence_ids
    assert second.evidence_ids

    assert not set(first.evidence_ids).intersection(
        second.evidence_ids
    )

    evidence_by_id = {
        item.evidence_id: item.text
        for item in candidate.evidence
    }

    first_text = " ".join(
        evidence_by_id[item]
        for item in first.evidence_ids
    )

    second_text = " ".join(
        evidence_by_id[item]
        for item in second.evidence_ids
    )

    assert "Python" in first_text
    assert "SQL" not in first_text

    assert "SQL" in second_text
    assert "Python" not in second_text


def test_identical_highlights_remain_separate_evidence() -> None:
    candidate = extract_candidate_profile(
        candidate_id="candidate-001",
        markdown="""
# Work Experience
Software Engineer | Company A | Jan 2020 - Jan 2024

- Developed Python applications.

Software Engineer | Company B | Jan 2024 - Jan 2026

- Developed Python applications.
""",
        as_of=AS_OF,
    )

    first, second = candidate.experiences

    assert first.evidence_ids
    assert second.evidence_ids

    assert not set(first.evidence_ids).intersection(
        second.evidence_ids
    )

    evidence_ids = [
        item.evidence_id
        for item in candidate.evidence
    ]

    assert len(evidence_ids) == len(set(evidence_ids))


def test_unassigned_content_does_not_contaminate_employment() -> None:
    candidate = extract_candidate_profile(
        candidate_id="candidate-001",
        markdown="""
# Work Experience

- Used AWS.

Software Engineer | Company A | Jan 2020 - Jan 2024
- Developed Python applications.

## Unclassified Employment
- Used Docker.
""",
        as_of=AS_OF,
    )

    assert len(candidate.experiences) == 1
    experience = candidate.experiences[0]

    assert experience.skills == ["Python"]

    evidence_by_id = {
        item.evidence_id: item.text
        for item in candidate.evidence
    }

    linked_text = " ".join(
        evidence_by_id[item]
        for item in experience.evidence_ids
    )

    assert "Python" in linked_text
    assert "AWS" not in linked_text
    assert "Docker" not in linked_text

    all_text = " ".join(
        item.text
        for item in candidate.evidence
    )

    assert "AWS" in all_text
    assert "Docker" in all_text


def test_unknown_duration_still_has_skills_and_evidence() -> None:
    candidate = extract_candidate_profile(
        candidate_id="candidate-001",
        markdown="""
# Work Experience

Software Engineer | Company A | 2020 - 2024
- Developed Python applications.
""",
        as_of=AS_OF,
    )

    experience = candidate.experiences[0]

    assert experience.years is None
    assert experience.skills == ["Python"]
    assert experience.evidence_ids


def test_machine_learning_text_preserves_skill_mentions() -> None:
    skills = extract_employment_skills(
        "",
        ["Developed machine learning models using Python."],
    )

    assert "Python" in skills
