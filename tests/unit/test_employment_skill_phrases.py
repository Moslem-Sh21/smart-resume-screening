import pytest

from resume_screening.services.candidate_extractor import (
    extract_candidate_profile,
    extract_employment_skills,
)


@pytest.mark.parametrize(
    ("highlight", "expected"),
    [
        (
            "Built Python services with no downtime on Kubernetes.",
            {"Python", "Kubernetes"},
        ),
        (
            "Built a course recommendation system using PyTorch.",
            {"PyTorch"},
        ),
        (
            "Completed a course recommendation system using PyTorch.",
            {"PyTorch"},
        ),
        (
            "Developed machine learning models using Python.",
            {"Python"},
        ),
        (
            "Built Python APIs with no downtime.",
            {"Python"},
        ),
        (
            "Developed Python APIs; no experience with AWS.",
            {"Python"},
        ),
        (
            "Developed Python APIs without using AWS.",
            {"Python"},
        ),
        (
            "No experience with AWS, but developed Python services.",
            {"Python"},
        ),
        (
            "No experience with AWS, Docker and Kubernetes.",
            set(),
        ),
        (
            "No Python experience.",
            set(),
        ),
        (
            "Never used Docker.",
            set(),
        ),
        (
            "Planning to learn Kubernetes.",
            set(),
        ),
        (
            "Completed a TensorFlow workshop.",
            set(),
        ),
        (
            "Took a course in Docker.",
            set(),
        ),
        (
            "Built Python APIs with no downtime "
            "and improved customer experience.",
            {"Python"},
        ),
    ],
)
def test_employment_skill_phrase_scope(
    highlight: str,
    expected: set[str],
) -> None:
    assert set(
        extract_employment_skills("", [highlight])
    ) == expected


def test_real_employment_preserves_affirmative_skills() -> None:
    candidate = extract_candidate_profile(
        candidate_id="candidate-001",
        markdown="""
# Work Experience
Software Engineer | Example Company | Jan 2020 - Jan 2026
- Built Python services with no downtime on Kubernetes.
- Built a course recommendation system using PyTorch.
- Developed SQL pipelines.
- Never used AWS.
""",
    )

    assert len(candidate.experiences) == 1

    assert set(candidate.experiences[0].skills) == {
        "Python",
        "Kubernetes",
        "PyTorch",
        "SQL",
    }

    assert candidate.experiences[0].years == 6.0
    assert candidate.experiences[0].evidence_ids
