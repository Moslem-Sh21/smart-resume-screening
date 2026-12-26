from io import BytesIO

import httpx
from docx import Document


def build_resume() -> bytes:
    document = Document()

    document.add_heading("Technical Skills", level=1)
    document.add_paragraph(
        "Python, FastAPI, SQL, Spark, AWS"
    )

    document.add_heading("Work Experience", level=1)

    document.add_paragraph(
        "Software Engineer | Company A | Jan 2020 - Jan 2024"
    )
    document.add_paragraph(
        "Developed Python APIs using FastAPI.",
        style="List Bullet",
    )
    document.add_paragraph(
        "Built Python services with no downtime on Kubernetes.",
        style="List Bullet",
    )
    document.add_paragraph(
        "Built a course recommendation system using PyTorch.",
        style="List Bullet",
    )
    document.add_paragraph(
        "No experience with AWS.",
        style="List Bullet",
    )

    document.add_paragraph(
        "Data Engineer | Company B | Jan 2022 - Jan 2025"
    )
    document.add_paragraph(
        "Developed SQL pipelines using Spark.",
        style="List Bullet",
    )

    stream = BytesIO()
    document.save(stream)

    return stream.getvalue()


def main() -> None:
    with httpx.Client(
        base_url="http://localhost:8000",
        timeout=180,
    ) as client:
        print("\n--- REAL RESUME EXTRACTION ---")

        response = client.post(
            "/resumes/extract",
            data={
                "candidate_id": "synthetic-employment-001",
            },
            files={
                "file": (
                    "synthetic-employment.docx",
                    build_resume(),
                    "application/vnd.openxmlformats-"
                    "officedocument.wordprocessingml.document",
                )
            },
        )

        response.raise_for_status()

        candidate = response.json()["candidate"]
        experiences = candidate["experiences"]

        for experience in experiences:
            print(
                experience["title"],
                "| Years:", experience["years"],
                "| Skills:", experience["skills"],
                "| Evidence:", experience["evidence_ids"],
            )

        assert len(experiences) == 2

        first, second = experiences

        assert first["years"] == 4.0
        assert second["years"] == 3.0

        assert set(first["skills"]) == {
            "Python",
            "FastAPI",
            "Kubernetes",
            "PyTorch",
        }

        assert set(second["skills"]) == {
            "SQL", "Spark",
        }

        assert "AWS" in candidate["skills"]
        assert "AWS" not in first["skills"]
        assert "AWS" not in second["skills"]

        assert first["evidence_ids"]
        assert second["evidence_ids"]

        assert not set(first["evidence_ids"]).intersection(
            second["evidence_ids"]
        )

        evidence_ids = {
            item["evidence_id"]
            for item in candidate["evidence"]
        }

        assert set(first["evidence_ids"]).issubset(
            evidence_ids
        )
        assert set(second["evidence_ids"]).issubset(
            evidence_ids
        )

        print("Employment extraction validation: Passed")

        print("\n--- REAL JOB EXTRACTION ---")

        response = client.post(
            "/jobs/extract",
            json={
                "job_id": "synthetic-employment-job-001",
                "title": "Software Engineer",
                "job_description": """
## Required Qualifications

- 5 years of work experience.
- 6 years of work experience.
- 5 years of Python experience.
- 3 years of Python and AWS experience.
""",
            },
        )

        response.raise_for_status()
        job = response.json()

        assert len(job["requirements"]) == 4

        requirement_ids = {
            requirement["description"]: requirement["requirement_id"]
            for requirement in job["requirements"]
        }

        for requirement in job["requirements"]:
            print(requirement)

        print("\n--- REAL EXPERIENCE MATCHING ---")

        response = client.post(
            "/matching/score",
            json={
                "candidate": candidate,
                "job": job,
            },
        )

        response.raise_for_status()
        result = response.json()

        matches = {
            match["requirement_id"]: match
            for match in result["requirement_matches"]
        }

        for description, requirement_id in requirement_ids.items():
            match = matches[requirement_id]

            print("\nRequirement:", description)
            print("Status:", match["status"])
            print("Score:", match["score"])
            print("Observed years:", match["observed_years"])
            print(
                "Relevant employment estimate:",
                match["estimated_relevant_employment_years"],
            )
            print("Duration status:", match["duration_status"])

        general_match = matches[
            requirement_ids["5 years of work experience."]
        ]

        assert general_match["observed_years"] == 5.0
        assert general_match["status"] == "matched"
        assert general_match["score"] == 1.0

        higher_requirement = matches[
            requirement_ids["6 years of work experience."]
        ]

        assert higher_requirement["observed_years"] == 5.0
        assert higher_requirement["status"] == "partial"

        python_match = matches[
            requirement_ids["5 years of Python experience."]
        ]

        assert python_match["observed_years"] is None
        assert (
            python_match["estimated_relevant_employment_years"]
            == 4.0
        )

        assert python_match["duration_status"] == "unknown"
        assert python_match["score"] is None

        combined_match = matches[
            requirement_ids["3 years of Python and AWS experience."]
        ]

        assert combined_match["observed_years"] is None
        assert (
            combined_match["estimated_relevant_employment_years"]
            is None
        )
        assert combined_match["score"] is None

        assert result["overall_score"] == (1.0 + 5 / 6) / 2
        assert result["overall_score_status"] == "provisional"
        assert result["required_assessment_coverage"] == 0.5

        assert set(
            result["unassessed_required_requirement_ids"]
        ) == {
            requirement_ids["5 years of Python experience."],
            requirement_ids["3 years of Python and AWS experience."],
        }

        print("Score status:", result["overall_score_status"])
        print(
            "Required assessment coverage:",
            result["required_assessment_coverage"],
        )
        assert result["assessed_requirements"] == 2
        assert result["unknown_requirements"] == 2

        print("\nOverall score:", result["overall_score"])
        print("Assessed:", result["assessed_requirements"])
        print("Unknown:", result["unknown_requirements"])

        print("\nReal employment matching integration passed.")


if __name__ == "__main__":
    main()
