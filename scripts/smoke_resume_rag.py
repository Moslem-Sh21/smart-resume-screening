from io import BytesIO

import httpx
from docx import Document


def create_synthetic_resume() -> bytes:
    document = Document()

    document.add_heading("Summary", level=1)
    document.add_heading("Jane Doe", level=2)
    document.add_paragraph("jane@example.com")

    document.add_heading("Technical Skills", level=1)
    document.add_paragraph("Python, FastAPI, Docker")

    document.add_heading("Professional Experience", level=1)
    document.add_paragraph(
        "Software Engineer | Example Company | Jan 2020 - Jan 2024"
    )

    document.add_paragraph(
        "Developed Python APIs using FastAPI.",
        style="List Bullet",
    )

    document.add_paragraph(
        "Deployed applications using Docker.",
        style="List Bullet",
    )

    document.add_heading("Projects", level=1)
    document.add_paragraph(
        "Managed financial accounting records."
    )

    buffer = BytesIO()
    document.save(buffer)

    return buffer.getvalue()


def main() -> None:
    resume_bytes = create_synthetic_resume()

    with httpx.Client(
        base_url="http://localhost:8000",
        timeout=180.0,
    ) as client:
        print("\n--- RESUME UPLOAD AND EXTRACTION ---")

        response = client.post(
            "/resumes/extract",
            data={
                "candidate_id": "synthetic-candidate-001",
            },
            files={
                "file": (
                    "synthetic_resume.docx",
                    resume_bytes,
                    (
                        "application/vnd.openxmlformats-"
                        "officedocument.wordprocessingml.document"
                    ),
                ),
            },
        )

        response.raise_for_status()
        candidate = response.json()["candidate"]

        assert candidate["evidence"]

        print("Candidate:", candidate["candidate_id"])
        print("Skills:", candidate["skills"])
        print("Evidence passages:", len(candidate["evidence"]))

        for evidence in candidate["evidence"]:
            print(
                evidence["section"],
                "|",
                evidence["evidence_id"],
                "|",
                evidence["text"],
            )

        original_evidence = {
            item["evidence_id"]: item
            for item in candidate["evidence"]
        }

        assert len(original_evidence) == len(candidate["evidence"])

        assert all(
            "jane@example.com" not in item["text"]
            for item in candidate["evidence"]
        )

        assert all(
            "Jane Doe" not in item["text"]
            for item in candidate["evidence"]
        )

        assert any(
            "Developed Python APIs using FastAPI." in item["text"]
            for item in candidate["evidence"]
        )

        print("\nResume extraction validation: Passed")

        print("\n--- JOB DESCRIPTION EXTRACTION ---")

        response = client.post(
            "/jobs/extract",
            json={
                "job_id": "synthetic-job-001",
                "title": "Python Developer",
                "job_description": """
## Required Qualifications

- Strong Python and FastAPI skills.

## Preferred Qualifications

- Experience with Docker.
""",
            },
        )

        response.raise_for_status()
        job = response.json()

        assert len(job["requirements"]) == 2

        for requirement in job["requirements"]:
            print(requirement)

        print("\nJob extraction validation: Passed")

        print("\n--- REAL HYBRID RETRIEVAL AND RAG ---")

        response = client.post(
            "/rag/context",
            json={
                "candidate": candidate,
                "job": job,
            },
        )

        response.raise_for_status()
        context = response.json()

        assert context["candidate_id"] == candidate["candidate_id"]
        assert context["job_id"] == job["job_id"]

        assert len(context["requirement_contexts"]) == len(
            job["requirements"]
        )

        for requirement_context in context["requirement_contexts"]:
            print("\nRequirement:")
            print(requirement_context["requirement"]["description"])

            assert requirement_context["status"] == "evidence_available"

            assert requirement_context["retrieval_method"] == "hybrid_rrf"

            assert requirement_context["used_evidence_chars"] <= 1000

            assert requirement_context["evidence"]

            for hit in requirement_context["evidence"]:
                evidence = hit["evidence"]

                assert evidence == original_evidence[
                    evidence["evidence_id"]
                ]

                print(
                    f"Rank {hit['rank']} | "
                    f"{evidence['evidence_id']} | "
                    f"{evidence['text']}"
                )

            description = requirement_context["requirement"][
                "description"
            ].casefold()

            selected_text = " ".join(
                hit["evidence"]["text"]
                for hit in requirement_context["evidence"]
            )

            if "fastapi" in description:
                assert (
                    "Developed Python APIs using FastAPI."
                    in selected_text
                )

            if "docker" in description:
                assert (
                    "Docker" in selected_text
                )

        print("\nRAG context validation: Passed")

        print("\n--- CANDIDATE WITH NO EVIDENCE ---")

        response = client.post(
            "/rag/context",
            json={
                "candidate": {
                    "candidate_id": "empty-candidate",
                },
                "job": job,
            },
        )

        response.raise_for_status()

        for requirement_context in response.json()[
            "requirement_contexts"
        ]:
            assert (
                requirement_context["status"]
                == "no_retrieved_evidence"
            )

            assert requirement_context["evidence"] == []

    print("\nEmpty candidate validation: Passed")
    print("\nReal document-upload-to-RAG integration passed.")


if __name__ == "__main__":
    main()
