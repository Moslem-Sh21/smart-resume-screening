import argparse
import os
from pathlib import Path

import httpx

from scripts.smoke_resume_rag import create_synthetic_resume

BASE_URL = "http://127.0.0.1:8000"

API_PATH = "/rag/explain"

DOCX_CONTENT_TYPE = (
    "application/vnd.openxmlformats-officedocument."
    "wordprocessingml.document"
)


def minimal_payload() -> dict[str, object]:
    return {
        "candidate": {
            "candidate_id": "synthetic-security-check",
        },
        "job": {
            "job_id": "synthetic-security-job",
            "title": "Synthetic Test",
        },
        "external_processing_authorized": True,
    }


def check_disabled(client: httpx.Client) -> None:
    response = client.post(
        API_PATH,
        json=minimal_payload(),
    )

    assert response.status_code == 503, response.status_code

    print("Disabled-by-default validation: Passed")
    print("Paid LLM calls: 0")


def check_security(client: httpx.Client) -> None:
    payload = minimal_payload()

    response = client.post(
        API_PATH,
        json=payload,
    )

    assert response.status_code == 401, response.status_code

    print("Missing API key validation: Passed")

    payload["external_processing_authorized"] = False

    response = client.post(
        API_PATH,
        json=payload,
        headers={
            "X-OpenAI-API-Key": "synthetic-test-key",
        },
    )

    assert response.status_code == 403, response.status_code

    print("External processing authorization: Passed")


def execute_smoke_test(
    client: httpx.Client,
    api_key: str,
) -> None:
    print("\n--- SECURITY VALIDATION ---")

    check_security(client)

    print("\n--- RESUME EXTRACTION ---")

    response = client.post(
        "/resumes/extract",
        data={
            "candidate_id": "synthetic-llm-candidate",
        },
        files={
            "file": (
                "synthetic_resume.docx",
                create_synthetic_resume(),
                DOCX_CONTENT_TYPE,
            ),
        },
    )

    response.raise_for_status()

    candidate = response.json()["candidate"]

    assert candidate["evidence"]

    print("Candidate:", candidate["candidate_id"])
    print("Evidence passages:", len(candidate["evidence"]))

    original_evidence = {
        evidence["evidence_id"]: evidence
        for evidence in candidate["evidence"]
    }

    print("\n--- JOB EXTRACTION ---")

    response = client.post(
        "/jobs/extract",
        json={
            "job_id": "synthetic-llm-job",
            "title": "Python Developer",
            "job_description": """
## Required Qualifications

- Experience developing Python APIs using FastAPI.
- Experience with Kubernetes.
""",
        },
    )

    response.raise_for_status()

    job = response.json()

    assert len(job["requirements"]) == 2

    for requirement in job["requirements"]:
        print(requirement["description"])

    print("\n--- DETERMINISTIC MATCHING ---")

    response = client.post(
        "/matching/score",
        json={
            "candidate": candidate,
            "job": job,
        },
    )

    response.raise_for_status()

    original_matching = response.json()

    print("Original score:", original_matching["overall_score"])

    print("\n--- REAL OPENAI + HYBRID RRF ---")

    response = client.post(
        API_PATH,
        headers={
            "X-OpenAI-API-Key": api_key,
        },
        json={
            "candidate": candidate,
            "job": job,
            "external_processing_authorized": True,
        },
    )

    response.raise_for_status()

    result = response.json()

    output_path = Path("data/debug/llm_smoke_result.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(response.text, encoding="utf-8")

    print("Smoke test response saved:", output_path)

    assert result["matching"] == original_matching

    print("Matching score unchanged: Passed")

    assert len(result["explanations"]) == 2

    total_input_tokens = 0
    total_output_tokens = 0
    total_reasoning_tokens = 0
    model_calls = 0

    expected_statuses = {
        "Experience developing Python APIs using FastAPI.": "supported",
        "Experience with Kubernetes.": "insufficient_evidence",
    }

    for explanation in result["explanations"]:
        context = explanation["context"]
        description = context["requirement"]["description"]

        summary = explanation["summary"]

        print("\nRequirement:", description)
        print("Assessment:", summary["status"])

        assert summary["status"] == expected_statuses[description]

        assert explanation["execution_status"] == "assessed"

        assert context["retrieval_method"] == "hybrid_rrf"

        assert context["used_evidence_chars"] <= 1000

        selected_evidence = {
            hit["evidence"]["evidence_id"]: hit["evidence"]
            for hit in context["evidence"]
        }

        for evidence_id, evidence in selected_evidence.items():
            assert original_evidence[evidence_id] == evidence

        assessment = explanation["assessment"]

        assert assessment is not None

        for condition in assessment["conditions"]:
            print("Explanation:", condition["explanation"])

            for relationship in (
                "supporting_citations",
                "contradicting_citations",
                "related_insufficient_citations",
            ):
                for citation in condition[relationship]:
                    evidence_id = citation["evidence_id"]
                    quote = citation["quote"]

                    assert evidence_id in selected_evidence
                    assert quote in selected_evidence[evidence_id]["text"]

                    print(
                        relationship,
                        "|",
                        evidence_id,
                        "|",
                        quote,
                    )

        for usage in (
            explanation["decomposition_usage"],
            explanation["assessment_usage"],
        ):
            if usage is None:
                continue

            assert usage["provider"] == "openai"

            model_calls += 1

            total_input_tokens += usage["input_tokens"]
            total_output_tokens += usage["billable_output_tokens"]
            total_reasoning_tokens += usage["reasoning_tokens"]

            print("Model:", usage["model"])
            print("Latency seconds:", usage["latency_seconds"])

        print("Grounding validation: Passed")

    assert model_calls == 4

    print("\n--- LLM USAGE ---")
    print("Model calls:", model_calls)
    print("Input tokens:", total_input_tokens)
    print("Billable output tokens:", total_output_tokens)
    print("Reasoning tokens:", total_reasoning_tokens)

    print("\nReal document-upload-to-explanation integration passed.")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Explicitly authorize paid synthetic-data LLM calls.",
    )

    args = parser.parse_args()

    with httpx.Client(
        base_url=BASE_URL,
        timeout=600.0,
        trust_env=False,
    ) as client:
        if not args.execute:
            check_disabled(client)
            return

        api_key = os.environ.get("OPENAI_API_KEY")

        if not api_key or not api_key.strip():
            raise SystemExit(
                "Set OPENAI_API_KEY in your private local environment."
            )

        execute_smoke_test(client, api_key)


if __name__ == "__main__":
    main()
