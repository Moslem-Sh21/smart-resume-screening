import numpy as np
import pytest
from fastapi.testclient import TestClient
from numpy.typing import NDArray

from apps.api.main import app
from apps.api.routers import resumes
from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.services import rag_context_builder
from resume_screening.services.hybrid_retriever import HybridEvidenceRetriever

client = TestClient(app)

JOB = {
    "job_id": "job-001",
    "title": "Python Developer",
    "requirements": [
        {
            "requirement_id": "req-001",
            "description": "Python and FastAPI development.",
            "category": "skill",
            "importance": "required",
        }
    ],
}


def controlled_embedder(
    texts: list[str],
) -> NDArray[np.float32]:
    vectors = [
        [1.0, 0.0]
        if "python" in text.casefold()
        else [0.0, 1.0]
        for text in texts
    ]

    return np.asarray(vectors, dtype=np.float32)


def controlled_retriever(
    evidence: list[CandidateEvidence],
) -> HybridEvidenceRetriever:
    return HybridEvidenceRetriever(
        evidence,
        fusion_constant=60,
        bm25_depth=3,
        dense_depth=3,
        embedder=controlled_embedder,
    )


def test_uploaded_resume_to_rag_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_parse(
        filename: str,
        content: bytes,
    ) -> str:
        return """
## SUMMARY

## Jane Doe

jane@example.com

## SKILLS

Python, FastAPI

## EXPERIENCE

Software Engineer | Example Corp | Jan 2020 - Jan 2024

- Developed Python APIs using FastAPI.

## PROJECTS

Managed financial accounting records.
"""

    monkeypatch.setattr(
        resumes,
        "parse_resume_to_markdown",
        fake_parse,
    )

    monkeypatch.setattr(
        rag_context_builder,
        "default_hybrid_factory",
        controlled_retriever,
    )

    extraction = client.post(
        "/resumes/extract",
        data={"candidate_id": "candidate-001"},
        files={
            "file": (
                "resume.pdf",
                b"fake PDF",
                "application/pdf",
            ),
        },
    )

    assert extraction.status_code == 200

    candidate = extraction.json()["candidate"]

    assert candidate["evidence"]

    response = client.post(
        "/rag/context",
        json={
            "candidate": candidate,
            "job": JOB,
        },
    )

    assert response.status_code == 200

    context = response.json()

    assert context["candidate_id"] == "candidate-001"
    assert context["job_id"] == "job-001"
    assert len(context["requirement_contexts"]) == 1

    requirement_context = context["requirement_contexts"][0]

    assert requirement_context["status"] == "evidence_available"
    assert requirement_context["retrieval_method"] == "hybrid_rrf"

    source_evidence = {
        item["evidence_id"]: item
        for item in candidate["evidence"]
    }

    selected = requirement_context["evidence"]

    assert selected

    for hit in selected:
        evidence = hit["evidence"]

        assert evidence == source_evidence[evidence["evidence_id"]]
        assert "jane@example.com" not in evidence["text"]

    assert any(
        "Developed Python APIs using FastAPI." in hit["evidence"]["text"]
        for hit in selected
    )


def test_rag_context_for_empty_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_retriever(
        evidence: list[CandidateEvidence],
    ) -> HybridEvidenceRetriever:
        raise AssertionError("Empty candidates must not load the model.")

    monkeypatch.setattr(
        rag_context_builder,
        "default_hybrid_factory",
        unexpected_retriever,
    )

    response = client.post(
        "/rag/context",
        json={
            "candidate": {
                "candidate_id": "candidate-empty",
            },
            "job": JOB,
        },
    )

    assert response.status_code == 200

    context = response.json()["requirement_contexts"][0]

    assert context["status"] == "no_retrieved_evidence"
    assert context["evidence"] == []
    assert context["used_evidence_chars"] == 0


def test_rag_context_requires_job() -> None:
    response = client.post(
        "/rag/context",
        json={
            "candidate": {
                "candidate_id": "candidate-001",
            },
        },
    )

    assert response.status_code == 422


def test_rag_context_rejects_blank_candidate_id() -> None:
    response = client.post(
        "/rag/context",
        json={
            "candidate": {
                "candidate_id": " ",
            },
            "job": JOB,
        },
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Invalid candidate or job context.",
    }


def test_rag_context_rejects_duplicate_evidence_ids() -> None:
    evidence = {
        "evidence_id": "ev-001",
        "section": "experience",
        "text": "Developed Python APIs.",
    }

    response = client.post(
        "/rag/context",
        json={
            "candidate": {
                "candidate_id": "candidate-001",
                "evidence": [evidence, evidence],
            },
            "job": JOB,
        },
    )

    assert response.status_code == 400
