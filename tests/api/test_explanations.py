from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from apps.api.main import app
from resume_screening.config import Settings
from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobRequirement
from resume_screening.schemas.llm_assessment import (
    AssessmentResponse,
    Citation,
    ConditionResult,
)
from resume_screening.schemas.requirement_decomposition import (
    RequirementCondition,
    RequirementDecomposition,
)
from resume_screening.schemas.retrieval import (
    RequirementRetrievalResult,
    RetrievalHit,
)
from resume_screening.services.llm_provider import (
    LLMInferenceResult,
    LLMProvider,
    LLMProviderError,
)
from resume_screening.services.rag_context_builder import (
    RAGContextBuilder,
)

client = TestClient(app)

API_PATH = "/rag/explain"

HEADERS = {
    "X-OpenAI-API-Key": "caller-test-key",
}

REQUIREMENT = "Professional Python development experience."

EVIDENCE = "Developed Python APIs as a software engineer."


class StaticRetriever:
    def __init__(
        self,
        evidence: list[CandidateEvidence],
    ) -> None:
        self.evidence = evidence

    def retrieve(
        self,
        requirement: JobRequirement,
        top_k: int = 5,
    ) -> RequirementRetrievalResult:
        return RequirementRetrievalResult(
            requirement_id=requirement.requirement_id,
            query_text=requirement.description,
            hits=[
                RetrievalHit(
                    evidence=evidence,
                    score=0.03,
                    rank=index,
                )
                for index, evidence in enumerate(
                    self.evidence[:top_k],
                    start=1,
                )
            ],
        )


def make_builder(
    candidate: CandidateProfile,
) -> RAGContextBuilder:
    return RAGContextBuilder(
        candidate,
        retriever_factory=StaticRetriever,
        retrieval_method="synthetic_test",
    )


def make_payload(
    *,
    authorized: bool = True,
    empty_evidence: bool = False,
    duplicate_requirements: bool = False,
) -> dict[str, object]:
    requirement = {
        "requirement_id": "req-001",
        "description": REQUIREMENT,
        "category": "skill",
        "importance": "required",
        "normalized_skills": ["Python"],
    }

    return {
        "candidate": {
            "candidate_id": "candidate-001",
            "skills": ["Python"],
            "evidence": [] if empty_evidence else [
                {
                    "evidence_id": "ev-001",
                    "section": "experience",
                    "text": EVIDENCE,
                },
            ],
        },
        "job": {
            "job_id": "job-001",
            "title": "Software Engineer",
            "requirements": (
                [requirement, requirement]
                if duplicate_requirements
                else [requirement]
            ),
        },
        "external_processing_authorized": authorized,
    }


def make_provider(
    *,
    quote: str = EVIDENCE,
) -> Mock:
    provider = Mock(spec=LLMProvider)

    provider.generate.return_value = LLMInferenceResult(
        provider="openai",
        model="mock-model",
        output=RequirementDecomposition(
            status="proposed",
            conditions=[
                RequirementCondition(
                    condition_id="c1",
                    description=REQUIREMENT,
                    source_quote=REQUIREMENT,
                ),
            ],
            alternative_groups=[["c1"]],
            reason="Single condition.",
        ),
        input_tokens=100,
        output_tokens=50,
        reasoning_tokens=0,
        latency_seconds=0.1,
    )

    provider.assess.return_value = LLMInferenceResult(
        provider="openai",
        model="mock-model",
        output=AssessmentResponse(
            conditions=[
                ConditionResult(
                    condition_id="c1",
                    supporting_citations=[
                        Citation(
                            evidence_id="ev-001",
                            quote=quote,
                        ),
                    ],
                    contradicting_citations=[],
                    related_insufficient_citations=[],
                    explanation="Python experience is documented.",
                ),
            ],
        ),
        input_tokens=200,
        output_tokens=60,
        reasoning_tokens=0,
        latency_seconds=0.2,
    )

    return provider


def configure_api(
    monkeypatch: pytest.MonkeyPatch,
    *,
    provider_name: str = "openai",
    provider: Mock | None = None,
) -> Mock:
    settings = Settings.model_validate(
        {"llm_provider": provider_name},
    )

    monkeypatch.setattr(
        "apps.api.routers.explanations.get_settings",
        lambda: settings,
    )

    monkeypatch.setattr(
        "apps.api.routers.explanations.RAGContextBuilder",
        make_builder,
    )

    factory = Mock(
        return_value=(
            provider if provider is not None else make_provider()
        ),
    )

    monkeypatch.setattr(
        "apps.api.routers.explanations.create_request_openai_provider",
        factory,
    )

    return factory


def test_disabled_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = configure_api(
        monkeypatch,
        provider_name="disabled",
    )

    response = client.post(
        API_PATH,
        json=make_payload(),
        headers=HEADERS,
    )

    assert response.status_code == 503
    factory.assert_not_called()


def test_missing_key_does_not_use_owner_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "private-owner-test-key",
    )

    factory = configure_api(monkeypatch)

    response = client.post(
        API_PATH,
        json=make_payload(),
    )

    assert response.status_code == 401
    factory.assert_not_called()


def test_external_processing_requires_authorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = configure_api(monkeypatch)

    response = client.post(
        API_PATH,
        json=make_payload(authorized=False),
        headers=HEADERS,
    )

    assert response.status_code == 403
    factory.assert_not_called()


def test_duplicate_requirements_rejected_before_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = configure_api(monkeypatch)

    response = client.post(
        API_PATH,
        json=make_payload(duplicate_requirements=True),
        headers=HEADERS,
    )

    assert response.status_code == 400
    factory.assert_not_called()


def test_grounded_explanation_and_matching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = make_provider()

    factory = configure_api(
        monkeypatch,
        provider=provider,
    )

    payload = make_payload()

    response = client.post(
        API_PATH,
        json=payload,
        headers=HEADERS,
    )

    assert response.status_code == 200

    result = response.json()

    assert result["matching"]["overall_score"] == 1.0

    explanation = result["explanations"][0]

    assert explanation["summary"]["status"] == "supported"
    assert explanation["execution_status"] == "assessed"

    assert explanation["assessment"]["conditions"][0][
        "supporting_citations"
    ][0]["quote"] == EVIDENCE

    assert explanation["assessment_usage"]["input_tokens"] == 200

    original_matching = client.post(
        "/matching/score",
        json={
            "candidate": payload["candidate"],
            "job": payload["job"],
        },
    )

    assert original_matching.status_code == 200

    assert result["matching"] == original_matching.json()

    assert factory.call_args.args[1] == "caller-test-key"

    provider.generate.assert_called_once()
    provider.assess.assert_called_once()
    provider.close.assert_called_once()


def test_empty_evidence_skips_assessment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = make_provider()

    configure_api(
        monkeypatch,
        provider=provider,
    )

    response = client.post(
        API_PATH,
        json=make_payload(empty_evidence=True),
        headers=HEADERS,
    )

    assert response.status_code == 200

    explanation = response.json()["explanations"][0]

    assert explanation["execution_status"] == "no_evidence"

    assert (
        explanation["summary"]["status"]
        == "insufficient_evidence"
    )

    assert explanation["assessment_usage"] is None

    provider.assess.assert_not_called()
    provider.close.assert_called_once()


def test_provider_failure_is_not_candidate_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = make_provider()

    provider.generate.side_effect = LLMProviderError(
        "Provider failure containing caller-test-key.",
    )

    configure_api(
        monkeypatch,
        provider=provider,
    )

    response = client.post(
        API_PATH,
        json=make_payload(),
        headers=HEADERS,
    )

    assert response.status_code == 502
    assert "caller-test-key" not in response.text

    provider.close.assert_called_once()


def test_invalid_citation_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = make_provider(
        quote="Fabricated evidence.",
    )

    configure_api(
        monkeypatch,
        provider=provider,
    )

    response = client.post(
        API_PATH,
        json=make_payload(),
        headers=HEADERS,
    )

    assert response.status_code == 502

    provider.close.assert_called_once()
