from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from google.genai.interactions import Interaction

from resume_screening.config import Settings
from resume_screening.schemas.job import JobRequirement
from resume_screening.schemas.requirement_decomposition import (
    RequirementCondition,
    RequirementDecomposition,
)
from resume_screening.services.llm_provider import (
    GeminiProvider,
    LLMInferenceResult,
    LLMProviderError,
    OpenAIProvider,
)
from resume_screening.services.requirement_decomposition import (
    decompose_requirement,
)


@pytest.fixture
def requirement() -> JobRequirement:
    return JobRequirement(
        requirement_id="req-001",
        description="Python or Java experience.",
        category="skill",
        importance="required",
    )


@pytest.fixture
def plan() -> RequirementDecomposition:
    return RequirementDecomposition(
        status="proposed",
        conditions=[
            RequirementCondition(
                condition_id="c1",
                description="Python experience.",
                source_quote="Python",
            ),
            RequirementCondition(
                condition_id="c2",
                description="Java experience.",
                source_quote="Java",
            ),
        ],
        alternative_groups=[
            ["c1"],
            ["c2"],
        ],
        reason="Either language satisfies the requirement.",
    )


@pytest.fixture
def settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Settings:
    monkeypatch.chdir(tmp_path)

    return Settings(
        llm_provider="disabled",
        llm_openai_model="gpt-6.2-sol",
        llm_gemini_model="gemini-4-neon",
    )


def make_result(
    plan: RequirementDecomposition,
) -> LLMInferenceResult[RequirementDecomposition]:
    return LLMInferenceResult(
        provider="openai",
        model="gpt-6.2-sol",
        output=plan,
        input_tokens=100,
        output_tokens=50,
        reasoning_tokens=0,
        latency_seconds=1.0,
    )


def test_openai_generic_generation(
    settings: Settings,
    plan: RequirementDecomposition,
) -> None:
    client = Mock()

    client.responses.parse.return_value = SimpleNamespace(
        status="completed",
        model="gpt-6.2-sol",
        output_parsed=plan,
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
            output_tokens_details=SimpleNamespace(
                reasoning_tokens=0,
            ),
        ),
    )

    provider = OpenAIProvider(client, settings)

    result = provider.generate(
        "Decompose requirement",
        RequirementDecomposition,
    )

    assert result.output == plan

    kwargs = client.responses.parse.call_args.kwargs

    assert kwargs["text_format"] is RequirementDecomposition


def test_gemini_generic_generation(
    settings: Settings,
    plan: RequirementDecomposition,
) -> None:
    client = Mock()

    client.interactions.create.return_value = Mock(
        spec=Interaction,
        status="completed",
        output_text=plan.model_dump_json(),
        usage=SimpleNamespace(
            total_input_tokens=100,
            total_output_tokens=50,
            total_thought_tokens=10,
        ),
    )

    provider = GeminiProvider(client, settings)

    result = provider.generate(
        "Decompose requirement",
        RequirementDecomposition,
    )

    assert result.output == plan
    assert result.output_tokens == 60

    kwargs = client.interactions.create.call_args.kwargs

    assert kwargs["response_format"]["schema"] == (
        RequirementDecomposition.model_json_schema()
    )


def test_decomposition_service(
    requirement: JobRequirement,
    plan: RequirementDecomposition,
) -> None:
    provider = Mock()

    provider.generate.return_value = make_result(plan)

    result = decompose_requirement(
        requirement,
        provider,
    )

    assert result.output == plan

    args = provider.generate.call_args.args

    assert requirement.description in args[0]
    assert args[1] is RequirementDecomposition


def test_fabricated_decomposition_rejected(
    requirement: JobRequirement,
) -> None:
    provider = Mock()

    fabricated = RequirementDecomposition(
        status="proposed",
        conditions=[
            RequirementCondition(
                condition_id="c1",
                description="Kubernetes experience.",
                source_quote="Kubernetes",
            )
        ],
        alternative_groups=[["c1"]],
        reason="Fabricated condition.",
    )

    provider.generate.return_value = make_result(fabricated)

    with pytest.raises(
        ValueError,
        match="Condition quotation not found",
    ):
        decompose_requirement(requirement, provider)


def test_review_required_preserved(
    requirement: JobRequirement,
) -> None:
    provider = Mock()

    plan = RequirementDecomposition(
        status="needs_review",
        conditions=[],
        alternative_groups=[],
        reason="Ambiguous requirement.",
    )

    provider.generate.return_value = make_result(plan)

    result = decompose_requirement(
        requirement,
        provider,
    )

    assert result.output.status == "needs_review"


def test_provider_failure_propagates(
    requirement: JobRequirement,
) -> None:
    provider = Mock()

    provider.generate.side_effect = LLMProviderError(
        "Provider unavailable."
    )

    with pytest.raises(LLMProviderError):
        decompose_requirement(requirement, provider)


def test_blank_requirement_no_api_call(
    requirement: JobRequirement,
) -> None:
    provider = Mock()

    requirement.description = "   "

    with pytest.raises(ValueError):
        decompose_requirement(requirement, provider)

    provider.generate.assert_not_called()
