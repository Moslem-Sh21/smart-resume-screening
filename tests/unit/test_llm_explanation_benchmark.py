from pathlib import Path

import pytest

from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.llm_assessment import (
    AssessmentResponse,
    Citation,
    ConditionResult,
)
from resume_screening.schemas.requirement_decomposition import (
    RequirementCondition,
    RequirementDecomposition,
)
from resume_screening.services.llm_assessment_aggregation import (
    aggregate_requirement_assessment,
)
from resume_screening.services.llm_explanation import (
    RequirementExplanationResult,
)
from resume_screening.services.llm_explanation_benchmark import (
    BenchmarkCandidate,
    BenchmarkRequirement,
    ExplanationBenchmark,
    build_full_context,
    compare_evidence,
    evaluate_explanation_case,
    load_explanation_benchmark,
    map_benchmark_conditions,
)

BENCHMARK_PATH = Path(
    "tests/fixtures/llm_explanation_benchmark_v1.json"
)

DESCRIPTIONS = {
    "python": "Professional Python development experience",
    "sql": "Professional SQL development experience",
    "kubernetes": "Professional experience deploying applications to Kubernetes",
    "ecs": "Professional experience deploying applications to AWS ECS",
    "python_duration": (
        "At least three years of professional Python development experience"
    ),
    "model_evaluation": "Hands-on experience evaluating machine learning models",
}


@pytest.fixture
def benchmark() -> ExplanationBenchmark:
    return load_explanation_benchmark(BENCHMARK_PATH)


def make_decomposition(
    requirement: BenchmarkRequirement,
) -> RequirementDecomposition:
    mapping = {
        key: f"c{index}"
        for index, key in enumerate(
            requirement.conditions,
            start=1,
        )
    }

    return RequirementDecomposition(
        status="proposed",
        conditions=[
            RequirementCondition(
                condition_id=mapping[key],
                description=DESCRIPTIONS[key],
                source_quote=requirement.description,
            )
            for key in requirement.conditions
        ],
        alternative_groups=[
            [mapping[key] for key in group]
            for group in requirement.alternative_groups
        ],
        reason="Synthetic test decomposition.",
    )


def make_result(
    candidate: BenchmarkCandidate,
    requirement: BenchmarkRequirement,
    support_overrides: dict[str, list[str]] | None = None,
) -> tuple[dict[str, str], RequirementExplanationResult]:
    decomposition = make_decomposition(requirement)

    mapping = map_benchmark_conditions(
        requirement,
        decomposition,
    )

    source = {
        item.evidence_id: item.text
        for item in candidate.evidence
    }

    def citations(ids: list[str]) -> list[Citation]:
        return [
            Citation(
                evidence_id=evidence_id,
                quote=source[evidence_id],
            )
            for evidence_id in ids
        ]

    conditions: list[ConditionResult] = []

    for key, condition_id in mapping.items():
        gold = candidate.gold[key]

        support = (support_overrides or {}).get(
            key,
            gold.support,
        )

        conditions.append(
            ConditionResult(
                condition_id=condition_id,
                supporting_citations=citations(support),
                contradicting_citations=citations(
                    gold.contradiction
                ),
                related_insufficient_citations=citations(
                    gold.related
                ),
                explanation="Synthetic test assessment.",
            )
        )

    assessment = AssessmentResponse(
        conditions=conditions
    )

    summary = aggregate_requirement_assessment(
        decomposition,
        assessment,
    )

    return mapping, RequirementExplanationResult(
        candidate_id=candidate.candidate_id,
        job_id="synthetic-benchmark-job",
        requirement_id=requirement.id,
        context_status="evidence_available",
        execution_status="assessed",
        assessment=assessment,
        summary=summary,
        inference=None,
    )


def test_benchmark_integrity(
    benchmark: ExplanationBenchmark,
) -> None:
    assert len(benchmark.candidates) == 5
    assert len(benchmark.requirements) == 4

    assert sum(
        len(candidate.evidence)
        for candidate in benchmark.candidates
    ) == 60

    assert sum(
        len(requirement.conditions)
        for requirement in benchmark.requirements
    ) == 6


def test_full_context_preserves_every_passage(
    benchmark: ExplanationBenchmark,
) -> None:
    candidate = benchmark.candidates[0].to_candidate()

    context = build_full_context(
        candidate,
        "synthetic-benchmark-job",
        benchmark.requirements[0].to_requirement(),
    )

    assert context.retrieval_method == "full_context"
    assert len(context.evidence) == 12

    assert [
        hit.evidence for hit in context.evidence
    ] == candidate.evidence

    assert context.budget_omitted_count == 0

    assert context.used_evidence_chars == sum(
        len(item.text)
        for item in candidate.evidence
    )


def test_empty_full_context(
    benchmark: ExplanationBenchmark,
) -> None:
    context = build_full_context(
        CandidateProfile(candidate_id="empty-candidate"),
        "synthetic-benchmark-job",
        benchmark.requirements[0].to_requirement(),
    )

    assert context.status == "no_retrieved_evidence"
    assert context.evidence == []


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_condition_mapping(
    benchmark: ExplanationBenchmark,
    index: int,
) -> None:
    requirement = benchmark.requirements[index]

    mapping = map_benchmark_conditions(
        requirement,
        make_decomposition(requirement),
    )

    assert set(mapping) == set(requirement.conditions)


def test_incorrect_boolean_structure_is_rejected(
    benchmark: ExplanationBenchmark,
) -> None:
    requirement = benchmark.requirements[1]

    decomposition = make_decomposition(requirement)

    changed = decomposition.model_copy(
        update={
            "alternative_groups": [["c1", "c2"]],
        }
    )

    with pytest.raises(
        ValueError,
        match="logical structure",
    ):
        map_benchmark_conditions(
            requirement,
            changed,
        )


def test_missing_duration_qualifier_is_rejected(
    benchmark: ExplanationBenchmark,
) -> None:
    requirement = benchmark.requirements[2]

    decomposition = make_decomposition(requirement)

    decomposition.conditions[0].description = (
        "Professional Python development experience"
    )

    with pytest.raises(ValueError):
        map_benchmark_conditions(
            requirement,
            decomposition,
        )


def test_perfect_assessment(
    benchmark: ExplanationBenchmark,
) -> None:
    candidate = benchmark.candidates[0]
    requirement = benchmark.requirements[0]

    mapping, result = make_result(
        candidate,
        requirement,
    )

    metrics = evaluate_explanation_case(
        candidate,
        requirement,
        mapping,
        result,
    )

    assert metrics.requirement_correct
    assert metrics.condition_correct == 2
    assert metrics.relations["support"].precision == 1.0
    assert metrics.relations["support"].recall == 1.0
    assert metrics.false_support_conditions == 0
    assert metrics.missed_support_conditions == 0


def test_false_support(
    benchmark: ExplanationBenchmark,
) -> None:
    candidate = benchmark.candidates[4]
    requirement = benchmark.requirements[0]

    mapping, result = make_result(
        candidate,
        requirement,
        support_overrides={
            "python": ["synthetic-E-p01"],
        },
    )

    metrics = evaluate_explanation_case(
        candidate,
        requirement,
        mapping,
        result,
    )

    assert not metrics.requirement_correct
    assert metrics.false_support_conditions == 1
    assert metrics.relations["support"].false_positive == 1


def test_missed_support(
    benchmark: ExplanationBenchmark,
) -> None:
    candidate = benchmark.candidates[0]
    requirement = benchmark.requirements[0]

    mapping, result = make_result(
        candidate,
        requirement,
        support_overrides={"python": []},
    )

    metrics = evaluate_explanation_case(
        candidate,
        requirement,
        mapping,
        result,
    )

    assert metrics.missed_support_conditions == 1
    assert metrics.relations["support"].false_negative == 1
    assert metrics.relations["support"].recall == 0.5


def test_correct_status_with_wrong_citation(
    benchmark: ExplanationBenchmark,
) -> None:
    candidate = benchmark.candidates[0]
    requirement = benchmark.requirements[0]

    mapping, result = make_result(
        candidate,
        requirement,
        support_overrides={
            "python": ["synthetic-A-p06"],
        },
    )

    metrics = evaluate_explanation_case(
        candidate,
        requirement,
        mapping,
        result,
    )

    assert metrics.requirement_correct
    assert metrics.condition_correct == 2

    assert metrics.missed_support_conditions == 1
    assert metrics.relations["support"].false_positive == 1
    assert metrics.relations["support"].false_negative == 1
    assert metrics.relations["support"].precision == 0.5


def test_conflicting_evidence_metrics(
    benchmark: ExplanationBenchmark,
) -> None:
    candidate = benchmark.candidates[2]
    requirement = benchmark.requirements[1]

    mapping, result = make_result(
        candidate,
        requirement,
    )

    metrics = evaluate_explanation_case(
        candidate,
        requirement,
        mapping,
        result,
    )

    assert result.summary.status == "conflicting_evidence"
    assert metrics.requirement_correct
    assert metrics.condition_correct == 2
    assert metrics.relations["support"].true_positive == 1
    assert metrics.relations["contradiction"].true_positive == 1


def test_undefined_precision_and_recall() -> None:
    counts = compare_evidence(set(), set())

    assert counts.precision is None
    assert counts.recall is None
