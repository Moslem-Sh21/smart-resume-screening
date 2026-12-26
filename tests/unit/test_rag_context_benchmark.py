import pytest

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.graded_retrieval_evaluation import (
    GradedRetrievalBenchmarkCase,
)
from resume_screening.schemas.job import JobRequirement
from resume_screening.schemas.retrieval import (
    RequirementRetrievalResult,
    RetrievalHit,
)
from resume_screening.services.rag_context_benchmark import (
    RetrievedContextRun,
    collect_retrieved_cases,
    evaluate_context_budget,
)
from resume_screening.services.requirement_benchmark import (
    BenchmarkItem,
)
from resume_screening.services.requirement_benchmark_runner import (
    run_requirement_benchmark,
)


class RetrieverSpy:
    def __init__(self) -> None:
        self.factory_calls = 0
        self.query_calls: list[tuple[str, int]] = []

        self.evidence: list[CandidateEvidence] = []

        self.fixed_result: RequirementRetrievalResult | None = None

    def factory(
        self,
        evidence: list[CandidateEvidence],
    ) -> "RetrieverSpy":
        self.factory_calls += 1
        self.evidence = evidence

        return self

    def retrieve(
        self,
        requirement: JobRequirement,
        top_k: int = 5,
    ) -> RequirementRetrievalResult:
        self.query_calls.append(
            (requirement.requirement_id, top_k)
        )

        if self.fixed_result is not None:
            return self.fixed_result

        return make_result(
            requirement,
            self.evidence[:top_k],
        )


def make_result(
    requirement: JobRequirement,
    evidence: list[CandidateEvidence],
) -> RequirementRetrievalResult:
    return RequirementRetrievalResult(
        requirement_id=requirement.requirement_id,
        query_text=requirement.description,
        hits=[
            RetrievalHit(
                evidence=item,
                score=1.0 / rank,
                rank=rank,
            )
            for rank, item in enumerate(
                evidence,
                start=1,
            )
        ],
    )


@pytest.fixture
def items() -> list[BenchmarkItem]:
    evidence = [
        CandidateEvidence(
            evidence_id="ev-001",
            section="experience",
            text="AAAA",
        ),
        CandidateEvidence(
            evidence_id="ev-002",
            section="experience",
            text="BBBBBB",
        ),
        CandidateEvidence(
            evidence_id="ev-003",
            section="projects",
            text="CCCCCCCC",
        ),
    ]

    first = JobRequirement(
        requirement_id="req-001",
        description="Python development.",
        category="skill",
        importance="required",
    )

    second = JobRequirement(
        requirement_id="req-002",
        description="AWS development.",
        category="skill",
        importance="required",
    )

    return [
        BenchmarkItem(
            case=GradedRetrievalBenchmarkCase(
                candidate_id="candidate-001",
                job_id="job-001",
                requirement_id="req-001",
                grades={
                    "ev-001": 3,
                    "ev-002": 2,
                    "ev-003": 0,
                },
            ),
            requirement=first,
            evidence=evidence,
        ),
        BenchmarkItem(
            case=GradedRetrievalBenchmarkCase(
                candidate_id="candidate-001",
                job_id="job-001",
                requirement_id="req-002",
                grades={
                    "ev-001": 0,
                    "ev-002": 0,
                    "ev-003": 0,
                },
            ),
            requirement=second,
            evidence=evidence,
        ),
    ]


@pytest.fixture
def spy() -> RetrieverSpy:
    return RetrieverSpy()


@pytest.fixture
def retrieved_run(
    items: list[BenchmarkItem],
    spy: RetrieverSpy,
) -> RetrievedContextRun:
    return collect_retrieved_cases(
        items,
        spy.factory,
        retrieval_depth=5,
    )


def test_collect_retrieved_cases(
    retrieved_run: RetrievedContextRun,
    spy: RetrieverSpy,
) -> None:
    assert len(retrieved_run.cases) == 2
    assert retrieved_run.retrieval_depth == 5

    assert spy.factory_calls == 1

    assert spy.query_calls == [
        ("req-001", 5),
        ("req-002", 5),
    ]

    assert retrieved_run.index_build_seconds >= 0
    assert retrieved_run.total_query_seconds >= 0


def test_raw_baseline_matches_existing_benchmark(
    items: list[BenchmarkItem],
    retrieved_run: RetrievedContextRun,
) -> None:
    baseline_spy = RetrieverSpy()

    old_baseline = run_requirement_benchmark(
        items,
        retriever_factory=baseline_spy.factory,
        cutoffs=(1, 3, 5),
    )

    new_baseline = evaluate_context_budget(
        retrieved_run,
        budget=None,
    )

    assert (
        new_baseline.retrieval.summaries
        == old_baseline.summaries
    )

    assert (
        new_baseline.retrieval.strict_summaries
        == old_baseline.strict_summaries
    )

    assert (
        new_baseline.retrieval.case_metrics
        == old_baseline.case_metrics
    )


def test_raw_baseline_context_metrics(
    retrieved_run: RetrievedContextRun,
) -> None:
    result = evaluate_context_budget(
        retrieved_run,
        budget=None,
    )

    metrics = result.context_metrics

    assert metrics.total_cases == 2
    assert metrics.empty_contexts == 0

    assert metrics.retrieved_passages == 6
    assert metrics.selected_passages == 6

    assert metrics.duplicate_passages == 0
    assert metrics.budget_omitted_passages == 0

    assert metrics.total_retrieved_chars == 36
    assert metrics.total_selected_chars == 36

    assert metrics.mean_evidence_chars == 18
    assert metrics.context_coverage == 1.0
    assert metrics.context_reduction == 0.0

    assert metrics.mean_budget_utilization is None


def test_primary_support_retention(
    retrieved_run: RetrievedContextRun,
) -> None:
    result = evaluate_context_budget(
        retrieved_run,
        budget=4,
    )

    metrics = result.context_metrics

    assert metrics.primary_supporting_retrieved == 2
    assert metrics.primary_supporting_selected == 1
    assert metrics.primary_unsupported_selected == 1

    assert metrics.primary_support_retention == 0.5


def test_strict_support_retention(
    retrieved_run: RetrievedContextRun,
) -> None:
    result = evaluate_context_budget(
        retrieved_run,
        budget=4,
    )

    metrics = result.context_metrics

    assert metrics.strict_supporting_retrieved == 1
    assert metrics.strict_supporting_selected == 1
    assert metrics.strict_unsupported_selected == 1

    assert metrics.strict_support_retention == 1.0


def test_context_character_reduction(
    retrieved_run: RetrievedContextRun,
) -> None:
    result = evaluate_context_budget(
        retrieved_run,
        budget=4,
    )

    metrics = result.context_metrics

    assert metrics.total_retrieved_chars == 36
    assert metrics.total_selected_chars == 8

    assert metrics.mean_evidence_chars == 4

    assert metrics.context_reduction == pytest.approx(
        1 - 8 / 36
    )

    assert metrics.mean_budget_utilization == 1.0


def test_formatted_context_size(
    retrieved_run: RetrievedContextRun,
) -> None:
    result = evaluate_context_budget(
        retrieved_run,
        budget=4,
    )

    metrics = result.context_metrics

    assert (
        metrics.mean_formatted_chars
        > metrics.mean_evidence_chars
    )

    for case in result.case_context_metrics:
        assert case.formatted_chars > case.selected_chars


def test_budgeted_retrieval_metrics(
    retrieved_run: RetrievedContextRun,
) -> None:
    result = evaluate_context_budget(
        retrieved_run,
        budget=4,
    )

    primary = result.retrieval.summaries[3]
    strict = result.retrieval.strict_summaries[3]

    assert primary.mean_recall_at_k == 0.5
    assert primary.missed_support_rate == 0.0
    assert primary.unsupported_return_rate == 1.0

    assert strict.mean_recall_at_k == 1.0
    assert strict.missed_support_rate == 0.0


def test_budget_retains_all_support(
    retrieved_run: RetrievedContextRun,
) -> None:
    result = evaluate_context_budget(
        retrieved_run,
        budget=10,
    )

    metrics = result.context_metrics

    assert metrics.selected_passages == 4
    assert metrics.budget_omitted_passages == 2

    assert metrics.primary_support_retention == 1.0
    assert metrics.strict_support_retention == 1.0

    assert result.retrieval.summaries[3].mean_recall_at_k == 1.0


def test_budget_excludes_all_passages(
    retrieved_run: RetrievedContextRun,
) -> None:
    result = evaluate_context_budget(
        retrieved_run,
        budget=1,
    )

    metrics = result.context_metrics
    primary = result.retrieval.summaries[3]

    assert metrics.empty_contexts == 2
    assert metrics.context_coverage == 0.0
    assert metrics.selected_passages == 0

    assert metrics.primary_support_retention == 0.0
    assert metrics.strict_support_retention == 0.0

    assert metrics.context_reduction == 1.0
    assert metrics.mean_budget_utilization == 0.0

    assert primary.mean_recall_at_k == 0.0
    assert primary.missed_support_rate == 1.0
    assert primary.unsupported_return_rate == 0.0


def test_large_budget_matches_raw_ranking(
    retrieved_run: RetrievedContextRun,
) -> None:
    baseline = evaluate_context_budget(
        retrieved_run,
        budget=None,
    )

    selected = evaluate_context_budget(
        retrieved_run,
        budget=100,
    )

    assert (
        selected.retrieval.summaries
        == baseline.retrieval.summaries
    )

    assert (
        selected.retrieval.strict_summaries
        == baseline.retrieval.strict_summaries
    )

    assert selected.context_metrics.context_reduction == 0.0

    assert (
        selected.context_metrics.mean_budget_utilization
        == pytest.approx(0.18)
    )


def test_budget_sweep_reuses_rankings(
    retrieved_run: RetrievedContextRun,
    spy: RetrieverSpy,
) -> None:
    for budget in (None, 1, 4, 10, 20, 100):
        result = evaluate_context_budget(
            retrieved_run,
            budget=budget,
        )

        assert result.context_construction_seconds >= 0

    assert spy.factory_calls == 1

    assert spy.query_calls == [
        ("req-001", 5),
        ("req-002", 5),
    ]


def test_selected_evidence_ids_are_recorded(
    retrieved_run: RetrievedContextRun,
) -> None:
    result = evaluate_context_budget(
        retrieved_run,
        budget=10,
    )

    for item in result.case_context_metrics:
        assert item.selected_evidence_ids == [
            "ev-001",
            "ev-002",
        ]


def test_duplicate_text_is_removed_only_in_budgeted_context(
    items: list[BenchmarkItem],
    spy: RetrieverSpy,
) -> None:
    items[0].evidence[1].text = (
        items[0].evidence[0].text
    )

    run = collect_retrieved_cases(
        [items[0]],
        spy.factory,
    )

    baseline = evaluate_context_budget(
        run,
        budget=None,
    )

    selected = evaluate_context_budget(
        run,
        budget=100,
    )

    assert baseline.context_metrics.selected_passages == 3
    assert baseline.context_metrics.duplicate_passages == 0

    assert selected.context_metrics.selected_passages == 2
    assert selected.context_metrics.duplicate_passages == 1

    assert selected.context_metrics.primary_support_retention == 0.5
    assert selected.context_metrics.strict_support_retention == 1.0


def test_no_retrieved_evidence(
    items: list[BenchmarkItem],
    spy: RetrieverSpy,
) -> None:
    spy.fixed_result = make_result(
        items[0].requirement,
        [],
    )

    run = collect_retrieved_cases(
        [items[0]],
        spy.factory,
    )

    result = evaluate_context_budget(
        run,
        budget=100,
    )

    metrics = result.context_metrics

    assert metrics.retrieved_passages == 0
    assert metrics.selected_passages == 0
    assert metrics.context_coverage == 0.0

    assert metrics.context_reduction is None

    assert metrics.primary_support_retention is None
    assert metrics.strict_support_retention is None


def test_retrieval_missed_all_support(
    items: list[BenchmarkItem],
    spy: RetrieverSpy,
) -> None:
    spy.fixed_result = make_result(
        items[0].requirement,
        [items[0].evidence[2]],
    )

    run = collect_retrieved_cases(
        [items[0]],
        spy.factory,
    )

    result = evaluate_context_budget(
        run,
        budget=100,
    )

    metrics = result.context_metrics

    assert metrics.primary_supporting_retrieved == 0
    assert metrics.primary_support_retention is None

    assert (
        result.retrieval.summaries[3].mean_recall_at_k
        == 0.0
    )


@pytest.mark.parametrize("budget", [0, -1])
def test_invalid_budget(
    retrieved_run: RetrievedContextRun,
    budget: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="Context budget must be positive",
    ):
        evaluate_context_budget(
            retrieved_run,
            budget=budget,
        )


@pytest.mark.parametrize(
    "cutoffs",
    [(), (0,), (1, 1), (6,)],
)
def test_invalid_cutoffs(
    retrieved_run: RetrievedContextRun,
    cutoffs: tuple[int, ...],
) -> None:
    with pytest.raises(
        ValueError,
        match="Invalid retrieval cutoffs",
    ):
        evaluate_context_budget(
            retrieved_run,
            budget=10,
            cutoffs=cutoffs,
        )


def test_empty_benchmark(
    spy: RetrieverSpy,
) -> None:
    with pytest.raises(
        ValueError,
        match="Benchmark must not be empty",
    ):
        collect_retrieved_cases(
            [],
            spy.factory,
        )


def test_duplicate_benchmark_case(
    items: list[BenchmarkItem],
    spy: RetrieverSpy,
) -> None:
    with pytest.raises(
        ValueError,
        match="Duplicate benchmark case",
    ):
        collect_retrieved_cases(
            [items[0], items[0]],
            spy.factory,
        )


def test_invalid_retrieval_depth(
    items: list[BenchmarkItem],
    spy: RetrieverSpy,
) -> None:
    with pytest.raises(
        ValueError,
        match="Retrieval depth must be positive",
    ):
        collect_retrieved_cases(
            items,
            spy.factory,
            retrieval_depth=0,
        )


def test_inconsistent_candidate_evidence(
    items: list[BenchmarkItem],
    spy: RetrieverSpy,
) -> None:
    items[1].evidence = [
        evidence.model_copy(deep=True)
        for evidence in items[1].evidence
    ]

    items[1].evidence[0].text = "Changed text."

    with pytest.raises(
        ValueError,
        match="Inconsistent candidate evidence",
    ):
        collect_retrieved_cases(
            items,
            spy.factory,
        )


def test_unknown_retrieved_evidence(
    items: list[BenchmarkItem],
    spy: RetrieverSpy,
) -> None:
    foreign_evidence = CandidateEvidence(
        evidence_id="foreign-001",
        section="experience",
        text="Another candidate's evidence.",
    )

    spy.fixed_result = make_result(
        items[0].requirement,
        [foreign_evidence],
    )

    with pytest.raises(
        ValueError,
        match="Retrieved evidence does not belong to candidate",
    ):
        collect_retrieved_cases(
            [items[0]],
            spy.factory,
        )


def test_modified_retrieved_evidence(
    items: list[BenchmarkItem],
    spy: RetrieverSpy,
) -> None:
    modified = items[0].evidence[0].model_copy(
        update={"text": "Changed evidence."}
    )

    spy.fixed_result = make_result(
        items[0].requirement,
        [modified],
    )

    with pytest.raises(
        ValueError,
        match="Retrieved evidence differs from source evidence",
    ):
        collect_retrieved_cases(
            [items[0]],
            spy.factory,
        )


def test_retrieval_requirement_mismatch(
    items: list[BenchmarkItem],
    spy: RetrieverSpy,
) -> None:
    result = make_result(
        items[0].requirement,
        items[0].evidence,
    )

    spy.fixed_result = result.model_copy(
        update={"requirement_id": "wrong-req"}
    )

    with pytest.raises(
        ValueError,
        match="Retrieval requirement ID mismatch",
    ):
        collect_retrieved_cases(
            [items[0]],
            spy.factory,
        )


def test_retrieval_query_mismatch(
    items: list[BenchmarkItem],
    spy: RetrieverSpy,
) -> None:
    result = make_result(
        items[0].requirement,
        items[0].evidence,
    )

    spy.fixed_result = result.model_copy(
        update={"query_text": "Wrong query"}
    )

    with pytest.raises(
        ValueError,
        match="Retrieval query text mismatch",
    ):
        collect_retrieved_cases(
            [items[0]],
            spy.factory,
        )


def test_retriever_exceeds_depth(
    items: list[BenchmarkItem],
    spy: RetrieverSpy,
) -> None:
    spy.fixed_result = make_result(
        items[0].requirement,
        items[0].evidence,
    )

    with pytest.raises(
        ValueError,
        match="Retriever exceeded requested depth",
    ):
        collect_retrieved_cases(
            [items[0]],
            spy.factory,
            retrieval_depth=1,
        )


def test_duplicate_retrieved_evidence_ids(
    items: list[BenchmarkItem],
    spy: RetrieverSpy,
) -> None:
    evidence = items[0].evidence[0]

    spy.fixed_result = make_result(
        items[0].requirement,
        [evidence, evidence],
    )

    with pytest.raises(
        ValueError,
        match="Duplicate retrieved evidence IDs",
    ):
        collect_retrieved_cases(
            [items[0]],
            spy.factory,
        )
