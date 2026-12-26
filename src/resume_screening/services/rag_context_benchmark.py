from dataclasses import dataclass
from statistics import mean
from time import perf_counter

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.graded_retrieval_evaluation import (
    GradedRetrievalBenchmarkCase,
    GradedRetrievalMetrics,
)
from resume_screening.schemas.job import JobRequirement
from resume_screening.schemas.rag_context import RequirementRAGContext
from resume_screening.schemas.retrieval import RequirementRetrievalResult
from resume_screening.services.graded_retrieval_evaluation import (
    evaluate_graded_ranking,
)
from resume_screening.services.rag_context_formatting import (
    format_requirement_context,
)
from resume_screening.services.rag_evidence_selection import (
    deduplicate_retrieval_hits,
    select_context_evidence,
)
from resume_screening.services.requirement_benchmark import BenchmarkItem
from resume_screening.services.requirement_benchmark_runner import (
    BenchmarkRun,
    EvidenceRetriever,
    RetrieverFactory,
    make_strict_case,
    summarize_metrics,
)


@dataclass(frozen=True)
class RetrievedContextCase:
    case: GradedRetrievalBenchmarkCase
    requirement: JobRequirement
    result: RequirementRetrievalResult


@dataclass
class RetrievedContextRun:
    cases: list[RetrievedContextCase]
    retrieval_depth: int
    retrieval_method: str
    index_build_seconds: float
    total_query_seconds: float


@dataclass(frozen=True)
class ContextCaseMetrics:
    candidate_id: str
    job_id: str
    requirement_id: str

    retrieved_count: int
    selected_count: int
    duplicate_count: int
    budget_omitted_count: int

    retrieved_chars: int
    selected_chars: int
    formatted_chars: int

    primary_supporting_retrieved: int
    primary_supporting_selected: int

    strict_supporting_retrieved: int
    strict_supporting_selected: int

    selected_evidence_ids: list[str]


@dataclass(frozen=True)
class ContextMetrics:
    total_cases: int
    empty_contexts: int
    context_coverage: float

    retrieved_passages: int
    selected_passages: int
    duplicate_passages: int
    budget_omitted_passages: int

    primary_supporting_retrieved: int
    primary_supporting_selected: int
    primary_unsupported_selected: int
    primary_support_retention: float | None

    strict_supporting_retrieved: int
    strict_supporting_selected: int
    strict_unsupported_selected: int
    strict_support_retention: float | None

    total_retrieved_chars: int
    total_selected_chars: int

    mean_evidence_chars: float
    mean_formatted_chars: float

    context_reduction: float | None
    mean_budget_utilization: float | None


@dataclass
class BudgetEvaluation:
    budget: int | None
    context_metrics: ContextMetrics
    case_context_metrics: list[ContextCaseMetrics]
    retrieval: BenchmarkRun
    context_construction_seconds: float


def collect_retrieved_cases(
    items: list[BenchmarkItem],
    retriever_factory: RetrieverFactory,
    *,
    retrieval_depth: int = 5,
    retrieval_method: str = "hybrid_rrf",
) -> RetrievedContextRun:
    """Retrieve each benchmark case once."""

    if not items:
        raise ValueError(
            "Benchmark must not be empty."
        )

    if retrieval_depth < 1:
        raise ValueError(
            "Retrieval depth must be positive."
        )

    if not retrieval_method.strip():
        raise ValueError(
            "Retrieval method must not be blank."
        )

    retrievers: dict[str, EvidenceRetriever] = {}

    indexed_evidence: dict[
        str, list[CandidateEvidence]
    ] = {}

    source_maps: dict[
        str, dict[str, CandidateEvidence]
    ] = {}

    seen_cases: set[tuple[str, str, str]] = set()

    cases: list[RetrievedContextCase] = []

    index_seconds = 0.0
    query_seconds = 0.0

    for item in items:
        candidate_id = item.case.candidate_id

        key = (
            candidate_id,
            item.case.job_id,
            item.case.requirement_id,
        )

        if key in seen_cases:
            raise ValueError(
                "Duplicate benchmark case."
            )

        seen_cases.add(key)

        if (
            item.requirement.requirement_id
            != item.case.requirement_id
        ):
            raise ValueError(
                "Benchmark requirement ID mismatch."
            )

        if candidate_id not in retrievers:
            source = [
                evidence.model_copy(deep=True)
                for evidence in item.evidence
            ]

            source_by_id = {
                evidence.evidence_id: evidence
                for evidence in source
            }

            if len(source_by_id) != len(source):
                raise ValueError(
                    "Duplicate candidate evidence IDs."
                )

            indexed_evidence[candidate_id] = source
            source_maps[candidate_id] = source_by_id

            start = perf_counter()

            retrievers[candidate_id] = retriever_factory(
                [
                    evidence.model_copy(deep=True)
                    for evidence in source
                ]
            )

            index_seconds += perf_counter() - start

        elif indexed_evidence[candidate_id] != item.evidence:
            raise ValueError(
                "Inconsistent candidate evidence."
            )

        source_map = source_maps[candidate_id]

        if set(item.case.grades) != set(source_map):
            raise ValueError(
                "Incomplete or inconsistent evidence annotations."
            )

        start = perf_counter()

        result = retrievers[candidate_id].retrieve(
            item.requirement.model_copy(deep=True),
            top_k=retrieval_depth,
        )

        query_seconds += perf_counter() - start

        if result.requirement_id != item.case.requirement_id:
            raise ValueError(
                "Retrieval requirement ID mismatch."
            )

        if result.query_text != item.requirement.description:
            raise ValueError(
                "Retrieval query text mismatch."
            )

        if len(result.hits) > retrieval_depth:
            raise ValueError(
                "Retriever exceeded requested depth."
            )

        retrieved_ids = [
            hit.evidence.evidence_id
            for hit in result.hits
        ]

        if len(retrieved_ids) != len(set(retrieved_ids)):
            raise ValueError(
                "Duplicate retrieved evidence IDs."
            )

        for hit in result.hits:
            source_evidence = source_map.get(
                hit.evidence.evidence_id
            )

            if source_evidence is None:
                raise ValueError(
                    "Retrieved evidence does not belong to candidate."
                )

            if source_evidence != hit.evidence:
                raise ValueError(
                    "Retrieved evidence differs from source evidence."
                )

        # Validate scores, identities and input ranks.
        # The deduplicated output is deliberately not used:
        # budgets are evaluated against the original rankings.
        deduplicate_retrieval_hits(result.hits)

        cases.append(
            RetrievedContextCase(
                case=item.case.model_copy(deep=True),
                requirement=item.requirement.model_copy(deep=True),
                result=result.model_copy(deep=True),
            )
        )

    return RetrievedContextRun(
        cases=cases,
        retrieval_depth=retrieval_depth,
        retrieval_method=retrieval_method,
        index_build_seconds=index_seconds,
        total_query_seconds=query_seconds,
    )


def summarize_context_metrics(
    cases: list[ContextCaseMetrics],
    budget: int | None,
) -> ContextMetrics:
    if not cases:
        raise ValueError(
            "Context metrics must not be empty."
        )

    selected_count = sum(
        case.selected_count
        for case in cases
    )

    empty_count = sum(
        case.selected_count == 0
        for case in cases
    )

    retrieved_chars = sum(
        case.retrieved_chars
        for case in cases
    )

    selected_chars = sum(
        case.selected_chars
        for case in cases
    )

    primary_retrieved = sum(
        case.primary_supporting_retrieved
        for case in cases
    )

    primary_selected = sum(
        case.primary_supporting_selected
        for case in cases
    )

    strict_retrieved = sum(
        case.strict_supporting_retrieved
        for case in cases
    )

    strict_selected = sum(
        case.strict_supporting_selected
        for case in cases
    )

    return ContextMetrics(
        total_cases=len(cases),
        empty_contexts=empty_count,
        context_coverage=(
            1.0 - empty_count / len(cases)
        ),
        retrieved_passages=sum(
            case.retrieved_count
            for case in cases
        ),
        selected_passages=selected_count,
        duplicate_passages=sum(
            case.duplicate_count
            for case in cases
        ),
        budget_omitted_passages=sum(
            case.budget_omitted_count
            for case in cases
        ),
        primary_supporting_retrieved=primary_retrieved,
        primary_supporting_selected=primary_selected,
        primary_unsupported_selected=(
            selected_count - primary_selected
        ),
        primary_support_retention=(
            primary_selected / primary_retrieved
            if primary_retrieved
            else None
        ),
        strict_supporting_retrieved=strict_retrieved,
        strict_supporting_selected=strict_selected,
        strict_unsupported_selected=(
            selected_count - strict_selected
        ),
        strict_support_retention=(
            strict_selected / strict_retrieved
            if strict_retrieved
            else None
        ),
        total_retrieved_chars=retrieved_chars,
        total_selected_chars=selected_chars,
        mean_evidence_chars=mean(
            case.selected_chars
            for case in cases
        ),
        mean_formatted_chars=mean(
            case.formatted_chars
            for case in cases
        ),
        context_reduction=(
            1.0 - selected_chars / retrieved_chars
            if retrieved_chars
            else None
        ),
        mean_budget_utilization=(
            mean(
                case.selected_chars / budget
                for case in cases
            )
            if budget is not None
            else None
        ),
    )


def evaluate_context_budget(
    retrieved_run: RetrievedContextRun,
    budget: int | None,
    cutoffs: tuple[int, ...] = (1, 3, 5),
) -> BudgetEvaluation:
    """Evaluate context construction using cached retrieval results."""

    if not retrieved_run.cases:
        raise ValueError(
            "Retrieved benchmark must not be empty."
        )

    if budget is not None and budget < 1:
        raise ValueError(
            "Context budget must be positive."
        )

    if (
        not cutoffs
        or any(k < 1 for k in cutoffs)
        or len(set(cutoffs)) != len(cutoffs)
        or max(cutoffs) > retrieved_run.retrieval_depth
    ):
        raise ValueError(
            "Invalid retrieval cutoffs."
        )

    primary_metrics: dict[int, list[GradedRetrievalMetrics]] = {
        k: [] for k in cutoffs
    }

    strict_metrics: dict[int, list[GradedRetrievalMetrics]] = {
        k: [] for k in cutoffs
    }

    context_metrics: list[ContextCaseMetrics] = []

    construction_seconds = 0.0

    for item in retrieved_run.cases:
        hits = item.result.hits

        retrieved_chars = sum(
            len(hit.evidence.text)
            for hit in hits
        )

        start = perf_counter()

        if budget is None:
            # Raw Hybrid RRF baseline:
            # no deduplication and no budget filtering.
            selected_hits = list(hits)
            duplicate_count = 0
            omitted_count = 0

            # Schema requires a positive budget.
            effective_budget = max(1, retrieved_chars)

        else:
            selection = select_context_evidence(
                hits,
                max_evidence_chars=budget,
            )

            selected_hits = list(selection.evidence)
            duplicate_count = selection.duplicate_count
            omitted_count = selection.budget_omitted_count

            effective_budget = budget

        context = RequirementRAGContext(
            candidate_id=item.case.candidate_id,
            job_id=item.case.job_id,
            requirement=item.requirement,
            retrieval_method=retrieved_run.retrieval_method,
            query_text=item.result.query_text,
            evidence=selected_hits,
            retrieved_count=len(hits),
            duplicate_count=duplicate_count,
            budget_omitted_count=omitted_count,
            max_evidence_chars=effective_budget,
        )

        formatted = format_requirement_context(context)

        construction_seconds += perf_counter() - start

        retrieved_ids = [
            hit.evidence.evidence_id
            for hit in hits
        ]

        selected_ids = [
            hit.evidence.evidence_id
            for hit in context.evidence
        ]

        grades = item.case.grades

        context_metrics.append(
            ContextCaseMetrics(
                candidate_id=item.case.candidate_id,
                job_id=item.case.job_id,
                requirement_id=item.case.requirement_id,
                retrieved_count=len(retrieved_ids),
                selected_count=len(selected_ids),
                duplicate_count=duplicate_count,
                budget_omitted_count=omitted_count,
                retrieved_chars=retrieved_chars,
                selected_chars=context.used_evidence_chars,
                formatted_chars=len(formatted),
                primary_supporting_retrieved=sum(
                    grades[evidence_id] >= 2
                    for evidence_id in retrieved_ids
                ),
                primary_supporting_selected=sum(
                    grades[evidence_id] >= 2
                    for evidence_id in selected_ids
                ),
                strict_supporting_retrieved=sum(
                    grades[evidence_id] == 3
                    for evidence_id in retrieved_ids
                ),
                strict_supporting_selected=sum(
                    grades[evidence_id] == 3
                    for evidence_id in selected_ids
                ),
                selected_evidence_ids=selected_ids,
            )
        )

        strict_case = make_strict_case(
            item.case
        )

        for k in cutoffs:
            primary_metrics[k].append(
                evaluate_graded_ranking(
                    item.case,
                    selected_ids,
                    k,
                )
            )

            strict_metrics[k].append(
                evaluate_graded_ranking(
                    strict_case,
                    selected_ids,
                    k,
                )
            )

    retrieval = BenchmarkRun(
        summaries={
            k: summarize_metrics(
                primary_metrics[k],
                k,
            )
            for k in cutoffs
        },
        strict_summaries={
            k: summarize_metrics(
                strict_metrics[k],
                k,
            )
            for k in cutoffs
        },
        case_metrics=primary_metrics,
        index_build_seconds=None,
        mean_query_latency_ms=None,
        total_query_seconds=None,
    )

    return BudgetEvaluation(
        budget=budget,
        context_metrics=summarize_context_metrics(
            context_metrics,
            budget,
        ),
        case_context_metrics=context_metrics,
        retrieval=retrieval,
        context_construction_seconds=construction_seconds,
    )
