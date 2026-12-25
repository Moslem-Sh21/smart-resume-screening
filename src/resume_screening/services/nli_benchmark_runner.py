from dataclasses import dataclass
from time import perf_counter

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.graded_retrieval_evaluation import (
    GradedRetrievalBenchmarkCase,
    GradedRetrievalMetrics,
)
from resume_screening.services.evidence_verifier import (
    NLIScoringFunction,
    PremiseFormatter,
    ScoredRetrievalResult,
    filter_verified_evidence,
    raw_evidence_premise,
    score_retrieved_evidence,
)
from resume_screening.services.graded_retrieval_evaluation import (
    evaluate_graded_ranking,
)
from resume_screening.services.nli_input import raw_requirement_hypothesis
from resume_screening.services.requirement_benchmark import BenchmarkItem
from resume_screening.services.requirement_benchmark_runner import (
    BenchmarkRun,
    EvidenceRetriever,
    RetrieverFactory,
    make_strict_case,
    summarize_metrics,
)
from resume_screening.services.verified_retriever import HypothesisFormatter


@dataclass(frozen=True)
class ScoredBenchmarkCase:
    case: GradedRetrievalBenchmarkCase
    result: ScoredRetrievalResult


@dataclass
class ScoredBenchmarkRun:
    cases: list[ScoredBenchmarkCase]
    verification_depth: int
    index_build_seconds: float
    hybrid_query_seconds: float
    verification_seconds: float


@dataclass(frozen=True)
class VerificationMetrics:
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int
    precision: float | None
    recall: float | None
    f1: float | None


@dataclass
class ThresholdEvaluation:
    threshold: float
    primary_verification: VerificationMetrics
    strict_verification: VerificationMetrics
    retrieval: BenchmarkRun


def collect_scored_cases(
    items: list[BenchmarkItem],
    retriever_factory: RetrieverFactory,
    *,
    scorer: NLIScoringFunction,
    verification_depth: int = 5,
    premise_formatter: PremiseFormatter = raw_evidence_premise,
    hypothesis_formatter: HypothesisFormatter = raw_requirement_hypothesis,
) -> ScoredBenchmarkRun:
    """Run retrieval and NLI inference once per evaluation case."""
    if not items:
        raise ValueError("Benchmark must not be empty.")

    if verification_depth < 1:
        raise ValueError("verification_depth must be at least 1.")

    retrievers: dict[str, EvidenceRetriever] = {}

    indexed_evidence: dict[
        str, list[CandidateEvidence]
    ] = {}

    seen_cases: set[tuple[str, str, str]] = set()

    scored_cases: list[ScoredBenchmarkCase] = []

    index_seconds = 0.0
    hybrid_seconds = 0.0
    verification_seconds = 0.0

    for item in items:
        candidate_id = item.case.candidate_id

        key = (
            candidate_id,
            item.case.job_id,
            item.case.requirement_id,
        )

        if key in seen_cases:
            raise ValueError("Duplicate benchmark case.")

        seen_cases.add(key)

        if item.requirement.requirement_id != item.case.requirement_id:
            raise ValueError("Requirement ID mismatch.")

        # Build the candidate index only once.
        if candidate_id not in retrievers:
            start = perf_counter()

            retrievers[candidate_id] = retriever_factory(
                item.evidence
            )

            index_seconds += perf_counter() - start
            indexed_evidence[candidate_id] = item.evidence

        elif indexed_evidence[candidate_id] != item.evidence:
            raise ValueError("Inconsistent candidate evidence.")

        retriever = retrievers[candidate_id]

        # Measure first-stage retrieval latency.
        start = perf_counter()

        result = retriever.retrieve(
            item.requirement,
            top_k=verification_depth,
        )

        hybrid_seconds += perf_counter() - start

        if result.requirement_id != item.case.requirement_id:
            raise ValueError("Retrieval requirement ID mismatch.")

        if len(result.hits) > verification_depth:
            raise ValueError("Retriever exceeded verification depth.")

        evidence_by_id = {
            evidence.evidence_id: evidence
            for evidence in item.evidence
        }

        for hit in result.hits:
            evidence_id = hit.evidence.evidence_id

            if evidence_id not in item.case.grades:
                raise ValueError("Unknown retrieved evidence ID.")

            if evidence_by_id.get(evidence_id) != hit.evidence:
                raise ValueError("Retrieved evidence was modified.")

        # Measure NLI formatting and scoring latency.
        start = perf_counter()

        scored = score_retrieved_evidence(
            result,
            hypothesis_formatter(item.requirement),
            scorer=scorer,
            premise_formatter=premise_formatter,
        )

        verification_seconds += perf_counter() - start

        scored_cases.append(
            ScoredBenchmarkCase(
                case=item.case,
                result=scored,
            )
        )

    return ScoredBenchmarkRun(
        cases=scored_cases,
        verification_depth=verification_depth,
        index_build_seconds=index_seconds,
        hybrid_query_seconds=hybrid_seconds,
        verification_seconds=verification_seconds,
    )


def calculate_verification_metrics(
    cases: list[ScoredBenchmarkCase],
    threshold: float,
    relevance_grade: int = 2,
) -> VerificationMetrics:
    """Calculate micro-averaged metrics over initially retrieved pairs."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between zero and one.")

    if relevance_grade not in {2, 3}:
        raise ValueError("Relevance grade must be 2 or 3.")

    tp = fp = tn = fn = 0

    for item in cases:
        for evidence in item.result.scores:
            evidence_id = evidence.hit.evidence.evidence_id

            relevant = (
                item.case.grades[evidence_id]
                >= relevance_grade
            )

            accepted = evidence.entailment >= threshold

            if accepted and relevant:
                tp += 1

            elif accepted and not relevant:
                fp += 1

            elif not accepted and relevant:
                fn += 1

            else:
                tn += 1

    return VerificationMetrics(
        true_positive=tp,
        false_positive=fp,
        true_negative=tn,
        false_negative=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=(
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn
            else None
        ),
    )


def evaluate_threshold(
    scored_run: ScoredBenchmarkRun,
    threshold: float,
    cutoffs: tuple[int, ...] = (1, 3, 5),
) -> ThresholdEvaluation:
    """Evaluate one threshold without repeating model inference."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between zero and one.")

    if not scored_run.cases:
        raise ValueError("Scored benchmark must not be empty.")

    if not cutoffs or any(k < 1 for k in cutoffs):
        raise ValueError("Invalid retrieval cutoffs.")

    if len(set(cutoffs)) != len(cutoffs):
        raise ValueError("Duplicate retrieval cutoffs.")

    max_k = max(cutoffs)

    if max_k > scored_run.verification_depth:
        raise ValueError(
            "Cutoff must not exceed verification depth."
        )

    primary_metrics: dict[int, list[GradedRetrievalMetrics]] = {
        k: [] for k in cutoffs
    }

    strict_metrics: dict[int, list[GradedRetrievalMetrics]] = {
        k: [] for k in cutoffs
    }

    for item in scored_run.cases:
        filtered = filter_verified_evidence(
            item.result,
            entailment_threshold=threshold,
            top_k=max_k,
        )

        retrieved_ids = [
            hit.evidence.evidence_id
            for hit in filtered.hits
        ]

        strict_case = make_strict_case(item.case)

        for k in cutoffs:
            primary_metrics[k].append(
                evaluate_graded_ranking(
                    item.case,
                    retrieved_ids,
                    k,
                )
            )

            strict_metrics[k].append(
                evaluate_graded_ranking(
                    strict_case,
                    retrieved_ids,
                    k,
                )
            )

    retrieval = BenchmarkRun(
        summaries={
            k: summarize_metrics(primary_metrics[k], k)
            for k in cutoffs
        },
        strict_summaries={
            k: summarize_metrics(strict_metrics[k], k)
            for k in cutoffs
        },
        case_metrics=primary_metrics,
        index_build_seconds=None,
        mean_query_latency_ms=None,
        total_query_seconds=None,
    )

    return ThresholdEvaluation(
        threshold=threshold,
        primary_verification=calculate_verification_metrics(
            scored_run.cases,
            threshold,
            relevance_grade=2,
        ),
        strict_verification=calculate_verification_metrics(
            scored_run.cases,
            threshold,
            relevance_grade=3,
        ),
        retrieval=retrieval,
    )
