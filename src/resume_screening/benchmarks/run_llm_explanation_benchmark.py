import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Literal, TypeVar

from pydantic import BaseModel

from resume_screening.config import get_settings
from resume_screening.schemas.rag_context import RequirementRAGContext
from resume_screening.services.embedding_service import embed_texts
from resume_screening.services.llm_explanation import (
    PreparedRequirement,
    explain_requirement,
    prepare_requirement,
)
from resume_screening.services.llm_explanation_benchmark import (
    EVIDENCE_ROLES,
    BenchmarkCandidate,
    BenchmarkRequirement,
    CaseMetrics,
    ExplanationBenchmark,
    RelationCounts,
    build_full_context,
    evaluate_explanation_case,
    load_explanation_benchmark,
    map_benchmark_conditions,
)
from resume_screening.services.llm_provider import (
    LLMInferenceResult,
    LLMProvider,
    LLMProviderError,
    create_llm_provider,
)
from resume_screening.services.rag_context_builder import RAGContextBuilder

BENCHMARK_PATH = Path(
    "tests/fixtures/llm_explanation_benchmark_v1.json"
)

OUTPUT_DIR = Path("data/benchmarks/llm_explanation")

JOB_ID = "synthetic-benchmark-job"

PRICES = {
    "openai": (2.0, 10.0),
    "gemini": (3.0, 15.0),
}

ContextMode = Literal["full_context", "hybrid_rrf"]
ProviderName = Literal["openai", "gemini"]

ResponseT = TypeVar("ResponseT", bound=BaseModel)


@dataclass(frozen=True)
class Usage:
    model: str
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    latency_seconds: float
    estimated_cost_usd: float


@dataclass(frozen=True)
class ContextCase:
    candidate: BenchmarkCandidate
    requirement: BenchmarkRequirement
    mode: ContextMode
    context: RequirementRAGContext
    construction_seconds: float


@dataclass(frozen=True)
class CaseRecord:
    candidate_id: str
    requirement_id: str
    mode: ContextMode
    expected_status: str
    predicted_status: str | None
    evidence_ids: list[str]
    evidence_characters: int
    construction_seconds: float
    assessment_seconds: float
    metrics: CaseMetrics | None
    usage: Usage | None
    assessment: dict[str, object] | None
    summary: dict[str, object] | None
    error: str | None


def safe_ratio(
    numerator: int | float,
    denominator: int | float,
) -> float | None:
    if denominator == 0:
        return None

    return numerator / denominator


def make_usage(
    inference: LLMInferenceResult[ResponseT],
) -> Usage:
    input_rate, output_rate = PRICES[inference.provider]

    cost = (
        inference.input_tokens * input_rate
        + inference.output_tokens * output_rate
    ) / 1_000_000

    return Usage(
        model=inference.model,
        input_tokens=inference.input_tokens,
        output_tokens=inference.output_tokens,
        reasoning_tokens=inference.reasoning_tokens,
        latency_seconds=inference.latency_seconds,
        estimated_cost_usd=cost,
    )


def collect_contexts(
    benchmark: ExplanationBenchmark,
) -> tuple[list[ContextCase], float]:
    cases: list[ContextCase] = []
    index_seconds = 0.0
    pair_index = 0

    for candidate in benchmark.candidates:
        profile = candidate.to_candidate()

        start = perf_counter()

        builder = RAGContextBuilder(
            profile,
            retrieval_depth=5,
            max_evidence_chars=1000,
        )

        index_seconds += perf_counter() - start

        for specification in benchmark.requirements:
            requirement = specification.to_requirement()

            start = perf_counter()

            full_context = build_full_context(
                profile,
                JOB_ID,
                requirement,
            )

            full = ContextCase(
                candidate=candidate,
                requirement=specification,
                mode="full_context",
                context=full_context,
                construction_seconds=perf_counter() - start,
            )

            start = perf_counter()

            rag_context = builder.build_requirement_context(
                JOB_ID,
                requirement,
            )

            rag = ContextCase(
                candidate=candidate,
                requirement=specification,
                mode="hybrid_rrf",
                context=rag_context,
                construction_seconds=perf_counter() - start,
            )

            # Alternate assessment order to reduce
            # systematic ordering effects.
            if pair_index % 2 == 0:
                cases.extend([full, rag])
            else:
                cases.extend([rag, full])

            pair_index += 1

    return cases, index_seconds


def summarize_records(
    records: list[CaseRecord],
    planned_cases: int,
    planned_conditions: int,
) -> dict[str, object]:
    metrics = [
        record.metrics
        for record in records
        if record.metrics is not None
    ]

    usage = [
        record.usage
        for record in records
        if record.usage is not None
    ]

    result: dict[str, object] = {
        "planned_cases": planned_cases,
        "attempted_cases": len(records),
        "valid_assessments": len(metrics),
        "failed_cases": len(records) - len(metrics),
        "unattempted_cases": planned_cases - len(records),
        "assessment_coverage": safe_ratio(
            len(metrics), planned_cases
        ),
        "requirement_accuracy": safe_ratio(
            sum(item.requirement_correct for item in metrics),
            planned_cases,
        ),
        "condition_accuracy": safe_ratio(
            sum(item.condition_correct for item in metrics),
            planned_conditions,
        ),
        "false_support_rate": safe_ratio(
            sum(item.false_support_conditions for item in metrics),
            sum(item.no_gold_support_conditions for item in metrics),
        ),
        "missed_support_rate": safe_ratio(
            sum(item.missed_support_conditions for item in metrics),
            sum(item.gold_support_conditions for item in metrics),
        ),
        "mean_evidence_characters": safe_ratio(
            sum(item.evidence_characters for item in records),
            len(records),
        ),
        "mean_context_construction_ms": safe_ratio(
            sum(item.construction_seconds for item in records) * 1000,
            len(records),
        ),
        "mean_assessment_wall_seconds": safe_ratio(
            sum(item.assessment_seconds for item in records),
            len(records),
        ),
        "mean_inference_seconds": safe_ratio(
            sum(item.latency_seconds for item in usage),
            len(usage),
        ),
        "recorded_model_calls": len(usage),
        "input_tokens": sum(item.input_tokens for item in usage),
        "billable_output_tokens": sum(
            item.output_tokens for item in usage
        ),
        "reasoning_tokens": sum(
            item.reasoning_tokens for item in usage
        ),
        "estimated_cost_usd": sum(
            item.estimated_cost_usd for item in usage
        ),
    }

    for role in EVIDENCE_ROLES:
        counts = RelationCounts(
            true_positive=sum(
                item.relations[role].true_positive
                for item in metrics
            ),
            false_positive=sum(
                item.relations[role].false_positive
                for item in metrics
            ),
            false_negative=sum(
                item.relations[role].false_negative
                for item in metrics
            ),
        )

        result[f"{role}_true_positive"] = counts.true_positive
        result[f"{role}_false_positive"] = counts.false_positive
        result[f"{role}_false_negative"] = counts.false_negative
        result[f"{role}_precision"] = counts.precision
        result[f"{role}_recall"] = counts.recall

        result[f"{role}_f1"] = safe_ratio(
            2 * counts.true_positive,
            2 * counts.true_positive
            + counts.false_positive
            + counts.false_negative,
        )

    return result


def save_report(
    path: Path,
    report: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def run_experiment(
    benchmark: ExplanationBenchmark,
    cases: list[ContextCase],
    provider: LLMProvider,
    output_path: Path,
    metadata: dict[str, object],
) -> None:
    prepared: dict[str, PreparedRequirement] = {}
    mappings: dict[str, dict[str, str]] = {}
    preparations: list[dict[str, object]] = []
    preparation_usage: list[Usage] = []
    records: list[CaseRecord] = []

    planned_cases = (
        len(benchmark.candidates)
        * len(benchmark.requirements)
    )

    planned_conditions = (
        len(benchmark.candidates)
        * sum(
            len(item.conditions)
            for item in benchmark.requirements
        )
    )

    def checkpoint(
        status: str,
        error: str | None = None,
    ) -> None:
        summaries = {
            mode: summarize_records(
                [
                    record
                    for record in records
                    if record.mode == mode
                ],
                planned_cases,
                planned_conditions,
            )
            for mode in ("full_context", "hybrid_rrf")
        }

        report: dict[str, object] = {
            "metadata": metadata,
            "status": status,
            "error": error,
            "preparations": preparations,
            "preparation_cost_usd": sum(
                item.estimated_cost_usd
                for item in preparation_usage
            ),
            "total_recorded_cost_usd": (
                sum(
                    item.estimated_cost_usd
                    for item in preparation_usage
                )
                + sum(
                    record.usage.estimated_cost_usd
                    for record in records
                    if record.usage is not None
                )
            ),
            "summaries": summaries,
            "cases": [
                asdict(record)
                for record in records
            ],
        }

        save_report(output_path, report)

    checkpoint("running")

    try:
        print("\n--- REQUIREMENT PREPARATION ---", flush=True)

        for specification in benchmark.requirements:
            requirement = specification.to_requirement()

            plan = prepare_requirement(
                JOB_ID,
                requirement,
                provider,
            )

            usage = make_usage(plan.inference)
            preparation_usage.append(usage)

            preparations.append({
                "requirement_id": specification.id,
                "decomposition": (
                    plan.inference.output.model_dump(mode="json")
                ),
                "usage": asdict(usage),
            })

            # Save the generated plan even if mapping fails.
            checkpoint("running")

            mapping = map_benchmark_conditions(
                specification,
                plan.inference.output,
            )

            prepared[specification.id] = plan
            mappings[specification.id] = mapping

            print(
                specification.id,
                "|",
                plan.inference.output.model_dump_json(),
                flush=True,
            )

        print("\n--- REAL EVIDENCE ASSESSMENT ---", flush=True)

        for index, case in enumerate(cases, start=1):
            key = case.requirement.id
            usage: Usage | None = None
            metrics: CaseMetrics | None = None
            predicted: str | None = None
            assessment: dict[str, object] | None = None
            summary: dict[str, object] | None = None
            error: str | None = None
            provider_failed = False

            start = perf_counter()

            try:
                result = explain_requirement(
                    case.context,
                    prepared[key],
                    provider,
                )

                if result.inference is not None:
                    usage = make_usage(result.inference)

                predicted = result.summary.status

                summary = result.summary.model_dump(
                    mode="json"
                )

                if result.assessment is not None:
                    assessment = result.assessment.model_dump(
                        mode="json"
                    )

                metrics = evaluate_explanation_case(
                    case.candidate,
                    case.requirement,
                    mappings[key],
                    result,
                )

            except LLMProviderError as exc:
                error = f"{type(exc).__name__}: {exc}"
                provider_failed = True

            except ValueError as exc:
                error = f"{type(exc).__name__}: {exc}"

            elapsed = perf_counter() - start

            record = CaseRecord(
                candidate_id=case.candidate.candidate_id,
                requirement_id=key,
                mode=case.mode,
                expected_status=case.candidate.expected[key],
                predicted_status=predicted,
                evidence_ids=[
                    hit.evidence.evidence_id
                    for hit in case.context.evidence
                ],
                evidence_characters=case.context.used_evidence_chars,
                construction_seconds=case.construction_seconds,
                assessment_seconds=elapsed,
                metrics=metrics,
                usage=usage,
                assessment=assessment,
                summary=summary,
                error=error,
            )

            records.append(record)

            checkpoint("running")

            print(
                f"{index}/{len(cases)} | "
                f"{case.candidate.candidate_id} | "
                f"{key} | {case.mode} | "
                f"Expected: {record.expected_status} | "
                f"Predicted: {predicted} | "
                f"Seconds: {elapsed:.3f} | "
                f"Error: {error}",
                flush=True,
            )

            # Stop on provider failures rather than
            # repeatedly sending potentially unsuccessful requests.
            if provider_failed:
                raise RuntimeError(
                    "Stopped after external provider failure."
                )

        checkpoint("completed")

    except BaseException as exc:
        checkpoint(
            "aborted",
            f"{type(exc).__name__}: {exc}",
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--provider",
        choices=["openai", "gemini"],
        required=True,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Explicitly authorize paid LLM calls.",
    )

    args = parser.parse_args()

    provider_name: ProviderName = args.provider

    benchmark = load_explanation_benchmark(BENCHMARK_PATH)

    settings = get_settings().model_copy(
        update={
            "llm_provider": provider_name,
            "llm_reasoning_effort": "medium",
        }
    )

    digest = hashlib.sha256(
        BENCHMARK_PATH.read_bytes()
    ).hexdigest()

    print("Benchmark SHA256:", digest)
    print("Provider:", provider_name)

    start = perf_counter()

    embed_texts(["Synthetic benchmark warm-up."])

    warmup_seconds = perf_counter() - start

    cases, index_seconds = collect_contexts(benchmark)

    print("Prepared contexts:", len(cases))
    print("Embedding warm-up seconds:", round(warmup_seconds, 4))
    print("Index build seconds:", round(index_seconds, 4))
    print("Maximum paid calls:", len(cases) + len(benchmark.requirements))

    if not args.execute:
        print("\nDry run passed. No paid LLM calls were made.")
        return

    timestamp = datetime.now(UTC).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output_path = OUTPUT_DIR / (
        f"llm_explanation_{provider_name}_{timestamp}.json"
    )

    metadata: dict[str, object] = {
        "benchmark_version": benchmark.version,
        "benchmark_sha256": digest,
        "provider": provider_name,
        "openai_model": settings.llm_openai_model,
        "gemini_model": settings.llm_gemini_model,
        "reasoning_effort": settings.llm_reasoning_effort,
        "embedding_model": settings.embedding_model,
        "embedding_device": settings.embedding_device,
        "fusion_constant": 60,
        "bm25_depth": 3,
        "dense_depth": 3,
        "retrieval_depth": 5,
        "max_evidence_chars": 1000,
        "warmup_seconds": warmup_seconds,
        "index_build_seconds": index_seconds,
        "assumed_prices_usd_per_million": PRICES[provider_name],
    }

    provider = create_llm_provider(settings)

    try:
        print("Checkpoint file:", output_path, flush=True)

        run_experiment(
            benchmark,
            cases,
            provider,
            output_path,
            metadata,
        )

    finally:
        provider.close()

    report = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    print("\n--- FINAL EXPERIMENT SUMMARY ---")

    print(
        json.dumps(
            report["summaries"],
            indent=2,
        )
    )

    print(
        "\nShared decomposition cost USD:",
        report["preparation_cost_usd"],
    )

    print(
        "Total recorded cost USD:",
        report["total_recorded_cost_usd"],
    )

    print("\nResults saved:", output_path)


if __name__ == "__main__":
    main()
