import argparse
import json
import platform
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from time import perf_counter

from resume_screening.benchmarks.run_requirement_level import (
    CUTOFFS,
    DATA_DIR,
    MANIFEST_HASH,
    format_metric,
    serialize_run,
)
from resume_screening.config import get_settings
from resume_screening.services.embedding_service import (
    embed_texts,
    get_embedding_model,
)
from resume_screening.services.hybrid_retriever import (
    HybridEvidenceRetriever,
)
from resume_screening.services.rag_context_benchmark import (
    BudgetEvaluation,
    collect_retrieved_cases,
    evaluate_context_budget,
)
from resume_screening.services.requirement_benchmark import (
    load_requirement_benchmark,
)

DEVELOPMENT_BUDGETS = (
    128,
    256,
    384,
    512,
    768,
    1000,
    1500,
    2000,
    3000,
)

FUSION_CONSTANT = 60
BM25_DEPTH = 3
DENSE_DEPTH = 3
RETRIEVAL_DEPTH = 5

MIN_SUPPORT_RETENTION = 0.95
MAX_RECALL_DROP = 0.05
MAX_MSR_INCREASE = 0.05

CONFIGURATION = "c60_b3_d3_n5"

DEVELOPMENT_OUTPUT = DATA_DIR / (
    f"rag_context_results_development_"
    f"{CONFIGURATION}_v1.0.0.json"
)


def budget_name(budget: int | None) -> str:
    return "Unlimited" if budget is None else str(budget)


def select_eligible_budgets(
    evaluations: list[BudgetEvaluation],
) -> list[int]:
    baseline = evaluations[0]

    if baseline.budget is not None:
        raise ValueError(
            "The first evaluation must be the raw baseline."
        )

    baseline_summary = baseline.retrieval.summaries[3]

    baseline_recall = baseline_summary.mean_recall_at_k
    baseline_msr = baseline_summary.missed_support_rate

    if baseline_recall is None or baseline_msr is None:
        raise ValueError(
            "Baseline supporting evidence metrics are unavailable."
        )

    eligible: list[int] = []

    for evaluation in evaluations[1:]:
        budget = evaluation.budget

        retention = (
            evaluation.context_metrics.primary_support_retention
        )

        summary = evaluation.retrieval.summaries[3]

        recall = summary.mean_recall_at_k
        msr = summary.missed_support_rate

        if (
            budget is None
            or retention is None
            or recall is None
            or msr is None
        ):
            continue

        if (
            retention >= MIN_SUPPORT_RETENTION - 1e-12
            and recall >= baseline_recall - MAX_RECALL_DROP - 1e-12
            and msr <= baseline_msr + MAX_MSR_INCREASE + 1e-12
        ):
            eligible.append(budget)

    return sorted(eligible)


def print_retrieval_results(
    evaluations: list[BudgetEvaluation],
    *,
    strict: bool = False,
) -> None:
    print(
        "\n--- STRICT RELEVANCE ---"
        if strict
        else "\n--- PRIMARY RELEVANCE ---"
    )

    print(
        f"{'Budget':>10} "
        f"{'Retention':>10} "
        f"{'P@3':>8} "
        f"{'R@3':>8} "
        f"{'NDCG@3':>8} "
        f"{'URR@3':>8} "
        f"{'MSR@3':>8}"
    )

    print("-" * 69)

    for evaluation in evaluations:
        metrics = evaluation.context_metrics

        retention = (
            metrics.strict_support_retention
            if strict
            else metrics.primary_support_retention
        )

        summaries = (
            evaluation.retrieval.strict_summaries
            if strict
            else evaluation.retrieval.summaries
        )

        summary = summaries[3]

        print(
            f"{budget_name(evaluation.budget):>10} "
            f"{format_metric(retention):>10} "
            f"{format_metric(summary.mean_precision_at_k):>8} "
            f"{format_metric(summary.mean_recall_at_k):>8} "
            f"{format_metric(summary.mean_ndcg_at_k):>8} "
            f"{format_metric(summary.unsupported_return_rate):>8} "
            f"{format_metric(summary.missed_support_rate):>8}"
        )


def print_context_results(
    evaluations: list[BudgetEvaluation],
) -> None:
    print("\n--- CONTEXT SIZE AND COVERAGE ---")

    print(
        f"{'Budget':>10} "
        f"{'Selected':>9} "
        f"{'Empty':>7} "
        f"{'Mean chars':>11} "
        f"{'JSON chars':>11} "
        f"{'Reduction':>10} "
        f"{'Coverage':>9} "
        f"{'Utilization':>11}"
    )

    print("-" * 90)

    for evaluation in evaluations:
        metrics = evaluation.context_metrics

        print(
            f"{budget_name(evaluation.budget):>10} "
            f"{metrics.selected_passages:>9} "
            f"{metrics.empty_contexts:>7} "
            f"{metrics.mean_evidence_chars:>11.2f} "
            f"{metrics.mean_formatted_chars:>11.2f} "
            f"{format_metric(metrics.context_reduction):>10} "
            f"{metrics.context_coverage:>9.4f} "
            f"{format_metric(metrics.mean_budget_utilization):>11}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=("development", "test"),
        required=True,
    )

    parser.add_argument(
        "--budget",
        type=int,
        choices=DEVELOPMENT_BUDGETS,
        default=None,
    )

    args = parser.parse_args()

    budgets: tuple[int | None, ...]

    if args.split == "development":
        if args.budget is not None:
            parser.error(
                "Development evaluates all predefined budgets."
            )

        budgets = (None, *DEVELOPMENT_BUDGETS)
        output = DEVELOPMENT_OUTPUT

    else:
        if args.budget is None:
            parser.error(
                "Test requires the development-selected budget."
            )

        if not DEVELOPMENT_OUTPUT.exists():
            parser.error(
                "Run the development experiment first."
            )

        development = json.loads(
            DEVELOPMENT_OUTPUT.read_text(encoding="utf-8")
        )

        if (
            development["split"] != "development"
            or development["manifest_sha256"] != MANIFEST_HASH
        ):
            raise ValueError(
                "Development result integrity mismatch."
            )

        if args.budget != development["selection"]["selected_budget"]:
            parser.error(
                "Test budget must match the development-selected budget."
            )

        budgets = (None, args.budget)

        output = DATA_DIR / (
            f"rag_context_results_test_"
            f"{CONFIGURATION}_budget{args.budget}_v1.0.0.json"
        )

    if output.exists():
        raise FileExistsError(
            f"Results already exist: {output}"
        )

    settings = get_settings()

    if settings.embedding_model != "BAAI/bge-m3":
        raise ValueError(
            "This experiment requires BAAI/bge-m3."
        )

    if settings.embedding_device != "cpu":
        raise ValueError(
            "This experiment requires CPU inference."
        )

    if settings.embedding_batch_size != 8:
        raise ValueError(
            "This experiment requires batch size 8."
        )

    items = load_requirement_benchmark(
        DATA_DIR,
        args.split,
        expected_manifest_hash=MANIFEST_HASH,
    )

    print("\n--- EXPERIMENT CONFIGURATION ---")

    print("Benchmark version: 1.0.0")
    print("Benchmark integrity: Passed")
    print("Split:", args.split)
    print("Cases:", len(items))

    print(
        "Annotated pairs:",
        sum(len(item.case.grades) for item in items),
    )

    print("Cutoffs:", CUTOFFS)
    print("Embedding model:", settings.embedding_model)
    print("Embedding device:", settings.embedding_device)
    print("Embedding batch size:", settings.embedding_batch_size)
    print("Fusion constant:", FUSION_CONSTANT)
    print("BM25 depth:", BM25_DEPTH)
    print("Dense depth:", DENSE_DEPTH)
    print("Retrieval depth:", RETRIEVAL_DEPTH)
    print("Budgets:", budgets)

    print("\nWarming up BGE-M3...", flush=True)

    start = perf_counter()

    vectors = embed_texts(
        ["Embedding model warm-up."],
        settings=settings,
    )

    warmup_seconds = perf_counter() - start

    model = get_embedding_model(
        settings.embedding_model,
        settings.embedding_device,
    )

    print("Embedding shape:", vectors.shape)
    print("Actual device:", model.device)
    print(f"Warm-up seconds: {warmup_seconds:.4f}")

    retriever_factory = partial(
        HybridEvidenceRetriever,
        fusion_constant=FUSION_CONSTANT,
        bm25_depth=BM25_DEPTH,
        dense_depth=DENSE_DEPTH,
        embedder=partial(
            embed_texts,
            settings=settings,
        ),
    )

    print(
        "\nCollecting Hybrid RRF retrieval results...",
        flush=True,
    )

    retrieved_run = collect_retrieved_cases(
        items,
        retriever_factory,
        retrieval_depth=RETRIEVAL_DEPTH,
    )

    print(
        "Retrieved pairs:",
        sum(
            len(item.result.hits)
            for item in retrieved_run.cases
        ),
    )

    print(
        "\nEvaluating cached retrieval results...",
        flush=True,
    )

    evaluations = [
        evaluate_context_budget(
            retrieved_run,
            budget=budget,
            cutoffs=CUTOFFS,
        )
        for budget in budgets
    ]

    print_retrieval_results(evaluations)
    print_retrieval_results(evaluations, strict=True)

    print_context_results(evaluations)

    eligible_budgets: list[int] = []

    selected_budget: int | None = None

    if args.split == "development":
        eligible_budgets = select_eligible_budgets(
            evaluations
        )

        selected_budget = (
            min(eligible_budgets)
            if eligible_budgets
            else None
        )

        print("\n--- DEVELOPMENT BUDGET SELECTION ---")

        print(
            "Minimum primary support retention:",
            MIN_SUPPORT_RETENTION,
        )

        print("Maximum Recall@3 drop:", MAX_RECALL_DROP)

        print("Maximum MSR@3 increase:", MAX_MSR_INCREASE)

        print("Eligible budgets:", eligible_budgets)
        print("Selected budget:", selected_budget)

    else:
        selected_budget = args.budget

    case_count = len(retrieved_run.cases)

    retrieval_latency_ms = (
        retrieved_run.total_query_seconds
        / case_count
        * 1000
    )

    print("\n--- LATENCY ---")

    print(
        "Index build seconds:",
        format_metric(retrieved_run.index_build_seconds),
    )

    print(
        "Mean retrieval latency (ms):",
        format_metric(retrieval_latency_ms),
    )

    print(
        f"\n{'Budget':>10} "
        f"{'Construction ms':>16} "
        f"{'Combined ms':>14}"
    )

    for evaluation in evaluations:
        construction_ms = (
            evaluation.context_construction_seconds
            / case_count
            * 1000
        )

        print(
            f"{budget_name(evaluation.budget):>10} "
            f"{construction_ms:>16.4f} "
            f"{retrieval_latency_ms + construction_ms:>14.4f}"
        )

    results = {
        "benchmark_version": "1.0.0",
        "manifest_sha256": MANIFEST_HASH,
        "split": args.split,
        "cases": case_count,
        "cutoffs": list(CUTOFFS),
        "fusion": {
            "fusion_constant": FUSION_CONSTANT,
            "bm25_depth": BM25_DEPTH,
            "dense_depth": DENSE_DEPTH,
            "retrieval_depth": RETRIEVAL_DEPTH,
        },
        "embedding": {
            "model_name": settings.embedding_model,
            "device": str(model.device),
            "batch_size": settings.embedding_batch_size,
            "dimensions": int(vectors.shape[1]),
            "warmup_seconds": warmup_seconds,
        },
        "selection": {
            "minimum_support_retention": MIN_SUPPORT_RETENTION,
            "maximum_recall_drop": MAX_RECALL_DROP,
            "maximum_msr_increase": MAX_MSR_INCREASE,
            "eligible_budgets": eligible_budgets,
            "selected_budget": selected_budget,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": version("numpy"),
            "bm25s": version("bm25s"),
            "sentence_transformers": version(
                "sentence-transformers"
            ),
            "torch": version("torch"),
        },
        "latency": {
            "index_build_seconds": (
                retrieved_run.index_build_seconds
            ),
            "total_query_seconds": (
                retrieved_run.total_query_seconds
            ),
            "mean_retrieval_latency_ms": retrieval_latency_ms,
        },
        "budget_results": [
            {
                "budget": evaluation.budget,
                "context_metrics": asdict(
                    evaluation.context_metrics
                ),
                "case_context_metrics": [
                    asdict(case)
                    for case in evaluation.case_context_metrics
                ],
                "retrieval": serialize_run(
                    evaluation.retrieval
                ),
                "context_construction_seconds": (
                    evaluation.context_construction_seconds
                ),
                "mean_construction_latency_ms": (
                    evaluation.context_construction_seconds
                    / case_count
                    * 1000
                ),
            }
            for evaluation in evaluations
        ],
    }

    with output.open("x", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=2,
            allow_nan=False,
        )

    print("\nResults saved:", output)
    print("Experiment completed successfully.")


if __name__ == "__main__":
    main()
