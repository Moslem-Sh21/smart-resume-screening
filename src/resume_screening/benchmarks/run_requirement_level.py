import argparse
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from resume_screening.config import get_settings
from resume_screening.services.bm25_retriever import BM25EvidenceRetriever
from resume_screening.services.dense_retriever import DenseEvidenceRetriever
from resume_screening.services.embedding_service import (
    embed_texts,
    get_embedding_model,
)
from resume_screening.services.requirement_benchmark import (
    load_requirement_benchmark,
)
from resume_screening.services.requirement_benchmark_runner import (
    BenchmarkRun,
    run_requirement_benchmark,
)

DATA_DIR = Path("data/external/djinni-2024")

MANIFEST_HASH = (
    "4b748eed9ecb99fa94e40e345908a16f53"
    "aab1719f16be47d8e025b87dc329ce"
)

CUTOFFS = (1, 3, 5)


def format_metric(value: float | None) -> str:
    if value is None:
        return "N/A"

    return f"{value:.4f}"


def print_results(
    runs: dict[str, BenchmarkRun],
    strict: bool = False,
) -> None:
    print(
        "\n--- STRICT RELEVANCE ---"
        if strict
        else "\n--- PRIMARY RELEVANCE ---"
    )

    print(
        f"{'Method':<10} {'K':>3} "
        f"{'P@K':>8} {'R@K':>8} "
        f"{'MRR':>8} {'NDCG':>8} "
        f"{'URR':>8} {'MSR':>8}"
    )

    print("-" * 80)

    for name, run in runs.items():
        summaries = (
            run.strict_summaries
            if strict
            else run.summaries
        )

        for k, summary in summaries.items():
            print(
                f"{name:<10} {k:>3} "
                f"{format_metric(summary.mean_precision_at_k):>8} "
                f"{format_metric(summary.mean_recall_at_k):>8} "
                f"{format_metric(summary.mean_reciprocal_rank_at_k):>8} "
                f"{format_metric(summary.mean_ndcg_at_k):>8} "
                f"{format_metric(summary.unsupported_return_rate):>8} "
                f"{format_metric(summary.missed_support_rate):>8}"
            )


def serialize_run(run: BenchmarkRun) -> dict:
    return {
        "summaries": {
            str(k): asdict(summary)
            for k, summary in run.summaries.items()
        },
        "strict_summaries": {
            str(k): asdict(summary)
            for k, summary in run.strict_summaries.items()
        },
        "case_metrics": {
            str(k): [
                item.model_dump()
                for item in metrics
            ]
            for k, metrics in run.case_metrics.items()
        },
        "index_build_seconds": run.index_build_seconds,
        "mean_query_latency_ms": run.mean_query_latency_ms,
        "total_query_seconds": run.total_query_seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["development", "test"],
        required=True,
    )

    args = parser.parse_args()

    split = args.split

    output = DATA_DIR / f"retrieval_results_{split}_v1.0.0.json"

    if output.exists():
        raise FileExistsError(
            f"Results already exist: {output}"
        )

    items = load_requirement_benchmark(
        DATA_DIR,
        split,
        expected_manifest_hash=MANIFEST_HASH,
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

    print("\n--- EXPERIMENT CONFIGURATION ---")
    print("Benchmark version: 1.0.0")
    print("Split:", split)
    print("Cases:", len(items))
    print("Cutoffs:", CUTOFFS)
    print("Embedding model:", settings.embedding_model)
    print("Embedding device:", settings.embedding_device)
    print("Batch size:", settings.embedding_batch_size)

    runs: dict[str, BenchmarkRun] = {}

    print("\nRunning analytical random baseline...", flush=True)

    runs["Random"] = run_requirement_benchmark(
        items,
        cutoffs=CUTOFFS,
    )

    print("Running BM25...", flush=True)

    runs["BM25"] = run_requirement_benchmark(
        items,
        retriever_factory=BM25EvidenceRetriever,
        cutoffs=CUTOFFS,
    )

    print("Loading and warming up BGE-M3...", flush=True)

    start = perf_counter()

    vectors = embed_texts([
        "Embedding model warm-up."
    ])

    warmup_seconds = perf_counter() - start

    model = get_embedding_model(
        settings.embedding_model,
        settings.embedding_device,
    )

    print("Embedding shape:", vectors.shape)
    print("Actual model device:", model.device)
    print(f"Warm-up seconds: {warmup_seconds:.3f}")

    print("Running BGE-M3...", flush=True)

    runs["BGE-M3"] = run_requirement_benchmark(
        items,
        retriever_factory=DenseEvidenceRetriever,
        cutoffs=CUTOFFS,
    )

    print_results(runs)
    print_results(runs, strict=True)

    print("\n--- RETRIEVAL LATENCY ---")

    for name, run in runs.items():
        print(f"\n{name}")

        print(
            "Index build seconds:",
            format_metric(run.index_build_seconds),
        )

        print(
            "Mean query latency (ms):",
            format_metric(run.mean_query_latency_ms),
        )

        print(
            "Total query seconds:",
            format_metric(run.total_query_seconds),
        )

    results = {
        "benchmark_version": "1.0.0",
        "manifest_sha256": MANIFEST_HASH,
        "split": split,
        "cutoffs": list(CUTOFFS),
        "model": {
            "name": settings.embedding_model,
            "device": str(model.device),
            "batch_size": settings.embedding_batch_size,
            "embedding_dimensions": int(vectors.shape[1]),
            "warmup_seconds": warmup_seconds,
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
        "runs": {
            name: serialize_run(run)
            for name, run in runs.items()
        },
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
