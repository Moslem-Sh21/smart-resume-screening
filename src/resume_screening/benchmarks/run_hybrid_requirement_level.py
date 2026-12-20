import argparse
import json
import platform
from functools import partial
from importlib.metadata import version
from time import perf_counter

from resume_screening.benchmarks.run_requirement_level import (
    CUTOFFS,
    DATA_DIR,
    MANIFEST_HASH,
    format_metric,
    print_results,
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
from resume_screening.services.requirement_benchmark import (
    load_requirement_benchmark,
)
from resume_screening.services.requirement_benchmark_runner import (
    run_requirement_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["development", "test"],
        required=True,
    )

    parser.add_argument(
        "--fusion-constant",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--bm25-depth",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--dense-depth",
        type=int,
        default=20,
    )

    args = parser.parse_args()

    if min(
        args.fusion_constant,
        args.bm25_depth,
        args.dense_depth,
    ) < 1:
        parser.error("All fusion parameters must be positive.")

    split = args.split

    configuration = (
        f"c{args.fusion_constant}"
        f"_b{args.bm25_depth}"
        f"_d{args.dense_depth}"
    )

    output = DATA_DIR / (
        f"hybrid_results_{split}_{configuration}_v1.0.0.json"
    )

    if output.exists():
        raise FileExistsError(
            f"Results already exist: {output}"
        )

    # Load and validate the unchanged benchmark.
    items = load_requirement_benchmark(
        DATA_DIR,
        split,
        expected_manifest_hash=MANIFEST_HASH,
    )

    settings = get_settings()

    if settings.embedding_model != "BAAI/bge-m3":
        raise ValueError("This experiment requires BAAI/bge-m3.")

    if settings.embedding_device != "cpu":
        raise ValueError("This experiment requires CPU inference.")

    if settings.embedding_batch_size != 8:
        raise ValueError("This experiment requires batch size 8.")

    print("\n--- EXPERIMENT CONFIGURATION ---")
    print("Benchmark version: 1.0.0")
    print("Split:", split)
    print("Cases:", len(items))
    print("Cutoffs:", CUTOFFS)
    print("Embedding model:", settings.embedding_model)
    print("Embedding device:", settings.embedding_device)
    print("Batch size:", settings.embedding_batch_size)
    print("Fusion constant:", args.fusion_constant)
    print("BM25 depth:", args.bm25_depth)
    print("Dense depth:", args.dense_depth)

    # Warm up the model before measuring retrieval latency.
    print("\nLoading and warming up BGE-M3...", flush=True)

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

    # Configure the retriever without changing the benchmark runner.
    retriever_factory = partial(
        HybridEvidenceRetriever,
        fusion_constant=args.fusion_constant,
        bm25_depth=args.bm25_depth,
        dense_depth=args.dense_depth,
    )

    print("\nRunning hybrid RRF retrieval...", flush=True)

    run = run_requirement_benchmark(
        items,
        retriever_factory=retriever_factory,
        cutoffs=CUTOFFS,
    )

    runs = {"Hybrid RRF": run}

    print_results(runs)
    print_results(runs, strict=True)

    print("\n--- RETRIEVAL LATENCY ---")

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
        "fusion": {
            "method": "reciprocal_rank_fusion",
            "fusion_constant": args.fusion_constant,
            "bm25_depth": args.bm25_depth,
            "dense_depth": args.dense_depth,
        },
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
            name: serialize_run(result)
            for name, result in runs.items()
        },
    }

    # Prevent accidental overwriting of previous experiments.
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
