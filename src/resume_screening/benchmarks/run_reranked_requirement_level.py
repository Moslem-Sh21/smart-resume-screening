import argparse
import json
import platform
import re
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
from resume_screening.services.reranked_retriever import (
    RerankedEvidenceRetriever,
)
from resume_screening.services.reranker_service import (
    get_reranker_model,
    score_pairs,
)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["development", "test"],
        required=True,
    )

    parser.add_argument(
        "--reranker-model",
        default=None,
    )

    parser.add_argument(
        "--fusion-constant",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--bm25-depth",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--dense-depth",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--rerank-depth",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    if min(
        args.fusion_constant,
        args.bm25_depth,
        args.dense_depth,
    ) < 1:
        parser.error(
            "Fusion parameters must be positive."
        )

    if args.rerank_depth < max(CUTOFFS):
        parser.error(
            "Rerank depth must cover all evaluation cutoffs."
        )

    settings = get_settings()

    if args.reranker_model is not None:
        model_name = args.reranker_model.strip()

        if not model_name:
            parser.error("Reranker model must not be empty.")

        settings = settings.model_copy(
            update={"reranker_model": model_name}
        )

    if settings.embedding_model != "BAAI/bge-m3":
        raise ValueError(
            "This experiment requires BAAI/bge-m3."
        )

    if (
        settings.embedding_device != "cpu"
        or settings.reranker_device != "cpu"
    ):
        raise ValueError(
            "This experiment requires CPU inference."
        )

    if (
        settings.embedding_batch_size != 8
        or settings.reranker_batch_size != 8
    ):
        raise ValueError(
            "This experiment requires batch size 8."
        )

    model_slug = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        settings.reranker_model,
    )

    configuration = (
        f"c{args.fusion_constant}"
        f"_b{args.bm25_depth}"
        f"_d{args.dense_depth}"
        f"_n{args.rerank_depth}"
    )

    output = DATA_DIR / (
        f"reranked_results_{args.split}_"
        f"{configuration}_{model_slug}_v1.0.0.json"
    )

    if output.exists():
        raise FileExistsError(
            f"Results already exist: {output}"
        )

    # Load and validate the frozen benchmark.
    items = load_requirement_benchmark(
        DATA_DIR,
        args.split,
        expected_manifest_hash=MANIFEST_HASH,
    )

    print("\n--- EXPERIMENT CONFIGURATION ---")

    print("Benchmark version: 1.0.0")
    print("Split:", args.split)
    print("Cases:", len(items))
    print("Cutoffs:", CUTOFFS)
    print("Embedding model:", settings.embedding_model)
    print("Reranker model:", settings.reranker_model)
    print("Embedding device:", settings.embedding_device)
    print("Reranker device:", settings.reranker_device)
    print("Embedding batch size:", settings.embedding_batch_size)
    print("Reranker batch size:", settings.reranker_batch_size)
    print("Fusion constant:", args.fusion_constant)
    print("BM25 depth:", args.bm25_depth)
    print("Dense depth:", args.dense_depth)
    print("Rerank depth:", args.rerank_depth)

    # Load and warm up the embedding model.
    print("\nWarming up BGE-M3...", flush=True)

    start = perf_counter()

    vectors = embed_texts(
        ["Embedding model warm-up."],
        settings=settings,
    )

    embedding_warmup = perf_counter() - start

    embedding_model = get_embedding_model(
        settings.embedding_model,
        settings.embedding_device,
    )

    print("Embedding shape:", vectors.shape)
    print("Actual device:", embedding_model.device)
    print(f"Warm-up seconds: {embedding_warmup:.4f}")

    # Load and warm up the reranking model.
    print("\nWarming up cross-encoder...", flush=True)

    start = perf_counter()

    scores = score_pairs(
        [
            (
                "Python programming",
                "Developed Python applications.",
            )
        ],
        settings=settings,
    )

    reranker_warmup = perf_counter() - start

    reranker_model = get_reranker_model(
        settings.reranker_model,
        settings.reranker_device,
    )

    print("Reranker output shape:", scores.shape)
    print("Actual device:", reranker_model.device)
    print(f"Warm-up seconds: {reranker_warmup:.4f}")

    # Configure identical first-stage retrieval.
    hybrid_factory = partial(
        HybridEvidenceRetriever,
        fusion_constant=args.fusion_constant,
        bm25_depth=args.bm25_depth,
        dense_depth=args.dense_depth,
        embedder=partial(
            embed_texts,
            settings=settings,
        ),
    )

    reranked_factory = partial(
        RerankedEvidenceRetriever,
        fusion_constant=args.fusion_constant,
        bm25_depth=args.bm25_depth,
        dense_depth=args.dense_depth,
        rerank_depth=args.rerank_depth,
        embedder=partial(
            embed_texts,
            settings=settings,
        ),
        scorer=partial(
            score_pairs,
            settings=settings,
        ),
    )

    # Evaluate hybrid retrieval without reranking.
    print("\nRunning hybrid baseline...", flush=True)

    hybrid_run = run_requirement_benchmark(
        items,
        retriever_factory=hybrid_factory,
        cutoffs=CUTOFFS,
    )

    # Evaluate hybrid retrieval with cross-encoder reranking.
    print("Running cross-encoder reranking...", flush=True)

    reranked_run = run_requirement_benchmark(
        items,
        retriever_factory=reranked_factory,
        cutoffs=CUTOFFS,
    )

    runs = {
        "Hybrid RRF": hybrid_run,
        "Reranked": reranked_run,
    }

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
        "split": args.split,
        "cutoffs": list(CUTOFFS),
        "fusion": {
            "fusion_constant": args.fusion_constant,
            "bm25_depth": args.bm25_depth,
            "dense_depth": args.dense_depth,
        },
        "reranking": {
            "model_name": settings.reranker_model,
            "device": str(reranker_model.device),
            "batch_size": settings.reranker_batch_size,
            "rerank_depth": args.rerank_depth,
            "warmup_seconds": reranker_warmup,
        },
        "embedding": {
            "model_name": settings.embedding_model,
            "device": str(embedding_model.device),
            "batch_size": settings.embedding_batch_size,
            "dimensions": int(vectors.shape[1]),
            "warmup_seconds": embedding_warmup,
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

    # Never overwrite existing experimental results.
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
