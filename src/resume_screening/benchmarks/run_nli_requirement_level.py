import argparse
import json
import platform
import re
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
from resume_screening.services.evidence_verifier import (
    raw_evidence_premise,
)
from resume_screening.services.hybrid_retriever import (
    HybridEvidenceRetriever,
)
from resume_screening.services.nli_benchmark_runner import (
    ThresholdEvaluation,
    collect_scored_cases,
    evaluate_threshold,
)
from resume_screening.services.nli_input import (
    contextualized_evidence_premise,
    contextualized_requirement_hypothesis,
    raw_requirement_hypothesis,
)
from resume_screening.services.nli_service import (
    get_nli_model,
    score_nli_pairs,
)
from resume_screening.services.requirement_benchmark import (
    load_requirement_benchmark,
)

NLI_MODELS = (
    "cross-encoder/nli-deberta-v3-small",
    "cross-encoder/nli-deberta-v3-base",
    "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
)

DEVELOPMENT_THRESHOLDS = (
    0.0,
    0.0001,
    0.001,
    0.005,
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
    0.99,
    1.0,
)

FUSION_CONSTANT = 60
BM25_DEPTH = 3
DENSE_DEPTH = 3
VERIFICATION_DEPTH = 5


def print_threshold_results(
    evaluations: list[ThresholdEvaluation],
    *,
    strict: bool = False,
) -> None:
    print(
        "\n--- STRICT RELEVANCE ---"
        if strict
        else "\n--- PRIMARY RELEVANCE ---"
    )

    print("Retrieval metrics at K=3")
    print("Verification metrics over the initial retrieved pool")

    print(
        f"{'Threshold':>10} "
        f"{'V-Prec':>8} "
        f"{'V-Recall':>8} "
        f"{'V-F1':>8} "
        f"{'P@3':>8} "
        f"{'R@3':>8} "
        f"{'NDCG@3':>8} "
        f"{'URR@3':>8} "
        f"{'MSR@3':>8}"
    )

    print("-" * 91)

    for evaluation in evaluations:
        verification = (
            evaluation.strict_verification
            if strict
            else evaluation.primary_verification
        )

        summaries = (
            evaluation.retrieval.strict_summaries
            if strict
            else evaluation.retrieval.summaries
        )

        summary = summaries[3]

        print(
            f"{evaluation.threshold:>10g} "
            f"{format_metric(verification.precision):>8} "
            f"{format_metric(verification.recall):>8} "
            f"{format_metric(verification.f1):>8} "
            f"{format_metric(summary.mean_precision_at_k):>8} "
            f"{format_metric(summary.mean_recall_at_k):>8} "
            f"{format_metric(summary.mean_ndcg_at_k):>8} "
            f"{format_metric(summary.unsupported_return_rate):>8} "
            f"{format_metric(summary.missed_support_rate):>8}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=("development", "test"),
        required=True,
    )

    parser.add_argument(
        "--nli-model",
        choices=NLI_MODELS,
        required=True,
    )

    parser.add_argument(
        "--format",
        dest="input_format",
        choices=("raw", "contextualized"),
        required=True,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
    )

    args = parser.parse_args()

    # Development performs the complete threshold sweep.
    # Test evaluates only one previously selected threshold.
    if args.split == "development":
        if args.threshold is not None:
            parser.error(
                "Development uses the predefined threshold grid."
            )

        thresholds = DEVELOPMENT_THRESHOLDS
        threshold_slug = "sweep"

    else:
        if args.threshold is None:
            parser.error(
                "Test requires a selected threshold."
            )

        if not 0.0 < args.threshold <= 1.0:
            parser.error(
                "Test threshold must be greater than 0 and at most 1."
            )

        thresholds = (0.0, args.threshold)
        threshold_slug = f"t{args.threshold:g}"

    settings = get_settings().model_copy(
        update={"nli_model": args.nli_model}
    )

    if settings.embedding_model != "BAAI/bge-m3":
        raise ValueError(
            "This experiment requires BAAI/bge-m3."
        )

    if (
        settings.embedding_device != "cpu"
        or settings.nli_device != "cpu"
    ):
        raise ValueError(
            "This experiment requires CPU inference."
        )

    if (
        settings.embedding_batch_size != 8
        or settings.nli_batch_size != 8
    ):
        raise ValueError(
            "This experiment requires batch size 8."
        )

    if settings.nli_max_length != 512:
        raise ValueError(
            "This experiment requires an NLI token limit of 512."
        )

    if args.input_format == "raw":
        premise_formatter = raw_evidence_premise
        hypothesis_formatter = raw_requirement_hypothesis
    else:
        premise_formatter = contextualized_evidence_premise
        hypothesis_formatter = contextualized_requirement_hypothesis

    model_slug = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        settings.nli_model,
    )

    output = DATA_DIR / (
        f"nli_results_{args.split}_"
        f"{model_slug}_{args.input_format}_"
        f"{threshold_slug}_v1.0.0.json"
    )

    if output.exists():
        raise FileExistsError(
            f"Results already exist: {output}"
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
    print("NLI model:", settings.nli_model)
    print("Input format:", args.input_format)
    print("Device: cpu")
    print("Embedding batch size:", settings.embedding_batch_size)
    print("NLI batch size:", settings.nli_batch_size)
    print("NLI maximum length:", settings.nli_max_length)
    print("Fusion constant:", FUSION_CONSTANT)
    print("BM25 depth:", BM25_DEPTH)
    print("Dense depth:", DENSE_DEPTH)
    print("Verification depth:", VERIFICATION_DEPTH)
    print("Thresholds:", thresholds)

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

    # Load and warm up the NLI model.
    print("\nWarming up NLI model...", flush=True)

    start = perf_counter()

    scores = score_nli_pairs(
        [
            (
                "The candidate developed Python APIs.",
                "The candidate has Python development experience.",
            )
        ],
        settings=settings,
    )

    nli_warmup = perf_counter() - start

    nli_model = get_nli_model(
        settings.nli_model,
        settings.nli_device,
        settings.nli_max_length,
    )

    print("NLI output shape:", scores.shape)
    print("Actual device:", nli_model.device)
    print(f"Warm-up seconds: {nli_warmup:.4f}")

    hybrid_factory = partial(
        HybridEvidenceRetriever,
        fusion_constant=FUSION_CONSTANT,
        bm25_depth=BM25_DEPTH,
        dense_depth=DENSE_DEPTH,
        embedder=partial(
            embed_texts,
            settings=settings,
        ),
    )

    scorer = partial(
        score_nli_pairs,
        settings=settings,
    )

    # Retrieval and NLI inference are performed only once.
    print("\nRetrieving and scoring evidence...", flush=True)

    scored_run = collect_scored_cases(
        items,
        hybrid_factory,
        scorer=scorer,
        verification_depth=VERIFICATION_DEPTH,
        premise_formatter=premise_formatter,
        hypothesis_formatter=hypothesis_formatter,
    )

    scored_pair_count = sum(
        len(item.result.scores)
        for item in scored_run.cases
    )

    print("Scored retrieved pairs:", scored_pair_count)

    # Reuse the calculated probabilities for every threshold.
    print("Evaluating thresholds...", flush=True)

    evaluations = [
        evaluate_threshold(
            scored_run,
            threshold=threshold,
            cutoffs=CUTOFFS,
        )
        for threshold in thresholds
    ]

    print_threshold_results(evaluations)
    print_threshold_results(evaluations, strict=True)

    case_count = len(scored_run.cases)

    hybrid_latency_ms = (
        scored_run.hybrid_query_seconds
        / case_count
        * 1000
    )

    verification_latency_ms = (
        scored_run.verification_seconds
        / case_count
        * 1000
    )

    combined_latency_ms = (
        hybrid_latency_ms + verification_latency_ms
    )

    print("\n--- RETRIEVAL AND VERIFICATION LATENCY ---")

    print(
        "Index build seconds:",
        format_metric(scored_run.index_build_seconds),
    )

    print(
        "Hybrid mean query latency (ms):",
        format_metric(hybrid_latency_ms),
    )

    print(
        "Additional NLI latency (ms):",
        format_metric(verification_latency_ms),
    )

    print(
        "Hybrid + NLI mean latency (ms):",
        format_metric(combined_latency_ms),
    )

    print(
        "Total verification seconds:",
        format_metric(scored_run.verification_seconds),
    )

    print(
        "Latency excludes model warm-up, threshold filtering "
        "and benchmark metric aggregation."
    )

    results = {
        "benchmark_version": "1.0.0",
        "manifest_sha256": MANIFEST_HASH,
        "split": args.split,
        "cutoffs": list(CUTOFFS),
        "cases": case_count,
        "scored_retrieved_pairs": scored_pair_count,
        "fusion": {
            "fusion_constant": FUSION_CONSTANT,
            "bm25_depth": BM25_DEPTH,
            "dense_depth": DENSE_DEPTH,
        },
        "embedding": {
            "model_name": settings.embedding_model,
            "device": str(embedding_model.device),
            "batch_size": settings.embedding_batch_size,
            "warmup_seconds": embedding_warmup,
        },
        "nli": {
            "model_name": settings.nli_model,
            "device": str(nli_model.device),
            "batch_size": settings.nli_batch_size,
            "max_length": settings.nli_max_length,
            "input_format": args.input_format,
            "verification_depth": VERIFICATION_DEPTH,
            "warmup_seconds": nli_warmup,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": version("numpy"),
            "bm25s": version("bm25s"),
            "sentence_transformers": version(
                "sentence-transformers"
            ),
            "transformers": version("transformers"),
            "torch": version("torch"),
        },
        "latency": {
            "index_build_seconds": (
                scored_run.index_build_seconds
            ),
            "hybrid_query_seconds": (
                scored_run.hybrid_query_seconds
            ),
            "verification_seconds": (
                scored_run.verification_seconds
            ),
            "hybrid_mean_query_latency_ms": hybrid_latency_ms,
            "additional_nli_latency_ms": verification_latency_ms,
            "combined_mean_query_latency_ms": combined_latency_ms,
        },
        "threshold_results": [
            {
                "threshold": evaluation.threshold,
                "primary_verification": asdict(
                    evaluation.primary_verification
                ),
                "strict_verification": asdict(
                    evaluation.strict_verification
                ),
                "retrieval": serialize_run(
                    evaluation.retrieval
                ),
            }
            for evaluation in evaluations
        ],
        "scored_pairs": [
            {
                "candidate_id": item.case.candidate_id,
                "job_id": item.case.job_id,
                "requirement_id": item.case.requirement_id,
                "evidence_id": score.hit.evidence.evidence_id,
                "grade": item.case.grades[
                    score.hit.evidence.evidence_id
                ],
                "original_rank": score.hit.rank,
                "entailment": score.entailment,
                "neutral": score.neutral,
                "contradiction": score.contradiction,
            }
            for item in scored_run.cases
            for score in item.result.scores
        ],
    }

    # Protect existing experimental results from overwriting.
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
