# Hybrid Evidence Retrieval Using Reciprocal Rank Fusion

## Overview

Hybrid retrieval combines BM25 lexical retrieval and BGE-M3
dense semantic retrieval using Reciprocal Rank Fusion (RRF).

Each retriever independently ranks candidate evidence passages
for a given job requirement. RRF combines the ranking positions
rather than the original retrieval scores.

## Architecture

    Job requirement
          |
    +-----+-----+
    |           |
    BM25      BGE-M3
    |           |
    +-----+-----+
          |
    Reciprocal Rank Fusion
          |
    Ranked evidence passages

## Implementation

- Configurable fusion constant and independent retrieval depths.
- Equal weighting of lexical and semantic rankings.
- Evidence deduplication using stable evidence IDs.
- Deterministic tie-breaking by evidence ID.
- Support for empty and partially overlapping rankings.
- Reuse of candidate indexes across requirements.
- Compatibility with existing retrieval response schemas.

RRF scores are ranking scores, not relevance probabilities
or candidate qualification scores.

## Benchmark

The experiments reuse requirement-level benchmark v1.0.0
from Issue #35 without modifying evidence or relevance judgments.

- Development split: 90 evaluation cases.
- Test split: 88 evaluation cases.
- Evaluation cutoffs: 1, 3 and 5.
- Embedding model: BAAI/bge-m3.
- Device: CPU.
- Embedding batch size: 8.

Primary relevance includes grades 2 and 3.
Strict relevance includes grade 3 only.

Precision, recall, MRR and NDCG are aggregated over cases
containing supporting evidence under the relevant definition.

The missed support rate measures the proportion of supported
cases where no supporting evidence is retrieved.

The unsupported return rate measures the proportion of
unsupported cases where retrieval returns any evidence.

## Development Experiments

| Constant | BM25 depth | Dense depth | Recall@3 | NDCG@3 |
| ---: | ---: | ---: | ---: | ---: |
| 60 | 20 | 20 | 0.9208 | 0.8384 |
| 10 | 20 | 20 | 0.9208 | 0.8384 |
| 1 | 20 | 20 | 0.9333 | 0.8409 |
| 60 | 3 | 20 | 0.9208 | 0.8288 |
| 60 | 20 | 3 | 0.9208 | 0.8423 |
| 60 | 3 | 3 | 0.9708 | 0.8677 |

Configuration selection prioritized primary NDCG@3,
followed by Recall@3.

The selected benchmark configuration was:

- Fusion constant: 60.
- BM25 depth: 3.
- Dense retrieval depth: 3.

The general-purpose retriever retains configurable defaults
of 60, 20 and 20. The selected experimental configuration
is supplied explicitly when reproducing the benchmark.

## Test Results

### Primary Relevance

| Metric | Random | BM25 | BGE-M3 | Hybrid RRF |
| --- | ---: | ---: | ---: | ---: |
| Precision@1 | 0.4276 | 0.6667 | 0.5833 | 0.7083 |
| Precision@3 | 0.4276 | 0.4028 | 0.4583 | 0.5000 |
| Recall@3 | 0.6994 | 0.7396 | 0.7931 | 0.8694 |
| MRR@3 | 0.6059 | 0.7292 | 0.7292 | 0.8194 |
| NDCG@3 | 0.5705 | 0.6997 | 0.6982 | 0.7836 |
| Recall@5 | 0.8879 | 0.8333 | 0.9729 | 0.9250 |
| NDCG@5 | 0.6544 | 0.7378 | 0.7808 | 0.8120 |

### Strict Relevance

| Metric | Random | BM25 | BGE-M3 | Hybrid RRF |
| --- | ---: | ---: | ---: | ---: |
| Precision@1 | 0.3503 | 0.1429 | 0.1429 | 0.4286 |
| Recall@3 | 0.7041 | 0.4286 | 0.5714 | 0.6429 |
| MRR@3 | 0.5566 | 0.2857 | 0.4286 | 0.5714 |
| NDCG@3 | 0.5559 | 0.3321 | 0.4337 | 0.5421 |

### Query Latency

| Method | Mean query latency |
| --- | ---: |
| BM25 | 0.1260 ms |
| BGE-M3 | 148.0617 ms |
| Hybrid RRF | 146.6899 ms |

Latency measurements come from separate experiment runs
after model warm-up. They do not establish a precise
measurement of RRF computational overhead.

## Findings

- Hybrid retrieval achieved the highest primary test NDCG@3.
- Primary test Recall@3 increased by 7.63 percentage points
  compared with standalone BGE-M3.
- Primary test NDCG@3 increased by 8.54 percentage points
  compared with standalone BGE-M3.
- Hybrid retrieval preserved supporting evidence in
  23 of 24 supported test cases at K=3.
- Shallower retrieval reduced Recall@5 compared with BGE-M3.
- Strict NDCG@3 improved over both standalone retrievers
  but remained below the analytical random baseline.

## Limitations

- The benchmark is small and uses provisional relevance judgments.
- The test split was previously examined in Issue #35.
- Unsupported return rate remained 100%.
- Retrieval identifies potentially relevant passages, not
  confirmed requirement satisfaction.
- Results should not be generalized to production performance
  without broader evaluation.

These findings motivate cross-encoder reranking and
evidence verification.

## Reproduce the Selected Configuration

Run the following command with the frozen benchmark data
available locally:

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    uv run --no-sync python -m \
        resume_screening.benchmarks.run_hybrid_requirement_level \
        --split test \
        --fusion-constant 60 \
        --bm25-depth 3 \
        --dense-depth 3

Replace test with development to reproduce the development
experiment.

The runner validates the benchmark manifest and saves each
configuration to a separate JSON file without overwriting
existing results.

Raw external data and detailed experiment outputs remain
excluded from version control.

## Validation

- 11 rank fusion unit tests.
- 18 hybrid retrieval unit tests.
- Real BGE-M3 integration testing.
- Docker offline hybrid retrieval validation.
- Existing API and matching endpoint regression testing.

Hybrid retrieval is available at the service layer.
No new HTTP endpoint is introduced in this issue.
