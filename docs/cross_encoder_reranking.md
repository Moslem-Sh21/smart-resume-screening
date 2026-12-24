# Cross-Encoder Evidence Reranking

## Objective

Cross-encoder reranking attempts to improve the ranking of
candidate evidence passages retrieved for individual job
requirements.

Unlike a bi-encoder, which independently embeds the query
and evidence, a cross-encoder processes both texts jointly.

Reranking is more computationally expensive and therefore
operates on a limited pool of previously retrieved passages.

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
    Initial evidence pool
          |
    Cross-encoder pair scoring
          |
    Sort by relevance score
          |
    Final top-K evidence

Cross-encoder reranking is optional. Hybrid RRF remains
the preferred retrieval method based on the experimental
findings.

## Implementation

- Lazy loading and caching of pretrained cross-encoder models.
- Configurable model name, device and batch size.
- Batch scoring of requirement and evidence pairs.
- Validation of score dimensions and finite values.
- Configurable initial retrieval and reranking depths.
- Deterministic tie-breaking using evidence IDs.
- Stable sigmoid transformation of raw model scores.
- Preservation of original evidence text and identifiers.
- Handling of empty retrieval results.
- Compatibility with existing retrieval schemas.

Sigmoid-transformed scores are not calibrated relevance
probabilities or candidate qualification scores.

## Models Evaluated

| Model | Hugging Face identifier |
| --- | --- |
| MiniLM-L6-v2 | cross-encoder/ms-marco-MiniLM-L6-v2 |
| Ettin-150M | cross-encoder/ettin-reranker-150m-v1 |

Both pretrained models were evaluated without fine-tuning.

## Engineering Tools

- Sentence Transformers: cross-encoder inference.
- PyTorch: model execution.
- NumPy: score validation and numerical operations.
- Pydantic: configuration and retrieval schemas.
- functools.lru_cache: model reuse.
- pytest: automated testing.
- Ruff: linting.
- Pyright: static type checking.
- Docker Compose: containerized integration testing.

## Benchmark Protocol

The experiments reuse frozen requirement-level benchmark
v1.0.0 from Issue #35.

- 10 candidate profiles.
- 5 job descriptions.
- 44 evidence passages.
- 37 job requirements.
- 178 evaluation cases.
- 793 provisional AI-generated relevance judgments.

The development split contains 90 cases and the test
split contains 88 cases.

Primary relevance includes grades 2 and 3.
Strict relevance includes grade 3 only.

Precision, recall, MRR and NDCG are macro-averaged over
the cases containing supporting evidence under the
corresponding relevance definition.

The unsupported return rate (URR) measures how often
any evidence is returned for unsupported cases.

The missed support rate (MSR) measures how often no
supporting passage is retrieved for supported cases.

All experiments use evaluation cutoffs of 1, 3 and 5,
BGE-M3 embeddings, CPU execution and batch sizes of 8.

Each reranking configuration is compared against hybrid
retrieval using the same initial retrieval settings.

## Development Experiments

Four reranking configurations were evaluated using two
models and two retrieval-depth configurations.

The RRF constant was fixed at 60.

### Primary Relevance

| Method | BM25 depth | Dense depth | Rerank depth | P@1 | R@3 | NDCG@3 | NDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid RRF | 3 | 3 | - | 0.7250 | 0.9708 | 0.8677 | 0.8677 |
| Hybrid RRF | 20 | 20 | - | 0.7250 | 0.9208 | 0.8384 | 0.8762 |
| MiniLM | 3 | 3 | 5 | 0.8000 | 0.8958 | 0.8470 | 0.8869 |
| MiniLM | 20 | 20 | 10 | 0.7750 | 0.8542 | 0.8139 | 0.8800 |
| Ettin | 3 | 3 | 5 | 0.6250 | 0.9208 | 0.7977 | 0.8257 |
| Ettin | 20 | 20 | 10 | 0.6250 | 0.8833 | 0.7723 | 0.8298 |

### Strict Relevance

| Method | BM25 depth | Dense depth | Rerank depth | P@1 | R@3 | NDCG@3 | NDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid RRF | 3 | 3 | - | 0.5294 | 1.0000 | 0.7952 | 0.7952 |
| Hybrid RRF | 20 | 20 | - | 0.5294 | 0.9412 | 0.7735 | 0.7988 |
| MiniLM | 3 | 3 | 5 | 0.7647 | 0.8529 | 0.8115 | 0.8761 |
| MiniLM | 20 | 20 | 10 | 0.7647 | 0.7647 | 0.7563 | 0.8602 |
| Ettin | 3 | 3 | 5 | 0.4706 | 0.9118 | 0.7407 | 0.7800 |
| Ettin | 20 | 20 | 10 | 0.4706 | 0.8235 | 0.6885 | 0.7687 |

### Development Query Latency

| Model | BM25 / dense / rerank depth | Hybrid baseline (ms) | Reranked (ms) |
| --- | --- | ---: | ---: |
| MiniLM | 3 / 3 / 5 | 150.66 | 182.95 |
| MiniLM | 20 / 20 / 10 | 159.17 | 190.48 |
| Ettin | 3 / 3 / 5 | 167.44 | 374.97 |
| Ettin | 20 / 20 / 10 | 159.49 | 348.63 |

## Configuration Selection

MiniLM with the narrow retrieval configuration achieved
the highest primary NDCG@3 among the reranking experiments.

The selected reranking configuration was:

- Reranker: cross-encoder/ms-marco-MiniLM-L6-v2.
- RRF constant: 60.
- BM25 depth: 3.
- Dense retrieval depth: 3.
- Reranking depth: 5.
- Device: CPU.
- Reranker batch size: 8.

However, Hybrid RRF achieved a higher development
primary NDCG@3 than all evaluated reranking configurations.

The selected MiniLM configuration was carried forward to
the test split without further parameter tuning.

## Test Results

### Primary Relevance

| Metric | Hybrid RRF | Hybrid + MiniLM |
| --- | ---: | ---: |
| Precision@1 | 0.7083 | 0.5833 |
| Precision@3 | 0.5000 | 0.4861 |
| Precision@5 | 0.3333 | 0.3333 |
| Recall@1 | 0.4688 | 0.4028 |
| Recall@3 | 0.8694 | 0.8486 |
| Recall@5 | 0.9250 | 0.9250 |
| MRR@3 | 0.8194 | 0.7569 |
| MRR@5 | 0.8194 | 0.7569 |
| NDCG@1 | 0.6528 | 0.5556 |
| NDCG@3 | 0.7836 | 0.7411 |
| NDCG@5 | 0.8120 | 0.7744 |

### Strict Relevance

| Metric | Hybrid RRF | Hybrid + MiniLM |
| --- | ---: | ---: |
| Precision@1 | 0.4286 | 0.4286 |
| Precision@3 | 0.3333 | 0.3333 |
| Precision@5 | 0.2286 | 0.2286 |
| Recall@1 | 0.2143 | 0.2857 |
| Recall@3 | 0.6429 | 0.6429 |
| Recall@5 | 0.7143 | 0.7143 |
| MRR@3 | 0.5714 | 0.5476 |
| MRR@5 | 0.5714 | 0.5476 |
| NDCG@1 | 0.4286 | 0.4286 |
| NDCG@3 | 0.5421 | 0.5438 |
| NDCG@5 | 0.5798 | 0.5777 |

### Evidence Availability

| Relevance definition | Supported cases | Unsupported cases |
| --- | ---: | ---: |
| Primary | 24 | 64 |
| Strict | 7 | 81 |

### Unsupported Retrieval and Missed Support

| Metric | Hybrid RRF | Hybrid + MiniLM |
| --- | ---: | ---: |
| Primary URR@3 | 1.0000 | 1.0000 |
| Primary MSR@3 | 0.0417 | 0.0417 |
| Strict URR@3 | 1.0000 | 1.0000 |
| Strict MSR@3 | 0.2857 | 0.2857 |

Reranking did not resolve unsupported evidence retrieval.

### Test Computational Performance

| Metric | Hybrid RRF | Hybrid + MiniLM |
| --- | ---: | ---: |
| Index construction (seconds) | 3.1400 | 2.9208 |
| Mean query latency (ms) | 159.14 | 200.69 |
| Total query time (seconds) | 14.0045 | 17.6609 |

MiniLM increased mean query latency by approximately 26.1%.

These are single-run CPU measurements after model warm-up.
They should not be interpreted as production latency guarantees.

## Findings

- MiniLM outperformed Ettin across the primary development
  NDCG@3 comparisons.
- Wider retrieval pools did not improve reranking NDCG@3.
- Neither cross-encoder outperformed Hybrid RRF on
  development primary NDCG@3.
- MiniLM improved development top-1 precision.
- On the test split, reranking reduced primary NDCG@3
  from 0.7836 to 0.7411.
- Recall@5 remained unchanged at 0.9250.
- Strict NDCG@3 improved only marginally.
- Reranking increased computational cost.
- Both methods returned evidence for every unsupported
  test case.

## Engineering Decision

Hybrid RRF remains the preferred retrieval method.

MiniLM is retained as an optional reranking component
for future experiments.

The default reranker model is MiniLM. Benchmark retrieval
depths are supplied explicitly and are configurable.

The next improvement will focus on Natural Language
Inference (NLI) to verify whether retrieved passages
actually support individual requirements.

Evidence rejection must not be interpreted as automatic
candidate rejection.

## Validation

- 14 reranker service unit tests.
- 20 reranked retriever unit tests.
- 319 passing automated tests.
- Ruff validation passed.
- Pyright validation passed with zero errors.
- Real-model integration testing passed.
- Four development reranking experiments completed.
- Selected test experiment completed.
- Docker image and container validation passed.
- Offline BGE-M3 and MiniLM inference passed after
  container recreation.
- Existing health, version and matching API regression
  tests passed.

Both pretrained models used by the selected pipeline
are available through the persistent Hugging Face
Docker cache.

The reranking component remains available at the service
layer. No new HTTP endpoint was introduced.

## Reproduce the Selected Experiment

With the frozen benchmark and model files available locally:

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    uv run --no-sync python -m \
        resume_screening.benchmarks.run_reranked_requirement_level \
        --split test \
        --reranker-model cross-encoder/ms-marco-MiniLM-L6-v2 \
        --fusion-constant 60 \
        --bm25-depth 3 \
        --dense-depth 3 \
        --rerank-depth 5

Use the development split to reproduce configuration
selection.

To reproduce the other development experiments, change
the reranker model and use retrieval depths of either
3/3/5 or 20/20/10.

The benchmark runner validates the frozen manifest and
saves separate JSON files without overwriting previous
results.

The raw external dataset and detailed experimental
outputs remain excluded from Git.

## Limitations

- The benchmark contains a small number of candidates
  and job requirements.
- Relevance judgments are provisional and AI-generated.
- Only seven test cases contain strict supporting evidence.
- The test split was examined during earlier retrieval
  experiments and is not a fresh independent holdout.
- Cross-encoders cannot retrieve evidence missing from
  their initial evidence pool.
- Relevance ranking does not establish logical entailment.
- Sigmoid scores are not calibrated probabilities.
- No evidence rejection threshold was implemented.
- Cross-encoder token truncation was not separately audited.
- Model revision pinning and broader domain evaluation
  remain future work.
- These experiments do not establish production hiring
  performance or candidate suitability.

All final hiring decisions remain with human reviewers.
