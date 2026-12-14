# Requirement-Level Evidence Retrieval Benchmark

## Objective

Evaluate BM25 and BGE-M3 for retrieving supporting evidence
from candidate profiles in response to individual job requirements.

Unlike whole-document vacancy ranking, this benchmark evaluates
fine-grained requirement-to-evidence retrieval.

## Dataset

Source: Djinni Recruitment Dataset (2024).

Repository:
https://github.com/Stereotypes-in-LLMs/recruitment-dataset

Benchmark version: 1.0.0

| Component | Development | Test | Total |
|---|---:|---:|---:|
| Candidates | 6 | 4 | 10 |
| Jobs | 3 | 2 | 5 |
| Evidence passages | 25 | 19 | 44 |
| Requirements | 15 | 22 | 37 |
| Evaluation cases | 90 | 88 | 178 |
| Relevance judgments | 375 | 418 | 793 |
| Supported cases | 40 | 24 | 64 |
| Unsupported cases | 50 | 64 | 114 |
| Directly supported cases | 17 | 7 | 24 |

Candidate and job documents are disjoint between splits.

The benchmark uses real recruitment profile text and job
requirements. Relevance annotations were generated with AI
assistance and have not been independently human-verified.

Raw documents, annotations, local preparation scripts and
individual experimental results are excluded from Git.

## Evidence preparation

- Selected English-language technical recruitment documents.
- Applied targeted document sanitization.
- Created deterministic evidence passage IDs.
- Used paragraph-first, sentence-aware evidence chunking.
- Preserved evidence source content after whitespace normalization.
- Segmented required and preferred job requirements.
- Annotated every available candidate-requirement-passage combination.
- Validated annotation coverage and document integrity.
- Froze the benchmark using SHA-256 checksums.

## Relevance grades

| Grade | Meaning |
|---|---|
| 0 | Irrelevant |
| 1 | Related but non-supporting |
| 2 | Partial supporting evidence |
| 3 | Direct supporting evidence |

Primary binary relevance includes grades 2 and 3.
Strict relevance includes grade 3 only.

Primary NDCG gains are 0, 0, 1 and 3 for grades 0-3.

## Evaluation methodology

Methods:

- Analytical uniform random ranking without replacement.
- BM25 lexical evidence retrieval.
- BGE-M3 dense semantic evidence retrieval.

Retrieval cutoffs: K = 1, 3 and 5.

Ranking metrics:

- Precision@K
- Recall@K
- MRR@K
- NDCG@K

Diagnostic metrics:

- Unsupported Return Rate (URR)
- Missed Support Rate (MSR)
- Mean returned passage count
- Index construction time
- Mean query latency

Ranking metrics are macro-averaged over supported cases.

Precision uses the requested K as its denominator, including
when fewer than K passages are available.

Recall and NDCG are undefined for unsupported cases.

The analytical random baseline uses exact expectations.
Its missed support probability is computed using combinations.

One index is constructed per candidate.
One ranking is retrieved at K=5 and evaluated at each cutoff.

## Primary results

### Development

| Method | P@1 | R@3 | MRR@3 | NDCG@3 | R@5 | NDCG@5 |
|---|---:|---:|---:|---:|---:|---:|
| Random | 0.4179 | 0.7700 | 0.6187 | 0.6138 | 0.9750 | 0.7089 |
| BM25 | 0.6250 | 0.8458 | 0.7458 | 0.7413 | 0.9000 | 0.7729 |
| BGE-M3 | 0.7000 | 0.9208 | 0.8417 | 0.8360 | 1.0000 | 0.8667 |

### Test

| Method | P@1 | R@3 | MRR@3 | NDCG@3 | R@5 | NDCG@5 |
|---|---:|---:|---:|---:|---:|---:|
| Random | 0.4276 | 0.6994 | 0.6059 | 0.5705 | 0.8879 | 0.6544 |
| BM25 | 0.6667 | 0.7396 | 0.7292 | 0.6997 | 0.8333 | 0.7378 |
| BGE-M3 | 0.5833 | 0.7931 | 0.7292 | 0.6982 | 0.9729 | 0.7808 |

## Strict relevance results

| Split | Method | P@1 | R@3 | NDCG@3 | R@5 | NDCG@5 |
|---|---|---:|---:|---:|---:|---:|
| Development | Random | 0.3167 | 0.7324 | 0.5548 | 0.9706 | 0.6568 |
| Development | BM25 | 0.4118 | 0.6471 | 0.5562 | 0.7647 | 0.6110 |
| Development | BGE-M3 | 0.5294 | 1.0000 | 0.8146 | 1.0000 | 0.8146 |
| Test | Random | 0.3503 | 0.7041 | 0.5559 | 0.8878 | 0.6435 |
| Test | BM25 | 0.1429 | 0.4286 | 0.3321 | 0.4286 | 0.3321 |
| Test | BGE-M3 | 0.1429 | 0.5714 | 0.4337 | 0.9286 | 0.6007 |

## Unsupported retrieval

| Split | Method | URR | MSR@3 | MSR@5 |
|---|---|---:|---:|---:|
| Development | Random | 1.0000 | 0.1213 | 0.0083 |
| Development | BM25 | 0.9400 | 0.1250 | 0.1000 |
| Development | BGE-M3 | 1.0000 | 0.0000 | 0.0000 |
| Test | Random | 1.0000 | 0.1604 | 0.0397 |
| Test | BM25 | 1.0000 | 0.2083 | 0.1667 |
| Test | BGE-M3 | 1.0000 | 0.0833 | 0.0000 |

Returning evidence is not equivalent to asserting that a
requirement is satisfied.

URR is a retrieval diagnostic, not a hallucination rate
or a hiring decision error rate.

## Case-level comparison

Test NDCG comparisons over 24 supported cases:

| Cutoff | BGE-M3 wins | Ties | BM25 wins |
|---|---:|---:|---:|
| 1 | 4 | 14 | 6 |
| 3 | 7 | 10 | 7 |
| 5 | 8 | 8 | 8 |

At K=3:

- Both retrievers find support in 18 cases.
- BM25 alone finds support in 1 case.
- BGE-M3 alone finds support in 4 cases.
- Both miss support in 1 case.

The union covers 23 of 24 supported cases.

This union may contain more than three passages and is not
a measured hybrid retrieval result at K=3.

## Computational performance

| Split | Method | Index build (s) | Mean query (ms) | Total query (s) |
|---|---|---:|---:|---:|
| Development | BM25 | 0.0865 | 0.2353 | 0.0212 |
| Development | BGE-M3 | 3.6687 | 158.4342 | 14.2591 |
| Test | BM25 | 0.0040 | 0.1260 | 0.0111 |
| Test | BGE-M3 | 3.0617 | 148.0617 | 13.0294 |

BGE-M3 warm-up times were 7.9619 seconds for development
and 3.7678 seconds for test.

Query latency measures retrieval at K=5 after warm-up.
Timing results are from single runs and are hardware-dependent.

## Experimental environment

- Python: 3.13.7
- Operating system: Windows 11
- NumPy: 2.5.4
- bm25s: 0.3.16
- sentence-transformers: 6.3.0
- PyTorch: 2.15.0
- Embedding model: BAAI/bge-m3
- Embedding dimensions: 1024
- Device: CPU
- Batch size: 8

Both runs used the cached model in offline mode.

## Reproducing the experiments

The frozen local benchmark must be available under:

    data/external/djinni-2024/

Manifest SHA-256:

    4b748eed9ecb99fa94e40e345908a16f53aab1719f16be47d8e025b87dc329ce

Development:

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    uv run --no-sync python -m \
        resume_screening.benchmarks.run_requirement_level \
        --split development

Test:

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    uv run --no-sync python -m \
        resume_screening.benchmarks.run_requirement_level \
        --split test

Output files:

    retrieval_results_development_v1.0.0.json
    retrieval_results_test_v1.0.0.json

Existing result files are protected against accidental overwrite.

## Quality assurance

- Ruff: passed.
- Pyright: passed with zero errors.
- Automated tests: 256 passed.
- Benchmark integrity verification: passed.
- Two existing dependency deprecation warnings remain.

## Conclusions

BGE-M3 performs better across primary ranking metrics on the
development split.

On the test split, BM25 performs better at rank one, while
BGE-M3 provides better evidence coverage at larger cutoffs.

Both methods have similar test NDCG@3.

Neither method beats random on strict test NDCG.

Both return passages for every unsupported test case.

BM25 provides substantially lower CPU query latency.

The complementary retrieval behavior motivates a future
hybrid retrieval experiment using rank fusion.

Both retrievers should be retained.

## Limitations

- Small, non-representative benchmark.
- AI-generated relevance labels with zero independent human verification.
- Only seven strictly supported test cases.
- Small evidence pools produce strong random baselines.
- No statistical significance or population-level inference established.
- Cases share candidate and job documents within each split.
- Single-run latency measurements.
- Embedding checkpoint revision not explicitly recorded.
- Saved metrics do not include complete ranked evidence IDs and scores.
- Original frozen local files are required to reproduce exact results.
- Dataset preparation is not fully reproducible from Git alone.
- No end-to-end hiring decision or fairness validation.
- No production readiness claim.

Independent human annotation review remains outstanding.

## Future work

- Hybrid lexical and dense retrieval.
- Reciprocal Rank Fusion.
- Requirement embedding caching.
- Cross-encoder reranking.
- Evidence relevance verification and abstention.
- Independent annotation review.
- Larger evaluation benchmark with fresh held-out documents.
