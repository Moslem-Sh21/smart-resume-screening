# NLI-Based Evidence Verification

## Objective

Natural Language Inference (NLI) provides an optional
verification stage for requirement-level evidence retrieval.

Hybrid retrieval identifies potentially relevant passages,
but relevance does not necessarily mean that a passage
supports a job requirement.

The objective of this experiment is to determine whether
NLI can remove unsupported evidence while preserving
supporting evidence and acceptable retrieval quality.

NLI is used to verify retrieved passages, not to reject
candidates or make hiring decisions.

## Architecture

    Job requirement + Candidate evidence
                    |
          Hybrid BM25 + BGE-M3
                    |
            Reciprocal Rank Fusion
                    |
            Retrieved evidence pool
                    |
           NLI input formatting
                    |
              NLI cross-encoder
                    |
     Entailment / Neutral / Contradiction
                    |
         Entailment threshold filtering
                    |
          Verified evidence passages

The original evidence text, evidence identifiers and
retrieval scores are preserved.

Filtering maintains the original relative ranking of
retained passages and assigns contiguous output ranks.

The verification stage can return an empty evidence list.

## Natural Language Inference

NLI evaluates the logical relationship between two texts:

- Premise: retrieved resume evidence.
- Hypothesis: the job requirement expressed as a claim.

The model produces three probabilities:

- Entailment: the premise supports the hypothesis.
- Neutral: the premise does not establish the hypothesis.
- Contradiction: the premise conflicts with the hypothesis.

These probabilities are model outputs rather than calibrated
confidence estimates for resume screening.

A low entailment score does not establish that the candidate
lacks the corresponding qualification.

## Implementation

The implementation includes:

| Component | Responsibility |
| --- | --- |
| `nli_service.py` | Cached NLI model loading and scoring |
| `nli_input.py` | Premise and hypothesis formatting |
| `evidence_verifier.py` | Evidence scoring and threshold filtering |
| `verified_retriever.py` | Hybrid retrieval and NLI integration |
| `nli_benchmark_runner.py` | Threshold evaluation and metric calculation |
| `run_nli_requirement_level.py` | Reproducible benchmark CLI |

The NLI service uses Sentence Transformers, Hugging Face
Transformers, PyTorch and NumPy.

Model-specific label mappings are converted to a canonical
output order:

    entailment, neutral, contradiction

Probability distributions are validated before use.

Models are loaded on demand and cached within the process.

No new project dependencies were required.

## Configuration

The NLI scoring service supports the following environment
variables:

| Variable | Default |
| --- | --- |
| NLI_MODEL | cross-encoder/nli-deberta-v3-small |
| NLI_DEVICE | cpu |
| NLI_BATCH_SIZE | 8 |
| NLI_MAX_LENGTH | 512 |

The default model is a configurable service default,
not an automatically enabled verification stage.

The selected experimental configuration is specified
explicitly when reproducing the benchmark.

## Input Formatting

Two input formatting strategies were compared.

### Raw

The resume passage is used as the premise and the
requirement description is used as the hypothesis.

### Contextualized

The premise and hypothesis receive short contextual
prefixes identifying their roles.

The original passage and requirement content are preserved.

Both strategies are supported independently of the
selected NLI model.

## Evaluated Models

Three pretrained NLI models were evaluated:

- cross-encoder/nli-deberta-v3-small
- cross-encoder/nli-deberta-v3-base
- MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli

No model fine-tuning was performed.

## Benchmark

The experiments use the frozen requirement-level
benchmark version 1.0.0.

Manifest SHA-256:

    4b748eed9ecb99fa94e40e345908a16f53aab1719f16be47d8e025b87dc329ce

| Dataset statistic | Development | Test |
| --- | ---: | ---: |
| Evaluation cases | 90 | 88 |
| Annotated pairs | 375 | 418 |
| Hybrid-retrieved pairs | 297 | 318 |
| Primary supported cases | 40 | 24 |
| Primary unsupported cases | 50 | 64 |
| Strict supported cases | 17 | 7 |
| Strict unsupported cases | 73 | 81 |

Primary relevance treats grades 2 and 3 as supporting
evidence.

Strict relevance treats only grade 3 as supporting
evidence.

The benchmark labels are provisional relevance judgments.

Raw source documents, annotations and experimental JSON
results remain excluded from version control.

## Experimental Configuration

The first-stage hybrid retrieval configuration was fixed
across all experiments:

| Parameter | Value |
| --- | --- |
| Embedding model | BAAI/bge-m3 |
| Fusion constant | 60 |
| BM25 retrieval depth | 3 |
| Dense retrieval depth | 3 |
| Verification depth | 5 |
| Evaluation cutoffs | 1, 3, 5 |
| Device | CPU |
| Embedding batch size | 8 |
| NLI batch size | 8 |
| NLI token limit | 512 |

Three models and two input formatting strategies were
combined with 19 predefined thresholds.

A total of 114 configurations were evaluated on the
development split, including the threshold-zero baseline
for each model-format combination.

Each model-format combination performs retrieval and NLI
inference once. The calculated scores are reused across
the threshold sweep.

## Token-Length Audits

All 375 development annotation pairs were audited for
each model and formatting strategy.

| Development statistic | Raw | Contextualized |
| --- | ---: | ---: |
| Mean tokens | 63.47 | 75.47 |
| Maximum tokens | 111 | 123 |
| Pairs exceeding 512 tokens | 0 | 0 |

The selected test configuration was audited across all
418 test annotation pairs.

| Test statistic | Value |
| --- | ---: |
| Mean tokens | 74.15 |
| Maximum tokens | 168 |
| Pairs exceeding 512 tokens | 0 |

No truncation was detected in these audits.

## Evaluation Metrics

Verification metrics are calculated over the initial
hybrid-retrieved evidence pool:

- Precision: fraction of retained passages that support
  the requirement.
- Recall: fraction of supporting retrieved passages
  retained after verification.
- F1: harmonic mean of verification precision and recall.

Verification recall does not measure supporting evidence
that was missed by first-stage retrieval.

Retrieval metrics evaluate filtered rankings against
the full annotated evidence set:

- Precision@K
- Recall@K
- Mean reciprocal rank
- NDCG@K
- Unsupported return rate (URR)
- Missed support rate (MSR)

URR measures the proportion of unsupported evaluation
cases that still return evidence.

MSR measures the proportion of supported evaluation
cases for which no supporting passage is returned.

## Development Selection Criteria

Configuration selection prioritizes the lowest primary
URR@3 subject to two constraints:

- Recall@3 must not decrease by more than 0.10 from
  the paired hybrid baseline.
- MSR@3 must not increase by more than 0.10 from
  the paired hybrid baseline.

Ties are resolved using higher primary verification F1
and then higher NDCG@3.

These are experimental engineering criteria rather than
clinical, legal or hiring decision thresholds.

Model, formatting strategy and threshold selection are
performed on the development split only.

## Development Results

### Maximum Primary Verification F1

| Model | Raw | Contextualized |
| --- | ---: | ---: |
| DeBERTa-v3-small | 0.3579 | 0.4071 |
| DeBERTa-v3-base | 0.3529 | 0.4423 |
| MoritzLaurer DeBERTa | 0.4366 | 0.4848 |

The maximum verification F1 is a diagnostic result.
Maximizing F1 alone does not necessarily preserve
retrieval quality.

### Configurations Meeting Selection Criteria

Only two nonzero-threshold configurations reduced
URR while satisfying both constraints.

| Model | Format | Threshold | R@3 | URR@3 | MSR@3 |
| --- | --- | ---: | ---: | ---: | ---: |
| DeBERTa Small | Raw | 0.0001 | 0.9458 | 0.9800 | 0.0000 |
| DeBERTa Base | Contextualized | 0.0001 | 0.9708 | 0.9400 | 0.0000 |

The selected configuration is:

- Model: cross-encoder/nli-deberta-v3-base
- Formatting: contextualized
- Entailment threshold: 0.0001
- Verification depth: 5

### Selected Configuration

| Primary development metric | Hybrid RRF | Hybrid + NLI |
| --- | ---: | ---: |
| Precision@3 | 0.4833 | 0.4833 |
| Recall@3 | 0.9708 | 0.9708 |
| NDCG@3 | 0.8677 | 0.8677 |
| URR@3 | 1.0000 | 0.9400 |
| MSR@3 | 0.0000 | 0.0000 |
| Verification F1 | 0.3268 | 0.3547 |

The selected model rejected 28 unsupported passages
without rejecting any of the 58 supporting passages
in the initial retrieved evidence pool.

Three of the 50 unsupported primary evaluation cases
stopped returning evidence at K=3.

## Test Results

The development-selected model, formatting strategy
and threshold were frozen before the test experiment.

The test split was held out from NLI configuration
selection, although it had previously been used for
earlier retrieval experiments.

### Primary Relevance

| Test metric | Hybrid RRF | Hybrid + NLI |
| --- | ---: | ---: |
| Precision@1 | 0.7083 | 0.7083 |
| Precision@3 | 0.5000 | 0.5000 |
| Recall@3 | 0.8694 | 0.8694 |
| NDCG@3 | 0.7836 | 0.7836 |
| Recall@5 | 0.9250 | 0.9250 |
| URR@3 | 1.0000 | 1.0000 |
| MSR@3 | 0.0417 | 0.0417 |
| Verification precision | 0.1258 | 0.1333 |
| Verification recall | 1.0000 | 1.0000 |
| Verification F1 | 0.2235 | 0.2353 |

### Strict Relevance

| Test metric | Hybrid RRF | Hybrid + NLI |
| --- | ---: | ---: |
| Precision@3 | 0.3333 | 0.3333 |
| Recall@3 | 0.6429 | 0.6429 |
| NDCG@3 | 0.5421 | 0.5421 |
| URR@3 | 1.0000 | 1.0000 |
| MSR@3 | 0.2857 | 0.2857 |
| Verification F1 | 0.0491 | 0.0519 |

### Primary Verification Confusion Matrix

| Outcome | Count |
| --- | ---: |
| True positives | 40 |
| False positives | 260 |
| True negatives | 18 |
| False negatives | 0 |

The NLI stage rejected 17 grade-0 passages and one
grade-1 passage.

All 40 primary supporting passages in the retrieved
pool were retained.

However, all 64 unsupported primary evaluation cases
continued to return evidence.

The selected NLI configuration did not improve the
main test ranking metrics or unsupported return rate.

## Computational Cost

### Additional NLI Latency on Development

| Model | Raw (ms) | Contextualized (ms) |
| --- | ---: | ---: |
| DeBERTa-v3-small | 116.02 | 126.56 |
| DeBERTa-v3-base | 232.02 | 261.18 |
| MoritzLaurer DeBERTa | 227.70 | 256.25 |

### Selected Configuration Latency

| Component | Development (ms) | Test (ms) |
| --- | ---: | ---: |
| Hybrid retrieval | 157.88 | 156.65 |
| Additional NLI | 261.18 | 280.90 |
| Combined | 419.05 | 437.55 |

Values represent mean latency per requirement on CPU.

Model warm-up, index construction, threshold filtering
and benchmark metric aggregation are excluded from
the reported mean query latency.

The selected NLI configuration increased measured
test query latency by approximately 179.3%.

These measurements describe the local experimental
environment rather than production performance guarantees.

## Reproduce the Development Experiments

Place the frozen benchmark under:

    data/external/djinni-2024/

Cache the required Hugging Face models before running
in offline mode.

Run:

    for model in \
        "cross-encoder/nli-deberta-v3-small" \
        "cross-encoder/nli-deberta-v3-base" \
        "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    do
        for format in raw contextualized
        do
            HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
            uv run --no-sync python -m \
                resume_screening.benchmarks.run_nli_requirement_level \
                --split development \
                --nli-model "$model" \
                --format "$format" || break 2
        done
    done

Existing experimental output files are not overwritten.

## Reproduce the Test Experiment

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    uv run --no-sync python -m \
        resume_screening.benchmarks.run_nli_requirement_level \
        --split test \
        --nli-model cross-encoder/nli-deberta-v3-base \
        --format contextualized \
        --threshold 0.0001

The test CLI evaluates the threshold-zero hybrid baseline
and one explicitly selected nonzero threshold.

## Testing and Engineering Validation

Automated tests cover:

- NLI output shape and probability validation.
- Model-specific label mapping.
- Model caching and configuration.
- Evidence identity and retrieval-rank preservation.
- Entailment threshold boundaries.
- Empty retrieval and empty verification results.
- Premise and hypothesis formatting.
- Candidate-level index reuse.
- Verification confusion-matrix calculations.
- Baseline equivalence at threshold zero.
- Retrieval metric aggregation.
- Reuse of NLI scores during threshold sweeps.

Issue #41 added 106 automated tests.

Final validation:

- Ruff: passed.
- Pyright: zero errors.
- Pytest: 425 tests passed.
- Docker model inference: passed.
- Docker offline inference after recreation: passed.
- Persistent Hugging Face cache: passed.
- Existing HTTP API regression: passed.

The NLI implementation remains available at the
service layer. No new HTTP endpoint was introduced.

## Docker Model Persistence

The existing named Hugging Face model-cache volume
is reused:

    /model-cache/huggingface

Both BGE-M3 and the selected NLI model were loaded
successfully after API container recreation with
Hugging Face offline mode enabled.

No Dockerfile or Compose modifications were required.

## Limitations

- The benchmark is small and has imbalanced relevance
  grades, particularly under strict relevance.
- General-purpose NLI training differs from
  requirement-level resume evidence verification.
- Model probabilities are not calibrated for this task.
- Incomplete sentences, technical terminology and
  composite requirements can affect NLI predictions.
- Unrelated evidence can be incorrectly classified as
  contradiction.
- Individual-passage entailment does not establish
  whether a complete candidate profile satisfies a
  requirement.
- The selected threshold did not reduce test URR.
- Test verification improvements were small compared
  with the additional computational cost.
- Exact pretrained model revisions are not pinned.
- The results alone do not establish production
  suitability, fairness or hiring validity.

## Architectural Decision

Hybrid RRF remains the preferred evidence retrieval
method.

Cross-encoder reranking and NLI verification remain
optional, independently configurable experimental
components.

NLI verification is not enabled by default because
the selected configuration did not improve primary
test retrieval quality and substantially increased
query latency.

Passage rejection must never be interpreted as
automatic candidate rejection.

The next development stage is a requirement-level
RAG pipeline that prepares grounded context, preserves
evidence identifiers and explicitly represents
insufficient information.
