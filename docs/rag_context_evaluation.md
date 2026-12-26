# Requirement-Level RAG Context Construction

## 1. Objective

Construct structured, traceable and size-controlled resume
evidence contexts for individual job requirements.

This stage prepares evidence for future large language
model (LLM) explanations without generating explanations
or making candidate qualification decisions.

## 2. Motivation

Retrieval identifies potentially relevant evidence passages.
However, directly passing all retrieved evidence to an LLM
can introduce redundant information, unnecessary context
and unsupported claims.

The context construction layer provides:

- Requirement-specific evidence selection.
- Duplicate evidence removal.
- Configurable evidence character budgets.
- Preservation of original evidence text.
- Evidence identifiers and source-page information.
- Structured JSON formatting.
- Citation resolution.
- Explicit handling of empty evidence contexts.

## 3. Architecture

```text
CandidateProfile + JobProfile
              |
              v
Individual job requirement
              |
              v
Hybrid evidence retrieval
     BM25 + BGE-M3 + RRF
              |
              v
Evidence deduplication
              |
              v
Character-budget selection
              |
              v
RequirementRAGContext
              |
              v
Structured JSON formatting
              |
              v
LLM explanation (future)
              |
              v
Citation resolution
              |
              v
Human reviewer
```

Hybrid RRF remains the default retrieval method.

Cross-encoder reranking and NLI verification remain
optional components because previous experiments did not
demonstrate sufficient test-set improvements.

## 4. Implementation

| Component | Responsibility |
| --- | --- |
| rag_context.py | Validated requirement-level and job-level context schemas |
| rag_evidence_selection.py | Deduplication and character-budget selection |
| rag_context_builder.py | Retrieval and context construction |
| rag_context_formatting.py | JSON formatting and citation resolution |
| rag_context_benchmark.py | Context quality and size evaluation |
| run_rag_context_benchmark.py | Reproducible benchmark execution |

The implementation reuses Pydantic domain schemas and
existing retrieval services.

The candidate-specific retrieval index is constructed once
and reused across the requirements of a job.

Custom retrieval strategies can be supplied through
a retriever factory.

## 5. Evidence Selection

Evidence is processed in its original retrieval order.

Repeated evidence identifiers and identical text passages
are deduplicated. Text comparison ignores surrounding
whitespace but preserves internal whitespace and case.

The first occurrence is retained.

Conflicting source content for the same evidence identifier
is rejected.

The selector adds complete evidence passages while respecting
the configured character budget.

If a passage exceeds the remaining budget, it is skipped
and the subsequent passages are considered.

Evidence text is never truncated or rewritten.

Original retrieval ranks, scores, evidence identifiers,
sections and source-page information are preserved internally.

The default builder configuration is:

- Retrieval depth: 5.
- Maximum evidence characters per requirement: 1000.
- Retrieval method: hybrid_rrf.
- RRF fusion constant: 60.
- BM25 retrieval depth: 3.
- Dense retrieval depth: 3.

The 1000-character default is provisional and has not
been validated on the test split.

## 6. Context Schema

Each requirement-level context includes:

- Candidate and job identifiers.
- Structured job requirement.
- Retrieval method and query text.
- Selected evidence passages.
- Retrieved passage count.
- Duplicate passage count.
- Budget-omitted passage count.
- Maximum and used evidence characters.
- Context availability status.

Supported availability statuses are:

- evidence_available
- no_retrieved_evidence
- no_evidence_within_budget

Context availability does not establish that the candidate
satisfies the requirement.

The job-level context contains an ordered collection of
requirement-level contexts for the same candidate and job.

Evidence may be reused across different requirements.

## 7. JSON Formatting and Citations

The model-facing JSON representation includes:

- Structured job requirement.
- Evidence availability status.
- Evidence identifiers.
- Original evidence text.
- Document sections.
- Source-page information when available.

Candidate and job identifiers, retrieval scores, internal
ranking positions and budget statistics are excluded from
the formatted representation.

Citation resolution accepts only evidence identifiers
present in the corresponding requirement context.

Unknown, blank and duplicate citation identifiers are rejected.

Citation resolution confirms that a referenced source exists.
It does not establish that a generated claim is supported
by that source.

The JSON representation also does not provide complete
protection against prompt injection.

## 8. Evaluation Benchmark

The experiment uses the frozen Djinni requirement-level
benchmark, version 1.0.0.

| Dataset statistic | Development | Test |
| --- | ---: | ---: |
| Candidates | 6 | 4 |
| Jobs | 3 | 2 |
| Requirements | 15 | 22 |
| Unique evidence passages | 25 | 19 |
| Evaluation cases | 90 | 88 |
| Relevance judgments | 375 | 418 |

Primary relevance includes grades 2 and 3.
Strict relevance includes grade 3 only.

Benchmark manifest SHA-256:

4b748eed9ecb99fa94e40e345908a16f53aab1719f16be47d8e025b87dc329ce

The experiment holds the retrieval method constant and
evaluates the effect of context construction.

The unlimited baseline includes all retrieved passages
up to the configured retrieval depth without context
deduplication or a character-budget restriction.

It does not represent unlimited retrieval from the
entire candidate document.

## 9. Experiment Configuration

- Embedding model: BAAI/bge-m3.
- Embedding dimensions: 1024.
- Device: CPU.
- Embedding batch size: 8.
- RRF fusion constant: 60.
- BM25 depth: 3.
- Dense retrieval depth: 3.
- Maximum retrieved passages: 5.
- Evaluation cutoffs: 1, 3 and 5.

Retrieval results are collected once for each split and
reused across the evaluated character budgets.

Development budgets:

128, 256, 384, 512, 768, 1000, 1500, 2000 and 3000 characters.

## 10. Evaluation Metrics

Supporting evidence retention measures the proportion
of initially retrieved supporting passages retained
after context selection.

Context coverage measures the proportion of evaluation
cases with at least one selected passage.

Context reduction measures the reduction in total original
evidence characters relative to the unlimited baseline.

Budget utilization measures the proportion of the
configured evidence character budget used.

Precision@K measures relevant passages among the top K.

Recall@K measures the proportion of annotated relevant
passages recovered within the top K.

NDCG@K measures ranking quality using graded relevance
and gives greater importance to higher-ranked evidence.

Unsupported return rate (URR) measures how often evidence
is returned for cases without annotated supporting evidence.

Missed support rate (MSR) measures how often no supporting
evidence is returned for cases with annotated support.

The evidence character budget excludes JSON formatting,
requirement text and future LLM prompt instructions.

It is not an LLM token budget.

## 11. Development Evidence Character Analysis

The development split contains 25 unique evidence passages.

| Statistic | Characters |
| --- | ---: |
| Minimum | 105 |
| Maximum | 428 |
| Mean | 257.36 |
| Median | 261 |
| Maximum possible total for five passages | 1457 |

No duplicate texts were detected within development
candidate evidence collections.

A 512-character budget can accommodate every individual
development passage, but may not accommodate multiple
passages together.

## 12. Development Results

### Primary relevance

| Budget | Retention | P@3 | R@3 | NDCG@3 | MSR@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unlimited | 1.0000 | 0.4833 | 0.9708 | 0.8677 | 0.0000 |
| 128 | 0.0172 | 0.0083 | 0.0125 | 0.0069 | 0.9750 |
| 256 | 0.2931 | 0.1417 | 0.2792 | 0.3105 | 0.5750 |
| 384 | 0.5517 | 0.2667 | 0.6042 | 0.6412 | 0.2000 |
| 512 | 0.6724 | 0.3250 | 0.6708 | 0.7009 | 0.1500 |
| 768 | 0.9655 | 0.4667 | 0.9458 | 0.8497 | 0.0000 |
| 1000 | 1.0000 | 0.4833 | 0.9708 | 0.8677 | 0.0000 |
| 1500 | 1.0000 | 0.4833 | 0.9708 | 0.8677 | 0.0000 |
| 2000 | 1.0000 | 0.4833 | 0.9708 | 0.8677 | 0.0000 |
| 3000 | 1.0000 | 0.4833 | 0.9708 | 0.8677 | 0.0000 |

### Context size

| Budget | Selected passages | Empty contexts | Mean evidence chars | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Unlimited | 297 | 0 | 880.63 | 0.00% |
| 128 | 17 | 73 | 20.67 | 97.65% |
| 256 | 78 | 26 | 143.41 | 83.72% |
| 384 | 110 | 0 | 272.83 | 69.02% |
| 512 | 154 | 0 | 396.09 | 55.02% |
| 768 | 236 | 0 | 666.61 | 24.30% |
| 1000 | 261 | 0 | 745.19 | 15.38% |
| 1500 | 297 | 0 | 880.63 | 0.00% |
| 2000 | 297 | 0 | 880.63 | 0.00% |
| 3000 | 297 | 0 | 880.63 | 0.00% |

The 1000-character development configuration retained
all initially retrieved primary and strict supporting
evidence while reducing the evidence character count
by 15.38%.

## 13. Development Budget Selection

The smallest budget was selected using predefined constraints:

- Minimum primary support retention: 95%.
- Maximum absolute Recall@3 decrease: 0.05.
- Maximum absolute MSR@3 increase: 0.05.

Eligible budgets:

768, 1000, 1500, 2000 and 3000 characters.

The selected development budget was 768 characters.

This configuration retained 56 of 58 primary supporting
passages and 19 of 20 strict supporting passages.

No development contexts were empty.

## 14. Test Results

Only the unlimited baseline and the development-selected
768-character budget were evaluated on the test split.

### Primary relevance

| Metric | Unlimited | Budget 768 |
| --- | ---: | ---: |
| Support retention | 1.0000 | 0.7750 |
| Precision@3 | 0.5000 | 0.4167 |
| Recall@3 | 0.8694 | 0.7444 |
| NDCG@3 | 0.7836 | 0.7245 |
| URR@3 | 1.0000 | 1.0000 |
| MSR@3 | 0.0417 | 0.0833 |

### Strict relevance

| Metric | Unlimited | Budget 768 |
| --- | ---: | ---: |
| Support retention | 1.0000 | 0.8750 |
| Precision@3 | 0.3333 | 0.3333 |
| Recall@3 | 0.6429 | 0.6429 |
| NDCG@3 | 0.5421 | 0.5536 |
| URR@3 | 1.0000 | 1.0000 |
| MSR@3 | 0.2857 | 0.2857 |

### Context size and coverage

| Metric | Unlimited | Budget 768 |
| --- | ---: | ---: |
| Selected passages | 318 | 232 |
| Primary supporting passages | 40 | 31 |
| Strict supporting passages | 8 | 7 |
| Primary unsupported passages | 278 | 201 |
| Empty contexts | 0 | 0 |
| Context coverage | 100% | 100% |
| Mean evidence characters | 964.28 | 653.60 |
| Mean formatted JSON characters | 1776.72 | 1338.01 |
| Evidence size reduction | 0.00% | 32.22% |

The 768-character budget removed 86 passages, including
77 primary unsupported passages and nine primary
supporting passages.

Although context coverage remained 100%, useful
supporting evidence was lost.

### Test acceptance criteria

| Criterion | Target | Observed | Outcome |
| --- | ---: | ---: | --- |
| Primary support retention | >= 0.95 | 0.7750 | Failed |
| Recall@3 decrease | <= 0.05 | 0.1250 | Failed |
| MSR@3 increase | <= 0.05 | 0.0417 | Passed |

The selected development budget did not generalize
sufficiently to the test split.

## 15. Latency

| Split | Retrieval latency (ms) | Construction latency at 768 (ms) |
| --- | ---: | ---: |
| Development | 165.9511 | 0.0434 |
| Test | 182.8364 | 0.0867 |

Context construction adds negligible computational cost
relative to retrieval on this benchmark.

These measurements use cached retrieval outputs for
budget evaluation and exclude model warm-up.

They do not measure complete HTTP request latency
or future LLM generation latency.

## 16. Engineering Decision

Hybrid RRF remains the preferred retrieval strategy.

Character-budget-based context construction is retained
as a configurable feature.

The 768-character configuration is not adopted as
the default because it failed two predefined test
acceptance criteria.

The existing 1000-character builder default remains
provisional. Its development performance was favorable,
but its test performance has not been measured.

No alternative budget was selected using test results.

Future work should evaluate token-aware and
relevance-aware evidence selection on additional data.

## 17. Engineering Validation

| Test module | Tests |
| --- | ---: |
| test_rag_context_schema.py | 32 |
| test_rag_evidence_selection.py | 30 |
| test_rag_context_builder.py | 46 |
| test_rag_context_formatting.py | 17 |
| test_rag_context_benchmark.py | 32 |
| Total new tests | 157 |

Final repository validation:

- Ruff: passed.
- Pyright: zero errors and warnings.
- Pytest: 582 passed.
- Two existing dependency deprecation warnings.
- Git diff whitespace validation: passed.
- Benchmark output exclusion from Git: passed.

Docker integration successfully verified:

- Offline BGE-M3 inference from the persistent cache.
- Hybrid retrieval using real model inference.
- Requirement-level context construction.
- Original evidence preservation.
- Character-budget compliance.
- JSON formatting.
- Citation resolution.
- Empty candidate handling.

The existing deterministic matching HTTP endpoint
also passed regression testing.

No new HTTP endpoint or LLM integration was
introduced in this issue.

## 18. Reproduction

Place the frozen benchmark artifacts under:

    data/external/djinni-2024/

Run the development experiment:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
uv run --no-sync python -m \
    resume_screening.benchmarks.run_rag_context_benchmark \
    --split development
```

Run the frozen development-selected configuration:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
uv run --no-sync python -m \
    resume_screening.benchmarks.run_rag_context_benchmark \
    --split test \
    --budget 768
```

These commands assume that the BGE-M3 model is already
available in the local Hugging Face cache.

Benchmark results are stored locally under the external
dataset directory and excluded from version control.

## 19. Limitations and Future Work

- The benchmark is small and its relevance labels are provisional.
- Previously evaluated test cases are not a fresh external benchmark.
- Character counts do not directly represent LLM token counts.
- Whole-passage selection can omit important evidence.
- Duplicate-text removal does not detect semantic redundancy.
- Unsupported evidence can remain in the context.
- Context availability does not indicate requirement satisfaction.
- Citation resolution does not establish claim faithfulness.
- Prompt-injection resistance requires separate evaluation.
- LLM explanation quality has not yet been evaluated.

The next development stage will introduce structured,
evidence-grounded LLM explanations with citation validation
and explicit uncertainty handling.

The system remains intended for human review rather than
automated candidate rejection or hiring decisions.
