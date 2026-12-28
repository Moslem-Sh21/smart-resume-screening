# LLM-Based Requirement-Level Grounded Explanations

## 1. Objective

Generate evidence-grounded explanations for individual job
requirements while preserving the existing deterministic
matching scores and supporting human review.

The LLM does not calculate candidate scores, rank candidates,
or make hiring decisions.

## 2. Architecture

    CandidateProfile + JobProfile
                 |
                 +--> Deterministic matching
                 |         |
                 |         v
                 |    Matching scores
                 |
                 +--> Requirement decomposition
                           |
                           v
                      Hybrid RRF retrieval
                           |
                           v
                      Requirement-level RAG context
                           |
                           v
                      LLM evidence assessment
                           |
                           v
                      Citation validation
                           |
                           v
                      Deterministic aggregation
                           |
                           v
                      Grounded explanations
                           |
                           v
                      Human reviewer

The candidate retrieval index is constructed once per
candidate-job explanation request.

Prepared job requirements can be reused across multiple
candidates at the service layer.

## 3. Requirement Decomposition

Compound requirements are decomposed into individual
conditions before evidence assessment.

Alternative groups represent OR relationships between
groups and AND relationships within each group.

The decomposition preserves:

- Skill-specific qualifications.
- Professional experience requirements.
- Minimum experience duration.
- Alternative technologies.
- Explicit qualifiers.

Ambiguous requirements may require human review.

## 4. Evidence Assessment

The LLM identifies three evidence relationships:

- Supporting evidence.
- Contradicting evidence.
- Related but insufficient evidence.

Irrelevant evidence should not be cited.

A missing supporting passage does not establish that
the candidate lacks a qualification.

The deterministic aggregation layer produces:

- Supported.
- Partially supported.
- Contradicted.
- Conflicting evidence.
- Insufficient evidence.
- Needs review.

Provider errors are not converted into candidate assessments.

## 5. Citation Validation

Each citation must reference an evidence identifier within
the corresponding requirement-level context.

Quoted text must occur in the original evidence passage.

The application validates condition identifiers, citation
identifiers and quoted evidence before accepting a response.

These checks establish source traceability, but do not
guarantee semantic correctness or complete factual grounding.

## 6. Model Selection

An exploratory experiment with local Qwen3.5 9B achieved
five successful assessments across seven diagnostic cases.

The local model incorrectly classified evidence relationships
in two cases.

This experiment used a different diagnostic dataset and
is not directly comparable with the subsequent benchmark.

Two cloud models were evaluated:

- OpenAI: gpt-6.2-sol.
- Google Gemini: gemini-4-neon.

Both used medium reasoning settings.

All models were used for inference without task-specific
fine-tuning.

## 7. Synthetic Explanation Benchmark

Benchmark version: 1.0.0.

Fixture:

    tests/fixtures/llm_explanation_benchmark_v1.json

SHA-256:

    7f74901fedfa134e6cd20135c1b2fef6514123a8b423e6920be81b3886642668

The benchmark contains:

| Dataset statistic | Count |
| --- | ---: |
| Synthetic candidates | 5 |
| Requirements | 4 |
| Candidate-requirement cases | 20 |
| Atomic condition assessments | 30 |
| Supporting evidence relationships | 11 |
| Contradicting evidence relationships | 5 |
| Related insufficient evidence relationships | 5 |

The benchmark includes compound requirements, alternative
technologies, explicit contradictions, conflicting evidence,
uncertain skill duration and a synthetic prompt-injection case.

Ground-truth requirement statuses:

| Status | Cases |
| --- | ---: |
| Supported | 6 |
| Partially supported | 2 |
| Contradicted | 2 |
| Conflicting evidence | 1 |
| Insufficient evidence | 9 |

## 8. Experimental Methodology

Each provider was evaluated under two context configurations:

- Full candidate evidence.
- Requirement-level Hybrid RRF context.

Hybrid retrieval configuration:

- Embedding model: BAAI/bge-m3.
- Embedding device: CPU.
- RRF fusion constant: 60.
- BM25 depth: 3.
- Dense retrieval depth: 3.
- Final retrieval depth: 5.
- Maximum evidence characters: 1000.

Requirement decompositions were generated once per provider
and reused across candidates and context configurations.

Each provider completed 40 evidence assessments and four
requirement decomposition calls.

The two providers were evaluated on identical candidate
evidence inputs.

## 9. Evidence Retention

| Evidence relationship | Total | Retained by RAG |
| --- | ---: | ---: |
| Supporting | 11 | 11 |
| Contradicting | 5 | 5 |
| Related insufficient | 5 | 5 |

Mean evidence characters:

| Context | Characters |
| --- | ---: |
| Full context | 1446.60 |
| Hybrid RRF | 488.75 |

Hybrid RRF reduced the mean evidence size by 66.21 percent
without losing annotated evidence in this synthetic benchmark.

This does not establish equivalent retention on larger or
more difficult real-world resumes.

## 10. Assessment Quality

| Metric | OpenAI Full | OpenAI RAG | Gemini Full | Gemini RAG |
| --- | ---: | ---: | ---: | ---: |
| Valid assessments | 20/20 | 20/20 | 20/20 | 20/20 |
| Requirement accuracy | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Condition accuracy | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| False support rate | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Missed support rate | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Supporting evidence F1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Contradicting evidence F1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Related evidence precision | 0.2500 | 0.3333 | 0.6250 | 0.6250 |
| Related evidence recall | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Related evidence F1 | 0.4000 | 0.5000 | 0.7692 | 0.7692 |

Gemini produced fewer additional related-insufficient citations.

All configurations recovered the same five annotated
related evidence relationships.

Related evidence annotations are not necessarily exhaustive.
Some additional citations may provide legitimate context.

Therefore, additional related citations should not be
interpreted automatically as fabricated evidence.

## 11. Latency

| Measurement | OpenAI Full | OpenAI RAG | Gemini Full | Gemini RAG |
| --- | ---: | ---: | ---: | ---: |
| Mean inference seconds | 2.8450 | 2.7292 | 8.3969 | 6.9307 |
| Mean context construction ms | 0.178 | 173.987 | 0.148 | 162.960 |

Latency measurements exclude model warm-up, index construction
and shared requirement decomposition.

For OpenAI, the additional retrieval overhead offset the
small inference latency reduction.

For Gemini, the RAG configuration reduced combined context
construction and assessment latency.

## 12. Token Usage and Estimated Cost

| Measurement | OpenAI Full | OpenAI RAG | Gemini Full | Gemini RAG |
| --- | ---: | ---: | ---: | ---: |
| Input tokens | 22818 | 15649 | 31806 | 23529 |
| Billable output tokens | 4098 | 3914 | 18461 | 14318 |
| Reasoning tokens | 158 | 231 | 15633 | 11540 |
| Estimated assessment cost USD | 0.086616 | 0.070438 | 0.372333 | 0.285357 |

Reasoning tokens are included in the recorded billable
output token counts and are not charged a second time
in these estimates.

Assumed experimental prices per million tokens:

| Provider | Input USD | Output USD |
| --- | ---: | ---: |
| OpenAI | 2.00 | 10.00 |
| Gemini | 3.00 | 15.00 |

These are experimental cost assumptions rather than a
guarantee of current or future provider pricing.

| Total experiment cost | USD |
| --- | ---: |
| OpenAI preparation | 0.008408 |
| OpenAI complete benchmark | 0.165462 |
| Gemini preparation | 0.044001 |
| Gemini complete benchmark | 0.701691 |

The estimated cost of OpenAI with Hybrid RRF was
approximately 75.3 percent lower than Gemini with Hybrid RRF
for the assessment portion of this experiment.

## 13. Selected Configuration

OpenAI with Hybrid RRF is the preferred explanation
configuration because it demonstrated:

- Equivalent observed requirement assessment accuracy.
- Equivalent supporting and contradicting evidence accuracy.
- Lower inference latency.
- Lower estimated cost.
- Substantial reduction in evidence context size.

Gemini remains available as an experimental comparison
provider.

The selection is provisional pending broader independent
evaluation.

## 14. Application Integration

The explanation endpoint is available at:

    POST /rag/explain

It accepts a structured candidate profile and job profile.

The response includes:

- Unchanged deterministic matching results.
- Retrieved evidence contexts.
- Requirement decompositions.
- Validated citations.
- Requirement assessment summaries.
- Provider model identifiers.
- Token consumption and inference latency.

The existing matching endpoint remains independent:

    POST /matching/score

## 15. Security and Credential Isolation

LLM processing is disabled by default.

The explanation endpoint requires:

- LLM_PROVIDER=openai.
- A caller-supplied X-OpenAI-API-Key header.
- Explicit external_processing_authorized acknowledgement.

The HTTP provider does not fall back to server-side
environment credentials.

Docker Compose clears usable OpenAI and Gemini API key
environment values in the API container.

Default Docker host ports are bound to localhost.

Users must obtain and pay for their own provider credentials.

Never commit API keys, private resumes or private experiment
outputs to the public repository.

Do not submit credentials to an untrusted hosted deployment.

Direct candidate identity fields are not included in the
assessment prompt. However, evidence text and evidence
identifiers may still contain personal information.

External processing acknowledgement is not a substitute
for verified authorization, privacy compliance, authentication
or production access controls.

A publicly hosted deployment requires additional security,
privacy, access control and abuse-prevention measures.

## 16. Docker Integration Results

A synthetic DOCX resume was uploaded through the actual API,
parsed with Docling, converted into evidence, matched against
job requirements and assessed through OpenAI with Hybrid RRF.

| Requirement | Assessment |
| --- | --- |
| Experience developing Python APIs using FastAPI | Supported |
| Experience with Kubernetes | Insufficient evidence |

The deterministic overall score remained 0.5.

All returned citations passed source validation.

The successful smoke experiment recorded:

- Four model calls.
- 2351 input tokens.
- 540 billable output tokens.
- Zero reported reasoning tokens.

Credential isolation and disabled-by-default behavior were
verified against the running Docker application.

An earlier diagnostic requirement asked for strong Python
and FastAPI skills.

The model found evidence of practical development experience
but insufficient evidence to establish strong proficiency.

This conservative behavior was preserved. The final smoke
test uses an objectively verifiable experience requirement.

## 17. Reproducibility

Benchmark configuration and preparation without paid
LLM execution:

    uv run python -m resume_screening.benchmarks.run_llm_explanation_benchmark --provider openai

Paid experiments require explicit execution:

    uv run python -m resume_screening.benchmarks.run_llm_explanation_benchmark --provider openai --execute

    uv run python -m resume_screening.benchmarks.run_llm_explanation_benchmark --provider gemini --execute

Set personal provider credentials in the private local
environment before execution.

Generated benchmark reports are excluded from Git.

## 18. Limitations

- Twenty synthetic cases are insufficient to establish
  production-level reliability.
- Ground-truth annotations require independent review.
- All annotated evidence was retained in this experiment,
  limiting evaluation of retrieval failures.
- Exact quotation validation does not establish entailment.
- Subjective skill proficiency may require human review.
- Employment duration does not prove skill-specific duration.
- The prompt-injection diagnostic does not establish
  general prompt-injection resistance.
- Model outputs and provider pricing may change over time.
- Fairness, robustness and broader grounding evaluations
  remain future work.
- The application is not intended for automatic hiring
  or candidate rejection.
