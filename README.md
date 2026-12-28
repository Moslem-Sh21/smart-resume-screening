# Smart Resume Screening

A human-in-the-loop platform for matching technical resumes to job descriptions, ranking candidates, retrieving requirement-level evidence, and producing evidence-grounded fit explanations with Retrieval-Augmented Generation (RAG) and Large Language Models (LLMs).

## Project Status

This project is currently under development.

Current focus: broader RAG retrieval quality and LLM grounding evaluation following integration of evidence-grounded fit explanations.

## Overview

Smart Resume Screening will allow reviewers to:

- Upload PDF and DOCX resumes
- Enter or upload a technical job description
- Extract structured candidate and job requirements
- Separate identity information from ranking features
- Match resumes to required and preferred job qualifications
- Rank candidates using structured, lexical, and semantic signals
- Retrieve requirement-specific resume evidence with hybrid search
- Use Retrieval-Augmented Generation (RAG) to build grounded context for each requirement
- Use an LLM to generate evidence-grounded strengths, gaps, and uncertainty explanations
- Review citations supporting every generated explanation
- Compare candidate strengths, gaps, and uncertainties
- Override system results and provide reviewer feedback

The platform is intended to support human reviewers. It will not automatically reject candidates or make final hiring decisions.

## Initial Role Scope

The first version will focus on:

- Machine Learning Engineer
- Data Scientist
- Data Engineer
- Software Engineer
- Cloud and DevOps Engineer
- Cybersecurity Analyst

## End-to-End Architecture

```text
Resume / Job Description
        ↓
Document and text ingestion
        ↓
Structured extraction
        ↓
CandidateProfile + JobProfile
        ↓
Skill / occupation normalization
        ↓
Structured matching + BM25 lexical retrieval
        ↓
BGE-M3 semantic retrieval
        ↓
Hybrid retrieval
        ↓
Optional cross-encoder reranking (MiniLM)
        ↓
Optional NLI evidence verification
        ↓
Requirement-level RAG context
        ↓
LLM / MLLM
        ↓
Evidence-grounded fit explanation
        ↓
Human reviewer
```

The retrieval and RAG layers are designed to connect each job requirement to the most relevant candidate evidence before the LLM generates an explanation.

## Planned Architecture

The project will include:

### Ingestion and structured data

- Docling for local PDF and DOCX parsing
- AWS Textract as a cloud parsing option
- Deterministic structured extraction as a testable baseline
- LLM-assisted extraction for ambiguous or difficult cases where it provides measurable value
- O*NET-based occupation and skill normalization
- Pydantic domain schemas for candidates, jobs, requirements, and evidence

### Retrieval, ranking, RAG, and LLMs

- Structured requirement-to-candidate matching
- BM25 lexical retrieval
- BGE-M3 semantic embeddings
- Hybrid lexical + semantic retrieval
- Optional cross-encoder reranking (MiniLM)
- Optional NLI-based evidence verification
- Requirement-level Retrieval-Augmented Generation (RAG)
- LLM-based evidence-grounded candidate-fit explanations
- Multimodal language-model support where visual document evidence is useful
- Prompt and context controls to reduce unsupported claims and data leakage

### Backend and persistence

- FastAPI backend
- PostgreSQL for application data
- OpenSearch for lexical and vector retrieval
- SQLAlchemy and Alembic for persistence and database migrations

### MLOps and infrastructure

- Docker and Docker Compose
- GitHub Actions CI/CD
- AWS ECS Fargate deployment
- MLflow experiment tracking and tracing
- CloudWatch monitoring
- Terraform infrastructure as code

## Repository Structure

- `.github/workflows/`
- `apps/`
- `infra/`
- `monitoring/`
- `notebooks/`
- `src/resume_screening/`
- `tests/`
- `.env.example`
- `.gitignore`
- `pyproject.toml`
- `README.md`

## Development Roadmap

- [x] Initialize Git repository
- [x] Create initial repository structure
- [x] Add environment configuration template
- [x] Configure Python project
- [x] Rescope the repository for resume screening
- [x] Create API and domain schemas
- [x] Add Docker development environment
- [x] Add PostgreSQL persistence and database migrations
- [x] Build PDF and DOCX ingestion with Docling
- [x] Implement structured resume extraction
- [x] Implement structured job-description extraction
- [x] Build controlled ranking benchmarks and classical baselines
- [x] Add BM25 lexical retrieval
- [x] Add BGE-M3 semantic retrieval
- [x] Add hybrid retrieval using RRF
- [x] Add cross-encoder reranking and evaluation
- [x] Add NLI-based evidence verification and rejection
- [x] Build requirement-level RAG context construction
- [x] Integrate LLMs for evidence-grounded fit explanations
- [ ] Evaluate RAG retrieval quality and LLM grounding
- [ ] Add fairness and robustness evaluations
- [ ] Deploy to AWS
- [ ] Add monitoring and automated evaluation
- [ ] Codify infrastructure using Terraform

## Evaluation

The system will be evaluated at each layer rather than only on the final generated answer.

### Extraction

- Precision
- Recall
- F1 score
- Evidence-span recall
- Employment-date accuracy
- Requirement extraction accuracy

### Ranking

- nDCG@5 and nDCG@10
- Recall@5 and Recall@10
- Mean reciprocal rank
- Mean average precision
- Pairwise ranking accuracy

### Retrieval and RAG

- Precision@k
- Recall@k
- Mean reciprocal rank
- Requirement-to-evidence retrieval accuracy
- Evidence-span recall
- Reranker improvement over first-stage retrieval

### LLM explanation quality

- Citation precision
- Citation recall
- Requirement coverage
- Unsupported-claim rate
- Correct missing-information rate
- Faithfulness to retrieved evidence
- Explanation consistency under equivalent evidence

### Fairness and robustness

- Counterfactual rank difference
- Top-k flip rate
- Resume-format sensitivity
- Keyword-stuffing resistance
- Prompt-injection resistance
- Identity-removal consistency

## Responsible-Use Principles

- Human reviewers make all final decisions
- Identity information is excluded from ranking
- Missing information is not treated as evidence of missing ability
- Candidate scores remain decomposable and reviewable
- RAG retrieval should expose the evidence used for each requirement
- LLM-generated claims must be grounded in retrieved candidate evidence
- Unsupported claims should be measurable and treated as evaluation failures
- The LLM must not infer personality, culture fit, or protected characteristics
- Generated explanations must distinguish evidence, gaps, and uncertainty
- Real resumes will not be published without explicit consent

## Local Development

Install dependencies:

```bash
uv sync --all-extras
```

Start the local PostgreSQL service:

```bash
docker compose up -d db
```

Apply database migrations:

```bash
uv run alembic upgrade head
```

Start the FastAPI application:

```bash
uv run uvicorn apps.api.main:app --reload
```

Run the quality checks:

```bash
uv run pytest
uv run ruff check .
uv run pyright
```

Docling PDF models should be downloaded during environment setup and reused from the local model cache rather than downloaded during normal API requests.

## Benchmark

The project will introduce a controlled technical-role matching benchmark built from synthetic candidate profiles, synthetic and manually reviewed job requirements, and manually reviewed relevance labels.

The benchmark will support separate evaluation of:

- Structured extraction
- Candidate-job requirement matching
- Lexical and semantic retrieval
- Reranking
- RAG evidence selection
- LLM explanation grounding

Publicly scraped resumes will not be included in the repository.

## Author

Matthew Shokrolahi

## License

This project's original source code is licensed under the [MIT License](LICENSE).

Third-party models, datasets, libraries and external services remain subject to their respective licenses and terms.

The license does not provide access to the author's API credentials or paid service accounts. Users are responsible for their own provider credentials and usage charges.

## BM25 Retrieval and Evaluation

### Requirement-Level Evidence Retrieval

The BM25 retrieval component identifies relevant candidate
evidence for individual job requirements.

- Retrieval engine: BM25S (Lucene scoring).
- Corpus: candidate evidence passages.
- Query: job requirement description.
- Output: ranked evidence passages with relevance scores.
- Evaluation metrics: Recall@K, Precision@K, and MRR.

### External Academic Benchmark

The project uses the Vanetik and Kogan (2023)
vacancy-resume matching dataset as an external benchmark.

Reference:
https://www.mdpi.com/2078-2489/14/8/468

The benchmark evaluates resume-to-vacancy ranking rather
than requirement-level evidence retrieval.

#### Evaluation Methodology

- Five vacancies form the BM25 corpus.
- Each CV is parsed into Markdown using Docling.
- Each parsed CV is submitted as a single BM25 query.
- Predicted vacancy rankings are compared against
  human rankings using Spearman correlation.
- Invalid human annotations are excluded without
  modifying the original ground truth.
- Equal BM25 scores are resolved by vacancy number.

The primary evaluation uses 28 CVs with valid rankings
from both annotators, resulting in 56 comparisons.

The supplementary evaluation uses all 58 valid
annotations across 30 CVs.

CVs 9 and 28 are excluded from the primary evaluation
because their first-annotator rankings are malformed.

#### Benchmark Results

| Method | Primary | Supplementary |
| --- | ---: | ---: |
| Random ranking (expected) | 0.0000 | 0.0000 |
| Fixed vacancy ranking | 0.4482 | 0.4466 |
| Most frequent BM25 ranking | 0.2696 | 0.2672 |
| BM25 | 0.2143 | 0.2138 |
| Human-to-human agreement | 0.1714 | N/A |

All reported scores represent mean Spearman correlation.

#### Findings and Limitations

- BM25 demonstrates weak positive ranking correlation.
- A fixed vacancy ranking outperforms BM25.
- Human rankings exhibit systematic vacancy preferences.
- Human-to-human agreement is relatively low.
- The most frequent BM25 ranking is a retrospective
  diagnostic rather than an independent baseline.
- The small benchmark limits generalization.
- Human agreement should not be interpreted as a
  theoretical performance ceiling.

These results are retained as a reference for future
semantic retrieval, hybrid retrieval, and reranking
experiments.

#### Reproduce the Benchmark

Place the original dataset under:

    data/external/vanetik-kogan-2023/

Run:

    uv run python -m resume_screening.benchmarks.run_bm25

The raw external dataset is excluded from version control.

### Future Evaluation

A separate requirement-level benchmark will use real
resumes and job descriptions with manually annotated
evidence relevance labels.

This benchmark will evaluate the production retrieval
architecture using Recall@K, Precision@K, and MRR.

## BGE-M3 Semantic Retrieval

The project supports dense semantic evidence retrieval
using the BAAI/bge-m3 embedding model.

### Architecture

- Shared embedding model loaded on demand and cached.
- Configurable model name, device, and batch size.
- L2-normalized 1024-dimensional embeddings with BGE-M3.
- Cosine similarity for requirement-level evidence ranking.
- Deterministic tie-breaking by evidence ID.
- Existing retrieval schemas reused.

Production retrieval scores are transformed using
(cosine_similarity + 1) / 2 to maintain compatibility
with non-negative retrieval scores.

These scores are not relevance probabilities.

### Configuration

- EMBEDDING_MODEL=BAAI/bge-m3
- EMBEDDING_DEVICE=cpu
- EMBEDDING_BATCH_SIZE=8

### External Benchmark Results

| Method | Primary Spearman | Supplementary Spearman |
| --- | ---: | ---: |
| Fixed vacancy ranking | 0.4482 | 0.4466 |
| BM25 | 0.2143 | 0.2138 |
| BGE-M3 | -0.2768 | -0.2690 |
| Human agreement | 0.1714 | N/A |

Both retrieval methods use the same benchmark runner,
dataset, annotation validation, and evaluation protocol.

The primary evaluation contains 28 CVs and 56 valid
human comparisons.

The supplementary evaluation contains 30 CVs and
58 valid human comparisons.

BGE-M3 underperformed BM25 and the fixed-ranking baseline.

Token-length analysis confirmed that none of the five
vacancies or 30 CVs exceeded the model's effective
8192-token sequence limit.

No model parameters were tuned against the benchmark.

### Reproduce the Experiments

    uv run python -m resume_screening.benchmarks.run_bm25
    uv run python -m resume_screening.benchmarks.run_dense

### Docker Model Persistence

The API container uses a persistent Hugging Face cache:

    /model-cache/huggingface

The named Docker volume preserves downloaded model
weights across container recreation.

Real embedding inference was successfully verified
inside Docker with HF_HUB_OFFLINE=1 after container
recreation.

Existing HTTP health, version, and matching endpoints
were also verified.

Semantic retrieval is currently available at the
service layer and is not yet exposed through an API endpoint.

### Limitations and Future Evaluation

- Whole-document ranking differs from requirement-level
  evidence retrieval.
- External benchmark size and annotator agreement limit
  generalization.
- Model revision pinning remains future work.
- A manually annotated requirement-level benchmark is
  required to evaluate retrieval quality directly.
- Hybrid retrieval and cross-encoder reranking will be
  evaluated against that benchmark.

## Hybrid Evidence Retrieval (RRF)

The hybrid retriever combines BM25 and BGE-M3 rankings
using Reciprocal Rank Fusion.

The selected benchmark configuration achieved:

| Test metric | BGE-M3 | Hybrid RRF |
| --- | ---: | ---: |
| Precision@1 | 0.5833 | 0.7083 |
| Recall@3 | 0.7931 | 0.8694 |
| NDCG@3 | 0.6982 | 0.7836 |

Hybrid retrieval is available at the service layer.

See the [hybrid retrieval evaluation](docs/hybrid_retrieval_evaluation.md)
for configuration, reproducibility, detailed results and limitations.


## Cross-Encoder Evidence Reranking

An optional cross-encoder reranking stage jointly scores
job requirements and retrieved evidence passages.

MiniLM-L6-v2 and Ettin-150M were evaluated on the frozen
requirement-level benchmark.

The selected MiniLM configuration produced:

| Test metric | Hybrid RRF | Hybrid + MiniLM |
| --- | ---: | ---: |
| Precision@1 | 0.7083 | 0.5833 |
| Recall@3 | 0.8694 | 0.8486 |
| NDCG@3 | 0.7836 | 0.7411 |
| Recall@5 | 0.9250 | 0.9250 |
| Query latency (ms) | 159.14 | 200.69 |

Hybrid RRF remains the preferred retrieval method.

Cross-encoder reranking remains optional because it did
not improve primary test ranking quality and increased
computational latency.

Unsupported evidence retrieval motivated the subsequent
NLI-based evidence verification experiments.

See the [cross-encoder evaluation](docs/cross_encoder_reranking.md)
for implementation details, experimental results,
reproducibility and limitations.

## NLI-Based Evidence Verification

An optional Natural Language Inference (NLI) stage
evaluates whether retrieved resume evidence supports
an individual job requirement.

Three pretrained NLI models and two input formatting
strategies were evaluated at 19 entailment thresholds.

The development-selected configuration uses
DeBERTa-v3-base with contextualized input formatting
and an entailment threshold of 0.0001.

| Primary test metric | Hybrid RRF | Hybrid + NLI |
| --- | ---: | ---: |
| Precision@3 | 0.5000 | 0.5000 |
| Recall@3 | 0.8694 | 0.8694 |
| NDCG@3 | 0.7836 | 0.7836 |
| Unsupported return rate@3 | 1.0000 | 1.0000 |
| Missed support rate@3 | 0.0417 | 0.0417 |
| Verification F1 | 0.2235 | 0.2353 |
| Mean query latency (ms) | 156.65 | 437.55 |

The NLI stage removed 18 unsupported evidence passages
without removing primary supporting passages from
the initial retrieved test evidence pool.

Hybrid RRF remains the preferred retrieval method.
NLI verification remains optional because it did not
improve the main test retrieval metrics and substantially
increased query latency.

Evidence rejection must not be interpreted as candidate
rejection.

See the [NLI evidence verification evaluation](docs/nli_evidence_verification.md)
for architecture, experimental methodology, detailed
results, reproducibility and limitations.

## Requirement-Level RAG Context Construction

The RAG context construction layer prepares structured,
traceable evidence for individual job requirements.

The implementation supports:

- Hybrid RRF evidence retrieval.
- Duplicate evidence removal.
- Configurable character budgets.
- Whole-passage evidence selection.
- Original evidence and source metadata preservation.
- Requirement-level and job-level context construction.
- Structured JSON formatting.
- Evidence citation resolution.
- Explicit empty-context handling.

The development-selected character budget was 768.

| Primary test metric | Unlimited | Budget 768 |
| --- | ---: | ---: |
| Supporting evidence retention | 1.0000 | 0.7750 |
| Precision@3 | 0.5000 | 0.4167 |
| Recall@3 | 0.8694 | 0.7444 |
| NDCG@3 | 0.7836 | 0.7245 |
| Missed support rate@3 | 0.0417 | 0.0833 |
| Mean evidence characters | 964.28 | 653.60 |
| Context size reduction | 0.00% | 32.22% |

The selected budget reduced evidence size but failed
the predefined test support-retention and recall criteria.

The existing 1000-character builder default remains
provisional and has not been validated on the test split.

Hybrid RRF remains the preferred retrieval method.

Context construction is available at the service layer and through the `/rag/context` API.
Grounded LLM explanations are available through `/rag/explain`.

See the [RAG context evaluation](docs/rag_context_evaluation.md)
for implementation details, evaluation methodology,
reproducibility, results and limitations.

## Matching Score Interpretation

Matching scores are calculated from assessable requirements.

The overall score uses required requirements when they exist.
For jobs containing only preferred requirements, preferred
requirements form the scoring basis.

The matching response includes:

- `overall_score_status`: complete, provisional or unavailable.
- `required_assessment_coverage`: proportion of required
  requirements with an assessable score.
- `unassessed_required_requirement_ids`: required requirements
  that remain unassessed and require further review.

A provisional score represents assessed requirements only.
When no required requirement is assessable, the overall score
remains unavailable and any preferred score is reported separately.

Unknown skill-specific experience duration is not treated as
zero experience or confirmed experience. Employment duration
and relevant employment estimates do not establish exact
skill-specific duration.

Provisional scores must not be treated as equivalent to complete
scores without considering assessment coverage.

Employment skill extraction uses phrase-based rules to reduce
incorrect exclusion of affirmative technical skill mentions.
These rules do not establish general semantic evidence validity.

All matching results are intended to support human review.

## LLM-Based Evidence-Grounded Explanations

The explanation layer decomposes job requirements,
retrieves evidence with Hybrid RRF, assesses evidence
relationships with an LLM, validates citations and
deterministically aggregates requirement assessments.

| Synthetic benchmark metric | OpenAI + RAG | Gemini + RAG |
| --- | ---: | ---: |
| Requirement accuracy | 1.0000 | 1.0000 |
| Condition accuracy | 1.0000 | 1.0000 |
| Supporting evidence F1 | 1.0000 | 1.0000 |
| Contradicting evidence F1 | 1.0000 | 1.0000 |
| Related evidence F1 | 0.5000 | 0.7692 |
| Mean inference latency (s) | 2.7292 | 6.9307 |
| Estimated assessment cost (USD) | 0.070438 | 0.285357 |

Hybrid RRF reduced mean evidence size by 66.21 percent
while retaining all annotated supporting and contradicting
evidence in the synthetic benchmark.

OpenAI remains the preferred experimental explanation
provider based on observed accuracy, latency and cost.

The benchmark contains only 20 synthetic cases.
These results do not establish production-level accuracy.

LLM explanations do not modify deterministic matching
scores and are intended for human review.

See the [LLM grounded explanation evaluation](docs/llm_grounded_explanations.md)
for implementation details, experimental methodology,
reproducibility, results and limitations.

## API Credential Security

This repository is public, but paid provider credentials
are private.

The application uses a bring-your-own-key architecture.

- LLM processing is disabled by default.
- Users must obtain and pay for their own API credentials.
- The explanation endpoint requires a caller-supplied key.
- The HTTP provider never falls back to an environment key.
- Docker Compose clears provider API key environment values
  inside the API container.
- The default Docker deployment is bound to localhost.
- Automated tests use mocked LLM providers.
- Private environment files and local experiment outputs
  are excluded from version control.

### Local LLM Usage

For a trusted local installation, explicitly set
`LLM_PROVIDER=openai` to enable explanation processing.

Send requests to `POST /rag/explain` using the
`X-OpenAI-API-Key` header and the
`external_processing_authorized` acknowledgement.

Keep credentials in your own private environment and
never include real keys in source code or request examples.

To validate the disabled configuration without paid calls:

    uv run python -m scripts.smoke_llm_explanations

The synthetic end-to-end smoke test requires an enabled
local API and explicit paid execution:

    uv run python -m scripts.smoke_llm_explanations --execute

The current API is intended for trusted local development.
Public hosting requires additional authentication,
rate limiting, HTTPS, privacy controls and operational
security.

Real resume data must not be transmitted to an external
provider without appropriate authorization.
