from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.retrieval import (
    RequirementRetrievalResult,
    RetrievalHit,
)
from resume_screening.services.nli_service import score_nli_pairs

NLIScoringFunction = Callable[
    [list[tuple[str, str]]],
    NDArray[np.float32],
]

PremiseFormatter = Callable[
    [CandidateEvidence],
    str,
]


@dataclass(frozen=True)
class ScoredEvidence:
    hit: RetrievalHit
    entailment: float
    neutral: float
    contradiction: float


@dataclass(frozen=True)
class ScoredRetrievalResult:
    requirement_id: str
    query_text: str
    hypothesis: str
    scores: tuple[ScoredEvidence, ...]


def raw_evidence_premise(
    evidence: CandidateEvidence,
) -> str:
    """Return original evidence without rewriting its content."""
    return evidence.text


def score_retrieved_evidence(
    result: RequirementRetrievalResult,
    hypothesis: str,
    *,
    scorer: NLIScoringFunction = score_nli_pairs,
    premise_formatter: PremiseFormatter = raw_evidence_premise,
) -> ScoredRetrievalResult:
    """Calculate NLI scores for retrieved evidence passages."""
    if not hypothesis.strip():
        raise ValueError("Hypothesis must not be empty.")

    evidence_ids = [
        hit.evidence.evidence_id
        for hit in result.hits
    ]

    if len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("Duplicate evidence IDs.")

    if any(
        hit.rank != rank
        for rank, hit in enumerate(result.hits, start=1)
    ):
        raise ValueError("Invalid retrieval ranks.")

    if not result.hits:
        return ScoredRetrievalResult(
            requirement_id=result.requirement_id,
            query_text=result.query_text,
            hypothesis=hypothesis,
            scores=(),
        )

    pairs = [
        (
            premise_formatter(hit.evidence),
            hypothesis,
        )
        for hit in result.hits
    ]

    if any(not premise.strip() for premise, _ in pairs):
        raise ValueError("Premise must not be empty.")

    scores = np.asarray(
        scorer(pairs),
        dtype=np.float32,
    )

    if scores.shape != (len(result.hits), 3):
        raise ValueError("Invalid NLI output shape.")

    if not np.isfinite(scores).all():
        raise ValueError("NLI scores contain non-finite values.")

    if np.any(scores < 0.0) or np.any(scores > 1.0):
        raise ValueError("NLI scores must be between zero and one.")

    if not np.allclose(
        scores.sum(axis=1),
        1.0,
        atol=1e-6,
        rtol=0.0,
    ):
        raise ValueError("NLI scores must sum to one.")

    scored_evidence = tuple(
        ScoredEvidence(
            hit=hit,
            entailment=float(row[0]),
            neutral=float(row[1]),
            contradiction=float(row[2]),
        )
        for hit, row in zip(
            result.hits,
            scores,
            strict=True,
        )
    )

    return ScoredRetrievalResult(
        requirement_id=result.requirement_id,
        query_text=result.query_text,
        hypothesis=hypothesis,
        scores=scored_evidence,
    )


def filter_verified_evidence(
    result: ScoredRetrievalResult,
    entailment_threshold: float,
    top_k: int = 5,
) -> RequirementRetrievalResult:
    """Filter evidence while preserving the original ranking."""
    if not 0.0 <= entailment_threshold <= 1.0:
        raise ValueError(
            "Entailment threshold must be between zero and one."
        )

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    retained = [
        item.hit
        for item in result.scores
        if item.entailment >= entailment_threshold
    ]

    hits = [
        RetrievalHit(
            evidence=hit.evidence,
            score=hit.score,
            rank=rank,
        )
        for rank, hit in enumerate(
            retained[:top_k],
            start=1,
        )
    ]

    return RequirementRetrievalResult(
        requirement_id=result.requirement_id,
        query_text=result.query_text,
        hits=hits,
    )
