from collections.abc import Callable
from math import exp

import numpy as np
from numpy.typing import NDArray

from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobProfile, JobRequirement
from resume_screening.schemas.retrieval import (
    JobRetrievalResult,
    RequirementRetrievalResult,
    RetrievalHit,
)
from resume_screening.services.dense_retriever import EmbeddingFunction
from resume_screening.services.embedding_service import embed_texts
from resume_screening.services.hybrid_retriever import HybridEvidenceRetriever
from resume_screening.services.reranker_service import score_pairs

ScoringFunction = Callable[
    [list[tuple[str, str]]],
    NDArray[np.float32],
]


def sigmoid_score(value: float) -> float:
    """Convert a raw logit into a nonnegative score."""

    if value >= 0:
        return 1.0 / (1.0 + exp(-value))

    exp_value = exp(value)

    return exp_value / (1.0 + exp_value)


class RerankedEvidenceRetriever:
    """Rerank hybrid retrieval results using a cross-encoder."""

    def __init__(
        self,
        evidence: list[CandidateEvidence],
        *,
        fusion_constant: int = 60,
        bm25_depth: int = 20,
        dense_depth: int = 20,
        rerank_depth: int = 10,
        embedder: EmbeddingFunction = embed_texts,
        scorer: ScoringFunction = score_pairs,
    ) -> None:
        if rerank_depth < 1:
            raise ValueError(
                "rerank_depth must be at least 1."
            )

        self._rerank_depth = rerank_depth
        self._scorer = scorer

        self._hybrid = HybridEvidenceRetriever(
            evidence,
            fusion_constant=fusion_constant,
            bm25_depth=bm25_depth,
            dense_depth=dense_depth,
            embedder=embedder,
        )

    def retrieve(
        self,
        requirement: JobRequirement,
        top_k: int = 5,
    ) -> RequirementRetrievalResult:
        if top_k < 1:
            raise ValueError(
                "top_k must be at least 1."
            )

        if top_k > self._rerank_depth:
            raise ValueError(
                "top_k must not exceed rerank_depth."
            )

        # First-stage hybrid retrieval.
        initial_result = self._hybrid.retrieve(
            requirement,
            top_k=self._rerank_depth,
        )

        if not initial_result.hits:
            return initial_result

        # Build requirement-passage pairs.
        pairs = [
            (initial_result.query_text, hit.evidence.text)
            for hit in initial_result.hits
        ]

        # Joint cross-encoder scoring.
        scores = self._scorer(pairs)

        if scores.shape != (len(pairs),):
            raise ValueError(
                "Invalid reranker output shape."
            )

        if not np.isfinite(scores).all():
            raise ValueError(
                "Reranker scores contain non-finite values."
            )

        # Sort using original logits and stable evidence IDs.
        ranked_indices = sorted(
            range(len(pairs)),
            key=lambda index: (
                -float(scores[index]),
                initial_result.hits[index].evidence.evidence_id,
            ),
        )

        hits: list[RetrievalHit] = []

        for rank, index in enumerate(
            ranked_indices[:top_k],
            start=1,
        ):
            hits.append(
                RetrievalHit(
                    evidence=initial_result.hits[index].evidence,
                    score=sigmoid_score(float(scores[index])),
                    rank=rank,
                )
            )

        return RequirementRetrievalResult(
            requirement_id=initial_result.requirement_id,
            query_text=initial_result.query_text,
            hits=hits,
        )


def retrieve_job_evidence_reranked(
    candidate: CandidateProfile,
    job: JobProfile,
    top_k: int = 5,
    *,
    fusion_constant: int = 60,
    bm25_depth: int = 20,
    dense_depth: int = 20,
    rerank_depth: int = 10,
    embedder: EmbeddingFunction = embed_texts,
    scorer: ScoringFunction = score_pairs,
) -> JobRetrievalResult:
    if top_k < 1 or top_k > rerank_depth:
        raise ValueError(
            "top_k must be between 1 and rerank_depth."
        )

    retriever = RerankedEvidenceRetriever(
        candidate.evidence,
        fusion_constant=fusion_constant,
        bm25_depth=bm25_depth,
        dense_depth=dense_depth,
        rerank_depth=rerank_depth,
        embedder=embedder,
        scorer=scorer,
    )

    requirement_results = [
        retriever.retrieve(requirement, top_k=top_k)
        for requirement in job.requirements
    ]

    return JobRetrievalResult(
        candidate_id=candidate.candidate_id,
        job_id=job.job_id,
        requirement_results=requirement_results,
    )
