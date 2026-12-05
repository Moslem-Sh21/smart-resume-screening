from collections.abc import Callable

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
from resume_screening.services.embedding_service import embed_texts

EmbeddingFunction = Callable[
    [list[str]],
    NDArray[np.float32],
]


class DenseEvidenceRetriever:
    def __init__(
        self,
        evidence: list[CandidateEvidence],
        embedder: EmbeddingFunction = embed_texts,
    ) -> None:
        self._evidence = list(evidence)
        self._embedder = embedder

        self._embeddings = (
            self._embedder(
                [item.text for item in self._evidence]
            )
            if self._evidence
            else np.empty((0, 0), dtype=np.float32)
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

        query_text = requirement.description

        if not query_text.strip():
            raise ValueError(
                "Query text must not be empty."
            )

        if not self._evidence:
            return RequirementRetrievalResult(
                requirement_id=requirement.requirement_id,
                query_text=query_text,
            )

        query_embedding = self._embedder(
            [query_text]
        )[0]

        similarities = (
            self._embeddings @ query_embedding
        )

        # Correct minor floating-point boundary errors.
        similarities = np.clip(
            similarities, -1.0, 1.0
        )

        ranked_indices = sorted(
            range(len(self._evidence)),
            key=lambda index: (
                -float(similarities[index]),
                self._evidence[index].evidence_id,
            ),
        )

        hits: list[RetrievalHit] = []

        for index in ranked_indices[:top_k]:
            cosine = float(similarities[index])

            hits.append(
                RetrievalHit(
                    evidence=self._evidence[index],
                    score=(cosine + 1.0) / 2.0,
                    rank=len(hits) + 1,
                )
            )

        return RequirementRetrievalResult(
            requirement_id=requirement.requirement_id,
            query_text=query_text,
            hits=hits,
        )


def retrieve_job_evidence_dense(
    candidate: CandidateProfile,
    job: JobProfile,
    top_k: int = 5,
    embedder: EmbeddingFunction = embed_texts,
) -> JobRetrievalResult:
    if top_k < 1:
        raise ValueError(
            "top_k must be at least 1."
        )

    retriever = DenseEvidenceRetriever(
        candidate.evidence,
        embedder=embedder,
    )

    requirement_results = [
        retriever.retrieve(
            requirement,
            top_k=top_k,
        )
        for requirement in job.requirements
    ]

    return JobRetrievalResult(
        candidate_id=candidate.candidate_id,
        job_id=job.job_id,
        requirement_results=requirement_results,
    )
