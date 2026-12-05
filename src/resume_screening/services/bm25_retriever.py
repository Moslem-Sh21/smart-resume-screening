import bm25s

from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import (
    JobProfile,
    JobRequirement,
)
from resume_screening.schemas.retrieval import (
    JobRetrievalResult,
    RequirementRetrievalResult,
    RetrievalHit,
)
from resume_screening.services.retrieval_text import (
    tokenize_retrieval_text,
)


class BM25EvidenceRetriever:
    def __init__(
        self,
        evidence: list[CandidateEvidence],
    ) -> None:
        self._evidence = list(evidence)
        self._retriever: bm25s.BM25 | None = None

        if not self._evidence:
            return

        corpus_tokens: list[list[str]] = [
            tokenize_retrieval_text(item.text)
            for item in self._evidence
        ]

        if not any(corpus_tokens):
            return

        self._retriever = bm25s.BM25(
            method="lucene",
        )

        self._retriever.index(
            corpus_tokens,
            show_progress=False,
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

        if self._retriever is None:
            return RequirementRetrievalResult(
                requirement_id=requirement.requirement_id,
                query_text=query_text,
            )

        query_tokens: list[list[str]] = [
            tokenize_retrieval_text(query_text)
        ]

        k = min(
            top_k,
            len(self._evidence),
        )

        document_ids, scores = (
            self._retriever.retrieve(
                query_tokens,
                k=k,
                show_progress=False,
            )
        )

        hits: list[RetrievalHit] = []

        for document_id, score in zip(
            document_ids[0],
            scores[0],
            strict=True,
        ):
            numeric_score = float(score)

            if numeric_score <= 0:
                continue

            evidence_item = self._evidence[
                int(document_id)
            ]

            hits.append(
                RetrievalHit(
                    evidence=evidence_item,
                    score=numeric_score,
                    rank=len(hits) + 1,
                )
            )

        return RequirementRetrievalResult(
            requirement_id=requirement.requirement_id,
            query_text=query_text,
            hits=hits,
        )


def retrieve_job_evidence(
    candidate: CandidateProfile,
    job: JobProfile,
    top_k: int = 5,
) -> JobRetrievalResult:
    retriever = BM25EvidenceRetriever(
        candidate.evidence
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
