from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobProfile, JobRequirement
from resume_screening.schemas.retrieval import (
    JobRetrievalResult,
    RequirementRetrievalResult,
    RetrievalHit,
)
from resume_screening.services.bm25_retriever import (
    BM25EvidenceRetriever,
)
from resume_screening.services.dense_retriever import (
    DenseEvidenceRetriever,
    EmbeddingFunction,
)
from resume_screening.services.embedding_service import embed_texts
from resume_screening.services.rank_fusion import reciprocal_rank_fusion


class HybridEvidenceRetriever:
    """Combine lexical and semantic evidence retrieval using RRF."""

    def __init__(
        self,
        evidence: list[CandidateEvidence],
        *,
        fusion_constant: int = 60,
        bm25_depth: int = 20,
        dense_depth: int = 20,
        embedder: EmbeddingFunction = embed_texts,
    ) -> None:
        if fusion_constant < 1:
            raise ValueError("Fusion constant must be positive.")

        if bm25_depth < 1 or dense_depth < 1:
            raise ValueError("Retrieval depths must be positive.")

        self._evidence_by_id = {
            item.evidence_id: item for item in evidence
        }

        if len(self._evidence_by_id) != len(evidence):
            raise ValueError("Duplicate evidence IDs.")

        self._fusion_constant = fusion_constant
        self._bm25_depth = bm25_depth
        self._dense_depth = dense_depth

        # Build both indexes once per candidate.
        self._bm25 = BM25EvidenceRetriever(evidence)

        self._dense = DenseEvidenceRetriever(
            evidence,
            embedder=embedder,
        )

    def retrieve(
        self,
        requirement: JobRequirement,
        top_k: int = 5,
    ) -> RequirementRetrievalResult:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        query_text = requirement.description

        if not query_text.strip():
            raise ValueError("Query text must not be empty.")

        # Retrieve independently from both indexes.
        bm25_result = self._bm25.retrieve(
            requirement,
            top_k=self._bm25_depth,
        )

        dense_result = self._dense.retrieve(
            requirement,
            top_k=self._dense_depth,
        )

        # Extract ranked evidence IDs.
        bm25_ranking = [
            hit.evidence.evidence_id
            for hit in bm25_result.hits
        ]

        dense_ranking = [
            hit.evidence.evidence_id
            for hit in dense_result.hits
        ]

        # Fuse rankings instead of raw retrieval scores.
        fused_ranking = reciprocal_rank_fusion(
            [bm25_ranking, dense_ranking],
            fusion_constant=self._fusion_constant,
        )

        hits: list[RetrievalHit] = []

        for rank, (evidence_id, score) in enumerate(
            fused_ranking[:top_k],
            start=1,
        ):
            hits.append(
                RetrievalHit(
                    evidence=self._evidence_by_id[evidence_id],
                    score=score,
                    rank=rank,
                )
            )

        return RequirementRetrievalResult(
            requirement_id=requirement.requirement_id,
            query_text=query_text,
            hits=hits,
        )


def retrieve_job_evidence_hybrid(
    candidate: CandidateProfile,
    job: JobProfile,
    top_k: int = 5,
    *,
    fusion_constant: int = 60,
    bm25_depth: int = 20,
    dense_depth: int = 20,
    embedder: EmbeddingFunction = embed_texts,
) -> JobRetrievalResult:
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    retriever = HybridEvidenceRetriever(
        candidate.evidence,
        fusion_constant=fusion_constant,
        bm25_depth=bm25_depth,
        dense_depth=dense_depth,
        embedder=embedder,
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
