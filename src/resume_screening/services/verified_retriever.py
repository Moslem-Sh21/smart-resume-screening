from collections.abc import Callable

from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobProfile, JobRequirement
from resume_screening.schemas.retrieval import (
    JobRetrievalResult,
    RequirementRetrievalResult,
)
from resume_screening.services.dense_retriever import EmbeddingFunction
from resume_screening.services.embedding_service import embed_texts
from resume_screening.services.evidence_verifier import (
    NLIScoringFunction,
    PremiseFormatter,
    ScoredRetrievalResult,
    filter_verified_evidence,
    raw_evidence_premise,
    score_retrieved_evidence,
)
from resume_screening.services.hybrid_retriever import (
    HybridEvidenceRetriever,
)
from resume_screening.services.nli_input import raw_requirement_hypothesis
from resume_screening.services.nli_service import score_nli_pairs

HypothesisFormatter = Callable[
    [JobRequirement],
    str,
]


class VerifiedEvidenceRetriever:
    """Retrieve evidence using Hybrid RRF and filter it using NLI."""

    def __init__(
        self,
        evidence: list[CandidateEvidence],
        *,
        entailment_threshold: float,
        fusion_constant: int = 60,
        bm25_depth: int = 3,
        dense_depth: int = 3,
        verification_depth: int = 5,
        embedder: EmbeddingFunction = embed_texts,
        scorer: NLIScoringFunction = score_nli_pairs,
        premise_formatter: PremiseFormatter = raw_evidence_premise,
        hypothesis_formatter: HypothesisFormatter = raw_requirement_hypothesis,
    ) -> None:
        if not 0.0 <= entailment_threshold <= 1.0:
            raise ValueError(
                "Entailment threshold must be between zero and one."
            )

        if verification_depth < 1:
            raise ValueError(
                "verification_depth must be at least 1."
            )

        self._threshold = entailment_threshold
        self._verification_depth = verification_depth
        self._scorer = scorer
        self._premise_formatter = premise_formatter
        self._hypothesis_formatter = hypothesis_formatter

        self._hybrid = HybridEvidenceRetriever(
            evidence,
            fusion_constant=fusion_constant,
            bm25_depth=bm25_depth,
            dense_depth=dense_depth,
            embedder=embedder,
        )

    def score_retrieval(
        self,
        requirement: JobRequirement,
    ) -> ScoredRetrievalResult:
        """Retrieve and score evidence independently of the threshold."""
        hypothesis = self._hypothesis_formatter(requirement)

        initial_result = self._hybrid.retrieve(
            requirement,
            top_k=self._verification_depth,
        )

        return score_retrieved_evidence(
            initial_result,
            hypothesis,
            scorer=self._scorer,
            premise_formatter=self._premise_formatter,
        )

    def retrieve(
        self,
        requirement: JobRequirement,
        top_k: int = 5,
    ) -> RequirementRetrievalResult:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if top_k > self._verification_depth:
            raise ValueError(
                "top_k must not exceed verification_depth."
            )

        scored_result = self.score_retrieval(requirement)

        return filter_verified_evidence(
            scored_result,
            entailment_threshold=self._threshold,
            top_k=top_k,
        )


def retrieve_job_evidence_verified(
    candidate: CandidateProfile,
    job: JobProfile,
    top_k: int = 5,
    *,
    entailment_threshold: float,
    fusion_constant: int = 60,
    bm25_depth: int = 3,
    dense_depth: int = 3,
    verification_depth: int = 5,
    embedder: EmbeddingFunction = embed_texts,
    scorer: NLIScoringFunction = score_nli_pairs,
    premise_formatter: PremiseFormatter = raw_evidence_premise,
    hypothesis_formatter: HypothesisFormatter = raw_requirement_hypothesis,
) -> JobRetrievalResult:
    if top_k < 1 or top_k > verification_depth:
        raise ValueError(
            "top_k must be between 1 and verification_depth."
        )

    retriever = VerifiedEvidenceRetriever(
        candidate.evidence,
        entailment_threshold=entailment_threshold,
        fusion_constant=fusion_constant,
        bm25_depth=bm25_depth,
        dense_depth=dense_depth,
        verification_depth=verification_depth,
        embedder=embedder,
        scorer=scorer,
        premise_formatter=premise_formatter,
        hypothesis_formatter=hypothesis_formatter,
    )

    return JobRetrievalResult(
        candidate_id=candidate.candidate_id,
        job_id=job.job_id,
        requirement_results=[
            retriever.retrieve(requirement, top_k=top_k)
            for requirement in job.requirements
        ],
    )
