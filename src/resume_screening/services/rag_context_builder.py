from collections.abc import Callable
from typing import Protocol

from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.evidence import CandidateEvidence
from resume_screening.schemas.job import JobProfile, JobRequirement
from resume_screening.schemas.rag_context import (
    JobRAGContext,
    RequirementRAGContext,
)
from resume_screening.schemas.retrieval import RequirementRetrievalResult
from resume_screening.services.hybrid_retriever import HybridEvidenceRetriever
from resume_screening.services.rag_evidence_selection import (
    select_context_evidence,
)


class ContextRetriever(Protocol):
    """Retrieval interface required by the RAG context builder."""

    def retrieve(
        self,
        requirement: JobRequirement,
        top_k: int = 5,
    ) -> RequirementRetrievalResult:
        ...


ContextRetrieverFactory = Callable[
    [list[CandidateEvidence]],
    ContextRetriever,
]


def default_hybrid_factory(
    evidence: list[CandidateEvidence],
) -> HybridEvidenceRetriever:
    """Use the previously selected Hybrid RRF configuration."""

    return HybridEvidenceRetriever(
        evidence,
        fusion_constant=60,
        bm25_depth=3,
        dense_depth=3,
    )


class RAGContextBuilder:
    """Build requirement-level RAG contexts for one candidate."""

    def __init__(
        self,
        candidate: CandidateProfile,
        *,
        retrieval_depth: int = 5,
        max_evidence_chars: int = 1000,
        retriever_factory: ContextRetrieverFactory | None = None,
        retrieval_method: str | None = None,
    ) -> None:
        if not candidate.candidate_id.strip():
            raise ValueError(
                "Candidate ID must not be blank."
            )

        if retrieval_depth < 1:
            raise ValueError(
                "Retrieval depth must be positive."
            )

        if max_evidence_chars < 1:
            raise ValueError(
                "Evidence context budget must be positive."
            )

        if retriever_factory is None:
            if retrieval_method not in (None, "hybrid_rrf"):
                raise ValueError(
                    "Default retriever must be identified as hybrid_rrf."
                )

            retriever_factory = default_hybrid_factory
            retrieval_method = "hybrid_rrf"

        elif (
            retrieval_method is None
            or not retrieval_method.strip()
        ):
            raise ValueError(
                "Custom retriever requires a retrieval method name."
            )

        self._candidate_id = candidate.candidate_id
        self._retrieval_depth = retrieval_depth
        self._max_evidence_chars = max_evidence_chars
        self._retrieval_method = retrieval_method

        self._source_evidence: dict[
            str, CandidateEvidence
        ] = {}

        for evidence in candidate.evidence:
            if not evidence.evidence_id.strip():
                raise ValueError(
                    "Candidate evidence ID must not be blank."
                )

            if not evidence.text.strip():
                raise ValueError(
                    "Candidate evidence text must not be blank."
                )

            if evidence.evidence_id in self._source_evidence:
                raise ValueError(
                    "Duplicate candidate evidence IDs."
                )

            self._source_evidence[evidence.evidence_id] = (
                evidence.model_copy(deep=True)
            )

        # Build the candidate retrieval index once.
        # Empty candidates do not require model loading.
        self._retriever: ContextRetriever | None = None

        if self._source_evidence:
            self._retriever = retriever_factory(
                [
                    evidence.model_copy(deep=True)
                    for evidence in self._source_evidence.values()
                ]
            )

    def build_requirement_context(
        self,
        job_id: str,
        requirement: JobRequirement,
    ) -> RequirementRAGContext:
        if not job_id.strip():
            raise ValueError(
                "Job ID must not be blank."
            )

        if not requirement.requirement_id.strip():
            raise ValueError(
                "Requirement ID must not be blank."
            )

        if not requirement.description.strip():
            raise ValueError(
                "Requirement description must not be blank."
            )

        if self._retriever is None:
            result = RequirementRetrievalResult(
                requirement_id=requirement.requirement_id,
                query_text=requirement.description,
                hits=[],
            )
        else:
            result = self._retriever.retrieve(
                requirement.model_copy(deep=True),
                top_k=self._retrieval_depth,
            )

        if (
            result.requirement_id
            != requirement.requirement_id
        ):
            raise ValueError(
                "Retrieval requirement ID mismatch."
            )

        if result.query_text != requirement.description:
            raise ValueError(
                "Retrieval query text mismatch."
            )

        if len(result.hits) > self._retrieval_depth:
            raise ValueError(
                "Retriever exceeded requested depth."
            )

        # Validate every retrieved passage against
        # the original candidate evidence.
        for hit in result.hits:
            source = self._source_evidence.get(
                hit.evidence.evidence_id
            )

            if source is None:
                raise ValueError(
                    "Retrieved evidence does not belong to candidate."
                )

            if source != hit.evidence:
                raise ValueError(
                    "Retrieved evidence differs from source evidence."
                )

        selection = select_context_evidence(
            result.hits,
            max_evidence_chars=self._max_evidence_chars,
        )

        return RequirementRAGContext(
            candidate_id=self._candidate_id,
            job_id=job_id,
            requirement=requirement.model_copy(deep=True),
            retrieval_method=self._retrieval_method,
            query_text=result.query_text,
            evidence=[
                hit.model_copy(deep=True)
                for hit in selection.evidence
            ],
            retrieved_count=selection.retrieved_count,
            duplicate_count=selection.duplicate_count,
            budget_omitted_count=selection.budget_omitted_count,
            max_evidence_chars=selection.max_evidence_chars,
        )

    def build_job_context(
        self,
        job: JobProfile,
    ) -> JobRAGContext:
        """Build context for every requirement in one job."""

        job = job.model_copy(deep=True)

        if not job.job_id.strip():
            raise ValueError(
                "Job ID must not be blank."
            )

        if not job.title.strip():
            raise ValueError(
                "Job title must not be blank."
            )

        requirement_ids: set[str] = set()

        # Validate all requirements before starting retrieval.
        for requirement in job.requirements:
            if not requirement.requirement_id.strip():
                raise ValueError(
                    "Requirement ID must not be blank."
                )

            if not requirement.description.strip():
                raise ValueError(
                    "Requirement description must not be blank."
                )

            if requirement.requirement_id in requirement_ids:
                raise ValueError(
                    "Duplicate job requirement IDs."
                )

            requirement_ids.add(
                requirement.requirement_id
            )

        contexts = [
            self.build_requirement_context(
                job_id=job.job_id,
                requirement=requirement,
            )
            for requirement in job.requirements
        ]

        return JobRAGContext(
            candidate_id=self._candidate_id,
            job_id=job.job_id,
            job_title=job.title,
            requirement_contexts=contexts,
        )

