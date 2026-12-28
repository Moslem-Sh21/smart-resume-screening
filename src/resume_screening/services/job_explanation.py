from collections.abc import Callable
from dataclasses import dataclass

from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.job import JobProfile, JobRequirement
from resume_screening.schemas.matching import JobMatchResult
from resume_screening.schemas.rag_context import JobRAGContext
from resume_screening.schemas.requirement_decomposition import (
    RequirementDecomposition,
)
from resume_screening.services.llm_explanation import (
    PreparedRequirement,
    RequirementExplanationResult,
    explain_requirement,
    prepare_requirement,
)
from resume_screening.services.llm_provider import LLMProvider
from resume_screening.services.matcher import match_job
from resume_screening.services.rag_context_builder import (
    RAGContextBuilder,
)
from resume_screening.services.requirement_decomposition import (
    validate_decomposition,
)


@dataclass(frozen=True)
class PreparedJob:
    """Reusable requirement decomposition for a single job."""

    job_id: str
    job_json: str
    requirements: tuple[PreparedRequirement, ...]


@dataclass(frozen=True)
class JobExplanationResult:
    """Independent matching scores and grounded explanations."""

    matching: JobMatchResult
    prepared: PreparedJob
    context: JobRAGContext
    explanations: tuple[RequirementExplanationResult, ...]


def validate_job(job: JobProfile) -> None:
    if not job.job_id.strip():
        raise ValueError("Job ID must not be blank.")

    if not job.title.strip():
        raise ValueError("Job title must not be blank.")

    requirement_ids: set[str] = set()

    for requirement in job.requirements:
        if not requirement.requirement_id.strip():
            raise ValueError("Requirement ID must not be blank.")

        if not requirement.description.strip():
            raise ValueError(
                "Requirement description must not be blank."
            )

        if requirement.requirement_id in requirement_ids:
            raise ValueError("Duplicate job requirement IDs.")

        requirement_ids.add(requirement.requirement_id)


def prepare_job(
    job: JobProfile,
    provider: LLMProvider,
) -> PreparedJob:
    """Decompose each requirement once for reuse across candidates."""

    job = JobProfile.model_validate(job.model_dump())

    # Validate the complete job before making paid calls.
    validate_job(job)

    prepared_requirements = tuple(
        prepare_requirement(
            job.job_id,
            requirement,
            provider,
        )
        for requirement in job.requirements
    )

    return PreparedJob(
        job_id=job.job_id,
        job_json=job.model_dump_json(),
        requirements=prepared_requirements,
    )


def validate_prepared_job(
    job: JobProfile,
    prepared: PreparedJob,
) -> None:
    """Reject stale or inconsistent preparation before inference."""

    validate_job(job)

    if prepared.job_id != job.job_id:
        raise ValueError("Prepared job ID mismatch.")

    if JobProfile.model_validate_json(prepared.job_json) != job:
        raise ValueError("Prepared job differs from current job.")

    if len(prepared.requirements) != len(job.requirements):
        raise ValueError("Prepared requirement count mismatch.")

    for requirement, plan in zip(
        job.requirements,
        prepared.requirements,
        strict=True,
    ):
        if plan.job_id != job.job_id:
            raise ValueError("Prepared requirement job ID mismatch.")

        original_requirement = JobRequirement.model_validate_json(
            plan.requirement_json,
        )

        if original_requirement != requirement:
            raise ValueError("Prepared requirement mismatch.")

        decomposition = RequirementDecomposition.model_validate_json(
            plan.decomposition_json,
        )

        if decomposition != plan.inference.output:
            raise ValueError("Prepared decomposition was modified.")

        validate_decomposition(requirement, decomposition)


def explain_candidate_job(
    candidate: CandidateProfile,
    job: JobProfile,
    prepared: PreparedJob,
    provider: LLMProvider,
    *,
    builder_factory: Callable[
        [CandidateProfile], RAGContextBuilder
    ] = RAGContextBuilder,
) -> JobExplanationResult:
    """Build contexts and explain every requirement for a candidate."""

    candidate = CandidateProfile.model_validate(
        candidate.model_dump(),
    )

    job = JobProfile.model_validate(job.model_dump())

    validate_prepared_job(job, prepared)

    # Existing scoring remains independent of the LLM.
    matching = match_job(candidate, job)

    # Construct one retrieval index for the candidate.
    builder = builder_factory(candidate)
    context = builder.build_job_context(job)

    explanations = tuple(
        explain_requirement(
            requirement_context,
            plan,
            provider,
        )
        for requirement_context, plan in zip(
            context.requirement_contexts,
            prepared.requirements,
            strict=True,
        )
    )

    return JobExplanationResult(
        matching=matching,
        prepared=prepared,
        context=context,
        explanations=explanations,
    )
