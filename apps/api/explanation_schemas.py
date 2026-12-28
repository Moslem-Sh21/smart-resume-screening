from pydantic import BaseModel, ConfigDict

from resume_screening.schemas.candidate import CandidateProfile
from resume_screening.schemas.job import JobProfile
from resume_screening.schemas.llm_assessment import AssessmentResponse
from resume_screening.schemas.llm_assessment_summary import (
    RequirementAssessmentSummary,
)
from resume_screening.schemas.matching import JobMatchResult
from resume_screening.schemas.rag_context import RequirementRAGContext
from resume_screening.schemas.requirement_decomposition import (
    RequirementDecomposition,
)
from resume_screening.services.llm_explanation import ExecutionStatus


class JobExplanationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate: CandidateProfile
    job: JobProfile

    external_processing_authorized: bool = False


class LLMCallUsage(BaseModel):
    provider: str
    model: str
    input_tokens: int
    billable_output_tokens: int
    reasoning_tokens: int
    latency_seconds: float


class RequirementExplanationResponse(BaseModel):
    context: RequirementRAGContext
    decomposition: RequirementDecomposition

    execution_status: ExecutionStatus

    assessment: AssessmentResponse | None
    summary: RequirementAssessmentSummary

    decomposition_usage: LLMCallUsage
    assessment_usage: LLMCallUsage | None


class JobExplanationResponse(BaseModel):
    matching: JobMatchResult

    explanations: list[RequirementExplanationResponse]
