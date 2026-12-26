from fastapi import APIRouter, HTTPException, status

from apps.api.schemas import RAGContextRequest
from resume_screening.schemas.rag_context import JobRAGContext
from resume_screening.services.rag_context_builder import RAGContextBuilder

router = APIRouter(
    prefix="/rag",
    tags=["rag"],
)


@router.post(
    "/context",
    response_model=JobRAGContext,
)
def build_rag_context(
    request: RAGContextRequest,
) -> JobRAGContext:
    try:
        builder = RAGContextBuilder(request.candidate)

        return builder.build_job_context(request.job)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid candidate or job context.",
        ) from exc
