from fastapi import APIRouter, Response, status
from sqlalchemy.exc import SQLAlchemyError

from apps.api.schemas import HealthResponse
from resume_screening.db.health import check_database_connection

router = APIRouter(
    prefix="/health",
    tags=["health"],
)


@router.get("/live", response_model=HealthResponse)
def liveness_check() -> HealthResponse:
    return HealthResponse(status="alive")


@router.get(
    "/ready",
    response_model=HealthResponse,
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": HealthResponse,
        },
    },
)
def readiness_check(response: Response) -> HealthResponse:
    try:
        database_ready = check_database_connection()
    except SQLAlchemyError:
        database_ready = False

    if not database_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(status="not_ready")

    return HealthResponse(status="ready")
