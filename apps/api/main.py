import logging

from fastapi import FastAPI

from apps.api.exception_handlers import invalid_file_exception_handler
from apps.api.routers.explanations import router as explanations_router
from apps.api.routers.health import router as health_router
from apps.api.routers.jobs import router as jobs_router
from apps.api.routers.matching import router as matching_router
from apps.api.routers.rag import router as rag_router
from apps.api.routers.resumes import router as resumes_router
from apps.api.routers.system import router as system_router
from resume_screening import __version__
from resume_screening.config import get_settings
from resume_screening.config.logging_config import configure_logging
from resume_screening.exceptions import InvalidFileError

settings = get_settings()

configure_logging()

logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description=(
        "Human-in-the-loop platform for matching technical resumes "
        "to job descriptions and generating evidence-grounded fit explanations."
    ),
)

app.add_exception_handler(
    InvalidFileError,
    invalid_file_exception_handler,
)

app.include_router(health_router)
app.include_router(jobs_router)
app.include_router(matching_router)
app.include_router(rag_router)
app.include_router(explanations_router)
app.include_router(system_router)
app.include_router(resumes_router)

logger.info("FastAPI application initialized")


