
import logging

from fastapi import APIRouter, HTTPException, status

from schemas.job_description import (
    JobDescriptionRequest,
    JobDescriptionResponse,
)
from services.job_description_service import JobDescriptionService

router = APIRouter(
    prefix="/job-descriptions",
    tags=["Job Description"],
)

logger = logging.getLogger(__name__)

jd_service = JobDescriptionService()


@router.post(
    "/parse",
    response_model=JobDescriptionResponse,
    status_code=status.HTTP_200_OK,
)
async def parse_job_description(
    request: JobDescriptionRequest,
):
    """Validate and normalize a job description."""

    try:
        result = jd_service.process_job_description(request)

        logger.info(
            "Job description processed | characters=%d | words=%d",
            result.character_count,
            result.word_count,
        )

        return result

    except ValueError as exc:
        logger.warning("Job description validation failed: %s", str(exc))

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
