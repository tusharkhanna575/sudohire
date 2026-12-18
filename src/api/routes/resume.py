import logging
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from core.config import get_settings
from schemas.resume import ResumeExtractionResponse
from services.resume_service import ResumeService

router = APIRouter(prefix="/resumes", tags=["Resume"])

logger = logging.getLogger(__name__)

resume_service = ResumeService()


@router.post(
    "/extract",
    response_model=ResumeExtractionResponse,
    status_code=status.HTTP_200_OK,
)
async def extract_resume(
    file: Annotated[UploadFile, File()],
):
    """Upload a PDF resume and extract its text."""

    settings = get_settings()
    max_size = settings.max_resume_size_mb * 1024 * 1024

    try:
        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="Filename is required",
            )

        if file.content_type != "application/pdf":
            raise HTTPException(
                status_code=415,
                detail="Only PDF files are supported",
            )

        file_bytes = await file.read(max_size + 1)

        if len(file_bytes) > max_size:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds the {settings.max_resume_size_mb} MB limit",
            )

        result = resume_service.process_resume(
            filename=file.filename,
            content_type=file.content_type,
            file_bytes=file_bytes,
        )

        # Never log the filename or content: both can identify the candidate.
        logger.info(
            "Resume extracted successfully | pages=%d | characters=%d",
            result.page_count,
            result.character_count,
        )

        return result

    except HTTPException:
        raise
    except ValueError as exc:
        logger.warning("Resume validation failed: %s", str(exc))
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    finally:
        await file.close()
