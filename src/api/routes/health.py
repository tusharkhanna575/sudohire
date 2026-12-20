
import logging

from fastapi import APIRouter

router = APIRouter(tags=["Health"])

logger = logging.getLogger(__name__)


@router.get("/health")
async def health_check():
    # DEBUG, not INFO: the frontend status badge polls this every few seconds.
    logger.debug("Health check requested")

    return {
        "success": True,
        "status": "healthy",
        "service": "sudohire",
    }
