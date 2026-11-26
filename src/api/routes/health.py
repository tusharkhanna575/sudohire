
import logging

from fastapi import APIRouter

router = APIRouter(tags=["Health"])

logger = logging.getLogger(__name__)


@router.get("/health")
async def health_check():
    logger.info("Health check requested")

    return {
        "success": True,
        "status": "healthy",
        "service": "sudohire",
    }
