
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from providers.exceptions import ProviderError, ProviderRateLimitError
from services.analysis_service import AnalysisInputError

logger = logging.getLogger(__name__)


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers."""

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ):
        return JSONResponse(
            status_code=422,
            content={
                "success": False,
                "error": "VALIDATION_ERROR",
                "message": "Invalid request data",
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request,
        exc: StarletteHTTPException,
    ):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "success": False,
                "error": "HTTP_ERROR",
                "message": str(exc.detail),
            },
            headers=exc.headers,
        )

    @app.exception_handler(AnalysisInputError)
    async def analysis_input_handler(
        request: Request,
        exc: AnalysisInputError,
    ):
        # The message is fixed validation text; it never contains document content.
        logger.warning("Analysis input rejected | path=%s", request.url.path)
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "error": "INVALID_INPUT",
                "message": str(exc),
            },
        )

    @app.exception_handler(ProviderError)
    async def provider_exception_handler(
        request: Request,
        exc: ProviderError,
    ):
        # Provider messages are fixed, safe text (see providers.exceptions).
        logger.warning(
            "AI provider error | path=%s | provider=%s | code=%s",
            request.url.path,
            exc.provider,
            exc.code,
        )
        headers = {}
        if isinstance(exc, ProviderRateLimitError) and exc.retry_after_seconds:
            headers["Retry-After"] = str(max(1, round(exc.retry_after_seconds)))
        return JSONResponse(
            status_code=exc.http_status,
            content={
                "success": False,
                "error": exc.code,
                "message": str(exc),
                "provider": exc.provider,
                "retryable": exc.retryable,
            },
            headers=headers or None,
        )

    @app.exception_handler(Exception)
    async def generic_exception_handler(
        request: Request,
        exc: Exception,
    ):
        logger.exception(
            "Unhandled exception | path=%s | method=%s",
            request.url.path,
            request.method,
        )

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected error occurred",
            },
        )
