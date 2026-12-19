"""POST /api/v1/analysis: resume PDF + job description -> full job-fit analysis.

The request is multipart/form-data so the PDF travels as a file, not base64.
The route only does HTTP work: it checks the upload's type and size while
reading it (so an oversized file is never read whole), then hands bytes and
text to AnalysisService in a worker thread, because the provider SDKs block.

Authentication: main.py requires a verified Firebase ID token on this router
(401 without one). That token identifies the user only. For Vertex AI the
client also sends the user's Google OAuth access token from the PKCE flow
(api.routes.auth) in X-Google-Access-Token, plus X-Vertex-Project; Google
confirms the token before the analysis starts. Bedrock ignores those headers.

Errors:
- 401 missing, invalid, expired or revoked Firebase ID token; 503 when
  authentication cannot be checked
- 401 GOOGLE_TOKEN_INVALID: Google access token invalid, expired, issued to
  another app or without a Vertex AI scope (sign in to Google again); 503
  OAUTH_UNAVAILABLE when Google cannot check it
- 400 invalid document, provider name or credential header; 413 file too
  large; 415 not a PDF; 422 missing form field
- provider errors map to their own status (401 auth, 429 throttled,
  502 malformed output, 503 unavailable, 504 timeout) via the handler in
  core.exceptions
"""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from api.dependencies import get_analysis_service, get_vertex_credentials
from core.config import get_settings
from providers.credentials import VertexCredentials
from schemas.analysis import AnalysisResponse
from services.analysis_service import AnalysisService

router = APIRouter(prefix="/analysis", tags=["Analysis"])

logger = logging.getLogger(__name__)


@router.post("", response_model=AnalysisResponse, status_code=status.HTTP_200_OK)
async def analyze_resume(
    resume: Annotated[UploadFile, File(description="Resume PDF")],
    job_description: Annotated[str, Form(description="Job description text")],
    provider: Annotated[str, Form(description="AI provider: vertex_ai or bedrock")],
    service: Annotated[AnalysisService, Depends(get_analysis_service)],
    vertex_credentials: Annotated[VertexCredentials | None, Depends(get_vertex_credentials)],
) -> AnalysisResponse:
    """Analyze how well a resume fits a job description.

    Returns an explainable job-fit estimate (not an ATS score), the skill
    match, feedback and truthful rewrite suggestions. Nothing is stored.
    """
    settings = get_settings()
    max_size = settings.max_resume_size_mb * 1024 * 1024
    try:
        if not resume.filename:
            raise HTTPException(status_code=400, detail="Filename is required")
        if resume.content_type != "application/pdf":
            raise HTTPException(status_code=415, detail="Only PDF files are supported")
        if len(job_description) > settings.max_jd_length:
            raise HTTPException(
                status_code=413,
                detail=f"Job description exceeds the {settings.max_jd_length} character limit",
            )

        file_bytes = await resume.read(max_size + 1)
        if len(file_bytes) > max_size:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds the {settings.max_resume_size_mb} MB limit",
            )

        return await run_in_threadpool(
            service.analyze,
            file_bytes=file_bytes,
            filename=resume.filename,
            content_type=resume.content_type,
            jd_text=job_description,
            provider_name=provider,
            vertex_credentials=vertex_credentials,
        )
    finally:
        await resume.close()
