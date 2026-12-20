"""Which AI providers this deployment offers, and automatic Vertex AI setup.

    GET  /api/v1/providers                  -> enabled providers, default first
    POST /api/v1/providers/vertex_ai/setup  -> the user's ready Google Cloud project

Both need a verified Firebase ID token (main.py). Setup also needs the
user's Google access token in X-Google-Access-Token: the one from signing in
to sudohire with Google, which includes the Vertex AI and project-listing
scopes. See services.vertex_setup_service.

Errors for setup:
- 401 GOOGLE_TOKEN_INVALID: token missing, invalid, expired, issued to
  another app or without a Vertex AI scope (sign in again)
- 403 PROVIDER_DISABLED: Vertex AI is turned off here
- 503 VERTEX_SETUP_UNAVAILABLE or OAUTH_UNAVAILABLE: Google could not answer
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Header, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import SecretStr

from api.dependencies import TOKEN_HEADER
from core.config import get_settings
from providers.exceptions import ProviderDisabledError
from schemas.providers import ProvidersResponse, VertexSetupResponse
from services.oauth_service import InvalidAccessTokenError
from services.vertex_setup_service import VertexSetupService, get_vertex_setup_service

router = APIRouter(prefix="/providers", tags=["Providers"])


@router.get("", response_model=ProvidersResponse)
def list_providers() -> ProvidersResponse:
    """The providers users may choose here, the default first."""
    enabled = get_settings().enabled_providers
    return ProvidersResponse(providers=enabled, default=enabled[0])


@router.post("/vertex_ai/setup", response_model=VertexSetupResponse)
async def setup_vertex_ai(
    response: Response,
    service: Annotated[VertexSetupService, Depends(get_vertex_setup_service)],
    access_token: Annotated[str | None, Header(alias=TOKEN_HEADER)] = None,
) -> VertexSetupResponse:
    """Find the user's Google Cloud project that can run Gemini, with no input from them."""
    response.headers["Cache-Control"] = "no-store"
    if "vertex_ai" not in get_settings().enabled_providers:
        raise ProviderDisabledError(
            "The vertex_ai provider is turned off on this server", provider="vertex_ai"
        )
    token = (access_token or "").strip()
    if not token or any(ch.isspace() for ch in token):
        raise InvalidAccessTokenError("Sign in with Google to set up Vertex AI")
    setup = await run_in_threadpool(service.discover, SecretStr(token))
    return VertexSetupResponse(
        project_id=setup.project_id,
        location=setup.location,
        token_expires_in=setup.token_expires_in,
        projects=[vars(check) for check in setup.projects],
        problem=setup.problem,
        fix_url=setup.fix_url,
    )
