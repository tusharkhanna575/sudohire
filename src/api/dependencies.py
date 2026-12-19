"""FastAPI dependencies shared by the API routes.

Authentication (step 12): get_current_user verifies the Firebase ID token in
``Authorization: Bearer <token>`` and returns the caller as an
AuthenticatedUser. main.py puts it in front of every router except health.

Credentials for Vertex AI (temporary, until step 13): the user's Google OAuth
access token, Google Cloud project and region come in request headers. Step 13
replaces this with the server-side PKCE flow. This is a separate credential
from the Firebase ID token: signing in to sudohire grants no Vertex AI access.

The token is wrapped in VertexCredentials (a SecretStr) straight away. Errors
name the header that failed and never echo its value.
"""

import logging
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import ValidationError

from core.security import (
    AuthenticatedUser,
    AuthenticationError,
    AuthUnavailableError,
    verify_firebase_token,
)
from providers.credentials import VertexCredentials
from providers.factory import ProviderFactory, get_provider_factory
from services.analysis_service import AnalysisService

logger = logging.getLogger(__name__)

TOKEN_HEADER = "X-Google-Access-Token"
PROJECT_HEADER = "X-Vertex-Project"
LOCATION_HEADER = "X-Vertex-Location"

_FIELD_TO_HEADER = {
    "access_token": TOKEN_HEADER,
    "project_id": PROJECT_HEADER,
    "location": LOCATION_HEADER,
}


# auto_error=False: we raise our own 401 with a WWW-Authenticate header.
# The scheme also makes Swagger UI show an "Authorize" button.
_bearer = HTTPBearer(
    auto_error=False,
    scheme_name="FirebaseIdToken",
    description="Firebase ID token from Firebase Google Sign-In",
)

AUTH_REALM = "sudohire"


def _unauthorized(detail: str, reason: str | None) -> HTTPException:
    """A 401 carrying an RFC 6750 WWW-Authenticate challenge.

    A request with no credentials gets a bare challenge; a rejected token gets
    error="invalid_token" so clients know to refresh it and retry.
    """
    challenge = f'Bearer realm="{AUTH_REALM}"'
    if reason is not None:
        challenge += f', error="invalid_token", error_description="{detail}"'
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": challenge},
    )


def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> AuthenticatedUser:
    """The signed-in user, from a verified Firebase ID token.

    A plain def, so FastAPI runs it in a worker thread: verification can block
    on Google's certificate fetch. Override it in tests with
    ``app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(...)``.

    This proves identity only. It does not grant Vertex AI access; that needs
    the user's own Google OAuth token (get_vertex_credentials, step 13).
    """
    if credentials is None or not credentials.credentials.strip():
        raise _unauthorized("Authentication required", None)
    try:
        return verify_firebase_token(credentials.credentials.strip())
    except AuthenticationError as exc:
        # Log the category only: never the token, never the claims.
        logger.info("Authentication failed | reason=%s", exc.reason)
        raise _unauthorized(str(exc), exc.reason) from None
    except AuthUnavailableError as exc:
        logger.warning("Authentication unavailable")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from None


CurrentUser = Annotated[AuthenticatedUser, Depends(get_current_user)]


def get_vertex_credentials(
    access_token: Annotated[str | None, Header(alias=TOKEN_HEADER)] = None,
    project_id: Annotated[str | None, Header(alias=PROJECT_HEADER)] = None,
    location: Annotated[str | None, Header(alias=LOCATION_HEADER)] = None,
) -> VertexCredentials | None:
    """The caller's Vertex AI credentials, or None when no token header is sent.

    None is fine for Bedrock; the provider factory rejects it for Vertex AI
    with a 401. A token sent without a project is a client error.

    TODO(step 13): read the access token from the server-side OAuth session
    created by the PKCE flow instead of a request header.
    """
    if not access_token:
        return None
    if not project_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{PROJECT_HEADER} is required with {TOKEN_HEADER}",
        )
    values = {"access_token": access_token, "project_id": project_id.strip()}
    if location:
        values["location"] = location.strip()
    try:
        return VertexCredentials(**values)
    except ValidationError as exc:
        # Report header names only: the error's input value could be the token.
        bad = sorted({_FIELD_TO_HEADER.get(str(e["loc"][0]), "header") for e in exc.errors()})
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid header: {', '.join(bad)}",
        ) from None


def get_analysis_service(
    factory: Annotated[ProviderFactory, Depends(get_provider_factory)],
) -> AnalysisService:
    """A per-request AnalysisService. Override get_provider_factory in tests."""
    return AnalysisService(factory)
