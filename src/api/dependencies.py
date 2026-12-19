"""FastAPI dependencies shared by the API routes.

Authentication (step 12): get_current_user verifies the Firebase ID token in
``Authorization: Bearer <token>`` and returns the caller as an
AuthenticatedUser. main.py puts it in front of every router except health.

Credentials for Vertex AI (step 13): the user gets a Google OAuth access
token through the PKCE flow (api.routes.auth, services.oauth_service). The
Streamlit server keeps it in session memory and sends it with each Vertex AI
request in X-Google-Access-Token, with the Google Cloud project and region in
X-Vertex-Project and X-Vertex-Location. It cannot go in Authorization, which
carries the Firebase ID token: signing in to sudohire grants no Vertex AI
access, and the Google token proves nothing about who the user is.

get_vertex_credentials asks Google (tokeninfo) whether the token is still
valid, was issued to sudohire's OAuth client and holds a Vertex AI scope. A
bad or expired token is a 401 (GOOGLE_TOKEN_INVALID). The token is wrapped in
VertexCredentials (a SecretStr) straight away. Errors name the header that
failed and never echo its value.
"""

import logging
from typing import Annotated

from fastapi import Depends, Form, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import ValidationError

from core.security import (
    AuthenticatedUser,
    AuthenticationError,
    AuthUnavailableError,
    verify_firebase_token,
)
from providers.credentials import VertexCredentials
from providers.factory import (
    USER_TOKEN_PROVIDERS,
    ProviderFactory,
    get_provider_factory,
    parse_provider_name,
)
from services.analysis_service import AnalysisService
from services.oauth_service import GoogleOAuthService, get_oauth_service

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
    the user's own Google OAuth token (get_vertex_credentials).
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
    oauth: Annotated[GoogleOAuthService, Depends(get_oauth_service)],
    provider: Annotated[str, Form(description="AI provider: vertex_ai or bedrock")],
    access_token: Annotated[str | None, Header(alias=TOKEN_HEADER)] = None,
    project_id: Annotated[str | None, Header(alias=PROJECT_HEADER)] = None,
    location: Annotated[str | None, Header(alias=LOCATION_HEADER)] = None,
) -> VertexCredentials | None:
    """The caller's verified Vertex AI credentials, or None.

    None when the chosen provider does not act as the user (Bedrock: the
    headers are ignored and Google is not called) or when no token header is
    sent; the provider factory rejects the latter for Vertex AI with a 401. A token sent without a project is a client error (400), checked
    before the token so a malformed request costs no call to Google.

    A plain def: the tokeninfo call blocks, so FastAPI runs this in a worker
    thread. Raises InvalidAccessTokenError (401) for an invalid, expired or
    foreign token and OAuthUnavailableError (503) when Google cannot answer.
    """
    if parse_provider_name(provider) not in USER_TOKEN_PROVIDERS or not access_token:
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
        credentials = VertexCredentials(**values)
    except ValidationError as exc:
        # Report header names only: the error's input value could be the token.
        bad = sorted({_FIELD_TO_HEADER.get(str(e["loc"][0]), "header") for e in exc.errors()})
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid header: {', '.join(bad)}",
        ) from None
    oauth.verify_access_token(credentials.access_token)
    return credentials


def get_analysis_service(
    factory: Annotated[ProviderFactory, Depends(get_provider_factory)],
) -> AnalysisService:
    """A per-request AnalysisService. Override get_provider_factory in tests."""
    return AnalysisService(factory)
