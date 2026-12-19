"""FastAPI dependencies shared by the API routes.

Credentials for Vertex AI (temporary, until steps 12 and 13):
the user's Google OAuth access token, Google Cloud project and region come in
request headers. Step 13 replaces this with the server-side PKCE flow, and
step 12 adds Firebase ID-token verification in front of every analysis.

The token is wrapped in VertexCredentials (a SecretStr) straight away. Errors
name the header that failed and never echo its value.
"""

from typing import Annotated

from fastapi import Depends, Header, HTTPException, status
from pydantic import ValidationError

from providers.credentials import VertexCredentials
from providers.factory import ProviderFactory, get_provider_factory
from services.analysis_service import AnalysisService

TOKEN_HEADER = "X-Google-Access-Token"
PROJECT_HEADER = "X-Vertex-Project"
LOCATION_HEADER = "X-Vertex-Location"

_FIELD_TO_HEADER = {
    "access_token": TOKEN_HEADER,
    "project_id": PROJECT_HEADER,
    "location": LOCATION_HEADER,
}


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
