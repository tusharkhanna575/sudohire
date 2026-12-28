"""Response bodies for the provider routes: which providers are on, and Vertex AI setup."""

from typing import Literal

from pydantic import BaseModel, Field

ProviderId = Literal["vertex_ai", "bedrock"]


class ProvidersResponse(BaseModel):
    """GET /providers."""

    providers: list[ProviderId] = Field(description="Providers users may choose here")
    default: ProviderId = Field(description="The provider to preselect")


class VertexProjectCheck(BaseModel):
    """One of the user's projects and whether Vertex AI can run in it."""

    project_id: str
    display_name: str
    status: Literal[
        "ready",
        "api_disabled",
        "billing_disabled",
        "permission_denied",
        "scope_insufficient",
        "unchecked",
        "error",
    ] = Field(description="ready: Vertex AI answered from this project")
    fix_url: str | None = Field(
        default=None, description="Google Cloud console page that fixes the status"
    )


class VertexSetupResponse(BaseModel):
    """POST /providers/vertex_ai/setup."""

    project_id: str | None = Field(
        description="The project chosen automatically: the newest one that is ready"
    )
    location: str = Field(description="Vertex AI region to send with X-Vertex-Location")
    token_expires_in: int = Field(description="Seconds the Google access token stays valid")
    projects: list[VertexProjectCheck] = Field(description="Every project found, newest first")
    problem: (
        Literal["no_projects", "no_ready_project", "cannot_list_projects", "scope_insufficient"]
        | None
    ) = Field(default=None, description="Why no project was chosen")
    fix_url: str | None = Field(default=None, description="Where to fix the problem")
