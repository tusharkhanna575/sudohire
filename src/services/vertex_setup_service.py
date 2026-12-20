"""Automatic Vertex AI setup: find a Google Cloud project that can run Gemini.

The user signs in to sudohire once with Google. That consent also grants a
short-lived access token with two extra scopes: Vertex AI (aiplatform) and
read-only project listing (cloudplatformprojects.readonly). With that token
this service:

1. checks it with Google (tokeninfo): valid, issued to sudohire's OAuth
   client and allowed to call Vertex AI;
2. lists the user's active projects (Resource Manager v3 projects.search),
   newest first;
3. probes up to ``vertex_setup_max_projects`` of them in parallel with a
   Vertex AI countTokens call. countTokens is free and fails the same way
   generateContent would when the Vertex AI API is off, billing is missing
   or the user lacks the Vertex AI User role;
4. picks the newest project that answered, and reports the others with the
   reason and a console link to fix it.

Nothing is stored. The token is only sent to Google, as a Bearer header,
and is never logged. Google's error text is reduced to fixed status codes.

Quota and billing: projects.search runs against the OAuth client's own
project (so the Cloud Resource Manager API must be enabled there); the
countTokens probes run in each user's project and cost nothing.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import httpx
from pydantic import SecretStr

from core.config import PROJECT_LIST_SCOPES, Settings, get_settings
from providers.credentials import PROJECT_ID_PATTERN
from services.oauth_service import (
    GoogleOAuthService,
    InvalidAccessTokenError,
    OAuthError,
    _shared_http_client,
    get_oauth_service,
)

logger = logging.getLogger(__name__)

PROJECTS_SEARCH_ENDPOINT = "https://cloudresourcemanager.googleapis.com/v3/projects:search"
VERTEX_ENDPOINT = "https://aiplatform.googleapis.com/v1"
#: Projects fetched from Resource Manager; more than any person keeps for Vertex AI.
_SEARCH_PAGE_SIZE = 100

ProjectStatus = Literal[
    "ready", "api_disabled", "billing_disabled", "permission_denied", "unchecked", "error"
]
SetupProblem = Literal["no_projects", "no_ready_project", "cannot_list_projects"]

CONSOLE = "https://console.cloud.google.com"
CREATE_PROJECT_URL = f"{CONSOLE}/projectcreate"
_FIX_URLS = {
    "api_disabled": CONSOLE + "/apis/library/aiplatform.googleapis.com?project={p}",
    "billing_disabled": CONSOLE + "/billing/linkedaccount?project={p}",
    "permission_denied": CONSOLE + "/iam-admin/iam?project={p}",
}


class VertexSetupUnavailableError(OAuthError):
    """Google could not list projects for a reason the user cannot fix."""

    http_status = 503
    code = "VERTEX_SETUP_UNAVAILABLE"


@dataclass(frozen=True)
class ProjectCheck:
    """A project, its Vertex AI status and the console page that fixes it."""

    project_id: str
    display_name: str
    status: ProjectStatus
    fix_url: str | None = None


@dataclass(frozen=True)
class VertexSetup:
    """The chosen project (or why none), and every project checked."""

    project_id: str | None
    location: str
    token_expires_in: int
    projects: tuple[ProjectCheck, ...]
    problem: SetupProblem | None = None
    fix_url: str | None = None


@dataclass(frozen=True)
class _Project:
    project_id: str
    display_name: str
    create_time: str


class VertexSetupService:
    """Finds the user's Google Cloud project that can run Gemini. Stateless."""

    def __init__(
        self,
        settings: Settings | None = None,
        oauth: GoogleOAuthService | None = None,
        http_client: httpx.Client | None = None,
    ):
        self._settings = settings or get_settings()
        self._oauth = oauth or GoogleOAuthService(self._settings, http_client)
        # Reuse the OAuth service's pooled client: one per process, not per request.
        self._http = http_client or _shared_http_client()

    def discover(self, access_token: SecretStr) -> VertexSetup:
        """Check the token, list projects, probe them and pick the newest ready one."""
        info = self._oauth.verify_access_token(access_token)
        location = self._settings.vertex_default_location
        if not any(scope in PROJECT_LIST_SCOPES for scope in info.scopes):
            # Granular consent lets the user untick project listing.
            return VertexSetup(None, location, info.expires_in, (), "cannot_list_projects")

        projects = self._search_projects(access_token)
        if not projects:
            return VertexSetup(
                None, location, info.expires_in, (), "no_projects", CREATE_PROJECT_URL
            )

        limit = self._settings.vertex_setup_max_projects
        to_probe, rest = projects[:limit], projects[limit:]
        with ThreadPoolExecutor(max_workers=len(to_probe)) as pool:
            statuses = list(pool.map(lambda p: self._probe(access_token, p.project_id), to_probe))

        checks = [_check(p, s) for p, s in zip(to_probe, statuses, strict=True)]
        checks += [_check(p, "unchecked") for p in rest]
        chosen = next((c.project_id for c in checks if c.status == "ready"), None)
        problem: SetupProblem | None = None if chosen else "no_ready_project"
        logger.info(
            "Vertex AI setup | projects=%d | probed=%d | ready=%d",
            len(projects),
            len(to_probe),
            sum(c.status == "ready" for c in checks),
        )
        return VertexSetup(chosen, location, info.expires_in, tuple(checks), problem)

    # --- Google calls -------------------------------------------------------

    def _get(self, method: str, url: str, token: SecretStr, **kwargs) -> httpx.Response:
        return self._http.request(
            method,
            url,
            headers={
                "Authorization": f"Bearer {token.get_secret_value()}",
                "Accept": "application/json",
            },
            timeout=self._settings.vertex_setup_http_timeout_seconds,
            **kwargs,
        )

    def _search_projects(self, token: SecretStr) -> list[_Project]:
        try:
            response = self._get(
                "GET",
                PROJECTS_SEARCH_ENDPOINT,
                token,
                params={"query": "state:ACTIVE", "pageSize": _SEARCH_PAGE_SIZE},
            )
        except httpx.HTTPError:
            logger.warning("Vertex AI setup | step=projects_search | error=network")
            raise VertexSetupUnavailableError(
                "Google Cloud did not answer; try again shortly"
            ) from None
        if response.status_code == 401:
            raise InvalidAccessTokenError(
                "Google access token is invalid or expired; sign in to Google again"
            )
        if response.status_code != 200:
            reason = _error_reason(response)
            logger.warning(
                "Vertex AI setup | step=projects_search | status=%s | reason=%s",
                response.status_code,
                reason,
            )
            if reason == "SERVICE_DISABLED":
                raise VertexSetupUnavailableError(
                    "Project lookup is not enabled for sudohire yet "
                    "(Cloud Resource Manager API); ask the site owner",
                    reason="resource_manager_disabled",
                )
            raise VertexSetupUnavailableError("Could not list your Google Cloud projects")
        try:
            raw = response.json().get("projects") or []
        except (ValueError, AttributeError):
            raise VertexSetupUnavailableError("Google sent an unexpected project list") from None
        projects = [
            _Project(
                project_id=str(item.get("projectId", "")),
                display_name=str(item.get("displayName") or item.get("projectId", ""))[:100],
                create_time=str(item.get("createTime", "")),
            )
            for item in raw
            if isinstance(item, dict)
        ]
        # Skip anything that is not a well-formed project id: it goes into a URL.
        projects = [p for p in projects if PROJECT_ID_PATTERN.fullmatch(p.project_id)]
        # RFC 3339 timestamps in UTC sort correctly as strings: newest first.
        return sorted(projects, key=lambda p: p.create_time, reverse=True)

    def _probe(self, token: SecretStr, project_id: str) -> ProjectStatus:
        location = self._settings.vertex_default_location
        url = (
            f"{VERTEX_ENDPOINT}/projects/{project_id}/locations/{location}"
            f"/publishers/google/models/{self._settings.vertex_model}:countTokens"
        )
        body = {"contents": [{"role": "user", "parts": [{"text": "ping"}]}]}
        try:
            response = self._get("POST", url, token, json=body)
        except httpx.HTTPError:
            return "error"
        if response.status_code == 200:
            return "ready"
        reason = _error_reason(response)
        if reason == "SERVICE_DISABLED":
            return "api_disabled"
        if reason == "BILLING_DISABLED":
            return "billing_disabled"
        if response.status_code == 403:
            return "permission_denied"
        return "error"


def _check(project: _Project, status: ProjectStatus) -> ProjectCheck:
    template = _FIX_URLS.get(status)
    return ProjectCheck(
        project_id=project.project_id,
        display_name=project.display_name,
        status=status,
        fix_url=template.format(p=project.project_id) if template else None,
    )


def _error_reason(response: httpx.Response) -> str:
    """The google.rpc.ErrorInfo reason (e.g. SERVICE_DISABLED), as a safe token."""
    try:
        details = response.json()["error"].get("details") or []
    except (ValueError, KeyError, TypeError, AttributeError):
        return "unknown"
    for detail in details:
        if isinstance(detail, dict) and detail.get("@type", "").endswith("ErrorInfo"):
            reason = str(detail.get("reason", ""))
            if reason.replace("_", "").isalnum() and len(reason) <= 64:
                return reason
    return "unknown"


def get_vertex_setup_service() -> VertexSetupService:
    """FastAPI dependency. Override it in tests with a service on a mock transport."""
    return VertexSetupService(get_settings(), get_oauth_service())
