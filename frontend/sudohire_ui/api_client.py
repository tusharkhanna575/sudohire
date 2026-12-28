"""HTTP client for the sudohire API.

Every call carries the user's Firebase ID token in ``Authorization: Bearer``.
Vertex AI setup and analyses also carry the user's Google access token (from
signing in with Google) in ``X-Google-Access-Token``; analyses add the
project and region, exactly as api.dependencies expects. Bedrock analyses
send no Google headers at all.

Nothing here logs. Errors carry only the API's fixed error code and message,
never a token, a header value or document content. httpx's own INFO log of
request lines is silenced in app.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import httpx

API_PREFIX = "/api/v1"
_PROJECT_ID = re.compile(r"[a-z][a-z0-9-]{4,28}[a-z0-9]")
_LOCATION = re.compile(r"global|[a-z]+(?:-[a-z0-9]+)+")
PROVIDERS = ("vertex_ai", "bedrock")


@dataclass(frozen=True)
class VertexAccess:
    """What a Vertex AI analysis needs. The token is hidden from repr()."""

    access_token: str = field(repr=False)
    project_id: str
    location: str


@dataclass(frozen=True)
class VertexProject:
    project_id: str
    display_name: str
    # ready, api_disabled, billing_disabled, permission_denied, scope_insufficient,
    # unchecked, error
    status: str
    fix_url: str | None = None


@dataclass(frozen=True)
class VertexSetup:
    """Where Vertex AI will run, as POST /providers/vertex_ai/setup found it."""

    project_id: str | None
    location: str
    token_expires_in: int
    projects: tuple[VertexProject, ...]
    problem: str | None = None
    fix_url: str | None = None

    @property
    def ready_projects(self) -> list[VertexProject]:
        return [p for p in self.projects if p.status == "ready"]


class ApiError(Exception):
    """A failed API call, reduced to safe fields.

    ``code`` is the API's error code (for example GOOGLE_TOKEN_INVALID,
    PROVIDER_TIMEOUT) or a client-side code: NETWORK_ERROR, TIMEOUT,
    BAD_RESPONSE. ``firebase_auth_failed`` marks a 401 for the Firebase ID
    token (realm "sudohire"), as opposed to the Google token.
    """

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        retry_after: int | None = None,
        firebase_auth_failed: bool = False,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retryable = retryable
        self.retry_after = retry_after
        self.firebase_auth_failed = firebase_auth_failed


class SudohireApiClient:
    """Thin, synchronous wrapper over the API routes the frontend uses."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 40.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/") + API_PREFIX,
            # Short connect timeout: an unreachable API should fail fast.
            timeout=httpx.Timeout(timeout_seconds, connect=5.0),
            transport=transport,
            follow_redirects=False,
            headers={"Accept": "application/json"},
        )

    def close(self) -> None:
        self._client.close()

    # --- routes ---------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        return self._send("GET", "/health")

    def providers(self, firebase_token: str) -> tuple[list[str], str]:
        """The providers this server offers, and the default one."""
        body = self._send("GET", "/providers", firebase_token=firebase_token)
        try:
            names = [str(name) for name in body["providers"] if str(name) in PROVIDERS]
            default = str(body["default"])
        except (KeyError, TypeError):
            raise _bad_response() from None
        if not names or default not in names:
            raise _bad_response()
        return names, default

    def setup_vertex(self, firebase_token: str, google_access_token: str) -> VertexSetup:
        """Let the API find the user's Google Cloud project that can run Gemini."""
        body = self._send(
            "POST",
            "/providers/vertex_ai/setup",
            firebase_token=firebase_token,
            headers={"X-Google-Access-Token": google_access_token},
        )
        try:
            setup = VertexSetup(
                project_id=body.get("project_id") or None,
                location=str(body["location"]),
                token_expires_in=int(body["token_expires_in"]),
                projects=tuple(
                    VertexProject(
                        project_id=str(p["project_id"]),
                        display_name=str(p.get("display_name") or p["project_id"]),
                        status=str(p["status"]),
                        fix_url=_console_url(p.get("fix_url")),
                    )
                    for p in body.get("projects") or []
                ),
                problem=body.get("problem") or None,
                fix_url=_console_url(body.get("fix_url")),
            )
        except (KeyError, TypeError, ValueError):
            raise _bad_response() from None
        # Ids and the region are shown verbatim in the UI and sent back as
        # headers, so they must have Google's exact shape.
        ids = [p.project_id for p in setup.projects] + [setup.project_id or "my-project"]
        if not all(_PROJECT_ID.fullmatch(i) for i in ids) or not _LOCATION.fullmatch(
            setup.location
        ):
            raise _bad_response()
        return setup

    def analyze(
        self,
        firebase_token: str,
        *,
        resume_bytes: bytes,
        filename: str,
        job_description: str,
        provider: str,
        vertex: VertexAccess | None = None,
    ) -> dict[str, Any]:
        """POST /analysis as multipart. Returns the AnalysisResponse JSON."""
        if provider not in PROVIDERS:
            raise ValueError(f"provider must be one of {PROVIDERS}")
        if provider == "vertex_ai" and vertex is None:
            raise ValueError("Vertex AI needs the user's Google access token and project")
        headers: dict[str, str] = {}
        if provider == "vertex_ai" and vertex is not None:
            headers = {
                "X-Google-Access-Token": vertex.access_token,
                "X-Vertex-Project": vertex.project_id,
                "X-Vertex-Location": vertex.location,
            }
        return self._send(
            "POST",
            "/analysis",
            firebase_token=firebase_token,
            headers=headers,
            data={"job_description": job_description, "provider": provider},
            files={"resume": (filename, resume_bytes, "application/pdf")},
        )

    # --- plumbing -------------------------------------------------------------

    def _send(
        self,
        method: str,
        path: str,
        *,
        firebase_token: str | None = None,
        headers: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        all_headers = dict(headers or {})
        if firebase_token is not None:
            all_headers["Authorization"] = f"Bearer {firebase_token}"
        try:
            response = self._client.request(method, path, headers=all_headers, **kwargs)
        except httpx.TimeoutException:
            raise ApiError(
                504, "TIMEOUT", "The sudohire API took too long to answer.", retryable=True
            ) from None
        except httpx.HTTPError:
            # The exception text can include the URL; keep it out of the UI.
            raise ApiError(
                503, "NETWORK_ERROR", "Could not reach the sudohire API.", retryable=True
            ) from None
        if response.is_success:
            try:
                body = response.json()
            except ValueError:
                raise _bad_response() from None
            if not isinstance(body, dict):
                raise _bad_response()
            return body
        raise error_from_response(response)


def error_from_response(response: httpx.Response) -> ApiError:
    """Turn an error response into an ApiError, trusting only known fields."""
    code, message, retryable = "HTTP_ERROR", "", False
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        code = str(body.get("error") or code)[:64]
        message = str(body.get("message") or "")[:500]
        retryable = bool(body.get("retryable", False))
    if not message:
        message = f"The sudohire API returned HTTP {response.status_code}."

    retry_after = None
    raw_retry = response.headers.get("Retry-After", "")
    if raw_retry.isdigit():
        retry_after = int(raw_retry)

    challenge = response.headers.get("WWW-Authenticate", "")
    firebase_auth_failed = response.status_code == 401 and 'realm="sudohire"' in challenge
    return ApiError(
        response.status_code,
        code,
        message,
        retryable=retryable or response.status_code in {429, 503, 504},
        retry_after=retry_after,
        firebase_auth_failed=firebase_auth_failed,
    )


def _console_url(value: object) -> str | None:
    """Only links into the Google Cloud console are shown to the user."""
    if isinstance(value, str) and value.startswith("https://console.cloud.google.com/"):
        return value
    return None


def _bad_response() -> ApiError:
    return ApiError(502, "BAD_RESPONSE", "The sudohire API sent an unexpected response.")
