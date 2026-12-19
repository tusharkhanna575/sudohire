"""HTTP client for the sudohire API.

Every call carries the user's Firebase ID token in ``Authorization: Bearer``.
Vertex AI analyses also carry the user's Google access token in
``X-Google-Access-Token`` with the project and region, exactly as
api.dependencies expects. Bedrock analyses send no Google headers at all.

Nothing here logs. Errors carry only the API's fixed error code and message,
never a token, a header value or document content. httpx's own INFO log of
request lines is silenced in app.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx

API_PREFIX = "/api/v1"
PROVIDERS = ("vertex_ai", "bedrock")


@dataclass(frozen=True)
class VertexAccess:
    """What a Vertex AI analysis needs. The token is hidden from repr()."""

    access_token: str = field(repr=False)
    project_id: str
    location: str


@dataclass(frozen=True)
class OAuthStart:
    authorization_url: str = field(repr=False)
    state: str = field(repr=False)
    code_verifier: str = field(repr=False)
    expires_in: int


@dataclass(frozen=True)
class GoogleToken:
    access_token: str = field(repr=False)
    expires_in: int
    scope: str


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

    def start_google_oauth(self, firebase_token: str, redirect_uri: str) -> OAuthStart:
        body = self._send(
            "POST",
            "/auth/google/start",
            firebase_token=firebase_token,
            json={"redirect_uri": redirect_uri},
        )
        try:
            return OAuthStart(
                authorization_url=str(body["authorization_url"]),
                state=str(body["state"]),
                code_verifier=str(body["code_verifier"]),
                expires_in=int(body["expires_in"]),
            )
        except (KeyError, TypeError, ValueError):
            raise _bad_response() from None

    def finish_google_oauth(
        self,
        firebase_token: str,
        *,
        state: str,
        code_verifier: str,
        redirect_uri: str,
        code: str | None = None,
        error: str | None = None,
    ) -> GoogleToken:
        """Send what Google put on the redirect. Exactly one of code and error."""
        if (code is None) == (error is None):
            raise ValueError("pass exactly one of code or error")
        payload: dict[str, str] = {
            "state": state,
            "code_verifier": code_verifier,
            "redirect_uri": redirect_uri,
        }
        if code is not None:
            payload["code"] = code
        else:
            payload["error"] = error  # type: ignore[assignment]
        body = self._send(
            "POST", "/auth/google/callback", firebase_token=firebase_token, json=payload
        )
        try:
            return GoogleToken(
                access_token=str(body["access_token"]),
                expires_in=int(body["expires_in"]),
                scope=str(body.get("scope", "")),
            )
        except (KeyError, TypeError, ValueError):
            raise _bad_response() from None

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


def _bad_response() -> ApiError:
    return ApiError(502, "BAD_RESPONSE", "The sudohire API sent an unexpected response.")
