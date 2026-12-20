"""Checks the user's Google access token before it is used for Vertex AI.

Why per-user tokens: Vertex AI runs in the *user's* Google Cloud project and is
billed there, so each call carries the user's own access token. Signing in to
sudohire with Firebase proves who the user is but grants no Google Cloud
access (see core.security).

Where the token comes from: the user's single "Sign in with Google" in the
Streamlit app (st.login), whose consent also grants the Vertex AI and
read-only project-listing scopes. Streamlit keeps the token in its server
memory and sends it in X-Google-Access-Token. There is no refresh token:
when it expires (about an hour) the user signs in again.

verify_access_token() asks Google (tokeninfo) whether the token is still
valid, was issued to sudohire's OAuth client (GOOGLE_OAUTH_CLIENT_ID, the
same client st.login uses) and holds a Vertex AI scope. Tokens minted for
other apps are refused even if they could call Vertex AI.

Tokens and Google's error descriptions are never logged and never put in
exception messages. Logs carry fixed reason codes only.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

import httpx
from pydantic import SecretStr

from core.config import VERTEX_ACCEPTED_SCOPES, Settings, get_settings

logger = logging.getLogger(__name__)

TOKENINFO_ENDPOINT = "https://oauth2.googleapis.com/tokeninfo"


# --- Errors -----------------------------------------------------------------


class OAuthError(Exception):
    """Base class. ``code`` and the message are fixed, safe text for the API response."""

    http_status = 400
    code = "OAUTH_ERROR"

    def __init__(self, message: str, *, reason: str | None = None) -> None:
        super().__init__(message)
        self.reason = reason or self.code.lower()


class OAuthNotConfiguredError(OAuthError):
    """The server has no Google OAuth client id configured."""

    http_status = 503
    code = "OAUTH_NOT_CONFIGURED"


class InvalidAccessTokenError(OAuthError):
    """The Google access token is invalid, expired or was issued to another client."""

    http_status = 401
    code = "GOOGLE_TOKEN_INVALID"


class OAuthUnavailableError(OAuthError):
    """Google's OAuth endpoints could not be reached or failed."""

    http_status = 503
    code = "OAUTH_UNAVAILABLE"


# --- Results ----------------------------------------------------------------


@dataclass(frozen=True)
class AccessTokenInfo:
    """What Google says about a still-valid access token."""

    expires_in: int
    scopes: tuple[str, ...]


def _scopes(value: object) -> tuple[str, ...]:
    return tuple(str(value).split()) if value else ()


def _has_vertex_scope(scopes: tuple[str, ...]) -> bool:
    return any(scope in VERTEX_ACCEPTED_SCOPES for scope in scopes)


def _google_error(response: httpx.Response) -> str:
    """Google's error code from a JSON error body, reduced to a safe token for logs."""
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        return "unknown"
    if isinstance(error, str) and error.replace("_", "").isalpha() and len(error) <= 40:
        return error
    return "unknown"


# --- Service ----------------------------------------------------------------


@lru_cache
def _shared_http_client() -> httpx.Client:
    """One pooled client per process, so a warm Lambda reuses its TLS connection."""
    return httpx.Client(follow_redirects=False)


class GoogleOAuthService:
    """Checks Google access tokens with Google's tokeninfo endpoint.

    Blocking (sync httpx), so call it from a worker thread. Pass
    ``http_client`` in tests (httpx.MockTransport).
    """

    def __init__(self, settings: Settings | None = None, http_client: httpx.Client | None = None):
        self._settings = settings or get_settings()
        self._http = http_client

    @property
    def _client(self) -> httpx.Client:
        return self._http or _shared_http_client()

    def verify_access_token(self, access_token: SecretStr) -> AccessTokenInfo:
        """Ask Google whether the token is valid, ours and scoped for Vertex AI.

        The token goes in the POST body, not the URL, so it stays out of any
        request log. Raises InvalidAccessTokenError (401) for a bad token and
        OAuthUnavailableError (503) when Google cannot answer.
        """
        client_id = self._settings.google_oauth_client_id
        if not client_id:
            raise OAuthNotConfiguredError("Google sign-in for Vertex AI is not configured")
        response = self._post(
            TOKENINFO_ENDPOINT,
            {"access_token": access_token.get_secret_value()},
            step="tokeninfo",
        )
        if response.status_code >= 500:
            logger.warning("Google tokeninfo failed | status=%s", response.status_code)
            raise OAuthUnavailableError("Google token check is unavailable; try again later")
        invalid = InvalidAccessTokenError(
            "Google access token is invalid or expired; sign in to Google again"
        )
        if response.status_code != 200:
            logger.info("Google access token rejected | error=%s", _google_error(response))
            raise invalid
        try:
            data = response.json()
            expires_in = int(data.get("expires_in", 0))
        except (ValueError, TypeError, AttributeError):
            raise invalid from None
        # aud/azp is the OAuth client the token was issued to. Tokens minted
        # for other apps are refused even if they could call Vertex AI.
        audience = data.get("aud") or data.get("azp")
        if audience != client_id:
            logger.info("Google access token rejected | error=wrong_audience")
            raise invalid
        if expires_in <= 0:
            raise invalid
        scopes = _scopes(data.get("scope"))
        if not _has_vertex_scope(scopes):
            logger.info("Google access token rejected | error=insufficient_scope")
            raise InvalidAccessTokenError(
                "Google access token does not allow Vertex AI; sign in to Google again",
                reason="insufficient_scope",
            )
        return AccessTokenInfo(expires_in=expires_in, scopes=scopes)

    # HTTP -------------------------------------------------------------------

    def _post(self, url: str, form: dict, *, step: str) -> httpx.Response:
        try:
            return self._client.post(
                url,
                data=form,
                headers={"Accept": "application/json"},
                timeout=self._settings.google_oauth_http_timeout_seconds,
            )
        except httpx.TimeoutException:
            logger.warning("Google OAuth call timed out | step=%s", step)
            raise OAuthUnavailableError("Google sign-in timed out; try again") from None
        except httpx.HTTPError:
            logger.warning("Google OAuth call failed | step=%s", step)
            raise OAuthUnavailableError("Google sign-in is unavailable; try again later") from None


def get_oauth_service() -> GoogleOAuthService:
    """FastAPI dependency. Override it in tests with a service on a mock transport."""
    return GoogleOAuthService(get_settings())
