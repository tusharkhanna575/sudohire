"""Per-user Google OAuth 2.0 for Vertex AI: Authorization Code + PKCE + state.

Why per-user OAuth: Vertex AI runs in the *user's* Google Cloud project and is
billed there, so the call must carry the user's own access token. Signing in
to sudohire with Firebase proves who the user is but grants no Google Cloud
access (see core.security).

Where state lives. The API is a stateless Lambda: memory does not survive
between requests and there is no database. So nothing about a sign-in in
progress is kept on the server:

1. start(): the API makes a PKCE pair and a signed ``state`` and returns the
   Google authorization URL, the state and the code_verifier. The Streamlit
   *server* keeps the verifier and state in its per-user session memory (never
   in the browser, a URL or a cookie) and sends the user to the URL.
2. Google redirects the browser back to Streamlit with ``code`` and ``state``
   (or ``error``).
3. exchange(): Streamlit posts code, state, verifier and redirect URI back.
   The API checks the state, then trades the code for an access token at
   Google's token endpoint, with the client secret only the API knows.
4. Streamlit keeps the access token in session memory until it expires and
   sends it with each Vertex AI analysis request. verify_access_token() asks
   Google whether it is still valid, was issued to our OAuth client and holds
   a Vertex AI scope.

The state is ``base64url(payload).base64url(HMAC-SHA256(payload))``, signed
with OAUTH_STATE_SECRET, which every Lambda instance shares. The payload binds
the sign-in to: the Firebase uid that started it (another user cannot finish
it), the exact redirect URI, a SHA-256 hash of the code_verifier (the verifier
sent back must be the one issued with this state), an expiry and a random
nonce. Without storage the state cannot be made single-use; that is acceptable
because Google accepts each authorization code once, and PKCE ties the code to
the verifier.

No refresh token: access_type=online, so Google issues only a one-hour access
token. When it expires the user signs in again. A refresh token would have to
be stored somewhere to be useful, which this project rules out.

Tokens, codes, verifiers and Google's error descriptions are never logged and
never put in exception messages. Logs carry fixed reason codes only.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import secrets
import time
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urlencode

import httpx
from pydantic import SecretStr

from core.config import VERTEX_ACCEPTED_SCOPES, Settings, get_settings

logger = logging.getLogger(__name__)

AUTHORIZATION_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
TOKENINFO_ENDPOINT = "https://oauth2.googleapis.com/tokeninfo"

STATE_VERSION = 1
# RFC 7636: 43-128 characters from the unreserved set.
VERIFIER_PATTERN = r"^[A-Za-z0-9\-._~]{43,128}$"

# OAuth error codes Google may put on the redirect (RFC 6749 4.1.2.1).
# Anything else is reported as a generic failure.
_KNOWN_REDIRECT_ERRORS = frozenset(
    {
        "access_denied",
        "invalid_request",
        "unauthorized_client",
        "unsupported_response_type",
        "invalid_scope",
        "server_error",
        "temporarily_unavailable",
        "admin_policy_enforced",
        "org_internal",
    }
)
# Token endpoint errors that mean our OAuth client is misconfigured, not that
# the user did something wrong.
_CLIENT_CONFIG_ERRORS = frozenset(
    {"invalid_client", "unauthorized_client", "redirect_uri_mismatch"}
)


# --- Errors -----------------------------------------------------------------


class OAuthError(Exception):
    """Base class. ``code`` and the message are fixed, safe text for the API response."""

    http_status = 400
    code = "OAUTH_ERROR"

    def __init__(self, message: str, *, reason: str | None = None) -> None:
        super().__init__(message)
        self.reason = reason or self.code.lower()


class OAuthNotConfiguredError(OAuthError):
    """The server has no OAuth client or state secret configured."""

    http_status = 503
    code = "OAUTH_NOT_CONFIGURED"


class OAuthStateError(OAuthError):
    """State is malformed, forged, expired or belongs to another user or redirect."""

    code = "OAUTH_INVALID_STATE"


class OAuthRedirectError(OAuthError):
    """The redirect URI is not on the allowlist."""

    code = "OAUTH_INVALID_REDIRECT_URI"


class OAuthVerifierError(OAuthError):
    """The code_verifier does not belong to this state."""

    code = "OAUTH_INVALID_VERIFIER"


class OAuthAccessDeniedError(OAuthError):
    """The user declined consent on Google's screen."""

    http_status = 403
    code = "OAUTH_ACCESS_DENIED"


class OAuthAuthorizationError(OAuthError):
    """Google redirected back with an error other than access_denied."""

    code = "OAUTH_AUTHORIZATION_FAILED"


class OAuthGrantError(OAuthError):
    """The authorization code is invalid, expired, already used or not for this verifier."""

    code = "OAUTH_INVALID_GRANT"


class OAuthScopeError(OAuthError):
    """The user did not grant a scope that Vertex AI accepts."""

    http_status = 403
    code = "OAUTH_INSUFFICIENT_SCOPE"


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
class AuthorizationStart:
    """What the client needs to send the user to Google and finish later."""

    authorization_url: str
    state: str
    code_verifier: SecretStr
    expires_in: int


@dataclass(frozen=True)
class GoogleAccessToken:
    """A short-lived access token. No refresh token is ever returned."""

    access_token: SecretStr
    expires_in: int
    scopes: tuple[str, ...]
    token_type: str = "Bearer"


@dataclass(frozen=True)
class AccessTokenInfo:
    """What Google says about a still-valid access token."""

    expires_in: int
    scopes: tuple[str, ...]


# --- PKCE and state ---------------------------------------------------------


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def generate_code_verifier() -> str:
    """A PKCE code_verifier: 64 random bytes, 86 base64url characters."""
    return secrets.token_urlsafe(64)


def code_challenge(verifier: str) -> str:
    """The S256 code_challenge for a verifier (RFC 7636 4.2)."""
    return _b64url(hashlib.sha256(verifier.encode("ascii")).digest())


def _verifier_hash(verifier: str) -> str:
    # Same transform as the challenge; Google never sees the state, so reusing it is fine.
    return code_challenge(verifier)


@dataclass(frozen=True)
class StateClaims:
    uid: str
    redirect_uri: str
    verifier_hash: str
    expires_at: int


def sign_state(claims: StateClaims, secret: SecretStr) -> str:
    """Encode and sign the state. The payload is not secret, only tamper-proof."""
    payload = {
        "v": STATE_VERSION,
        "uid": claims.uid,
        "ruri": claims.redirect_uri,
        "vh": claims.verifier_hash,
        "exp": claims.expires_at,
        "n": secrets.token_urlsafe(16),
    }
    body = _b64url(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode())
    return f"{body}.{_signature(body, secret)}"


def _signature(body: str, secret: SecretStr) -> str:
    key = secret.get_secret_value().encode()
    return _b64url(hmac.new(key, body.encode("ascii"), hashlib.sha256).digest())


def verify_state(state: str, secret: SecretStr, *, now: float | None = None) -> StateClaims:
    """Check the signature and expiry and return the claims, or raise OAuthStateError."""
    invalid = OAuthStateError("Invalid OAuth state", reason="malformed")
    body, sep, signature = state.partition(".")
    if not sep or not body or not signature:
        raise invalid
    try:
        expected = _signature(body, secret)
    except (UnicodeEncodeError, ValueError):
        raise invalid from None
    if not hmac.compare_digest(expected, signature):
        raise OAuthStateError("Invalid OAuth state", reason="bad_signature")
    try:
        payload = json.loads(_b64url_decode(body))
        claims = StateClaims(
            uid=str(payload["uid"]),
            redirect_uri=str(payload["ruri"]),
            verifier_hash=str(payload["vh"]),
            expires_at=int(payload["exp"]),
        )
        version = payload["v"]
    except (ValueError, KeyError, TypeError):
        raise invalid from None
    if version != STATE_VERSION:
        raise invalid
    if (time.time() if now is None else now) >= claims.expires_at:
        raise OAuthStateError("OAuth state has expired; start sign-in again", reason="expired")
    return claims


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
    """Starts the PKCE flow, exchanges codes and checks access tokens.

    Stateless: every method works from its arguments and configuration, so any
    Lambda instance can serve any step. Blocking (sync httpx), so call it from
    a worker thread. Pass ``http_client`` in tests (httpx.MockTransport).
    """

    def __init__(self, settings: Settings | None = None, http_client: httpx.Client | None = None):
        self._settings = settings or get_settings()
        self._http = http_client

    @property
    def _client(self) -> httpx.Client:
        return self._http or _shared_http_client()

    # Configuration ----------------------------------------------------------

    def _require_config(self) -> tuple[str, SecretStr]:
        client_id = self._settings.google_oauth_client_id
        secret = self._settings.oauth_state_secret
        if not client_id or secret is None or not self._settings.google_oauth_redirect_uris:
            raise OAuthNotConfiguredError("Google sign-in for Vertex AI is not configured")
        return client_id, secret

    def _check_redirect_uri(self, redirect_uri: str) -> None:
        # Exact string match, as Google itself does: no prefix or host-only matching.
        if redirect_uri not in self._settings.google_oauth_redirect_uris:
            raise OAuthRedirectError("Redirect URI is not allowed")

    # Step 1 -----------------------------------------------------------------

    def start(self, uid: str, redirect_uri: str) -> AuthorizationStart:
        """Create a PKCE pair and signed state, and build Google's authorization URL."""
        client_id, secret = self._require_config()
        self._check_redirect_uri(redirect_uri)
        verifier = generate_code_verifier()
        ttl = self._settings.oauth_state_ttl_seconds
        state = sign_state(
            StateClaims(
                uid=uid,
                redirect_uri=redirect_uri,
                verifier_hash=_verifier_hash(verifier),
                expires_at=int(time.time()) + ttl,
            ),
            secret,
        )
        params = {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": self._settings.google_oauth_scope,
            "state": state,
            "code_challenge": code_challenge(verifier),
            "code_challenge_method": "S256",
            # online: no refresh token. Ask only for this scope, not earlier grants.
            "access_type": "online",
            "include_granted_scopes": "false",
        }
        return AuthorizationStart(
            authorization_url=f"{AUTHORIZATION_ENDPOINT}?{urlencode(params)}",
            state=state,
            code_verifier=SecretStr(verifier),
            expires_in=ttl,
        )

    # Step 3 -----------------------------------------------------------------

    def check_callback(
        self, *, uid: str, state: str, code_verifier: str, redirect_uri: str
    ) -> None:
        """Validate the callback's state for this user, redirect URI and verifier."""
        _, secret = self._require_config()
        self._check_redirect_uri(redirect_uri)
        claims = verify_state(state, secret)
        if not hmac.compare_digest(claims.uid, uid):
            raise OAuthStateError("Invalid OAuth state", reason="uid_mismatch")
        if claims.redirect_uri != redirect_uri:
            raise OAuthStateError("Invalid OAuth state", reason="redirect_mismatch")
        if not hmac.compare_digest(claims.verifier_hash, _verifier_hash(code_verifier)):
            raise OAuthVerifierError("code_verifier does not match this sign-in")

    @staticmethod
    def raise_for_redirect_error(error: str) -> None:
        """Turn an ``error`` redirect parameter into an exception. Never echoes Google's text."""
        known = error if error in _KNOWN_REDIRECT_ERRORS else "other"
        logger.info("Google OAuth redirect error | error=%s", known)
        if error == "access_denied":
            raise OAuthAccessDeniedError("Access to Vertex AI was not granted", reason=known)
        raise OAuthAuthorizationError("Google sign-in failed; try again", reason=known)

    def exchange(
        self, *, uid: str, code: str, state: str, code_verifier: str, redirect_uri: str
    ) -> GoogleAccessToken:
        """Check the callback, then trade the authorization code for an access token."""
        self.check_callback(
            uid=uid, state=state, code_verifier=code_verifier, redirect_uri=redirect_uri
        )
        client_id = self._settings.google_oauth_client_id
        form = {
            "grant_type": "authorization_code",
            "code": code,
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "code_verifier": code_verifier,
        }
        if self._settings.google_oauth_client_secret is not None:
            form["client_secret"] = self._settings.google_oauth_client_secret.get_secret_value()
        response = self._post(TOKEN_ENDPOINT, form, step="token_exchange")

        if response.status_code != 200:
            error = _google_error(response)
            logger.info(
                "Google token exchange rejected | status=%s | error=%s",
                response.status_code,
                error,
            )
            if response.status_code >= 500:
                raise OAuthUnavailableError("Google sign-in is unavailable; try again later")
            if error in _CLIENT_CONFIG_ERRORS:
                raise OAuthNotConfiguredError(
                    "Google sign-in for Vertex AI is misconfigured", reason=error
                )
            raise OAuthGrantError(
                "Authorization code is invalid or expired; start sign-in again", reason=error
            )

        try:
            data = response.json()
            access_token = data["access_token"]
            expires_in = int(data.get("expires_in", 0))
            token_type = str(data.get("token_type", "Bearer"))
        except (ValueError, KeyError, TypeError):
            logger.warning("Google token response was malformed")
            raise OAuthUnavailableError("Google returned an unexpected response") from None
        if not isinstance(access_token, str) or not access_token or expires_in <= 0:
            logger.warning("Google token response was malformed")
            raise OAuthUnavailableError("Google returned an unexpected response")
        # Any refresh_token or id_token in the response is dropped here, unread.
        scopes = _scopes(data.get("scope"))
        if not _has_vertex_scope(scopes):
            # Granular consent lets the user untick the scope.
            raise OAuthScopeError("Vertex AI access was not granted; allow it and try again")
        return GoogleAccessToken(
            access_token=SecretStr(access_token),
            expires_in=expires_in,
            scopes=scopes,
            token_type=token_type,
        )

    # Step 4 -----------------------------------------------------------------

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
