"""Firebase sign-in over the Firebase Auth REST API.

Streamlit runs Python on the server and cannot run the Firebase JS SDK, so
sign-in has two steps:

1. ``st.login()`` signs the user in to Google with OpenID Connect
   (Authorization Code flow, run server-side by Streamlit with Authlib) and
   exposes Google's ID token through ``st.user.tokens["id"]``.
2. ``FirebaseAuthClient.sign_in_with_google`` exchanges that Google ID token
   for a Firebase session with ``accounts:signInWithIdp``. The Firebase ID
   token it returns is what the sudohire API verifies (core.security).

The Firebase ID token lasts one hour. ``refresh`` swaps the refresh token for
a new one through the Secure Token API, so the user is not sent back to
Google every hour. Both tokens live only in ``st.session_state``.

The web API key goes in the ``X-Goog-Api-Key`` header rather than the
``?key=`` query string, so it never appears in a logged URL.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

SIGN_IN_URL = "https://identitytoolkit.googleapis.com/v1/accounts:signInWithIdp"
REFRESH_URL = "https://securetoken.googleapis.com/v1/token"

#: Refresh this many seconds before expiry, so a token never expires mid-request.
REFRESH_MARGIN_SECONDS = 120

# Firebase error codes that mean "sign in to Google again".
_REAUTH_CODES = {
    "INVALID_IDP_RESPONSE",
    "TOKEN_EXPIRED",
    "INVALID_REFRESH_TOKEN",
    "USER_DISABLED",
    "USER_NOT_FOUND",
    "INVALID_ID_TOKEN",
}


class FirebaseAuthError(Exception):
    """Firebase refused or could not be reached. ``code`` is Firebase's fixed code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    @property
    def needs_reauth(self) -> bool:
        return self.code in _REAUTH_CODES


@dataclass(frozen=True)
class FirebaseSession:
    """A signed-in Firebase user. Tokens are hidden from repr()."""

    uid: str
    email: str | None
    id_token: str = field(repr=False)
    refresh_token: str = field(repr=False)
    expires_at: float

    def needs_refresh(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return now >= self.expires_at - REFRESH_MARGIN_SECONDS


class FirebaseAuthClient:
    def __init__(
        self,
        api_key: str,
        *,
        timeout_seconds: float = 10.0,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._client = httpx.Client(
            timeout=timeout_seconds,
            transport=transport,
            headers={"X-Goog-Api-Key": api_key},
        )
        self._clock = clock

    def close(self) -> None:
        self._client.close()

    def sign_in_with_google(self, google_id_token: str, request_uri: str) -> FirebaseSession:
        """Exchange a Google OIDC ID token for a Firebase session."""
        body = self._post(
            SIGN_IN_URL,
            json={
                "postBody": f"id_token={google_id_token}&providerId=google.com",
                "requestUri": request_uri,
                "returnSecureToken": True,
                "returnIdpCredential": False,
            },
        )
        try:
            return FirebaseSession(
                uid=str(body["localId"]),
                email=body.get("email"),
                id_token=str(body["idToken"]),
                refresh_token=str(body["refreshToken"]),
                expires_at=self._clock() + int(body["expiresIn"]),
            )
        except (KeyError, TypeError, ValueError):
            raise FirebaseAuthError(
                "BAD_RESPONSE", "Firebase sent an unexpected response."
            ) from None

    def refresh(self, session: FirebaseSession) -> FirebaseSession:
        """A new ID token for the same user, from the refresh token."""
        body = self._post(
            REFRESH_URL,
            data={"grant_type": "refresh_token", "refresh_token": session.refresh_token},
        )
        try:
            return FirebaseSession(
                uid=str(body["user_id"]),
                email=session.email,
                id_token=str(body["id_token"]),
                refresh_token=str(body["refresh_token"]),
                expires_at=self._clock() + int(body["expires_in"]),
            )
        except (KeyError, TypeError, ValueError):
            raise FirebaseAuthError(
                "BAD_RESPONSE", "Firebase sent an unexpected response."
            ) from None

    def ensure_fresh(self, session: FirebaseSession) -> FirebaseSession:
        """The same session if still valid for a while, otherwise a refreshed one."""
        if session.needs_refresh(self._clock()):
            return self.refresh(session)
        return session

    def _post(self, url: str, **kwargs) -> dict:
        try:
            response = self._client.post(url, **kwargs)
        except httpx.HTTPError:
            raise FirebaseAuthError("NETWORK_ERROR", "Could not reach Firebase.") from None
        try:
            body = response.json()
        except ValueError:
            body = {}
        if response.is_success and isinstance(body, dict):
            return body
        raise FirebaseAuthError(firebase_error_code(body), _MESSAGES_FALLBACK)


_MESSAGES_FALLBACK = "Firebase could not sign you in."


def firebase_error_code(body: object) -> str:
    """Firebase's fixed code from an error body, e.g. 'INVALID_IDP_RESPONSE'.

    Identity Toolkit sends {"error": {"message": "CODE : detail"}}; Secure
    Token sends {"error": {"message": "CODE"}}. Only the code is kept, never
    the free-text detail.
    """
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            message = str(error.get("message") or "")
            code = message.split(":", 1)[0].strip().split(" ", 1)[0]
            if code and code.replace("_", "").isalnum() and code.upper() == code:
                return code
    return "UNKNOWN"
