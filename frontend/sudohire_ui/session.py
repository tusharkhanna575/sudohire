"""What the app keeps in ``st.session_state``, and how sign-out clears it.

``st.session_state`` is per browser session and lives in the Streamlit
server's memory only. It is never written to disk, a cookie or the browser.
These helpers take any MutableMapping so they can be tested without
Streamlit.

Keys:
- firebase:      FirebaseSession (Firebase ID + refresh token)
- google:        GoogleAccess (Google access token for Vertex AI)
- oauth_pending: PendingGoogleSignIn (PKCE verifier and state, mid-flow)
- result:        the last analysis JSON, so it survives reruns
- notice:        a one-off message to show on the next run
"""

from __future__ import annotations

import time
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from typing import Any

from sudohire_ui.oauth_handoff import OAuthHandoff

K_FIREBASE = "firebase"
K_GOOGLE = "google"
K_PENDING = "oauth_pending"
K_RESULT = "result"
K_NOTICE = "notice"

#: Treat the Google token as expired a minute early, so it never runs out mid-analysis.
GOOGLE_EXPIRY_MARGIN_SECONDS = 60


@dataclass(frozen=True)
class GoogleAccess:
    access_token: str = field(repr=False)
    expires_at: float
    scope: str

    def is_valid(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return now < self.expires_at - GOOGLE_EXPIRY_MARGIN_SECONDS

    def minutes_left(self, now: float | None = None) -> int:
        now = time.time() if now is None else now
        return max(0, int((self.expires_at - now) // 60))


@dataclass(frozen=True)
class PendingGoogleSignIn:
    """A started PKCE flow. The verifier never leaves server memory."""

    authorization_url: str = field(repr=False)
    state: str = field(repr=False)
    code_verifier: str = field(repr=False)
    expires_at: float

    def is_expired(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return now >= self.expires_at


def valid_google_access(state: MutableMapping[str, Any]) -> GoogleAccess | None:
    """The stored Google access if still usable; drops an expired one."""
    access = state.get(K_GOOGLE)
    if isinstance(access, GoogleAccess) and access.is_valid():
        return access
    state.pop(K_GOOGLE, None)
    return None


def drop_pending_sign_in(state: MutableMapping[str, Any], handoff: OAuthHandoff) -> None:
    pending = state.pop(K_PENDING, None)
    if isinstance(pending, PendingGoogleSignIn):
        handoff.cancel(pending.state)


def clear_session(state: MutableMapping[str, Any], handoff: OAuthHandoff) -> None:
    """Forget everything this session holds: tokens, verifier, result, widgets."""
    drop_pending_sign_in(state, handoff)
    for key in list(state.keys()):
        del state[key]
