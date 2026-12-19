"""Hands Google's OAuth redirect back to the Streamlit session that started it.

The problem: Streamlit keeps ``st.session_state`` per browser connection.
When Google redirects to ``SUDOHIRE_APP_URL?code=...&state=...`` the browser
loads the app again, which is a brand-new session that knows neither the PKCE
verifier nor the Firebase ID token needed to finish the sign-in.

The fix: the consent page opens in a new tab, so the original session (which
holds the verifier, the state and the Firebase token) stays alive. The new
tab drops ``code`` (or ``error``) into this store under the state and tells
the user to go back. The original session polls the store, takes the code
and finishes the flow with POST /auth/google/callback.

What the store holds and for how long:
- Only states that a session registered when it started a sign-in. Anything
  else is refused, so the store cannot be filled from outside.
- Keys are SHA-256 hashes of the state; the state itself is not kept.
- The authorization code waits here until taken once, at most until the
  sign-in attempt expires (the API's state TTL, 10 minutes by default). A
  code is useless without the verifier, which never leaves the session.

It is process memory (one Streamlit server process), not a database. Several
server replicas would need sticky sessions or a shared store.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

MAX_PENDING = 1000


@dataclass(frozen=True)
class OAuthRedirect:
    """What Google put on the redirect. Exactly one of code and error is set."""

    code: str | None = field(default=None, repr=False)
    error: str | None = None


@dataclass
class _Entry:
    expires_at: float
    redirect: OAuthRedirect | None = None


class OAuthHandoff:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._entries: dict[str, _Entry] = {}
        self._lock = threading.Lock()
        self._clock = clock

    def register(self, state: str, ttl_seconds: float) -> None:
        """Expect a redirect carrying this state within ttl_seconds."""
        with self._lock:
            self._purge()
            if len(self._entries) >= MAX_PENDING:
                raise RuntimeError("Too many Google sign-ins in progress; try again shortly.")
            self._entries[_key(state)] = _Entry(expires_at=self._clock() + ttl_seconds)

    def deliver(self, state: str, *, code: str | None = None, error: str | None = None) -> bool:
        """Store the redirect for a registered state. False if unknown, expired or used."""
        if (code is None) == (error is None):
            return False
        with self._lock:
            self._purge()
            entry = self._entries.get(_key(state))
            if entry is None or entry.redirect is not None:
                return False
            entry.redirect = OAuthRedirect(code=code, error=error)
            return True

    def take(self, state: str) -> OAuthRedirect | None:
        """The delivered redirect, once. None while still waiting."""
        with self._lock:
            self._purge()
            key = _key(state)
            entry = self._entries.get(key)
            if entry is None or entry.redirect is None:
                return None
            del self._entries[key]
            return entry.redirect

    def is_pending(self, state: str) -> bool:
        with self._lock:
            self._purge()
            return _key(state) in self._entries

    def cancel(self, state: str) -> None:
        with self._lock:
            self._entries.pop(_key(state), None)

    def __len__(self) -> int:
        with self._lock:
            self._purge()
            return len(self._entries)

    def _purge(self) -> None:
        now = self._clock()
        for key in [k for k, e in self._entries.items() if e.expires_at <= now]:
            del self._entries[key]


def _key(state: str) -> str:
    return hashlib.sha256(state.encode("utf-8")).hexdigest()
