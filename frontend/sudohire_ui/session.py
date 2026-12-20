"""What the app keeps in ``st.session_state``, and how sign-out clears it.

``st.session_state`` is per browser session and lives in the Streamlit
server's memory only. It is never written to disk, a cookie or the browser.
These helpers take any MutableMapping so they can be tested without
Streamlit.

The Google access token for Vertex AI is not stored here: Streamlit's own
login (st.login) holds it with the rest of the sign-in, in st.user.tokens.

Keys:
- firebase:  FirebaseSession (Firebase ID + refresh token)
- providers: (enabled provider names, default), from the API
- vertex:    VertexState (the project found for Vertex AI, and until when)
- result:    the last analysis JSON, so it survives reruns
- notice:    a one-off message to show on the next run
"""

from __future__ import annotations

import time
from collections.abc import MutableMapping
from dataclasses import dataclass
from typing import Any

from sudohire_ui.api_client import VertexSetup

K_FIREBASE = "firebase"
K_PROVIDERS = "providers"
K_VERTEX = "vertex"
K_RESULT = "result"
K_NOTICE = "notice"

#: Treat the Google token as expired a minute early, so it never runs out mid-analysis.
GOOGLE_EXPIRY_MARGIN_SECONDS = 60


@dataclass(frozen=True)
class VertexState:
    setup: VertexSetup
    project_id: str | None  # the setup's choice, or the ready project the user switched to
    expires_at: float  # when the Google access token runs out

    @classmethod
    def from_setup(cls, setup: VertexSetup, now: float | None = None) -> VertexState:
        now = time.time() if now is None else now
        return cls(setup, setup.project_id, now + setup.token_expires_in)

    def is_valid(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return now < self.expires_at - GOOGLE_EXPIRY_MARGIN_SECONDS

    def minutes_left(self, now: float | None = None) -> int:
        now = time.time() if now is None else now
        return max(0, int((self.expires_at - now) // 60))

    def with_project(self, project_id: str) -> VertexState:
        if project_id not in {p.project_id for p in self.setup.ready_projects}:
            raise ValueError("only a ready project can be chosen")
        return VertexState(self.setup, project_id, self.expires_at)


def current_vertex(state: MutableMapping[str, Any]) -> VertexState | None:
    """The stored Vertex AI setup if its token is still usable; drops an expired one."""
    vertex = state.get(K_VERTEX)
    if isinstance(vertex, VertexState) and vertex.is_valid():
        return vertex
    state.pop(K_VERTEX, None)
    return None


def clear_session(state: MutableMapping[str, Any]) -> None:
    """Forget everything this session holds: tokens, setup, result, widgets."""
    for key in list(state.keys()):
        del state[key]
