"""Why a Google sign-in can arrive without the access token Vertex AI needs.

Streamlit leaves the token out of ``st.user.tokens`` without raising, for
three reasons that need three different fixes.
"""

from __future__ import annotations

NOT_EXPOSED = "not_exposed"
OLD_SIGN_IN = "old_sign_in"
COOKIE_LIMIT = "cookie_limit"

MISSING_ACCESS_MESSAGES = {
    NOT_EXPOSED: (
        "Vertex AI is unavailable because `.streamlit/secrets.toml` is out of date: "
        'expose_tokens does not include "access". Signing in again will not help yet. '
        "From the repo root, run `python scripts/setup_local.py`, restart Streamlit, "
        "then sign out and in again."
    ),
    OLD_SIGN_IN: (
        "The sign-in settings changed after you signed in. Sign in again so sudohire can "
        "use Vertex AI in your Google Cloud."
    ),
    COOKIE_LIMIT: (
        "Streamlit did not keep Google's access token for this sign-in, most likely because "
        "the sign-in cookies were too large (its log then says \"The access token isn't "
        'stored for this login"). Stop Streamlit, start it with '
        "`WEBSOCKETS_MAX_LINE_LENGTH=16384 streamlit run app.py`, then sign out and in again."
    ),
}


def missing_access_reason(
    expose_tokens: object, signed_in_at: object, config_changed_at: float | None
) -> str:
    """Pick the cause from the config, the ID token's ``iat`` and secrets.toml's mtime."""
    exposed = [expose_tokens] if isinstance(expose_tokens, str) else expose_tokens or []
    if "access" not in exposed:
        return NOT_EXPOSED
    if (
        isinstance(signed_in_at, (int, float))
        and config_changed_at is not None
        and signed_in_at > config_changed_at
    ):
        return COOKIE_LIMIT
    return OLD_SIGN_IN
