"""Google OAuth (Authorization Code + PKCE) for the user's own Vertex AI access.

Both routes need a verified Firebase ID token (main.py adds get_current_user
to this router), and the OAuth state is bound to that user's uid.

    POST /api/v1/auth/google/start     -> authorization URL, state, code_verifier
    POST /api/v1/auth/google/callback  -> access token (code) or an error (error)

The flow and why it keeps no server-side state are described in
services.oauth_service. Responses carry no-store so no cache keeps a verifier
or token.

Errors (body: {"success": false, "error": <code>, "message": ...}):
- 400 OAUTH_INVALID_REDIRECT_URI, OAUTH_INVALID_STATE (bad signature, expired,
  other user, other redirect URI), OAUTH_INVALID_VERIFIER,
  OAUTH_INVALID_GRANT (bad, expired or reused code), OAUTH_AUTHORIZATION_FAILED
- 403 OAUTH_ACCESS_DENIED (user declined), OAUTH_INSUFFICIENT_SCOPE
- 422 missing or malformed field (for example no code_verifier)
- 503 OAUTH_NOT_CONFIGURED, OAUTH_UNAVAILABLE (Google unreachable)
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Response
from fastapi.concurrency import run_in_threadpool

from api.dependencies import CurrentUser
from schemas.oauth import (
    OAuthCallbackRequest,
    OAuthStartRequest,
    OAuthStartResponse,
    OAuthTokenResponse,
)
from services.oauth_service import GoogleOAuthService, get_oauth_service

router = APIRouter(prefix="/auth/google", tags=["Google OAuth"])

OAuthService = Annotated[GoogleOAuthService, Depends(get_oauth_service)]


def _no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"


@router.post("/start", response_model=OAuthStartResponse)
def start_google_oauth(
    body: OAuthStartRequest, user: CurrentUser, oauth: OAuthService, response: Response
) -> OAuthStartResponse:
    """Begin Google sign-in for Vertex AI. No network call, so a plain def is fine."""
    _no_store(response)
    started = oauth.start(user.uid, body.redirect_uri)
    return OAuthStartResponse(
        authorization_url=started.authorization_url,
        state=started.state,
        code_verifier=started.code_verifier.get_secret_value(),
        expires_in=started.expires_in,
    )


@router.post("/callback", response_model=OAuthTokenResponse)
async def finish_google_oauth(
    body: OAuthCallbackRequest, user: CurrentUser, oauth: OAuthService, response: Response
) -> OAuthTokenResponse:
    """Finish Google sign-in: validate state, then exchange the code for a token."""
    _no_store(response)
    if body.error is not None:
        # Check the state even for an error, so a forged redirect gets a state error.
        oauth.check_callback(
            uid=user.uid,
            state=body.state,
            code_verifier=body.code_verifier,
            redirect_uri=body.redirect_uri,
        )
        oauth.raise_for_redirect_error(body.error)
    token = await run_in_threadpool(
        oauth.exchange,
        uid=user.uid,
        code=body.code,
        state=body.state,
        code_verifier=body.code_verifier,
        redirect_uri=body.redirect_uri,
    )
    return OAuthTokenResponse(
        access_token=token.access_token.get_secret_value(),
        token_type=token.token_type,
        expires_in=token.expires_in,
        scope=" ".join(token.scopes),
    )
