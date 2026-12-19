"""Request and response bodies for the Google OAuth (Vertex AI) routes.

Field limits stop oversized or malformed input before it reaches the service.
Secret-bearing response fields are plain strings because the client must read
them; they are only ever sent to the Streamlit server, never logged.
"""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from services.oauth_service import VERIFIER_PATTERN

_STATE_MAX = 2048
_URI_MAX = 512


class OAuthStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    redirect_uri: str = Field(
        min_length=1,
        max_length=_URI_MAX,
        description="Where Google sends the user back; must be on the server's allowlist",
    )


class OAuthStartResponse(BaseModel):
    authorization_url: str = Field(description="Send the user's browser here")
    state: str = Field(description="Keep in server-side session; compare on callback")
    code_verifier: str = Field(
        description="PKCE verifier. Keep in server-side session only; never send to the browser"
    )
    expires_in: int = Field(description="Seconds until this sign-in attempt expires")


class OAuthCallbackRequest(BaseModel):
    """What Google put on the redirect, plus the verifier the client kept.

    Exactly one of ``code`` and ``error`` must be set. ``error_description``
    from Google is deliberately not accepted: it is never shown or logged.
    """

    model_config = ConfigDict(extra="forbid")

    state: str = Field(min_length=1, max_length=_STATE_MAX)
    code_verifier: str = Field(pattern=VERIFIER_PATTERN)
    redirect_uri: str = Field(min_length=1, max_length=_URI_MAX)
    code: str | None = Field(default=None, min_length=1, max_length=2048)
    error: str | None = Field(default=None, pattern=r"^[a-z_]{1,64}$")

    @model_validator(mode="after")
    def _code_xor_error(self) -> "OAuthCallbackRequest":
        if (self.code is None) == (self.error is None):
            raise ValueError("send exactly one of code or error")
        return self


class OAuthTokenResponse(BaseModel):
    access_token: str = Field(
        description="Google access token. Keep in server-side session memory until it expires"
    )
    token_type: str = "Bearer"
    expires_in: int = Field(description="Seconds until the token expires (about 3600)")
    scope: str = Field(description="Space-separated scopes Google granted")
