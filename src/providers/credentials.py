"""Per-request credentials for providers that act as the signed-in user.

Vertex AI runs in the user's own Google Cloud project with the user's
access token (from their Google sign-in, checked by services.oauth_service). It is held in a
pydantic SecretStr, so repr(), str() and model_dump_json() show asterisks,
and the object lives only as long as the request that created it.

Bedrock needs no user credentials: it runs with the Lambda's IAM role.
"""

import re

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

# Google Cloud project IDs: 6-30 chars, lowercase letters, digits, hyphens,
# start with a letter, not end with a hyphen.
_PROJECT_ID_PATTERN = r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$"
PROJECT_ID_PATTERN = re.compile(_PROJECT_ID_PATTERN)
_LOCATION_PATTERN = r"^[a-z]+(?:-[a-z0-9]+)+$|^global$"


class VertexCredentials(BaseModel):
    """The user's short-lived Google access token and the project to bill."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    access_token: SecretStr
    project_id: str = Field(pattern=_PROJECT_ID_PATTERN)
    location: str = Field(default="us-central1", pattern=_LOCATION_PATTERN)

    @field_validator("access_token")
    @classmethod
    def _token_not_blank(cls, value: SecretStr) -> SecretStr:
        token = value.get_secret_value()
        if not token.strip() or any(ch.isspace() for ch in token):
            raise ValueError("access token must be a non-empty string without whitespace")
        return value
