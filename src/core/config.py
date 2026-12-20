from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

#: OAuth scopes that let an access token call Vertex AI generateContent.
#: aiplatform covers Vertex AI only; cloud-platform covers all of Google Cloud.
VERTEX_AI_SCOPE = "https://www.googleapis.com/auth/aiplatform"
CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
VERTEX_ACCEPTED_SCOPES = frozenset({VERTEX_AI_SCOPE, CLOUD_PLATFORM_SCOPE})
#: Scopes that let an access token list the user's Google Cloud projects
#: (Resource Manager projects.search), for automatic Vertex AI setup.
PROJECTS_READONLY_SCOPE = "https://www.googleapis.com/auth/cloudplatformprojects.readonly"
PROJECT_LIST_SCOPES = frozenset(
    {
        PROJECTS_READONLY_SCOPE,
        "https://www.googleapis.com/auth/cloudplatformprojects",
        "https://www.googleapis.com/auth/cloud-platform.read-only",
        CLOUD_PLATFORM_SCOPE,
    }
)
KNOWN_PROVIDERS = ("vertex_ai", "bedrock")


class Settings(BaseSettings):
    """Central application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "SudoHire"
    app_version: str = "0.1.0"
    app_env: Literal["development", "testing", "production"] = "development"
    debug: bool = False

    # API
    api_v1_prefix: str = "/api/v1"

    # Logging
    log_level: str = Field(default="INFO")

    # Resume processing
    max_resume_size_mb: int = 5
    max_resume_pages: int = 20

    max_jd_length: int = 20_000

    # Firebase Authentication (who the caller is; see core.security).
    # The Firebase project id (FIREBASE_PROJECT_ID). Required to verify ID
    # tokens; without it every protected route answers 503.
    firebase_project_id: str | None = None
    # Also check revocation and disabled users with the Firebase Auth API.
    # Adds a network call per request and needs Google credentials (ADC).
    firebase_check_revoked: bool = False
    # Tolerance for clock drift when checking token iat/exp (SDK allows 0-60).
    firebase_clock_skew_seconds: int = Field(default=5, ge=0, le=60)

    # Google OAuth for Vertex AI (per-user; see services.oauth_service).
    # OAuth client of type "Web application" from the Google Cloud console.
    google_oauth_client_id: str | None = None
    google_oauth_client_secret: SecretStr | None = None
    # Exact redirect URIs the Streamlit app may use, comma-separated
    # (GOOGLE_OAUTH_REDIRECT_URIS). Each must also be registered on the client.
    google_oauth_redirect_uris: Annotated[list[str], NoDecode] = Field(default_factory=list)
    # The one scope requested. aiplatform is the narrowest scope Vertex AI
    # generateContent accepts; set cloud-platform only if Google rejects it.
    google_oauth_scope: str = VERTEX_AI_SCOPE
    # HMAC key that signs the OAuth state (OAUTH_STATE_SECRET, >= 32 chars).
    # Every Lambda instance must share it, so it comes from configuration.
    oauth_state_secret: SecretStr | None = None
    # How long a started sign-in may take before its state expires.
    oauth_state_ttl_seconds: int = Field(default=600, ge=60, le=3600)
    # Timeout for calls to Google's token and tokeninfo endpoints.
    google_oauth_http_timeout_seconds: float = Field(default=5.0, gt=0, le=15)

    # AI providers
    # Providers users may choose, comma-separated (ENABLED_PROVIDERS). The first
    # is the default. Leave bedrock out to make sure the deployment never pays
    # for Bedrock: only Vertex AI, billed to each user's own Google Cloud.
    enabled_providers: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: list(KNOWN_PROVIDERS)
    )
    # Gemini model on Vertex AI. It must be offered in the user's chosen region.
    vertex_model: str = "gemini-3.8-flash"
    # Region for automatic Vertex AI setup. "global" lets Google route the call
    # and is where the newest Gemini models are offered first.
    vertex_default_location: str = "global"
    # Automatic setup checks at most this many of the user's projects, newest first.
    vertex_setup_max_projects: int = Field(default=8, ge=1, le=20)
    # Timeout for each Google call made during automatic setup.
    vertex_setup_http_timeout_seconds: float = Field(default=5.0, gt=0, le=10)
    # Bedrock model or inference profile id (BEDROCK_MODEL). The default is
    # Claude Haiku 5.5 through the US geo inference profile; use the eu., jp.,
    # au., in., ca. or global. profile that matches the deployment region.
    bedrock_model: str = "us.anthropic.claude-haiku-5-5"
    # None: boto3 uses AWS_REGION, which Lambda sets.
    bedrock_region: str | None = None
    bedrock_connect_timeout_seconds: float = Field(default=5.0, gt=0)
    # A new JSON schema can take Bedrock up to ~90 s to compile on first use;
    # later calls reuse the cached grammar for 24 h.
    bedrock_read_timeout_seconds: float = Field(default=60.0, gt=0)
    # Constrain Bedrock replies to the prompt's JSON schema (outputConfig).
    bedrock_structured_output: bool = True

    # Analysis pipeline time budget. API Gateway REST APIs cut a synchronous
    # request at ~29 s, so the whole analysis must finish well inside that.
    analysis_time_budget_seconds: float = Field(default=25.0, gt=0, le=28)
    # Upper bound for any single LLM call; the remaining budget can lower it.
    llm_call_timeout_seconds: float = Field(default=15.0, gt=0)
    # Time kept back for the feedback call while the first LLM round runs.
    feedback_reserve_seconds: float = Field(default=9.0, ge=0)
    # Below this much remaining time an LLM call is skipped rather than started.
    min_llm_call_seconds: float = Field(default=3.0, gt=0)

    @field_validator("google_oauth_redirect_uris", mode="before")
    @classmethod
    def _split_redirect_uris(cls, value: object) -> object:
        if isinstance(value, str):
            return [uri.strip() for uri in value.split(",") if uri.strip()]
        return value

    @field_validator("enabled_providers", mode="before")
    @classmethod
    def _split_providers(cls, value: object) -> object:
        if isinstance(value, str):
            return [name.strip().lower() for name in value.split(",") if name.strip()]
        return value

    @field_validator("enabled_providers")
    @classmethod
    def _known_providers(cls, value: list[str]) -> list[str]:
        unknown = sorted(set(value) - set(KNOWN_PROVIDERS))
        if unknown:
            raise ValueError(f"unknown provider(s) in enabled_providers: {', '.join(unknown)}")
        if not value:
            raise ValueError("enabled_providers must name at least one provider")
        return list(dict.fromkeys(value))  # drop duplicates, keep order

    @field_validator(
        "google_oauth_client_id", "google_oauth_client_secret", "oauth_state_secret", mode="before"
    )
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        # An empty line copied from .env.example means "not configured".
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("google_oauth_scope")
    @classmethod
    def _vertex_scope(cls, value: str) -> str:
        if value not in VERTEX_ACCEPTED_SCOPES:
            raise ValueError("google_oauth_scope must be the aiplatform or cloud-platform scope")
        return value

    @field_validator("oauth_state_secret")
    @classmethod
    def _strong_state_secret(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and len(value.get_secret_value()) < 32:
            raise ValueError("oauth_state_secret must be at least 32 characters")
        return value


@lru_cache
def get_settings() -> Settings:
    """Return a cached application settings instance."""
    return Settings()
