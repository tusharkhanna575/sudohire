
from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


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

    # AI providers
    # Gemini model on Vertex AI. It must be offered in the user's chosen region.
    vertex_model: str = "gemini-3.8-flash"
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


@lru_cache
def get_settings() -> Settings:
    """Return a cached application settings instance."""
    return Settings()


