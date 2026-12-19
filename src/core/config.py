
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


@lru_cache
def get_settings() -> Settings:
    """Return a cached application settings instance."""
    return Settings()


