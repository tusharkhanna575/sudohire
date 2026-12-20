"""Frontend configuration, read from environment variables.

Secrets for st.login (OAuth client secret, cookie secret) live in
.streamlit/secrets.toml because Streamlit reads them from there. Everything
here is non-secret: URLs, the Firebase web API key (a public project
identifier) and limits that mirror the API's own.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class ConfigError(ValueError):
    """A required setting is missing or invalid. The message names the variable only."""


@dataclass(frozen=True)
class FrontendConfig:
    api_base_url: str
    app_url: str
    firebase_api_key: str
    firebase_project_id: str
    api_timeout_seconds: float = 40.0
    max_resume_size_mb: int = 5
    max_jd_length: int = 20_000
    vertex_default_location: str = "us-central1"
    # How often the status badge pings /health; 0 checks once per page load.
    health_poll_seconds: int = 15

    @property
    def max_resume_bytes(self) -> int:
        return self.max_resume_size_mb * 1024 * 1024

    @property
    def oauth_redirect_uri(self) -> str:
        """The Vertex AI sign-in returns here: the app's own root URL."""
        return self.app_url

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> FrontendConfig:
        env = os.environ if env is None else env

        def required(name: str) -> str:
            value = env.get(name, "").strip()
            if not value:
                raise ConfigError(f"{name} is not set")
            return value

        def number(name: str, default: float, cast: type, low: float, high: float):
            raw = env.get(name, "").strip()
            if not raw:
                return default
            try:
                value = cast(raw)
            except ValueError:
                raise ConfigError(f"{name} must be a number") from None
            if not low <= value <= high:
                raise ConfigError(f"{name} must be between {low} and {high}")
            return value

        api_base_url = _check_url("SUDOHIRE_API_BASE_URL", required("SUDOHIRE_API_BASE_URL"))
        app_url = _check_url("SUDOHIRE_APP_URL", required("SUDOHIRE_APP_URL"))
        return cls(
            api_base_url=api_base_url.rstrip("/"),
            app_url=app_url,
            firebase_api_key=required("FIREBASE_API_KEY"),
            firebase_project_id=required("FIREBASE_PROJECT_ID"),
            api_timeout_seconds=number("SUDOHIRE_API_TIMEOUT_SECONDS", 40.0, float, 5, 120),
            max_resume_size_mb=number("MAX_RESUME_SIZE_MB", 5, int, 1, 50),
            max_jd_length=number("MAX_JD_LENGTH", 20_000, int, 1_000, 200_000),
            health_poll_seconds=number("HEALTH_POLL_SECONDS", 15, int, 0, 300),
            vertex_default_location=env.get("VERTEX_DEFAULT_LOCATION", "").strip() or "us-central1",
        )


def _check_url(name: str, value: str) -> str:
    """HTTPS everywhere except localhost, so tokens never cross the network in clear."""
    parts = urlsplit(value)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ConfigError(f"{name} must be an http(s) URL")
    if parts.scheme == "http" and parts.hostname not in _LOCAL_HOSTS:
        raise ConfigError(f"{name} must use https unless it points at localhost")
    if parts.query or parts.fragment or parts.username or parts.password:
        raise ConfigError(f"{name} must not contain credentials, a query or a fragment")
    return value
