"""Settings validation: values from the environment are normalised or rejected early."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from core.config import CLOUD_PLATFORM_SCOPE, VERTEX_AI_SCOPE, Settings


def test_redirect_uris_split_from_comma_separated_env(monkeypatch):
    monkeypatch.setenv(
        "GOOGLE_OAUTH_REDIRECT_URIS", " http://localhost:8501/ ,, https://app.example/cb "
    )

    assert Settings().google_oauth_redirect_uris == [
        "http://localhost:8501/",
        "https://app.example/cb",
    ]


@pytest.mark.parametrize(
    "field", ["google_oauth_client_id", "google_oauth_client_secret", "oauth_state_secret"]
)
def test_blank_secrets_mean_not_configured(field):
    assert getattr(Settings(**{field: "   "}), field) is None


@pytest.mark.parametrize("scope", [VERTEX_AI_SCOPE, CLOUD_PLATFORM_SCOPE])
def test_vertex_scopes_accepted(scope):
    assert Settings(google_oauth_scope=scope).google_oauth_scope == scope


@pytest.mark.parametrize("scope", ["openid email", "https://www.googleapis.com/auth/drive", ""])
def test_other_oauth_scopes_rejected(scope):
    with pytest.raises(ValidationError, match="aiplatform or cloud-platform"):
        Settings(google_oauth_scope=scope)


def test_short_state_secret_rejected():
    with pytest.raises(ValidationError, match="at least 32 characters"):
        Settings(oauth_state_secret="too-short")


def test_state_secret_is_hidden():
    settings = Settings(oauth_state_secret="s" * 32)

    assert "s" * 32 not in repr(settings)
    assert settings.oauth_state_secret.get_secret_value() == "s" * 32


@pytest.mark.parametrize(
    "field", ["analysis_time_budget_seconds", "llm_call_timeout_seconds", "min_llm_call_seconds"]
)
def test_timeouts_must_be_positive(field):
    with pytest.raises(ValidationError):
        Settings(**{field: 0})


def test_tests_ignore_a_local_env_file(tmp_path, monkeypatch):
    # tests/support/settings_isolation.py: a developer's .env must not change results.
    (tmp_path / ".env").write_text("DEBUG=true\nFIREBASE_PROJECT_ID=from-dotenv\n")
    monkeypatch.chdir(tmp_path)

    settings = Settings()

    assert settings.debug is False
    assert settings.firebase_project_id is None


def test_env_example_keeps_debug_off():
    example = Path(__file__).resolve().parents[2] / ".env.example"
    assert "DEBUG=false" in example.read_text().splitlines()


def test_enabled_providers_from_env(monkeypatch):
    monkeypatch.setenv("ENABLED_PROVIDERS", " Vertex_AI ,, vertex_ai ")
    assert Settings(_env_file=None).enabled_providers == ["vertex_ai"]


def test_enabled_providers_default_to_both():
    assert Settings(_env_file=None).enabled_providers == ["vertex_ai", "bedrock"]


@pytest.mark.parametrize("value", ["", "openai", "vertex_ai,gpt"])
def test_enabled_providers_rejects_unknown_or_empty(value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, enabled_providers=value)
