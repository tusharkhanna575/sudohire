"""Settings validation: values from the environment are normalised or rejected early."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from core.config import Settings


def test_blank_client_id_means_not_configured():
    assert Settings(google_oauth_client_id="   ").google_oauth_client_id is None


def test_removed_oauth_settings_are_ignored(monkeypatch):
    # Old .env files may still set them; they must not break startup.
    monkeypatch.setenv("OAUTH_STATE_SECRET", "x")
    monkeypatch.setenv("GOOGLE_OAUTH_REDIRECT_URIS", "http://localhost:8501/")
    assert not hasattr(Settings(), "oauth_state_secret")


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
