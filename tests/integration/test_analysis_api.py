"""POST /api/v1/analysis through FastAPI with the provider factory overridden.

get_provider_factory is replaced with one that builds a scripted
FakeProvider, so the real route, dependencies, service and exception
handlers run, with no network calls.
"""

import logging

import pytest
from analysis_fakes import JD_TEXT, fake_factory, make_pdf, scripted_provider
from fastapi.testclient import TestClient

from core.config import Settings
from main import app
from providers.base import ProviderName
from providers.exceptions import (
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from providers.factory import ProviderFactory, get_provider_factory

URL = "/api/v1/analysis"
TOKEN = "ya29.fake-token-value"
VERTEX_HEADERS = {
    "X-Google-Access-Token": TOKEN,
    "X-Vertex-Project": "my-gcp-project",
    "X-Vertex-Location": "europe-west4",
}


@pytest.fixture
def client(fake_google):
    fake_google.add_token(TOKEN)
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def use_provider(overrides=None, seen_contexts=None):
    provider = scripted_provider(overrides)
    app.dependency_overrides[get_provider_factory] = lambda: fake_factory(provider, seen_contexts)
    return provider


def post(client, *, pdf=None, jd=JD_TEXT, provider="bedrock", headers=None, content_type=None):
    files = {"resume": ("resume.pdf", pdf or make_pdf(), content_type or "application/pdf")}
    data = {"job_description": jd, "provider": provider}
    return client.post(URL, files=files, data=data, headers=headers or {})


def test_analysis_returns_full_result(client):
    use_provider()
    response = post(client)
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    for key in (
        "job_fit",
        "skills",
        "category_scores",
        "keyword_coverage",
        "resume_profile",
        "job_profile",
        "interpretation",
        "feedback",
        "metadata",
        "privacy_notice",
    ):
        assert body[key] is not None, key
    assert "not an ATS score" in body["job_fit"]["disclaimer"]
    assert body["feedback"]["bullet_rewrites"]
    assert body["warnings"] == []


def test_vertex_credentials_come_from_headers(client):
    seen = []
    use_provider(seen_contexts=seen)
    response = post(client, provider="vertex_ai", headers=VERTEX_HEADERS)
    assert response.status_code == 200
    creds = seen[0].vertex_credentials
    assert creds.access_token.get_secret_value() == TOKEN
    assert creds.project_id == "my-gcp-project"
    assert creds.location == "europe-west4"


def test_bedrock_never_receives_user_credentials(client):
    seen = []
    use_provider(seen_contexts=seen)
    assert post(client, headers=VERTEX_HEADERS).status_code == 200
    assert seen[0].vertex_credentials is None


def test_vertex_without_token_is_401(client):
    use_provider()
    response = post(client, provider="vertex_ai")
    assert response.status_code == 401
    assert response.json()["error"] == "PROVIDER_AUTH_ERROR"


def test_token_without_project_is_400(client):
    use_provider()
    response = post(client, provider="vertex_ai", headers={"X-Google-Access-Token": TOKEN})
    assert response.status_code == 400
    assert "X-Vertex-Project" in response.json()["message"]


def test_invalid_credential_header_never_echoes_the_token(client):
    use_provider()
    headers = {**VERTEX_HEADERS, "X-Vertex-Project": "Bad_Project!"}
    response = post(client, provider="vertex_ai", headers=headers)
    assert response.status_code == 400
    assert "X-Vertex-Project" in response.json()["message"]
    assert TOKEN not in response.text


def test_disabled_provider_is_403(client):
    provider = scripted_provider()
    factory = ProviderFactory(
        {ProviderName.BEDROCK: lambda ctx: provider, ProviderName.VERTEX_AI: lambda ctx: provider},
        settings=Settings(_env_file=None, enabled_providers="vertex_ai"),
    )
    app.dependency_overrides[get_provider_factory] = lambda: factory
    response = post(client, provider="bedrock")
    assert response.status_code == 403
    assert response.json()["error"] == "PROVIDER_DISABLED"


def test_unknown_provider_is_400(client):
    use_provider()
    response = post(client, provider="openai")
    assert response.status_code == 400
    assert response.json()["error"] == "UNSUPPORTED_PROVIDER"


@pytest.mark.parametrize(
    "kwargs, status",
    [
        ({"content_type": "text/plain"}, 415),
        ({"pdf": b"not a pdf"}, 400),
        ({"jd": "too short"}, 400),
        ({"jd": "x" * 20_001}, 413),
    ],
)
def test_bad_input(client, kwargs, status):
    provider = use_provider()
    response = post(client, **kwargs)
    assert response.status_code == status
    assert response.json()["success"] is False
    assert provider.calls == []


def test_oversized_pdf_is_413(client, monkeypatch):
    from core.config import get_settings

    use_provider()
    monkeypatch.setattr(get_settings(), "max_resume_size_mb", 0)
    assert post(client).status_code == 413


def test_missing_form_field_is_422(client):
    use_provider()
    response = client.post(URL, data={"job_description": JD_TEXT, "provider": "bedrock"})
    assert response.status_code == 422


@pytest.mark.parametrize(
    "error, status, code",
    [
        (ProviderAuthError("expired"), 401, "PROVIDER_AUTH_ERROR"),
        (ProviderRateLimitError("slow down", retry_after_seconds=7), 429, "PROVIDER_RATE_LIMITED"),
    ],
)
def test_fatal_provider_errors_map_to_http_status(client, error, status, code):
    use_provider({"skills_analysis": error})
    response = post(client)
    assert response.status_code == status
    body = response.json()
    assert body["error"] == code
    assert body["provider"] == "fake"
    if status == 429:
        assert response.headers["Retry-After"] == "7"
        assert body["retryable"] is True


@pytest.mark.parametrize(
    "error, status",
    [(ProviderTimeoutError("slow"), 504), (ProviderUnavailableError("down"), 503)],
)
def test_every_stage_failing_maps_to_http_status(client, error, status):
    stages = ("resume_extraction", "jd_extraction", "skills_analysis", "resume_feedback")
    use_provider(dict.fromkeys(stages, error))
    assert post(client).status_code == status


def test_partial_failure_is_200_with_warning(client):
    use_provider({"resume_feedback": "not json"})
    response = post(client)
    assert response.status_code == 200
    body = response.json()
    assert body["feedback"] is None
    assert body["warnings"][0]["code"] == "PROVIDER_MALFORMED_OUTPUT"


def test_logs_hold_no_token_or_content(client, caplog):
    use_provider()
    with caplog.at_level(logging.DEBUG):
        post(client, provider="vertex_ai", headers=VERTEX_HEADERS)
    logged = "\n".join(r.getMessage() for r in caplog.records)
    for secret in (TOKEN, "Jane Doe", "Acme", "resume.pdf"):
        assert secret not in logged
