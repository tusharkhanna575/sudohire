"""The HTTP contract the frontend (and any other client) relies on.

- Route inventory: the public surface changes only on purpose.
- Every error, whatever raised it, uses the same JSON envelope
  (schemas.common.ErrorResponse) and never echoes internal detail.
- Each route's success body validates against its declared response model,
  and the OpenAPI document advertises that model.
"""

import pytest
from analysis_fakes import JD_TEXT, fake_factory, make_pdf, scripted_provider
from fake_google_oauth import REDIRECT_URI, oauth_settings
from fastapi.testclient import TestClient
from pdfs import image_only_pdf

from api.dependencies import get_analysis_service
from main import app
from providers.exceptions import ProviderMalformedOutputError, ProviderTimeoutError
from providers.factory import get_provider_factory
from schemas.analysis import AnalysisResponse
from schemas.common import ErrorResponse
from schemas.job_description import JobDescriptionResponse
from schemas.oauth import OAuthStartResponse, OAuthTokenResponse
from schemas.providers import ProvidersResponse, VertexSetupResponse
from schemas.resume import ResumeExtractionResponse
from services.oauth_service import get_oauth_service

PREFIX = "/api/v1"

EXPECTED_ROUTES = {
    ("GET", "/api/v1/health"),
    ("POST", "/api/v1/resumes/extract"),
    ("POST", "/api/v1/job-descriptions/parse"),
    ("POST", "/api/v1/analysis"),
    ("POST", "/api/v1/auth/google/start"),
    ("POST", "/api/v1/auth/google/callback"),
    ("GET", "/api/v1/providers"),
    ("POST", "/api/v1/providers/vertex_ai/setup"),
}

RESPONSE_MODELS = {
    ("POST", "/api/v1/resumes/extract"): ResumeExtractionResponse,
    ("POST", "/api/v1/job-descriptions/parse"): JobDescriptionResponse,
    ("POST", "/api/v1/analysis"): AnalysisResponse,
    ("POST", "/api/v1/auth/google/start"): OAuthStartResponse,
    ("POST", "/api/v1/auth/google/callback"): OAuthTokenResponse,
    ("GET", "/api/v1/providers"): ProvidersResponse,
    ("POST", "/api/v1/providers/vertex_ai/setup"): VertexSetupResponse,
}


def analyze(client, *, provider="bedrock", pdf=None, content_type="application/pdf"):
    return client.post(
        f"{PREFIX}/analysis",
        files={"resume": ("resume.pdf", pdf or make_pdf(), content_type)},
        data={"job_description": JD_TEXT, "provider": provider},
    )


def use_provider(overrides=None):
    provider = scripted_provider(overrides)
    app.dependency_overrides[get_provider_factory] = lambda: fake_factory(provider)


def assert_error_envelope(response, status, code=None):
    assert response.status_code == status
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    error = ErrorResponse.model_validate(body)
    assert error.success is False
    assert error.error and error.message
    if code is not None:
        assert error.error == code
    return body


# --- route inventory ---------------------------------------------------------


def test_route_inventory_is_stable():
    routes = {
        (method.upper(), path)
        for path, operations in app.openapi()["paths"].items()
        for method in operations
    }
    assert routes == EXPECTED_ROUTES


def test_every_route_but_health_requires_auth_in_openapi():
    paths = app.openapi()["paths"]
    for method, path in EXPECTED_ROUTES:
        operation = paths[path][method.lower()]
        if path.endswith("/health"):
            assert "security" not in operation
        else:
            assert operation.get("security"), f"{method} {path} is not marked as authenticated"


@pytest.mark.parametrize(("method", "path"), sorted(RESPONSE_MODELS))
def test_openapi_advertises_the_response_model(method, path):
    operation = app.openapi()["paths"][path][method.lower()]
    schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
    assert schema["$ref"].rsplit("/", 1)[-1] == RESPONSE_MODELS[(method, path)].__name__


# --- error envelope ----------------------------------------------------------


def test_validation_error_envelope(api_client):
    body = assert_error_envelope(
        api_client.post(f"{PREFIX}/job-descriptions/parse", json={}), 422, "VALIDATION_ERROR"
    )
    assert "detail" not in body


def test_http_error_envelopes(api_client):
    assert_error_envelope(api_client.get(f"{PREFIX}/nope"), 404, "HTTP_ERROR")
    assert_error_envelope(api_client.post(f"{PREFIX}/health"), 405, "HTTP_ERROR")
    use_provider()
    assert_error_envelope(analyze(api_client, content_type="text/plain"), 415, "HTTP_ERROR")


def test_invalid_input_envelopes(api_client):
    use_provider()
    assert_error_envelope(analyze(api_client, provider="openai"), 400, "UNSUPPORTED_PROVIDER")
    assert_error_envelope(analyze(api_client, pdf=image_only_pdf()), 400, "INVALID_INPUT")


@pytest.mark.real_auth
def test_missing_firebase_token_envelope(api_client):
    response = analyze(api_client)
    assert_error_envelope(response, 401, "HTTP_ERROR")
    assert 'realm="sudohire"' in response.headers["WWW-Authenticate"]


def test_invalid_google_token_envelope(api_client):
    use_provider()
    response = api_client.post(
        f"{PREFIX}/analysis",
        files={"resume": ("resume.pdf", make_pdf(), "application/pdf")},
        data={"job_description": JD_TEXT, "provider": "vertex_ai"},
        headers={"X-Google-Access-Token": "ya29.unknown", "X-Vertex-Project": "my-gcp-project"},
    )
    assert_error_envelope(response, 401, "GOOGLE_TOKEN_INVALID")
    assert 'realm="google-vertex-ai"' in response.headers["WWW-Authenticate"]


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (ProviderTimeoutError("bedrock"), 504, "PROVIDER_TIMEOUT"),
        (ProviderMalformedOutputError("bedrock"), 502, "PROVIDER_MALFORMED_OUTPUT"),
    ],
)
def test_provider_error_envelope_adds_provider_and_retryable(api_client, error, status, code):
    stages = ("resume_extraction", "jd_extraction", "skills_analysis", "resume_feedback")
    use_provider(dict.fromkeys(stages, error))
    body = assert_error_envelope(analyze(api_client), status, code)
    assert body["provider"] == "fake"  # the scripted FakeProvider
    assert isinstance(body["retryable"], bool)


def test_unhandled_error_envelope_hides_the_exception():
    def explode():
        raise RuntimeError("secret internal detail")

    app.dependency_overrides[get_analysis_service] = explode
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            body = assert_error_envelope(analyze(client), 500, "INTERNAL_SERVER_ERROR")
    finally:
        app.dependency_overrides.pop(get_analysis_service, None)
    assert "secret" not in str(body)


# --- success bodies ----------------------------------------------------------


def test_health_body(api_client):
    assert api_client.get(f"{PREFIX}/health").json() == {
        "success": True,
        "status": "healthy",
        "service": "sudohire",
    }


def test_resume_extract_body(api_client):
    response = api_client.post(
        f"{PREFIX}/resumes/extract",
        files={"file": ("resume.pdf", make_pdf(), "application/pdf")},
    )
    assert response.status_code == 200
    ResumeExtractionResponse.model_validate(response.json())


def test_job_description_body(api_client):
    response = api_client.post(f"{PREFIX}/job-descriptions/parse", json={"text": JD_TEXT})
    assert response.status_code == 200
    JobDescriptionResponse.model_validate(response.json())


def test_analysis_body(api_client):
    use_provider()
    response = analyze(api_client)
    assert response.status_code == 200
    result = AnalysisResponse.model_validate(response.json())
    assert result.success is True
    # The estimate is never presented as an ATS score.
    assert not any("ats" in key.lower().split("_") for key in response.json()["job_fit"])


def test_oauth_bodies(api_client, fake_google):
    app.dependency_overrides[get_oauth_service] = lambda: fake_google.service(oauth_settings())
    started = api_client.post(f"{PREFIX}/auth/google/start", json={"redirect_uri": REDIRECT_URI})
    assert started.status_code == 200
    start = OAuthStartResponse.model_validate(started.json())

    code = fake_google.authorize(start.authorization_url)
    finished = api_client.post(
        f"{PREFIX}/auth/google/callback",
        json={
            "state": start.state,
            "code_verifier": start.code_verifier,
            "redirect_uri": REDIRECT_URI,
            "code": code,
        },
    )
    assert finished.status_code == 200
    token = OAuthTokenResponse.model_validate(finished.json())
    assert "refresh_token" not in finished.json()
    assert token.token_type == "Bearer"
