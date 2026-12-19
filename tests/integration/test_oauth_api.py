"""The Google OAuth routes and the analysis route's Google token check, end to end.

The real routes, dependencies, service and exception handlers run. Google is
the FakeGoogle from tests/conftest.py; the signed-in Firebase user is the
fixed test user unless a test switches users.
"""

import pytest
from analysis_fakes import JD_TEXT, fake_factory, make_pdf, scripted_provider
from fake_google_oauth import REDIRECT_URI, FakeGoogle, oauth_settings
from fastapi.testclient import TestClient

from api.dependencies import get_current_user
from core.security import AuthenticatedUser
from main import app
from providers.factory import get_provider_factory
from services.oauth_service import get_oauth_service

START = "/api/v1/auth/google/start"
CALLBACK = "/api/v1/auth/google/callback"
ANALYSIS = "/api/v1/analysis"


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def start(client, redirect_uri=REDIRECT_URI):
    return client.post(START, json={"redirect_uri": redirect_uri})


def callback(client, started, **fields):
    body = {
        "state": started["state"],
        "code_verifier": started["code_verifier"],
        "redirect_uri": REDIRECT_URI,
    }
    body.update(fields)
    return client.post(CALLBACK, json={k: v for k, v in body.items() if v is not None})


def test_full_flow_then_analysis_with_the_token(client, fake_google):
    started = start(client).json()
    assert start(client).headers["Cache-Control"] == "no-store"
    code = fake_google.authorize(started["authorization_url"])

    response = callback(client, started, code=code)
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    token = response.json()
    assert token["access_token"].startswith("ya29.")
    assert token["expires_in"] == 3599
    assert "refresh_token" not in token

    seen = []
    provider = scripted_provider()
    app.dependency_overrides[get_provider_factory] = lambda: fake_factory(
        provider, seen_contexts=seen
    )
    analysis = client.post(
        ANALYSIS,
        data={"job_description": JD_TEXT, "provider": "vertex_ai"},
        files={"resume": ("resume.pdf", make_pdf(), "application/pdf")},
        headers={
            "X-Google-Access-Token": token["access_token"],
            "X-Vertex-Project": "my-gcp-project",
        },
    )
    app.dependency_overrides.pop(get_provider_factory)
    assert analysis.status_code == 200
    creds = seen[0].vertex_credentials
    assert creds.access_token.get_secret_value() == token["access_token"]


def test_start_rejects_unlisted_redirect_uri(client):
    response = start(client, "https://evil.example/callback")
    assert response.status_code == 400
    assert response.json()["error"] == "OAUTH_INVALID_REDIRECT_URI"


def test_callback_missing_verifier_is_422(client, fake_google):
    started = start(client).json()
    code = fake_google.authorize(started["authorization_url"])
    response = callback(client, started, code=code, code_verifier=None)
    assert response.status_code == 422
    assert fake_google.requests == []


def test_callback_state_mismatch_is_400(client, fake_google):
    first = start(client).json()
    second = start(client).json()
    code = fake_google.authorize(first["authorization_url"])
    response = callback(client, first, code=code, state=second["state"])
    assert response.status_code == 400
    assert response.json()["error"] == "OAUTH_INVALID_VERIFIER"
    assert fake_google.requests == []


def test_callback_by_another_user_is_400(client, fake_google):
    started = start(client).json()
    code = fake_google.authorize(started["authorization_url"])
    signed_in = app.dependency_overrides[get_current_user]
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(uid="attacker")
    try:
        response = callback(client, started, code=code)
    finally:
        app.dependency_overrides[get_current_user] = signed_in
    assert response.status_code == 400
    assert response.json()["error"] == "OAUTH_INVALID_STATE"
    assert fake_google.requests == []


def test_callback_invalid_code_is_400(client):
    started = start(client).json()
    response = callback(client, started, code="4/forged-code")
    assert response.status_code == 400
    assert response.json()["error"] == "OAUTH_INVALID_GRANT"
    assert "4/forged-code" not in response.text


def test_callback_access_denied_is_403(client, fake_google):
    started = start(client).json()
    response = callback(client, started, error="access_denied")
    assert response.status_code == 403
    assert response.json()["error"] == "OAUTH_ACCESS_DENIED"
    assert fake_google.requests == []


def test_callback_error_with_bad_state_is_a_state_error(client):
    started = start(client).json()
    response = callback(client, started, error="access_denied", state="forged.state")
    assert response.status_code == 400
    assert response.json()["error"] == "OAUTH_INVALID_STATE"


@pytest.mark.parametrize(
    "fields",
    [
        {},  # neither code nor error
        {"code": "4/x", "error": "access_denied"},  # both
        {"error": "<script>"},  # error outside the OAuth charset
        {"code": "4/x", "error_description": "anything"},  # not accepted
    ],
)
def test_callback_malformed_body_is_422(client, fields):
    started = start(client).json()
    assert callback(client, started, **fields).status_code == 422


def test_routes_report_missing_configuration(client):
    service = FakeGoogle().service(oauth_settings(google_oauth_client_id=None))
    app.dependency_overrides[get_oauth_service] = lambda: service
    response = start(client)
    assert response.status_code == 503
    assert response.json()["error"] == "OAUTH_NOT_CONFIGURED"


# --- the analysis route's token check ---


def post_analysis(client, provider, token):
    app.dependency_overrides[get_provider_factory] = lambda: fake_factory(scripted_provider())
    try:
        return client.post(
            ANALYSIS,
            data={"job_description": JD_TEXT, "provider": provider},
            files={"resume": ("resume.pdf", make_pdf(), "application/pdf")},
            headers={"X-Google-Access-Token": token, "X-Vertex-Project": "my-gcp-project"},
        )
    finally:
        app.dependency_overrides.pop(get_provider_factory, None)


def test_invalid_google_token_is_401(client):
    response = post_analysis(client, "vertex_ai", "ya29.revoked-or-expired")
    assert response.status_code == 401
    assert response.json()["error"] == "GOOGLE_TOKEN_INVALID"
    assert 'realm="google-vertex-ai"' in response.headers["WWW-Authenticate"]
    assert "ya29.revoked-or-expired" not in response.text


def test_google_token_for_another_app_is_401(client, fake_google):
    fake_google.add_token("ya29.other", aud="999-other.apps.googleusercontent.com")
    assert post_analysis(client, "vertex_ai", "ya29.other").status_code == 401


def test_bedrock_ignores_google_headers_without_calling_google(client, fake_google):
    response = post_analysis(client, "bedrock", "ya29.whatever")
    assert response.status_code == 200
    assert fake_google.requests == []


@pytest.mark.real_auth
def test_oauth_routes_require_firebase_auth(client):
    assert start(client).status_code == 401
    response = client.post(
        CALLBACK,
        json={"state": "s", "code_verifier": "v" * 43, "redirect_uri": REDIRECT_URI, "code": "c"},
    )
    assert response.status_code == 401
