"""Authentication through the real app: which routes need a Firebase ID token.

Marked real_auth, so the real get_current_user runs. verify_firebase_token is
replaced (no Firebase SDK, no network), and the provider factory is
overridden as in test_analysis_api.
"""

import logging

import pytest
from analysis_fakes import JD_TEXT, fake_factory, make_pdf, scripted_provider
from fastapi.testclient import TestClient

from api import dependencies
from core.security import AuthenticatedUser, AuthenticationError, AuthUnavailableError
from main import app
from providers.factory import get_provider_factory

pytestmark = pytest.mark.real_auth

PREFIX = "/api/v1"
TOKEN = "eyJhbGciOiJSUzI1NiJ9.fake-firebase-id-token.signature"
USER = AuthenticatedUser(uid="uid-1", email="jane@example.com", email_verified=True)


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def verifier(monkeypatch):
    """Replace token verification; tests set .result or .error."""

    class Verifier:
        def __init__(self):
            self.result = USER
            self.error = None
            self.seen: list[str] = []

        def __call__(self, id_token, settings=None):
            self.seen.append(id_token)
            if self.error is not None:
                raise self.error
            return self.result

    fake = Verifier()
    monkeypatch.setattr(dependencies, "verify_firebase_token", fake)
    return fake


def bearer(token=TOKEN):
    return {"Authorization": f"Bearer {token}"}


def post_analysis(client, headers):
    provider = scripted_provider()
    app.dependency_overrides[get_provider_factory] = lambda: fake_factory(provider)
    files = {"resume": ("resume.pdf", make_pdf(), "application/pdf")}
    data = {"job_description": JD_TEXT, "provider": "bedrock"}
    return client.post(f"{PREFIX}/analysis", files=files, data=data, headers=headers)


def test_health_is_public(client, verifier):
    response = client.get(f"{PREFIX}/health")
    assert response.status_code == 200
    assert verifier.seen == []


@pytest.mark.parametrize(
    "path",
    ["/analysis", "/resumes/extract", "/job-descriptions/parse"],
)
def test_protected_routes_reject_missing_token(client, verifier, path):
    response = client.post(f"{PREFIX}{path}")
    # 401 comes before body validation, so an empty request still gets 401, not 422.
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == 'Bearer realm="sudohire"'
    assert response.json() == {
        "success": False,
        "error": "HTTP_ERROR",
        "message": "Authentication required",
    }
    assert verifier.seen == []


@pytest.mark.parametrize(
    "headers",
    [
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": "Bearer"},
        {"Authorization": TOKEN},
    ],
)
def test_malformed_authorization_header_is_401(client, verifier, headers):
    response = post_analysis(client, headers)
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"].startswith("Bearer")
    assert verifier.seen == []


@pytest.mark.parametrize(
    ("reason", "message"),
    [
        ("invalid", "Invalid authentication token"),
        ("expired", "Token has expired"),
        ("revoked", "Token has been revoked"),
        ("disabled", "User account is disabled"),
    ],
)
def test_rejected_token_is_401_invalid_token(client, verifier, caplog, reason, message):
    verifier.error = AuthenticationError(reason, message)
    with caplog.at_level(logging.DEBUG):
        response = post_analysis(client, bearer())
    assert response.status_code == 401
    challenge = response.headers["WWW-Authenticate"]
    assert challenge.startswith('Bearer realm="sudohire", error="invalid_token"')
    assert message in challenge
    assert response.json()["message"] == message
    assert TOKEN not in caplog.text
    assert TOKEN not in response.text
    assert f"reason={reason}" in caplog.text


def test_verification_outage_is_503(client, verifier, caplog):
    verifier.error = AuthUnavailableError("Authentication service unavailable")
    with caplog.at_level(logging.DEBUG):
        response = post_analysis(client, bearer())
    assert response.status_code == 503
    assert "WWW-Authenticate" not in response.headers
    assert TOKEN not in caplog.text


def test_valid_token_reaches_analysis(client, verifier):
    response = post_analysis(client, bearer())
    assert response.status_code == 200
    assert response.json()["success"] is True
    assert verifier.seen == [TOKEN]


def test_valid_token_reaches_job_description_parse(client, verifier):
    response = client.post(
        f"{PREFIX}/job-descriptions/parse",
        json={"job_description": JD_TEXT},
        headers=bearer(),
    )
    assert response.status_code != 401
    assert verifier.seen == [TOKEN]


def test_firebase_token_is_not_used_as_vertex_credentials(client, verifier):
    # Signing in grants no Vertex AI access. With the real provider factory and
    # no Google OAuth headers, Vertex is refused before any network call; the
    # Firebase ID token is never passed on as a Vertex credential.
    files = {"resume": ("resume.pdf", make_pdf(), "application/pdf")}
    data = {"job_description": JD_TEXT, "provider": "vertex_ai"}
    response = client.post(f"{PREFIX}/analysis", files=files, data=data, headers=bearer())
    assert response.status_code == 401
    assert response.json()["error"] == "PROVIDER_AUTH_ERROR"
    assert verifier.seen == [TOKEN]


def test_dependency_override_replaces_auth(client):
    app.dependency_overrides[dependencies.get_current_user] = lambda: USER
    response = post_analysis(client, {})
    assert response.status_code == 200


def test_openapi_declares_bearer_scheme(client):
    schema = client.get("/openapi.json").json()
    assert "FirebaseIdToken" in schema["components"]["securitySchemes"]
    assert "security" not in schema["paths"][f"{PREFIX}/health"]["get"]
    assert schema["paths"][f"{PREFIX}/analysis"]["post"]["security"] == [{"FirebaseIdToken": []}]
