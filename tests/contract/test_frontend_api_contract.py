"""The Streamlit frontend's API client against the real FastAPI app.

Unit tests of SudohireApiClient use hand-written responses; these run its
requests through the actual routes (in-process, via TestClient), so a change
to a route, header or response field that breaks the frontend fails here.
"""

import httpx
import pytest
from analysis_fakes import JD_TEXT, fake_factory, make_pdf, scripted_provider
from fake_google_oauth import oauth_settings
from fastapi.testclient import TestClient

from api import dependencies
from core.config import PROJECTS_READONLY_SCOPE, VERTEX_AI_SCOPE
from core.security import AuthenticationError
from main import app
from providers.factory import get_provider_factory
from services.vertex_setup_service import get_vertex_setup_service
from sudohire_ui.api_client import ApiError, SudohireApiClient, VertexAccess

pytestmark = pytest.mark.frontend


@pytest.fixture
def ui_client():
    """SudohireApiClient whose transport forwards every request to the app."""
    with TestClient(app) as backend:

        def forward(request: httpx.Request) -> httpx.Response:
            reply = backend.request(
                request.method,
                request.url.path,
                headers={k: v for k, v in request.headers.items() if k.lower() != "host"},
                content=request.read(),
            )
            return httpx.Response(reply.status_code, headers=reply.headers, content=reply.content)

        client = SudohireApiClient("http://api.test", transport=httpx.MockTransport(forward))
        yield client
        client.close()
    app.dependency_overrides.clear()


def use_provider(seen=None):
    provider = scripted_provider()
    app.dependency_overrides[get_provider_factory] = lambda: fake_factory(provider, seen)


def test_health(ui_client):
    assert ui_client.health()["status"] == "healthy"


def test_bedrock_analysis_round_trip(ui_client):
    use_provider()
    result = ui_client.analyze(
        "firebase-id-token",
        resume_bytes=make_pdf(),
        filename="resume.pdf",
        job_description=JD_TEXT,
        provider="bedrock",
    )
    # The fields the dashboard reads.
    assert result["success"] is True
    for key in ("job_fit", "skills", "category_scores", "feedback", "warnings", "metadata"):
        assert key in result
    assert result["privacy_notice"]


def test_vertex_setup_then_analysis_with_the_sign_in_token(ui_client, fake_google):
    app.dependency_overrides[get_vertex_setup_service] = lambda: fake_google.setup_service(
        oauth_settings()
    )
    token = fake_google.add_token(
        "ya29.from-sign-in", scope=f"openid email {VERTEX_AI_SCOPE} {PROJECTS_READONLY_SCOPE}"
    )
    fake_google.add_project("my-gcp-project", "2026-01-01T00:00:00Z")
    assert ui_client.providers("firebase-id-token")[0] == ["vertex_ai", "bedrock"]
    setup = ui_client.setup_vertex("firebase-id-token", token)
    assert (setup.project_id, setup.location) == ("my-gcp-project", "global")

    seen = []
    use_provider(seen)
    result = ui_client.analyze(
        "firebase-id-token",
        resume_bytes=make_pdf(),
        filename="resume.pdf",
        job_description=JD_TEXT,
        provider="vertex_ai",
        vertex=VertexAccess(token, setup.project_id, setup.location),
    )

    assert result["success"] is True
    context = seen[0]
    assert context.vertex_credentials.access_token.get_secret_value() == token
    assert context.vertex_credentials.location == "global"
    assert context.vertex_credentials.project_id == "my-gcp-project"


def test_expired_google_token_maps_to_google_error_not_firebase(ui_client):
    use_provider()
    with pytest.raises(ApiError) as caught:
        ui_client.analyze(
            "firebase-id-token",
            resume_bytes=make_pdf(),
            filename="resume.pdf",
            job_description=JD_TEXT,
            provider="vertex_ai",
            vertex=VertexAccess("ya29.expired", "my-gcp-project", "us-central1"),
        )
    assert caught.value.status == 401
    assert caught.value.code == "GOOGLE_TOKEN_INVALID"
    assert caught.value.firebase_auth_failed is False


@pytest.mark.real_auth
def test_rejected_firebase_token_is_flagged_for_sign_out(ui_client, monkeypatch):
    def reject(id_token, settings=None):
        raise AuthenticationError("expired", "Token has expired")

    monkeypatch.setattr(dependencies, "verify_firebase_token", reject)
    with pytest.raises(ApiError) as caught:
        ui_client.providers("expired-firebase-token")
    assert caught.value.status == 401
    assert caught.value.firebase_auth_failed is True


def test_invalid_document_message_reaches_the_ui(ui_client):
    use_provider()
    with pytest.raises(ApiError) as caught:
        ui_client.analyze(
            "firebase-id-token",
            resume_bytes=b"%PDF-1.7 broken",
            filename="resume.pdf",
            job_description=JD_TEXT,
            provider="bedrock",
        )
    assert caught.value.status == 400
    assert caught.value.code == "INVALID_INPUT"
    assert caught.value.message
