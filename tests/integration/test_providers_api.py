"""GET /providers and POST /providers/vertex_ai/setup over the real app and FakeGoogle."""

import json

import httpx
import pytest
from fake_google_oauth import google_error

from core.config import (
    CLOUD_PLATFORM_SCOPE,
    PROJECTS_READONLY_SCOPE,
    VERTEX_AI_SCOPE,
    Settings,
    get_settings,
)

PREFIX = "/api/v1"
SETUP = f"{PREFIX}/providers/vertex_ai/setup"
BOTH_SCOPES = f"openid email {VERTEX_AI_SCOPE} {PROJECTS_READONLY_SCOPE}"


@pytest.fixture
def settings_with(monkeypatch):
    def _apply(**values):
        settings = Settings(_env_file=None, **values)
        monkeypatch.setattr("api.routes.providers.get_settings", lambda: settings)
        return settings

    return _apply


def setup(client, token="ya29.user"):
    return client.post(SETUP, headers={"X-Google-Access-Token": token})


def test_providers_lists_enabled_default_first(api_client, settings_with):
    settings_with(enabled_providers="vertex_ai,bedrock")
    assert api_client.get(f"{PREFIX}/providers").json() == {
        "providers": ["vertex_ai", "bedrock"],
        "default": "vertex_ai",
    }
    settings_with(enabled_providers="vertex_ai")
    assert api_client.get(f"{PREFIX}/providers").json()["providers"] == ["vertex_ai"]


@pytest.mark.real_auth
def test_provider_routes_need_firebase_sign_in(api_client):
    assert api_client.get(f"{PREFIX}/providers").status_code == 401
    assert setup(api_client).status_code == 401


def test_setup_picks_newest_ready_project_and_explains_the_rest(api_client, fake_google):
    fake_google.add_token("ya29.user", scope=BOTH_SCOPES)
    fake_google.add_project("old-ready-1", "2024-01-01T00:00:00Z")
    fake_google.add_project("newer-ready-1", "2025-06-01T00:00:00Z")
    fake_google.add_project("newest-off-1", "2026-11-01T00:00:00Z", vertex="SERVICE_DISABLED")
    fake_google.add_project("no-billing-1", "2026-10-01T00:00:00Z", vertex="BILLING_DISABLED")
    fake_google.add_project("no-role-1", "2026-09-01T00:00:00Z", vertex="IAM_PERMISSION_DENIED")

    response = setup(api_client)

    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    body = response.json()
    assert body["project_id"] == "newer-ready-1"
    assert body["location"] == "global"
    assert body["problem"] is None
    assert body["token_expires_in"] > 0
    statuses = {p["project_id"]: (p["status"], p["fix_url"]) for p in body["projects"]}
    assert body["projects"][0]["project_id"] == "newest-off-1"
    assert statuses["newest-off-1"] == (
        "api_disabled",
        "https://console.cloud.google.com/apis/library/aiplatform.googleapis.com?project=newest-off-1",
    )
    assert statuses["no-billing-1"][0] == "billing_disabled"
    assert statuses["no-role-1"][0] == "permission_denied"
    assert statuses["old-ready-1"] == ("ready", None)
    assert "secret details" not in response.text


def test_setup_probes_global_generate_content_with_bearer(api_client, fake_google):
    fake_google.add_token("ya29.user", scope=BOTH_SCOPES)
    fake_google.add_project("only-one-1", "2026-01-01T00:00:00Z")
    assert setup(api_client).json()["project_id"] == "only-one-1"
    probe = next(r for r in fake_google.requests if r.url.path.endswith(":generateContent"))
    assert probe.url.path == (
        "/v1/projects/only-one-1/locations/global/publishers/google/models/"
        f"{get_settings().vertex_model}:generateContent"
    )
    assert probe.headers["Authorization"] == "Bearer ya29.user"
    assert json.loads(probe.content)["generationConfig"] == {"maxOutputTokens": 1}  # billed: tiny


def test_setup_accepts_a_cloud_platform_token(api_client, fake_google):
    fake_google.add_token("ya29.user", scope=f"openid email {CLOUD_PLATFORM_SCOPE}")
    fake_google.add_project("only-one-1", "2026-01-01T00:00:00Z")
    assert setup(api_client).json()["project_id"] == "only-one-1"


def test_setup_reports_a_scope_problem_apart_from_a_missing_role(api_client, fake_google):
    fake_google.add_token("ya29.user", scope=BOTH_SCOPES)
    fake_google.add_project(
        "only-one-1", "2026-01-01T00:00:00Z", vertex="ACCESS_TOKEN_SCOPE_INSUFFICIENT"
    )
    body = setup(api_client).json()
    assert (body["project_id"], body["problem"]) == (None, "scope_insufficient")
    assert body["projects"][0]["status"] == "scope_insufficient"
    assert body["projects"][0]["fix_url"] is None


def test_setup_does_not_blame_iam_for_an_unknown_403(api_client, fake_google, caplog):
    fake_google.add_token("ya29.user", scope=BOTH_SCOPES)
    fake_google.add_project("only-one-1", "2026-01-01T00:00:00Z", vertex="SOMETHING_NEW")
    with caplog.at_level("INFO"):
        body = setup(api_client).json()
    assert body["projects"][0]["status"] == "error"
    assert "status=403 | google_status=PERMISSION_DENIED | reason=SOMETHING_NEW" in caplog.text
    assert "vertex_scopes=aiplatform" in caplog.text
    assert "secret details" not in caplog.text


def test_setup_with_no_projects_links_to_project_creation(api_client, fake_google):
    fake_google.add_token("ya29.user", scope=BOTH_SCOPES)
    body = setup(api_client).json()
    assert body["project_id"] is None
    assert body["problem"] == "no_projects"
    assert body["fix_url"] == "https://console.cloud.google.com/projectcreate"


def test_setup_with_no_ready_project(api_client, fake_google):
    fake_google.add_token("ya29.user", scope=BOTH_SCOPES)
    fake_google.add_project("off-project", "2026-01-01T00:00:00Z", vertex="SERVICE_DISABLED")
    body = setup(api_client).json()
    assert (body["project_id"], body["problem"]) == (None, "no_ready_project")


def test_setup_without_project_listing_scope(api_client, fake_google):
    fake_google.add_token("ya29.user", scope=VERTEX_AI_SCOPE)
    body = setup(api_client).json()
    assert (body["project_id"], body["problem"]) == (None, "cannot_list_projects")
    assert not any("projects:search" in str(r.url) for r in fake_google.requests)


def test_setup_checks_only_the_newest_projects(api_client, fake_google, monkeypatch):
    fake_google.add_token("ya29.user", scope=BOTH_SCOPES)
    for i in range(10):
        fake_google.add_project(f"project-{i:02d}", f"2026-01-{i + 1:02d}T00:00:00Z", "X")
    body = setup(api_client).json()
    statuses = [p["status"] for p in body["projects"]]
    assert statuses.count("unchecked") == 2  # default limit is 8
    assert body["projects"][-1]["project_id"] == "project-00"


@pytest.mark.parametrize("token", [None, "", "two words"])
def test_setup_needs_a_google_token(api_client, token):
    headers = {} if token is None else {"X-Google-Access-Token": token}
    response = api_client.post(SETUP, headers=headers)
    assert response.status_code == 401
    assert response.json()["error"] == "GOOGLE_TOKEN_INVALID"


def test_setup_rejects_unknown_token(api_client):
    response = setup(api_client, "ya29.forged")
    assert response.status_code == 401
    assert response.json()["error"] == "GOOGLE_TOKEN_INVALID"


def test_setup_when_resource_manager_is_disabled(api_client, fake_google):
    fake_google.add_token("ya29.user", scope=BOTH_SCOPES)
    fake_google.search_reply = google_error(403, "SERVICE_DISABLED")
    response = setup(api_client)
    assert response.status_code == 503
    assert response.json()["error"] == "VERTEX_SETUP_UNAVAILABLE"
    assert "Cloud Resource Manager" in response.json()["message"]
    assert "secret details" not in response.text


def test_setup_when_google_is_unreachable(api_client, fake_google):
    fake_google.add_token("ya29.user", scope=BOTH_SCOPES)
    fake_google.search_reply = None

    def boom(request):
        raise httpx.ConnectError("down", request=request)

    original = fake_google._search
    fake_google._search = boom
    try:
        response = setup(api_client)
    finally:
        fake_google._search = original
    assert response.status_code == 503
    assert response.json()["error"] == "VERTEX_SETUP_UNAVAILABLE"


def test_setup_refused_when_vertex_is_disabled(api_client, fake_google, settings_with):
    settings_with(enabled_providers="bedrock")
    fake_google.add_token("ya29.user", scope=BOTH_SCOPES)
    response = setup(api_client)
    assert response.status_code == 403
    assert response.json()["error"] == "PROVIDER_DISABLED"


def test_setup_never_logs_the_token(api_client, fake_google, caplog):
    fake_google.add_token("ya29.user-secret", scope=BOTH_SCOPES)
    fake_google.add_project("only-one-1", "2026-01-01T00:00:00Z")
    with caplog.at_level("DEBUG"):
        setup(api_client, "ya29.user-secret")
    assert "ya29.user-secret" not in caplog.text
