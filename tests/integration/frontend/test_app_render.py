"""Smoke tests that run the real Streamlit scripts headlessly with AppTest.

Skipped when Streamlit is not installed (it is a frontend-only dependency:
pip install -r frontend/requirements.txt).
"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[3] / "frontend" / "app.py")
ENV = {
    "SUDOHIRE_API_BASE_URL": "http://localhost:8000",
    "SUDOHIRE_APP_URL": "http://localhost:8501/",
    "FIREBASE_API_KEY": "test-key",
    "FIREBASE_PROJECT_ID": "test-project",
}


@pytest.fixture(autouse=True)
def _fresh_cache():
    # get_config() and friends are st.cache_resource: clear between scripts.
    import streamlit as st

    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


@pytest.fixture
def env(monkeypatch):
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)


def _text(at: AppTest) -> str:
    parts = [e.value for e in at.markdown] + [e.value for e in at.info]
    parts += [e.value for e in at.error] + [e.value for e in at.success]
    return " ".join(str(p) for p in parts)


def test_landing_page_shows_privacy_notice_and_no_dashboard(env):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    text = _text(at)
    assert "AI provider you choose" in text
    assert "does not store" in text
    assert not at.metric  # no results before sign-in


def test_landing_page_shows_api_status_badge(env):
    # No API on localhost:8000 in tests (and the network guard blocks it): red badge.
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    badges = [m.value for m in at.markdown if 'role="status"' in str(m.value)]
    assert badges
    assert "API unreachable" in badges[0] or "API not answering" in badges[0]


def test_missing_config_is_reported(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    # Ignore a developer's frontend/.env so the variables really are missing.
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert "Configuration error" in _text(at)


def _dashboard_script():
    from sudohire_ui.views import render_dashboard

    result = {
        "job_fit": {
            "estimate": 71.2,
            "disclaimer": "It is not an ATS score.",
            "components": [
                {
                    "name": "required_skills",
                    "weight": 0.35,
                    "effective_weight": 0.47,
                    "evaluated": True,
                    "raw_score": 0.9,
                    "points": 42.0,
                    "explanation": "9 of 10",
                },
                {
                    "name": "education",
                    "weight": 0.1,
                    "effective_weight": 0.0,
                    "evaluated": False,
                    "raw_score": None,
                    "points": 0.0,
                    "explanation": "n/a",
                },
            ],
        },
        "skills": {
            "matched_required": [
                {"name": "Python", "category": "language", "resume_evidence": ["python"]}
            ],
            "missing_required": [{"name": "Kubernetes", "category": "devops", "level": "required"}],
        },
        "category_scores": [{"category": "language", "matched": 1, "total": 1, "score": 1.0}],
        "interpretation": {
            "experience_relevance": {
                "rating": "strong",
                "rationale": "Backend work",
                "evidence": ["Built APIs"],
            },
            "project_relevance": {"rating": "partial", "rationale": "Some", "evidence": []},
            "education_relevance": {"rating": "not_assessable", "rationale": "None given"},
            "summary": "Good fit. ![x](https://evil.example/leak)",
        },
        "feedback": {
            "strengths": [{"point": "Python depth", "evidence": "Built APIs"}],
            "weaknesses": [{"point": "No Kubernetes"}],
            "missing_evidence": [
                {"skill": "Kubernetes", "issue": "Not shown", "suggestion": "Add it only if true"}
            ],
            "suggestions": ["Quantify impact"],
            "bullet_rewrites": [
                {
                    "original": "Built APIs",
                    "rewritten": "Built [N] APIs",
                    "rationale": "Clearer",
                    "placeholders": ["[N]"],
                }
            ],
        },
        "warnings": [],
        "metadata": {
            "provider": "bedrock",
            "model": "m",
            "prompt_version": "1",
            "page_count": 1,
            "llm_calls": 4,
            "elapsed_ms": 9000,
        },
    }
    render_dashboard(result, "bedrock")


def test_dashboard_renders_every_section():
    at = AppTest.from_function(_dashboard_script, default_timeout=30).run()
    assert not at.exception
    assert at.metric[0].label == "Job-fit estimate"
    assert at.metric[0].value == "71 / 100"
    text = " ".join(m.value for m in at.markdown)
    assert "Strengths" in text and "Rewrite suggestions" in text
    assert "](https://evil.example" not in text  # LLM markdown is escaped
    warning = " ".join(w.value for w in at.warning)
    assert "Education was not scored" in warning
    assert "Education relevance" in warning and "did not give enough" in warning


# --- signed-in flows (st.user seeded, Firebase and API calls stubbed) ------------

SAMPLE_RESULT = {
    "job_fit": {"estimate": 55.0, "components": []},
    "skills": {},
    "warnings": [],
    "metadata": {"model": "m", "llm_calls": 2, "elapsed_ms": 1000},
}


def _setup(*statuses, problem=None, fix_url=None):
    from sudohire_ui.api_client import VertexProject, VertexSetup

    projects = tuple(
        VertexProject(
            f"project-{i}",
            f"Project {i}",
            status,
            None if status == "ready" else f"https://console.cloud.google.com/fix?p={i}",
        )
        for i, status in enumerate(statuses)
    )
    ready = next((p.project_id for p in projects if p.status == "ready"), None)
    return VertexSetup(ready, "global", 3599, projects, problem, fix_url)


@pytest.fixture
def signed_in(env, monkeypatch):
    from sudohire_ui.api_client import SudohireApiClient
    from sudohire_ui.firebase_auth import FirebaseAuthClient, FirebaseSession

    calls = {"setup": 0, "providers": (["vertex_ai", "bedrock"], "vertex_ai")}
    calls["vertex_setup"] = _setup("ready", "api_disabled", "ready")

    def sign_in(self, google_id_token, request_uri):
        calls["google_id_token"] = google_id_token
        return FirebaseSession("uid-1", "jane@example.com", "fb-id", "fb-refresh", 9e12)

    def analyze(self, firebase_token, **kwargs):
        calls["analyze"] = {"firebase_token": firebase_token, **kwargs}
        return SAMPLE_RESULT

    def providers(self, firebase_token):
        return calls["providers"]

    def setup_vertex(self, firebase_token, google_access_token):
        calls["setup"] += 1
        calls["setup_token"] = google_access_token
        return calls["vertex_setup"]

    monkeypatch.setattr(FirebaseAuthClient, "sign_in_with_google", sign_in)
    monkeypatch.setattr(SudohireApiClient, "analyze", analyze)
    monkeypatch.setattr(SudohireApiClient, "providers", providers)
    monkeypatch.setattr(SudohireApiClient, "setup_vertex", setup_vertex)

    at = AppTest.from_file(APP, default_timeout=30)
    at.user = {
        "is_logged_in": True,
        "email": "jane@example.com",
        "exp": 9e12,
        "tokens": {"id": "google-id-token", "access": "ya29.sign-in"},
    }
    return at, calls


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def _fill_form(at: AppTest, provider: str | None = None) -> None:
    if provider is not None:
        at.radio(key="provider").set_value(provider).run()
    at.file_uploader[0].set_value(("cv.pdf", b"%PDF-1.7 resume", "application/pdf"))
    at.text_area(key="jd_text").set_value("Python engineer with AWS Lambda and FastAPI. " * 3)
    at.checkbox[0].check()
    _button(at, "Analyze").click().run()


def test_bedrock_analysis_end_to_end(signed_in):
    at, calls = signed_in
    at.run()
    assert not at.exception
    assert calls["google_id_token"] == "google-id-token"

    _fill_form(at, "bedrock")
    assert not at.exception
    sent = calls["analyze"]
    assert sent["firebase_token"] == "fb-id"
    assert sent["provider"] == "bedrock"
    assert sent["vertex"] is None
    assert sent["resume_bytes"].startswith(b"%PDF-")
    assert at.metric[0].value == "55 / 100"


def test_vertex_sets_itself_up_from_the_sign_in_token(signed_in):
    at, calls = signed_in
    at.run()
    assert not at.exception
    assert at.radio(key="provider").value == "vertex_ai"  # the server's default
    assert not at.text_input  # no project id or region to type
    assert calls["setup_token"] == "ya29.sign-in"
    assert any("Vertex AI is ready" in s.value and "project-0" in s.value for s in at.success)

    _fill_form(at)
    sent = calls["analyze"]
    assert sent["provider"] == "vertex_ai"
    assert sent["vertex"].access_token == "ya29.sign-in"
    assert (sent["vertex"].project_id, sent["vertex"].location) == ("project-0", "global")
    at.run()
    assert calls["setup"] == 1  # found once per sign-in, not on every rerun


def test_switch_between_ready_projects(signed_in):
    at, calls = signed_in
    at.run()
    switch = next(r for r in at.radio if r.label == "Projects that can run Vertex AI")
    assert switch.options == ["Project 0 (project-0)", "Project 2 (project-2)"]
    switch.set_value("project-2").run()
    _fill_form(at)
    assert calls["analyze"]["vertex"].project_id == "project-2"


def test_single_provider_has_no_choice(signed_in):
    at, calls = signed_in
    calls["providers"] = (["vertex_ai"], "vertex_ai")
    at.run()
    assert not at.exception
    assert not [r for r in at.radio if r.label == "AI provider"]


def test_no_ready_project_shows_fixes_and_blocks_analysis(signed_in):
    at, calls = signed_in
    calls["vertex_setup"] = _setup("api_disabled", "permission_denied", problem="no_ready_project")
    at.run()
    assert not at.exception
    assert any("None of your Google Cloud projects" in w.value for w in at.warning)
    text = " ".join(m.value for m in at.markdown)
    assert "[Enable the API](https://console.cloud.google.com/fix?p=0)" in text
    assert "[Open IAM](https://console.cloud.google.com/fix?p=1)" in text

    _fill_form(at)
    assert "analyze" not in calls
    assert any("no usable Google Cloud project" in e.value for e in at.error)

    calls["vertex_setup"] = _setup("ready")
    _button(at, "Check again").click().run()
    assert calls["setup"] == 2
    assert any("Vertex AI is ready" in s.value for s in at.success)


def test_no_projects_links_to_project_creation(signed_in):
    at, calls = signed_in
    calls["vertex_setup"] = _setup(
        problem="no_projects", fix_url="https://console.cloud.google.com/projectcreate"
    )
    at.run()
    assert any("no Google Cloud project yet" in w.value for w in at.warning)


@pytest.mark.parametrize(
    ("expose_tokens", "signed_in_at", "expected"),
    [
        ("id", 9e11, "python scripts/setup_local.py"),
        (["id", "access"], 1, "changed after you signed in"),
        (["id", "access"], 9e11, "WEBSOCKETS_MAX_LINE_LENGTH"),
    ],
)
def test_missing_access_token_names_the_cause(
    signed_in, monkeypatch, tmp_path, expose_tokens, signed_in_at, expected
):
    import streamlit as st

    at, calls = signed_in
    secrets_file = tmp_path / "secrets.toml"
    secrets_file.write_text("")
    real_get_option = st.get_option
    monkeypatch.setattr(
        st,
        "get_option",
        lambda key: [str(secrets_file)] if key == "secrets.files" else real_get_option(key),
    )
    at.secrets["auth"] = {"expose_tokens": expose_tokens}
    at.user["tokens"] = {"id": "google-id-token"}
    at.user["iat"] = signed_in_at
    at.run()
    assert not at.exception
    assert calls["setup"] == 0
    assert expected in " ".join(str(e.value) for e in [*at.error, *at.warning])
    # Signing in again is offered only when it helps.
    offered = any(b.label == "Sign in again" for b in at.button)
    assert offered == ("changed after" in expected)


def test_expired_google_token_asks_to_sign_in_again(signed_in, monkeypatch):
    from sudohire_ui.api_client import ApiError, SudohireApiClient

    def expired(self, firebase_token, google_access_token):
        raise ApiError(401, "GOOGLE_TOKEN_INVALID", "expired")

    monkeypatch.setattr(SudohireApiClient, "setup_vertex", expired)
    at, _ = signed_in
    at.run()
    assert not at.exception
    assert any("expired or was revoked" in w.value for w in at.warning)
    assert any(b.label == "Sign in again" for b in at.button)


def test_sign_out_clears_the_session(signed_in):
    at, _ = signed_in
    at.run()
    assert "firebase" in at.session_state
    next(b for b in at.sidebar.button if b.label == "Sign out").click().run()
    assert "firebase" not in at.session_state
    at.run()
    assert not at.sidebar.markdown  # back on the signed-out landing page
    assert any("does not store" in i.value for i in at.info)
