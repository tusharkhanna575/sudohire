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


def test_unknown_oauth_redirect_is_refused(env):
    at = AppTest.from_file(APP, default_timeout=30)
    at.query_params["state"] = "forged-state"
    at.query_params["code"] = "4/stolen"
    at.run()
    assert not at.exception
    assert "unknown, already used or expired" in _text(at)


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


@pytest.fixture
def signed_in(env, monkeypatch):
    from sudohire_ui.api_client import GoogleToken, OAuthStart, SudohireApiClient
    from sudohire_ui.firebase_auth import FirebaseAuthClient, FirebaseSession
    from sudohire_ui.oauth_handoff import OAuthHandoff, OAuthRedirect

    calls = {}

    def sign_in(self, google_id_token, request_uri):
        calls["google_id_token"] = google_id_token
        return FirebaseSession("uid-1", "jane@example.com", "fb-id", "fb-refresh", 9e12)

    def analyze(self, firebase_token, **kwargs):
        calls["analyze"] = {"firebase_token": firebase_token, **kwargs}
        return SAMPLE_RESULT

    def start(self, firebase_token, redirect_uri):
        calls["start"] = redirect_uri
        return OAuthStart("https://accounts.google.com/o/oauth2/v2/auth?x", "st-1", "v" * 64, 600)

    def finish(self, firebase_token, **kwargs):
        calls["finish"] = kwargs
        return GoogleToken("ya29.user", 3599, "https://www.googleapis.com/auth/aiplatform")

    monkeypatch.setattr(FirebaseAuthClient, "sign_in_with_google", sign_in)
    monkeypatch.setattr(SudohireApiClient, "analyze", analyze)
    monkeypatch.setattr(SudohireApiClient, "start_google_oauth", start)
    monkeypatch.setattr(SudohireApiClient, "finish_google_oauth", finish)
    # Stand in for the consent tab: the waiting session finds the code at once.
    monkeypatch.setattr(OAuthHandoff, "take", lambda self, state: OAuthRedirect(code="4/abc"))

    at = AppTest.from_file(APP, default_timeout=30)
    at.user = {
        "is_logged_in": True,
        "email": "jane@example.com",
        "exp": 9e12,
        "tokens": {"id": "google-id-token"},
    }
    return at, calls


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def _fill_form(at: AppTest, provider: str) -> None:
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


def test_vertex_needs_google_connection_then_sends_user_token(signed_in):
    at, calls = signed_in
    at.run()
    at.text_input(key="vertex_project").set_value("my-project-123")
    _fill_form(at, "vertex_ai")
    assert "analyze" not in calls
    assert any("Connect Google Cloud first" in e.value for e in at.error)

    _button(at, "Connect Google Cloud").click().run()
    assert calls["start"] == "http://localhost:8501/"
    at.run()  # the poller takes the code and finishes the sign-in
    assert calls["finish"]["code"] == "4/abc"
    assert calls["finish"]["code_verifier"] == "v" * 64
    assert any("Connected" in s.value for s in at.success)

    _button(at, "Analyze").click().run()
    sent = calls["analyze"]
    assert sent["provider"] == "vertex_ai"
    assert sent["vertex"].access_token == "ya29.user"
    assert sent["vertex"].project_id == "my-project-123"


def test_sign_out_clears_the_session(signed_in):
    at, _ = signed_in
    at.run()
    assert "firebase" in at.session_state
    next(b for b in at.sidebar.button if b.label == "Sign out").click().run()
    assert "firebase" not in at.session_state
    at.run()
    assert not at.sidebar.markdown  # back on the signed-out landing page
    assert any("does not store" in i.value for i in at.info)
