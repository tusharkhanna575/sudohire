"""Frontend config, input validation, session clearing and dashboard presenters."""

import pytest

from sudohire_ui import presenters as p
from sudohire_ui.api_client import ApiError, VertexProject, VertexSetup
from sudohire_ui.config import ConfigError, FrontendConfig
from sudohire_ui.session import (
    K_FIREBASE,
    K_RESULT,
    K_VERTEX,
    VertexState,
    clear_session,
    current_vertex,
)
from sudohire_ui.validation import (
    validate_job_description,
    validate_resume,
    validate_vertex_target,
)

MB = 1024 * 1024
BASE_ENV = {
    "SUDOHIRE_API_BASE_URL": "http://localhost:8000/",
    "SUDOHIRE_APP_URL": "http://localhost:8501/",
    "FIREBASE_API_KEY": "key",
    "FIREBASE_PROJECT_ID": "proj",
}

# --- config ---------------------------------------------------------------------


def test_config_from_env_defaults():
    cfg = FrontendConfig.from_env(BASE_ENV)
    assert cfg.api_base_url == "http://localhost:8000"
    assert cfg.app_url == "http://localhost:8501/"
    assert cfg.max_resume_bytes == 5 * MB
    assert cfg.max_jd_length == 20_000


@pytest.mark.parametrize(
    "override",
    [
        {"FIREBASE_API_KEY": ""},
        {"SUDOHIRE_API_BASE_URL": "http://api.example.com"},  # http off localhost
        {"SUDOHIRE_APP_URL": "https://user:pw@app.example.com/"},
        {"SUDOHIRE_API_BASE_URL": "ftp://localhost"},
        {"MAX_RESUME_SIZE_MB": "lots"},
        {"MAX_RESUME_SIZE_MB": "500"},
    ],
)
def test_config_rejects_bad_values(override):
    with pytest.raises(ConfigError):
        FrontendConfig.from_env({**BASE_ENV, **override})


def test_config_accepts_https_remote_api():
    cfg = FrontendConfig.from_env({**BASE_ENV, "SUDOHIRE_API_BASE_URL": "https://api.example.com"})
    assert cfg.api_base_url == "https://api.example.com"


# --- validation -----------------------------------------------------------------


def test_valid_pdf_passes():
    assert validate_resume("cv.PDF", "application/pdf", b"%PDF-1.7 ...", 5 * MB) == []


@pytest.mark.parametrize(
    ("name", "mime", "data"),
    [
        ("cv.docx", "application/pdf", b"%PDF-1.7"),
        ("cv.pdf", "text/plain", b"%PDF-1.7"),
        ("cv.pdf", "application/pdf", b""),
        ("cv.pdf", "application/pdf", b"PK\x03\x04 a zip"),
        ("cv.pdf", "application/pdf", b"%PDF-" + b"x" * (5 * MB)),
    ],
)
def test_bad_resume_is_rejected(name, mime, data):
    assert validate_resume(name, mime, data, 5 * MB)


def test_job_description_limits():
    assert validate_job_description("", 20_000)
    assert validate_job_description("too short", 20_000)
    assert validate_job_description("x" * 21_000, 20_000)
    assert validate_job_description("Senior Python engineer " * 5, 20_000) == []


def test_vertex_target():
    assert validate_vertex_target("my-project-123", "us-central1") == []
    assert validate_vertex_target("my-project-123", "global") == []
    assert len(validate_vertex_target("Bad_Project", "us central")) == 2


# --- session --------------------------------------------------------------------


def _setup(project_id="newest-ready", expires_in=3600):
    projects = (
        VertexProject("newest-ready", "Newest", "ready"),
        VertexProject("older-ready", "Older", "ready"),
        VertexProject("off-1", "Off", "api_disabled", "https://console.cloud.google.com/x"),
    )
    return VertexSetup(project_id, "global", expires_in, projects)


def test_clear_session_drops_tokens_setup_and_result():
    state = {
        K_FIREBASE: object(),
        K_VERTEX: VertexState.from_setup(_setup()),
        K_RESULT: {"data": {}},
        "jd_text": "job description",
    }
    clear_session(state)
    assert state == {}


def test_expired_vertex_setup_is_dropped():
    state = {K_VERTEX: VertexState.from_setup(_setup(), now=0)}
    assert current_vertex(state) is None
    assert K_VERTEX not in state


def test_vertex_state_counts_down_and_switches_only_to_ready_projects():
    vertex = VertexState.from_setup(_setup(expires_in=3600), now=1000)
    assert vertex.project_id == "newest-ready"
    assert vertex.is_valid(now=1000) and not vertex.is_valid(now=1000 + 3590)
    assert vertex.minutes_left(now=1000) == 60
    assert vertex.with_project("older-ready").project_id == "older-ready"
    with pytest.raises(ValueError):
        vertex.with_project("off-1")


@pytest.mark.parametrize(
    "problem", ["no_projects", "no_ready_project", "cannot_list_projects", "scope_insufficient"]
)
def test_every_vertex_problem_has_a_message(problem):
    assert len(p.vertex_problem(problem)) > 40


# --- presenters -----------------------------------------------------------------

RESULT = {
    "job_fit": {
        "estimate": 63.4,
        "disclaimer": "Not an ATS score.",
        "components": [
            {
                "name": "required_skills",
                "weight": 0.35,
                "effective_weight": 0.5,
                "evaluated": True,
                "raw_score": 0.8,
                "points": 40.0,
                "explanation": "4 of 5",
            },
            {
                "name": "experience_relevance",
                "weight": 0.25,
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
            {
                "name": "Python",
                "category": "language",
                "resume_evidence": ["python"],
                "implied_by": [],
            }
        ],
        "matched_preferred": [
            {
                "name": "AWS",
                "category": "cloud",
                "resume_evidence": [],
                "implied_by": ["AWS Lambda"],
            }
        ],
        "missing_required": [{"name": "Kubernetes", "category": "devops", "level": "required"}],
        "missing_preferred": [],
        "additional": [
            {"name": "Go", "category": "language", "aliases_found": ["golang"], "occurrences": 1}
        ],
    },
    "category_scores": [
        {"category": "cloud", "matched": 1, "total": 2, "score": 0.5},
        {"category": "data_ai", "matched": 1, "total": 1, "score": 1.0},
    ],
    "interpretation": None,
    "feedback": None,
    "warnings": [{"stage": "skills_analysis", "code": "PROVIDER_TIMEOUT", "message": "Timed out."}],
}


def test_estimate_is_formatted_and_never_called_ats():
    assert p.format_estimate(RESULT["job_fit"]) == "63 / 100"
    assert p.format_estimate(None) == "n/a"
    assert "ATS score" not in p.ESTIMATE_LABEL
    assert "not an ATS score" in p.ESTIMATE_CAVEAT


def test_component_rows_mark_unevaluated():
    rows = p.component_rows(RESULT["job_fit"])
    assert rows[0]["Component"] == "Required skills"
    assert rows[0]["Score"] == "80%"
    assert rows[1]["Status"] == "Not evaluated"
    assert rows[1]["Score"] == "—"


def test_category_rows_sorted_by_score():
    rows = p.category_rows(RESULT["category_scores"])
    assert [r["Category"] for r in rows] == ["Data & AI", "Cloud"]
    assert rows[1]["Matched"] == "1 of 2"


def test_skill_groups():
    groups = p.skill_groups(RESULT["skills"])
    assert groups.matched_required[0]["Resume evidence"] == "python"
    assert groups.matched_preferred[0]["Resume evidence"] == "via AWS Lambda"
    assert groups.missing_required == ["Kubernetes"]
    assert groups.additional == ["Go"]


def test_not_evaluated_notes_cover_warnings_components_and_missing_sections():
    notes = p.not_evaluated_notes(RESULT)
    joined = " ".join(notes)
    assert "Experience, project and education relevance: not evaluated. Timed out." in joined
    assert "Experience relevance was not scored" in joined
    assert "Feedback and rewrite suggestions: not evaluated." in joined
    # skills_analysis has a warning, so it is not reported twice
    assert sum("Experience, project and education relevance" in n for n in notes) == 1


def test_not_assessable_rating_is_reported():
    result = {
        "job_fit": {"components": []},
        "interpretation": {
            "experience_relevance": {"rating": "strong"},
            "project_relevance": {"rating": "not_assessable"},
            "education_relevance": {"rating": "weak"},
        },
        "feedback": {"strengths": []},
    }
    assert p.not_evaluated_notes(result) == [
        "Project relevance: the resume did not give enough to assess it."
    ]


@pytest.mark.parametrize(
    ("error", "action"),
    [
        (ApiError(401, "HTTP_ERROR", "x", firebase_auth_failed=True), p.ACTION_FIREBASE_SIGN_IN),
        (ApiError(401, "GOOGLE_TOKEN_INVALID", "x"), p.ACTION_GOOGLE_SIGN_IN),
        (ApiError(403, "OAUTH_ACCESS_DENIED", "You declined"), p.ACTION_GOOGLE_SIGN_IN),
        (ApiError(504, "PROVIDER_TIMEOUT", "x"), None),
    ],
)
def test_describe_error_actions(error, action):
    message, got = p.describe_error(error)
    assert message
    assert got == action


def test_rate_limit_message_includes_wait():
    message, _ = p.describe_error(ApiError(429, "PROVIDER_RATE_LIMITED", "x", retry_after=12))
    assert "12 s" in message


def test_md_escape_neutralises_links_and_images():
    hostile = "![x](https://evil.example/?d=secret) [click](javascript:alert(1)) $x$ :red[hi]"
    escaped = p.md_escape(hostile)
    assert "](" not in escaped
    assert "\\!\\[x\\]\\(" in escaped
    assert "\\$x\\$" in escaped


def test_privacy_notice_names_the_provider():
    assert "Google Vertex AI" in p.privacy_notice("vertex_ai")
    assert "your own Google Cloud project" in p.privacy_notice("vertex_ai")
    assert "AWS Bedrock" in p.privacy_notice("bedrock")
    assert "does not store" in p.privacy_notice("bedrock")
