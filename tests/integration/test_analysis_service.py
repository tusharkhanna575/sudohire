"""AnalysisService end to end with a scripted FakeProvider: no network, no real resume."""

import json
import logging
import threading

import pytest
from analysis_fakes import (
    JD_TEXT,
    REAL_BULLET,
    RESUME_REPLY,
    SKILLS_REPLY,
    fake_factory,
    fast_settings,
    make_pdf,
    scripted_provider,
)

from providers.exceptions import (
    ProviderAuthError,
    ProviderMalformedOutputError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedProviderError,
)
from schemas.skills import SkillCategory
from services.analysis_service import AnalysisInputError, AnalysisService, Deadline


def run(service, **overrides):
    kwargs = {
        "file_bytes": make_pdf(),
        "filename": "resume.pdf",
        "content_type": "application/pdf",
        "jd_text": JD_TEXT,
        "provider_name": "bedrock",
    }
    kwargs.update(overrides)
    return service.analyze(**kwargs)


def component(result, name):
    return next(c for c in result.job_fit.components if c.name == name)


def test_full_pipeline_returns_every_section(make_service):
    service, provider = make_service()
    result = run(service)

    assert result.success is True
    assert 0 <= result.job_fit.estimate <= 100
    assert "not an ATS score" in result.job_fit.disclaimer
    assert {m.name for m in result.skills.matched_required} >= {"Python", "FastAPI", "AWS"}
    assert "Docker" in {r.name for r in result.skills.missing_required}
    assert "Kubernetes" in {r.name for r in result.skills.missing_preferred}
    assert "PostgreSQL" in {s.name for s in result.skills.additional}
    assert result.resume_profile.experience[0].organization == "Acme Corp"
    assert result.job_profile.title == "Backend Engineer"
    assert result.feedback.strengths
    assert result.warnings == []
    assert result.metadata.llm_calls == 4
    assert result.metadata.provider == "fake"
    assert "AI provider" in result.privacy_notice
    assert sorted(c.purpose for c in provider.calls) == [
        "jd_extraction",
        "resume_extraction",
        "resume_feedback",
        "skills_analysis",
    ]


def test_llm_calls_get_the_per_call_timeout(make_service):
    service, provider = make_service()
    run(service)
    assert all(0 < c.timeout_seconds <= 2.0 for c in provider.calls)


def test_category_scores_cover_jd_skills(make_service):
    service, _ = make_service()
    result = run(service)
    by_cat = {c.category: c for c in result.category_scores}
    for cat in by_cat.values():
        assert cat.score == pytest.approx(cat.matched / cat.total, abs=1e-4)
    assert SkillCategory.LANGUAGE in by_cat


def test_ratings_without_real_quotes_are_not_scored(make_service):
    service, _ = make_service()
    result = run(service)

    assert component(result, "experience_relevance").evaluated is True
    # project: not_assessable; education: its only quote is invented.
    assert component(result, "project_relevance").evaluated is False
    assert component(result, "education").evaluated is False
    # Shown evidence keeps only verbatim quotes.
    assert result.interpretation.experience_relevance.evidence == [REAL_BULLET]
    assert result.interpretation.education_relevance.evidence == []


def test_transferable_skills_only_for_missing_skills(make_service):
    service, _ = make_service()
    result = run(service)
    assert [t.missing_skill for t in result.interpretation.transferable_skills] == ["Docker"]


def test_feedback_drops_fabrications_and_ats_wording(make_service):
    service, _ = make_service()
    feedback = run(service).feedback

    assert [p.evidence for p in feedback.strengths] == [REAL_BULLET]
    assert len(feedback.bullet_rewrites) == 1
    assert "[N users]" in feedback.bullet_rewrites[0].rewritten
    assert all("ATS" not in s for s in feedback.suggestions)


def test_estimate_is_deterministic_for_the_same_replies(make_service):
    first, _ = make_service()
    second, _ = make_service()
    assert run(first).job_fit == run(second).job_fit


# --- input validation ------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"file_bytes": b"not a pdf"}, "Invalid PDF"),
        ({"filename": "resume.docx"}, "Only PDF"),
        ({"jd_text": "   "}, "cannot be empty"),
        ({"jd_text": "too short"}, "at least 50"),
        ({"file_bytes": make_pdf("tiny")}, "No meaningful text"),
    ],
)
def test_invalid_input_raises_before_any_llm_call(make_service, overrides, message):
    service, provider = make_service()
    with pytest.raises(AnalysisInputError, match=message):
        run(service, **overrides)
    assert provider.calls == []


def test_unknown_provider_is_rejected_before_parsing(make_service):
    service, provider = make_service()
    with pytest.raises(UnsupportedProviderError):
        run(service, provider_name="openai", file_bytes=b"garbage")
    assert provider.calls == []


def test_vertex_without_credentials_is_an_auth_error(make_service):
    service, provider = make_service()
    with pytest.raises(ProviderAuthError):
        run(service, provider_name="vertex_ai")
    assert provider.calls == []


# --- provider failures -------------------------------------------------------------


@pytest.mark.parametrize("error_type", [ProviderAuthError, ProviderRateLimitError])
def test_fatal_provider_errors_stop_the_analysis(make_service, error_type):
    service, _ = make_service({"skills_analysis": error_type("scripted")})
    with pytest.raises(error_type):
        run(service)


@pytest.mark.parametrize(
    "stage, error, code",
    [
        ("skills_analysis", ProviderUnavailableError("down"), "PROVIDER_UNAVAILABLE"),
        ("resume_extraction", ProviderTimeoutError("slow"), "PROVIDER_TIMEOUT"),
        ("jd_extraction", "this is not json", "PROVIDER_MALFORMED_OUTPUT"),
        ("resume_feedback", '{"strengths": "wrong type"}', "PROVIDER_MALFORMED_OUTPUT"),
    ],
)
def test_one_failed_stage_becomes_a_warning(make_service, stage, error, code):
    service, _ = make_service({stage: error})
    result = run(service)
    assert [(w.stage, w.code) for w in result.warnings] == [(stage, code)]
    assert result.job_fit.estimate >= 0


def test_failed_skills_analysis_leaves_components_unevaluated(make_service):
    service, _ = make_service({"skills_analysis": ProviderUnavailableError("down")})
    result = run(service)
    assert result.interpretation is None
    for name in ("experience_relevance", "project_relevance", "education"):
        assert component(result, name).evaluated is False
    assert component(result, "required_skills").evaluated is True


def test_all_llm_stages_failing_raises_the_first_error(make_service):
    down = ProviderUnavailableError("down")
    service, _ = make_service(
        {s: down for s in ("resume_extraction", "jd_extraction", "skills_analysis")}
        | {"resume_feedback": "not json"}
    )
    with pytest.raises((ProviderUnavailableError, ProviderMalformedOutputError)):
        run(service)


def test_unexpected_exception_is_not_swallowed(make_service):
    service, _ = make_service({"jd_extraction": RuntimeError("bug")})
    with pytest.raises(RuntimeError):
        run(service)


# --- time budget -------------------------------------------------------------------


def test_slow_call_is_abandoned_at_its_timeout(make_service):
    settings = fast_settings(llm_call_timeout_seconds=0.3, feedback_reserve_seconds=0.5)
    release = threading.Event()

    def stuck():
        release.wait(5)
        return json.dumps(RESUME_REPLY)

    service, _ = make_service({"resume_extraction": stuck}, settings=settings)
    try:
        result = run(service)
    finally:
        release.set()  # let the abandoned call finish before the test run ends
    assert result.metadata.elapsed_ms < 1900
    assert [(w.stage, w.code) for w in result.warnings] == [
        ("resume_extraction", "PROVIDER_TIMEOUT")
    ]
    assert result.feedback is not None


def test_no_time_for_any_call_raises_timeout():
    settings = fast_settings(
        analysis_time_budget_seconds=1.0,
        llm_call_timeout_seconds=0.4,
        feedback_reserve_seconds=0.0,
        min_llm_call_seconds=0.7,
    )
    # Round 1 gets min(0.4, 1.0) = 0.4 s, below the 0.7 s floor, so it is skipped too;
    # nothing succeeds and the analysis reports a timeout instead of an empty result.
    service = AnalysisService(fake_factory(scripted_provider()), settings=settings)
    with pytest.raises(ProviderTimeoutError):
        run(service)


def test_feedback_skip_is_reported_as_a_warning():
    clock = FakeClock()
    settings = fast_settings(
        analysis_time_budget_seconds=10.0,
        llm_call_timeout_seconds=5.0,
        feedback_reserve_seconds=1.0,
        min_llm_call_seconds=1.0,
    )

    provider = scripted_provider({"skills_analysis": _ticking(clock, 9.5)})
    service = AnalysisService(fake_factory(provider), settings=settings, clock=clock)
    result = run(service)
    assert ("resume_feedback", "TIME_BUDGET_EXHAUSTED") in [
        (w.stage, w.code) for w in result.warnings
    ]
    assert result.feedback is None


def test_deadline_counts_down():
    clock = FakeClock()
    deadline = Deadline(10, clock)
    clock.now += 4
    assert deadline.remaining() == pytest.approx(6)
    clock.now += 20
    assert deadline.remaining() == 0


# --- privacy -------------------------------------------------------------------------


def test_logs_hold_no_resume_or_jd_content(make_service, caplog):
    service, _ = make_service()
    with caplog.at_level(logging.DEBUG):
        run(service)
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "Analysis complete" in logged
    for secret in ("Jane Doe", "Acme", REAL_BULLET, "Backend Engineer", "resume.pdf"):
        assert secret not in logged


# --- helpers ---------------------------------------------------------------------------


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _ticking(clock, seconds):
    """A reply that advances the fake clock, as if the call took `seconds`."""

    def answer():
        clock.now += seconds
        return json.dumps(SKILLS_REPLY)

    return answer
