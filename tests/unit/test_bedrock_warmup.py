"""services.bedrock_warmup: one schema-only request per analysis prompt, no user data."""

import logging

import pytest

from prompts import (
    build_jd_extraction_prompt,
    build_resume_extraction_prompt,
    build_resume_feedback_prompt,
    build_skills_analysis_prompt,
)
from providers.base import GenerationRequest
from providers.exceptions import (
    ProviderAuthError,
    ProviderMalformedOutputError,
    ProviderTimeoutError,
)
from providers.fake import FakeProvider
from services import bedrock_warmup
from services.bedrock_warmup import WARMUP_PROMPTS, warm_bedrock_schemas, warmup_request
from skills import (
    compute_keyword_coverage,
    extract_requirements,
    extract_skills,
    match_skills,
    score_fit,
)

RESUME = "Built REST APIs with Python and FastAPI on AWS Lambda."
JD = "Required: Python, Docker. Preferred: Kubernetes."


def _real_requests() -> list[GenerationRequest]:
    match = match_skills(extract_skills(RESUME), extract_requirements(JD))
    fit = score_fit(match, compute_keyword_coverage(RESUME, JD))
    specs = [
        build_resume_extraction_prompt(RESUME),
        build_jd_extraction_prompt(JD),
        build_skills_analysis_prompt(RESUME, JD, match),
        build_resume_feedback_prompt(RESUME, JD, match, fit),
    ]
    return [GenerationRequest.from_prompt(spec) for spec in specs]


def test_warms_exactly_the_schemas_the_analysis_sends():
    # Bedrock caches per schema, so the warm-up must send the same schema and name.
    real = {(r.purpose, str(r.response_schema)) for r in _real_requests()}
    warm = {
        (r.purpose, str(r.response_schema))
        for r in (warmup_request(name, model, 10) for name, model in WARMUP_PROMPTS)
    }
    assert warm == real


def test_requests_carry_no_document_text():
    for name, model in WARMUP_PROMPTS:
        request = warmup_request(name, model, 10)
        assert RESUME not in request.user and "BOUNDARY" not in request.user.upper()
        assert len(request.system) + len(request.user) < 200


def test_all_warmed():
    provider = FakeProvider(["{}"])
    result = warm_bedrock_schemas(provider, 30)
    assert result.ok
    assert set(result.outcomes) == {name for name, _ in WARMUP_PROMPTS}
    assert len(provider.calls) == len(WARMUP_PROMPTS)


def test_cut_off_reply_still_counts_as_warmed():
    provider = FakeProvider([ProviderMalformedOutputError("cut off")])
    assert warm_bedrock_schemas(provider, 30).ok


@pytest.mark.parametrize(
    "error", [ProviderAuthError("denied"), ProviderTimeoutError("slow")], ids=["auth", "timeout"]
)
def test_failures_are_reported_and_logged_without_content(error, caplog):
    provider = FakeProvider([error])
    with caplog.at_level(logging.INFO):
        result = warm_bedrock_schemas(provider, 30)
    assert not result.ok
    assert set(result.outcomes.values()) == {error.code}
    assert result.as_dict()["ok"] is False
    assert "warm-up" in caplog.text and "denied" not in caplog.text


def test_schema_too_complex_for_bedrock_is_skipped(monkeypatch):
    monkeypatch.setattr(bedrock_warmup, "to_bedrock_schema", lambda schema: None)
    provider = FakeProvider(["{}"])
    result = warm_bedrock_schemas(provider, 30)
    assert result.ok
    assert set(result.outcomes.values()) == {bedrock_warmup.UNCONSTRAINED}
    assert provider.calls == []
