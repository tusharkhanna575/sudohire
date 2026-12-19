import logging

import pytest

from prompts import build_resume_extraction_prompt
from providers import (
    GenerationRequest,
    ProviderMalformedOutputError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from providers.fake import FakeProvider
from schemas.llm_outputs import ResumeProfile

RESUME = "Jane Doe. Python developer at Acme Corp since 2021. Built FastAPI services on AWS."
VALID = '{"experience": [], "projects": [], "education": [], "certifications": ["AWS SAA"]}'


@pytest.fixture
def spec():
    return build_resume_extraction_prompt(RESUME)


def test_request_from_prompt_carries_schema_and_purpose(spec):
    request = GenerationRequest.from_prompt(spec, timeout_seconds=5)
    assert request.system == spec.system
    assert request.user == spec.user
    assert request.response_schema == ResumeProfile.model_json_schema()
    assert request.purpose == spec.name
    assert request.timeout_seconds == 5
    assert request.temperature == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"system": " ", "user": "u"},
        {"system": "s", "user": ""},
        {"system": "s", "user": "u", "temperature": 1.5},
        {"system": "s", "user": "u", "max_output_tokens": 0},
        {"system": "s", "user": "u", "timeout_seconds": 0},
    ],
)
def test_request_validation(kwargs):
    with pytest.raises(ValueError):
        GenerationRequest(**kwargs)


def test_request_and_response_repr_hide_text(spec):
    provider = FakeProvider([VALID])
    request = GenerationRequest.from_prompt(spec)
    response = provider.generate(request)
    assert "Acme" not in repr(request)
    assert "AWS SAA" not in repr(response)


def test_generate_structured_returns_model(spec):
    provider = FakeProvider([f"```json\n{VALID}\n```"])
    profile = provider.generate_structured(spec)
    assert isinstance(profile, ResumeProfile)
    assert profile.certifications == ["AWS SAA"]


def test_generate_fills_latency():
    response = FakeProvider(["{}"]).generate(GenerationRequest(system="s", user="u"))
    assert response.latency_ms is not None and response.latency_ms >= 0


@pytest.mark.parametrize("bad", ["not json at all", "[1, 2, 3]", '{"experience": "nope"}'])
def test_malformed_output_raises_provider_error(spec, bad):
    with pytest.raises(ProviderMalformedOutputError) as info:
        FakeProvider([bad]).generate_structured(spec)
    assert info.value.provider == "fake"
    assert info.value.__cause__ is None


def test_malformed_output_error_lists_fields(spec):
    with pytest.raises(ProviderMalformedOutputError) as info:
        FakeProvider(['{"experience": "Acme Corp secret"}']).generate_structured(spec)
    assert ("experience",) in {e["loc"] for e in info.value.errors}
    assert "Acme" not in str(info.value)


def test_builtin_timeout_is_mapped(spec):
    with pytest.raises(ProviderTimeoutError) as info:
        FakeProvider([TimeoutError("socket read")]).generate_structured(spec, timeout_seconds=7)
    assert info.value.retryable
    assert info.value.provider == "fake"
    assert "7s" in str(info.value)


def test_provider_errors_pass_through_with_provider_set(spec):
    with pytest.raises(ProviderRateLimitError) as info:
        FakeProvider([ProviderRateLimitError("slow down", retry_after_seconds=2)]).generate(
            GenerationRequest.from_prompt(spec)
        )
    assert info.value.provider == "fake"
    assert info.value.retry_after_seconds == 2


def test_unexpected_errors_are_not_swallowed(spec):
    with pytest.raises(RuntimeError):
        FakeProvider([RuntimeError("bug")]).generate(GenerationRequest.from_prompt(spec))


def test_logs_metadata_but_never_content(spec, caplog):
    caplog.set_level(logging.DEBUG)
    provider = FakeProvider([VALID, "garbage", TimeoutError()])
    provider.generate_structured(spec)
    with pytest.raises(ProviderMalformedOutputError):
        provider.generate_structured(spec)
    with pytest.raises(ProviderTimeoutError):
        provider.generate_structured(spec)

    text = caplog.text
    assert "provider=fake" in text
    assert "outcome=ok" in text
    assert "outcome=PROVIDER_TIMEOUT" in text
    for leaked in ("Jane", "Acme", "AWS SAA", "garbage", "Security rules"):
        assert leaked not in text


def test_fake_provider_script_order_and_repeat():
    provider = FakeProvider(["a", "b"])
    req = GenerationRequest(system="s", user="u")
    assert [provider.generate(req).text for _ in range(3)] == ["a", "b", "b"]
    assert len(provider.calls) == 3


def test_fake_provider_callable_reply():
    provider = FakeProvider([lambda req: f'{{"echo": {len(req.user)}}}'])
    assert provider.generate(GenerationRequest(system="s", user="abcd")).text == '{"echo": 4}'


def test_fake_provider_requires_script():
    with pytest.raises(ValueError):
        FakeProvider([])
