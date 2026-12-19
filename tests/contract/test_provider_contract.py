"""Contract every AIProvider implementation must meet.

Steps 9 and 10 add the Vertex AI and Bedrock adapters to PROVIDER_CASES,
with their SDK clients mocked, so the same checks run against each one.
"""

import inspect

import pytest

import providers.exceptions as exc_module
from prompts import build_jd_extraction_prompt
from providers import (
    AIProvider,
    GenerationRequest,
    GenerationResponse,
    ProviderError,
    ProviderMalformedOutputError,
    ProviderTimeoutError,
)
from providers.fake import FakeProvider
from schemas.llm_outputs import JobProfile

JD_REPLY = '{"title": "Backend Engineer", "seniority": "mid", "responsibilities": []}'

# Each case: a function that builds the provider from a list of scripted replies.
PROVIDER_CASES = {
    "fake": lambda replies: FakeProvider(replies),
}


@pytest.fixture(params=sorted(PROVIDER_CASES))
def make_provider(request):
    return PROVIDER_CASES[request.param]


@pytest.fixture
def spec():
    return build_jd_extraction_prompt("Backend Engineer. Required: Python, AWS.")


def test_is_an_aiprovider(make_provider):
    provider = make_provider(["{}"])
    assert isinstance(provider, AIProvider)
    assert isinstance(provider.name, str) and provider.name
    assert isinstance(provider.model, str) and provider.model


def test_generate_returns_response(make_provider, spec):
    provider = make_provider([JD_REPLY])
    response = provider.generate(GenerationRequest.from_prompt(spec))
    assert isinstance(response, GenerationResponse)
    assert isinstance(response.text, str)
    assert response.provider == provider.name
    assert response.model == provider.model
    assert response.latency_ms is not None


def test_structured_reply_matches_schema(make_provider, spec):
    result = make_provider([JD_REPLY]).generate_structured(spec)
    assert isinstance(result, JobProfile)
    assert result.title == "Backend Engineer"


def test_malformed_reply_is_provider_error(make_provider, spec):
    with pytest.raises(ProviderMalformedOutputError):
        make_provider(['{"seniority": "galactic"}']).generate_structured(spec)


def test_timeout_is_provider_timeout(make_provider, spec):
    with pytest.raises(ProviderTimeoutError) as info:
        make_provider([TimeoutError()]).generate_structured(spec)
    assert info.value.provider


def test_only_generate_hook_is_abstract():
    assert AIProvider.__abstractmethods__ == frozenset({"_generate"})
    with pytest.raises(TypeError):
        AIProvider()  # type: ignore[abstract]


def _error_classes():
    return [
        cls
        for _, cls in inspect.getmembers(exc_module, inspect.isclass)
        if issubclass(cls, ProviderError)
    ]


@pytest.mark.parametrize("cls", _error_classes(), ids=lambda c: c.__name__)
def test_error_classes_have_api_metadata(cls):
    assert issubclass(cls, Exception)
    assert isinstance(cls.code, str) and cls.code.isupper()
    assert 400 <= cls.http_status < 600
    assert isinstance(cls.retryable, bool)
    assert cls("msg", provider="p").provider == "p"


def test_error_codes_are_unique():
    codes = [cls.code for cls in _error_classes()]
    assert len(codes) == len(set(codes))
