"""Contract every AIProvider implementation must meet.

Each adapter is added to PROVIDER_CASES with its vendor API faked, so the
same checks run against each one, with no network calls:

- Vertex AI runs the real google-genai client over an httpx.MockTransport.
- Bedrock runs a real boto3 bedrock-runtime client under botocore's Stubber,
  which also validates each request against the Converse API model.
"""

import inspect

import boto3
import httpx
import pytest
from botocore.stub import Stubber
from google.genai import types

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
from providers.bedrock import BedrockProvider
from providers.credentials import VertexCredentials
from providers.fake import FakeProvider
from providers.vertex_ai import VertexAIProvider
from schemas.llm_outputs import JobProfile

JD_REPLY = '{"title": "Backend Engineer", "seniority": "mid", "responsibilities": []}'


def _vertex_provider(replies):
    """Vertex AI adapter whose HTTP layer replays the scripted replies."""
    script = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        reply = script.pop(0) if len(script) > 1 else script[0]
        if isinstance(reply, TimeoutError):
            raise httpx.ReadTimeout("scripted timeout", request=request)
        if isinstance(reply, BaseException):
            raise reply
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": reply}]},
                        "finishReason": "STOP",
                    }
                ]
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return VertexAIProvider(
        VertexCredentials(access_token="ya29.contract-token", project_id="contract-project"),
        model="gemini-contract",
        http_options=types.HttpOptions(httpx_client=http),
    )


def _bedrock_provider(replies):
    """Bedrock adapter whose boto3 client answers from a Stubber queue."""
    client = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="contract",
        aws_secret_access_key="contract",
    )
    stubber = Stubber(client)
    for reply in replies:
        if isinstance(reply, TimeoutError):
            stubber.add_client_error(
                "converse", service_error_code="ModelTimeoutException", http_status_code=408
            )
        elif isinstance(reply, BaseException):
            raise TypeError("Bedrock contract cases script timeouts or text only")
        else:
            stubber.add_response(
                "converse",
                {
                    "output": {"message": {"role": "assistant", "content": [{"text": reply}]}},
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                    "metrics": {"latencyMs": 1},
                },
            )
    stubber.activate()
    return BedrockProvider(model="us.anthropic.claude-contract", client=client)


# Each case: a function that builds the provider from a list of scripted replies.
PROVIDER_CASES = {
    "fake": lambda replies: FakeProvider(replies),
    "vertex_ai": _vertex_provider,
    "bedrock": _bedrock_provider,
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
