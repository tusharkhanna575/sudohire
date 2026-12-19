"""Vertex AI adapter tests.

The real google-genai client runs against an httpx.MockTransport, so the
tests check the actual HTTP request the SDK builds (URL, bearer token, JSON
mode) and the real SDK exceptions, without any network call.
"""

import json
import logging
from unittest.mock import MagicMock, patch

import httpx
import pytest
from google.auth import exceptions as auth_exceptions
from google.genai import types

from core.config import Settings
from prompts import build_jd_extraction_prompt
from providers import (
    GenerationRequest,
    ProviderAuthError,
    ProviderFactory,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    VertexAIProvider,
    VertexCredentials,
    get_provider_factory,
)
from providers.factory import DEFAULT_BUILDERS
from schemas.llm_outputs import JobProfile

TOKEN = "ya29.user-secret-token"
SECRET_PROMPT = "CONFIDENTIAL RESUME LINE"
JD_REPLY = '{"title": "Backend Engineer", "seniority": "mid", "responsibilities": []}'


def gemini_body(text="{}", finish="STOP", **extra):
    body = {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": finish}
        ],
        "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 30},
    }
    body.update(extra)
    return body


class Recorder:
    """httpx transport handler that records requests and replays one scripted answer."""

    def __init__(self, answer):
        self.answer = answer
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if isinstance(self.answer, BaseException):
            raise self.answer
        if isinstance(self.answer, httpx.Response):
            return self.answer
        return httpx.Response(200, json=self.answer)

    @property
    def last_json(self):
        return json.loads(self.requests[-1].content)


@pytest.fixture
def creds():
    return VertexCredentials(
        access_token=TOKEN, project_id="my-gcp-project", location="europe-west4"
    )


def make_provider(creds, answer, **kwargs):
    recorder = Recorder(answer)
    http = httpx.Client(transport=httpx.MockTransport(recorder))
    provider = VertexAIProvider(creds, http_options=types.HttpOptions(httpx_client=http), **kwargs)
    return provider, recorder


def request(**kwargs):
    return GenerationRequest(system="system rules", user=SECRET_PROMPT, **kwargs)


# --- request building ---------------------------------------------------------


def test_calls_users_project_region_and_model_with_bearer_token(creds):
    provider, rec = make_provider(creds, gemini_body(), model="gemini-test")
    provider.generate(request())
    sent = rec.requests[0]
    assert str(sent.url) == (
        "https://europe-west4-aiplatform.googleapis.com/v1/projects/my-gcp-project/"
        "locations/europe-west4/publishers/google/models/gemini-test:generateContent"
    )
    assert sent.headers["authorization"] == f"Bearer {TOKEN}"


def test_requests_json_output_with_schema(creds):
    provider, rec = make_provider(creds, gemini_body())
    schema = {"type": "object", "properties": {"x": {"type": "string"}}}
    provider.generate(request(response_schema=schema, temperature=0.2, max_output_tokens=512))
    body = rec.last_json
    config = body["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"] == schema
    assert config["temperature"] == 0.2
    assert config["maxOutputTokens"] == 512
    assert config["candidateCount"] == 1
    assert body["systemInstruction"]["parts"][0]["text"] == "system rules"
    assert body["contents"][0]["parts"][0]["text"] == SECRET_PROMPT


def test_json_mode_without_schema(creds):
    provider, rec = make_provider(creds, gemini_body())
    provider.generate(request())
    config = rec.last_json["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert "responseJsonSchema" not in config


def test_request_timeout_is_sent_to_server(creds):
    provider, rec = make_provider(creds, gemini_body())
    provider.generate(request(timeout_seconds=12))
    assert rec.requests[0].headers["x-server-timeout"] == "12"


def test_real_client_uses_only_user_token_no_adc(creds):
    with (
        patch("providers.vertex_ai.genai.Client") as client_cls,
        patch("google.auth.default") as adc,
    ):
        VertexAIProvider(creds)
    adc.assert_not_called()
    kwargs = client_cls.call_args.kwargs
    assert kwargs["vertexai"] is True
    assert kwargs["project"] == "my-gcp-project"
    assert kwargs["location"] == "europe-west4"
    assert kwargs["credentials"].token == TOKEN
    assert kwargs["credentials"].refresh_token is None
    assert kwargs["http_options"].api_version == "v1"
    assert kwargs["http_options"].retry_options.attempts == 1
    assert "api_key" not in kwargs


def test_empty_model_rejected(creds):
    with pytest.raises(ValueError):
        VertexAIProvider(creds, model=" ", client=MagicMock())


def test_close_releases_client(creds):
    client = MagicMock()
    VertexAIProvider(creds, client=client).close()
    client.close.assert_called_once()


# --- response handling --------------------------------------------------------


def test_response_text_usage_and_finish_reason(creds):
    provider, _ = make_provider(creds, gemini_body('{"a": 1}'), model="gemini-test")
    response = provider.generate(request())
    assert response.text == '{"a": 1}'
    assert response.provider == "vertex_ai"
    assert response.model == "gemini-test"
    assert response.usage.input_tokens == 120
    assert response.usage.output_tokens == 30
    assert response.finish_reason == "stop"


def test_thought_parts_are_skipped(creds):
    body = gemini_body()
    body["candidates"][0]["content"]["parts"] = [
        {"text": "thinking...", "thought": True},
        {"text": '{"ok": '},
        {"text": "true}"},
    ]
    provider, _ = make_provider(creds, body)
    assert provider.generate(request()).text == '{"ok": true}'


def test_structured_output_end_to_end(creds):
    provider, _ = make_provider(creds, gemini_body(JD_REPLY))
    spec = build_jd_extraction_prompt("Backend Engineer. Required: Python, AWS.")
    result = provider.generate_structured(spec)
    assert isinstance(result, JobProfile)


@pytest.mark.parametrize(
    "body",
    [
        {"promptFeedback": {"blockReason": "SAFETY"}},
        {"candidates": []},
        gemini_body("", finish="SAFETY"),
        gemini_body('{"partial":', finish="PROHIBITED_CONTENT"),
        gemini_body(""),
    ],
    ids=["prompt-blocked", "no-candidates", "safety", "prohibited", "empty"],
)
def test_blocked_or_empty_answers_are_unavailable(creds, body):
    provider, _ = make_provider(creds, body)
    with pytest.raises(ProviderUnavailableError):
        provider.generate(request())


# --- error mapping ------------------------------------------------------------


def error_response(status, headers=None):
    return httpx.Response(
        status,
        headers=headers,
        json={"error": {"code": status, "message": f"echo {SECRET_PROMPT}", "status": "X"}},
    )


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, ProviderAuthError),
        (403, ProviderAuthError),
        (429, ProviderRateLimitError),
        (408, ProviderTimeoutError),
        (504, ProviderTimeoutError),
        (500, ProviderUnavailableError),
        (503, ProviderUnavailableError),
        (404, ProviderUnavailableError),
        (400, ProviderUnavailableError),
    ],
)
def test_http_errors_are_mapped(creds, status, expected):
    provider, _ = make_provider(creds, error_response(status))
    with pytest.raises(expected) as info:
        provider.generate(request())
    err = info.value
    assert err.provider == "vertex_ai"
    assert SECRET_PROMPT not in str(err)
    assert TOKEN not in str(err)
    assert err.__suppress_context__  # SDK message (which may echo input) is dropped


@pytest.mark.parametrize(("header", "expected"), [("7", 7.0), ("abc", None), (None, None)])
def test_rate_limit_retry_after(creds, header, expected):
    headers = {"Retry-After": header} if header else None
    provider, _ = make_provider(creds, error_response(429, headers))
    with pytest.raises(ProviderRateLimitError) as info:
        provider.generate(request())
    assert info.value.retry_after_seconds == expected
    assert info.value.retryable


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (httpx.ReadTimeout("slow"), ProviderTimeoutError),
        (httpx.ConnectTimeout("slow"), ProviderTimeoutError),
        (httpx.ConnectError("dns"), ProviderUnavailableError),
    ],
)
def test_transport_errors_are_mapped(creds, exc, expected):
    provider, _ = make_provider(creds, exc)
    with pytest.raises(expected):
        provider.generate(request())


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (auth_exceptions.RefreshError("expired"), ProviderAuthError),
        (auth_exceptions.TransportError("net"), ProviderUnavailableError),
        (auth_exceptions.GoogleAuthError("other"), ProviderAuthError),
        (TimeoutError(), ProviderTimeoutError),
    ],
)
def test_auth_library_errors_are_mapped(creds, exc, expected):
    client = MagicMock()
    client.models.generate_content.side_effect = exc
    with pytest.raises(expected):
        VertexAIProvider(creds, client=client).generate(request())


def test_programming_errors_are_not_hidden(creds):
    client = MagicMock()
    client.models.generate_content.side_effect = TypeError("bug")
    with pytest.raises(TypeError):
        VertexAIProvider(creds, client=client).generate(request())


def test_nothing_sensitive_is_logged(creds, caplog):
    provider, _ = make_provider(creds, error_response(401))
    with caplog.at_level(logging.DEBUG), pytest.raises(ProviderAuthError):
        provider.generate(request())
    provider, _ = make_provider(creds, gemini_body('{"reply": "MODEL OUTPUT"}'))
    with caplog.at_level(logging.DEBUG):
        provider.generate(request())
    for text in (TOKEN, SECRET_PROMPT, "MODEL OUTPUT"):
        assert text not in caplog.text
    assert "provider=vertex_ai" in caplog.text


def test_provider_repr_hides_token(creds):
    provider = VertexAIProvider(creds, client=MagicMock())
    assert TOKEN not in repr(provider)
    assert TOKEN not in repr(vars(provider))


# --- factory ------------------------------------------------------------------


def test_default_factory_builds_vertex_with_configured_model(creds):
    factory = ProviderFactory(DEFAULT_BUILDERS, settings=Settings(vertex_model="gemini-custom"))
    with patch("providers.vertex_ai.genai.Client"):
        provider = factory.create("vertex_ai", vertex_credentials=creds)
    assert isinstance(provider, VertexAIProvider)
    assert provider.model == "gemini-custom"
    assert provider.project_id == "my-gcp-project"


def test_default_factory_registers_vertex_only():
    from providers import ProviderName

    assert get_provider_factory().available() == [ProviderName.VERTEX_AI]
