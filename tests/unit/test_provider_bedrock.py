"""Amazon Bedrock adapter tests.

A real boto3 bedrock-runtime client runs under botocore's Stubber, so every
request is validated against the actual Converse API model (including
outputConfig) and no network call is made. Transport-level failures that the
Stubber cannot raise (timeouts, missing credentials) use a mock client.
"""

import json
import logging
from unittest.mock import MagicMock, patch

import boto3
import pytest
from botocore.exceptions import (
    ConnectTimeoutError,
    EndpointConnectionError,
    NoCredentialsError,
    NoRegionError,
    ReadTimeoutError,
)
from botocore.stub import Stubber

from core.config import Settings
from prompts import build_jd_extraction_prompt
from providers import (
    BedrockProvider,
    GenerationRequest,
    ProviderAuthError,
    ProviderFactory,
    ProviderMalformedOutputError,
    ProviderName,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedProviderError,
    VertexCredentials,
)
from providers import bedrock as bedrock_module
from providers.bedrock import (
    DEFAULT_BEDROCK_MODEL,
    MAX_UNION_PROPERTIES,
    to_bedrock_schema,
)
from providers.factory import DEFAULT_BUILDERS
from schemas.llm_outputs import JobProfile, ResumeFeedback, ResumeProfile, SkillsInterpretation

MODEL = "us.anthropic.claude-haiku-5-5"
SECRET_PROMPT = "CONFIDENTIAL RESUME LINE"
GOOGLE_TOKEN = "ya29.user-google-token"
JD_REPLY = '{"title": "Backend Engineer", "seniority": "mid", "responsibilities": []}'


def converse_body(text="{}", stop="end_turn", content=None):
    return {
        "output": {
            "message": {"role": "assistant", "content": content or [{"text": text}]},
        },
        "stopReason": stop,
        "usage": {"inputTokens": 120, "outputTokens": 30, "totalTokens": 150},
        "metrics": {"latencyMs": 42},
    }


@pytest.fixture
def client():
    return boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    )


@pytest.fixture
def stubber(client):
    with Stubber(client) as stub:
        yield stub
        stub.assert_no_pending_responses()


def make_provider(client, **kwargs):
    return BedrockProvider(model=MODEL, client=client, **kwargs)


def request(**kwargs):
    defaults = {"system": "You are an analyst.", "user": SECRET_PROMPT}
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


# --- request shape ----------------------------------------------------------


def test_sends_converse_request_with_system_user_and_inference_config(client, stubber):
    stubber.add_response(
        "converse",
        converse_body("{}"),
        {
            "modelId": MODEL,
            "system": [{"text": "You are an analyst."}],
            "messages": [{"role": "user", "content": [{"text": SECRET_PROMPT}]}],
            "inferenceConfig": {"maxTokens": 2048, "temperature": 0.0},
        },
    )
    make_provider(client).generate(request(max_output_tokens=2048))


def test_requests_structured_output_with_bedrock_schema(client, stubber):
    spec = build_jd_extraction_prompt("Backend Engineer. Required: Python, AWS.")
    captured = {}

    def capture(params, **_):
        captured.update(params)

    client.meta.events.register("provide-client-params.bedrock-runtime.Converse", capture)
    stubber.add_response("converse", converse_body(JD_REPLY))
    make_provider(client).generate(GenerationRequest.from_prompt(spec))

    text_format = captured["outputConfig"]["textFormat"]
    assert text_format["type"] == "json_schema"
    sent = text_format["structure"]["jsonSchema"]
    assert sent["name"] == spec.name
    assert json.loads(sent["schema"]) == to_bedrock_schema(spec.response_schema())


def test_no_output_config_without_schema_or_when_disabled(client, stubber):
    spec = build_jd_extraction_prompt("Backend Engineer.")
    captured = []
    client.meta.events.register(
        "provide-client-params.bedrock-runtime.Converse",
        lambda params, **_: captured.append(params),
    )
    stubber.add_response("converse", converse_body("{}"))
    stubber.add_response("converse", converse_body("{}"))
    make_provider(client).generate(request())
    make_provider(client, structured_output=False).generate(GenerationRequest.from_prompt(spec))
    assert all("outputConfig" not in params for params in captured)


def test_empty_model_and_bad_timeouts_rejected(client):
    with pytest.raises(ValueError):
        BedrockProvider(model=" ", client=client)
    with pytest.raises(ValueError):
        BedrockProvider(read_timeout_seconds=0, client=client)


def test_real_client_has_explicit_timeouts_and_no_retries():
    bedrock_module._shared_client.cache_clear()
    provider = BedrockProvider(
        region="eu-west-1", connect_timeout_seconds=3, read_timeout_seconds=45
    )
    config = provider._client.meta.config
    assert provider._client.meta.region_name == "eu-west-1"
    assert config.connect_timeout == 3
    assert config.read_timeout == 45
    assert config.retries["total_max_attempts"] == 1
    # The client is shared between requests with the same settings.
    assert (
        BedrockProvider(
            region="eu-west-1", connect_timeout_seconds=3, read_timeout_seconds=45
        )._client
        is provider._client
    )
    bedrock_module._shared_client.cache_clear()


def test_missing_region_is_unsupported():
    bedrock_module._shared_client.cache_clear()
    with (
        patch.object(bedrock_module.boto3, "client", side_effect=NoRegionError()),
        pytest.raises(UnsupportedProviderError),
    ):
        BedrockProvider()
    bedrock_module._shared_client.cache_clear()


# --- responses ----------------------------------------------------------------


def test_response_text_usage_and_stop_reason(client, stubber):
    stubber.add_response("converse", converse_body('{"a": 1}'))
    response = make_provider(client).generate(request())
    assert response.text == '{"a": 1}'
    assert response.provider == "bedrock"
    assert response.model == MODEL
    assert response.usage.input_tokens == 120
    assert response.usage.output_tokens == 30
    assert response.finish_reason == "end_turn"
    assert response.latency_ms is not None


def test_reasoning_blocks_are_skipped(client, stubber):
    content = [
        {"reasoningContent": {"reasoningText": {"text": "thinking...", "signature": "sig"}}},
        {"text": '{"a": '},
        {"text": "1}"},
    ]
    stubber.add_response("converse", converse_body(content=content))
    assert make_provider(client).generate(request()).text == '{"a": 1}'


def test_structured_output_end_to_end(client, stubber):
    stubber.add_response("converse", converse_body(JD_REPLY))
    spec = build_jd_extraction_prompt("Backend Engineer. Required: Python.")
    result = make_provider(client).generate_structured(spec)
    assert isinstance(result, JobProfile)
    assert result.title == "Backend Engineer"


@pytest.mark.parametrize(
    ("stop", "text", "expected"),
    [
        ("guardrail_intervened", "{}", ProviderUnavailableError),
        ("content_filtered", "{}", ProviderUnavailableError),
        ("model_context_window_exceeded", "{}", ProviderUnavailableError),
        ("max_tokens", '{"a": ', ProviderMalformedOutputError),
        ("malformed_model_output", "{", ProviderMalformedOutputError),
        ("end_turn", "", ProviderUnavailableError),
    ],
)
def test_bad_stop_reasons_and_empty_answers(client, stubber, stop, text, expected):
    stubber.add_response("converse", converse_body(text, stop=stop))
    with pytest.raises(expected) as info:
        make_provider(client).generate(request())
    assert info.value.provider == "bedrock"


# --- errors -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "status", "expected"),
    [
        ("AccessDeniedException", 403, ProviderAuthError),
        ("UnrecognizedClientException", 403, ProviderAuthError),
        ("ExpiredTokenException", 403, ProviderAuthError),
        ("ThrottlingException", 429, ProviderRateLimitError),
        ("ServiceQuotaExceededException", 400, ProviderRateLimitError),
        ("ModelTimeoutException", 408, ProviderTimeoutError),
        ("ServiceUnavailableException", 503, ProviderUnavailableError),
        ("ModelNotReadyException", 429, ProviderUnavailableError),
        ("InternalServerException", 500, ProviderUnavailableError),
        ("ModelErrorException", 424, ProviderUnavailableError),
        ("ResourceNotFoundException", 404, UnsupportedProviderError),
        ("ValidationException", 400, UnsupportedProviderError),
        ("SomethingNewException", 400, ProviderUnavailableError),
    ],
)
def test_client_errors_are_mapped_with_fixed_messages(client, stubber, code, status, expected):
    aws_message = f"echo of {SECRET_PROMPT}"
    stubber.add_client_error(
        "converse", service_error_code=code, service_message=aws_message, http_status_code=status
    )
    with pytest.raises(expected) as info:
        make_provider(client).generate(request())
    assert info.value.provider == "bedrock"
    assert SECRET_PROMPT not in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (ReadTimeoutError(endpoint_url="https://bedrock"), ProviderTimeoutError),
        (ConnectTimeoutError(endpoint_url="https://bedrock"), ProviderTimeoutError),
        (EndpointConnectionError(endpoint_url="https://bedrock"), ProviderUnavailableError),
        (NoCredentialsError(), ProviderAuthError),
    ],
)
def test_transport_and_credential_errors_are_mapped(exc, expected):
    client = MagicMock()
    client.converse.side_effect = exc
    with pytest.raises(expected):
        make_provider(client).generate(request())


def test_programming_errors_are_not_hidden():
    client = MagicMock()
    client.converse.side_effect = KeyError("bug")
    with pytest.raises(KeyError):
        make_provider(client).generate(request())


def test_nothing_sensitive_is_logged(client, stubber, caplog):
    stubber.add_client_error("converse", service_error_code="AccessDeniedException")
    stubber.add_response("converse", converse_body(f'{{"echo": "{SECRET_PROMPT}"}}'))
    provider = make_provider(client)
    with caplog.at_level(logging.DEBUG, logger="providers"), pytest.raises(ProviderAuthError):
        provider.generate(request())
    with caplog.at_level(logging.DEBUG, logger="providers"):
        provider.generate(request())
    assert SECRET_PROMPT not in caplog.text
    assert "provider=bedrock" in caplog.text


# --- schema conversion ----------------------------------------------------------


def _walk(node):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item)


@pytest.mark.parametrize("model", [JobProfile, ResumeProfile, SkillsInterpretation, ResumeFeedback])
def test_prompt_schemas_fit_bedrock_subset(model):
    schema = to_bedrock_schema(model.model_json_schema())
    assert schema is not None
    for node in _walk(schema):
        assert not {"maxLength", "minLength", "maximum", "minimum", "maxItems"} & set(node)
        if "properties" in node:
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])
        if "minItems" in node:
            assert node["minItems"] in (0, 1)


def test_schema_conversion_keeps_property_names_that_look_like_keywords():
    schema = {
        "type": "object",
        "properties": {
            "maximum": {"type": "integer", "minimum": 0, "maximum": 5},
            "format": {"type": "string", "format": "email"},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 3},
            "site": {"type": "string", "format": "custom-format"},
        },
    }
    converted = to_bedrock_schema(schema)
    assert set(converted["properties"]) == {"maximum", "format", "tags", "site"}
    assert converted["properties"]["maximum"] == {"type": "integer"}
    assert converted["properties"]["format"]["format"] == "email"
    assert converted["properties"]["tags"]["minItems"] == 1
    assert "format" not in converted["properties"]["site"]
    assert converted["required"] == ["maximum", "format", "tags", "site"]


def test_schema_too_many_unions_is_sent_unconstrained():
    nullable = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    schema = {
        "type": "object",
        "properties": {f"f{i}": dict(nullable) for i in range(MAX_UNION_PROPERTIES + 1)},
    }
    assert to_bedrock_schema(schema) is None


def test_schema_name_is_sanitised():
    assert bedrock_module._schema_name("jd extraction/v1") == "jd_extraction_v1"
    assert bedrock_module._schema_name("") == "response"


# --- factory ------------------------------------------------------------------


def test_factory_builds_bedrock_from_settings_without_user_token():
    settings = Settings(
        bedrock_model="eu.anthropic.claude-haiku-5-5",
        bedrock_region="eu-west-1",
        bedrock_read_timeout_seconds=40,
        bedrock_structured_output=False,
    )
    creds = VertexCredentials(access_token=GOOGLE_TOKEN, project_id="my-gcp-project")
    with patch("providers.factory.BedrockProvider", wraps=BedrockProvider) as built:
        provider = ProviderFactory(DEFAULT_BUILDERS, settings).create(
            "bedrock", vertex_credentials=creds
        )
    assert isinstance(provider, BedrockProvider)
    assert provider.model == "eu.anthropic.claude-haiku-5-5"
    assert provider.structured_output is False
    kwargs = built.call_args.kwargs
    assert kwargs["region"] == "eu-west-1"
    assert kwargs["read_timeout_seconds"] == 40
    assert GOOGLE_TOKEN not in repr(kwargs)
    assert ProviderName.BEDROCK in ProviderFactory(DEFAULT_BUILDERS, settings).available()
    bedrock_module._shared_client.cache_clear()


def test_default_model_setting_matches_adapter_default():
    assert Settings().bedrock_model == DEFAULT_BEDROCK_MODEL
