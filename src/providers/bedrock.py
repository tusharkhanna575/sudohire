"""Amazon Bedrock adapter (Adapter pattern over boto3's bedrock-runtime Converse API).

Why Converse: it is Bedrock's model-neutral chat API. The same request shape
(system blocks, messages, inferenceConfig) works for every model that
supports it, so switching from Claude to another model is a config change.

How a call is authenticated:

- IAM only, through boto3's default credential chain. On Lambda that is the
  function's execution role; locally it is the developer's AWS profile.
- The signed-in user's Google token is never given to this class. The
  factory builds it without user credentials, and its constructor takes
  none.

Structured output: when the prompt carries a JSON schema, the request sets
`outputConfig.textFormat` to `json_schema`, so Bedrock constrains decoding to
that schema. Bedrock accepts only a subset of JSON Schema (no length or
numeric limits, at most 12 optional and 16 union-typed properties), so
`to_bedrock_schema()` strips what it rejects and marks every property
required. A schema that is still too complex is sent without the constraint;
the prompt already asks for JSON. Either way the base class validates the
reply with the full Pydantic model, including the limits stripped here.

Timeouts and retries are explicit: one attempt, a short connect timeout and a
read timeout from settings. The caller decides whether to retry.

Errors from botocore are turned into providers.exceptions types with fixed
messages. AWS error messages are dropped (`from None`) because they can echo
request details. Nothing here logs: the base class logs metadata only.
"""

import json
from functools import lru_cache
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectTimeoutError,
    EndpointConnectionError,
    NoCredentialsError,
    NoRegionError,
    PartialCredentialsError,
    ReadTimeoutError,
)

from providers.base import AIProvider, GenerationRequest, GenerationResponse, TokenUsage
from providers.exceptions import (
    ProviderAuthError,
    ProviderError,
    ProviderMalformedOutputError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedProviderError,
)

#: Claude Haiku 5.5 through the US geo cross-Region inference profile. The
#: bare model id is only served in-Region in eu-west-2, so a profile is needed
#: elsewhere. Override with BEDROCK_MODEL (e.g. eu.anthropic.claude-haiku-5-5).
DEFAULT_BEDROCK_MODEL = "us.anthropic.claude-haiku-5-5"
DEFAULT_CONNECT_TIMEOUT_SECONDS = 5.0
DEFAULT_READ_TIMEOUT_SECONDS = 60.0

#: Bedrock structured-output limits (JSON Schema subset).
MAX_OPTIONAL_PROPERTIES = 12
MAX_UNION_PROPERTIES = 16
_UNSUPPORTED_KEYWORDS = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "maxItems",
        "uniqueItems",
        "minProperties",
        "maxProperties",
    }
)
_SUPPORTED_FORMATS = frozenset(
    {"date-time", "time", "date", "duration", "email", "hostname", "uri", "ipv4", "ipv6", "uuid"}
)

#: Stop reasons that mean a guardrail or content filter stopped the answer.
_BLOCKED_STOP_REASONS = frozenset({"guardrail_intervened", "content_filtered"})
#: Stop reasons that mean the JSON is cut off or broken.
_MALFORMED_STOP_REASONS = frozenset({"max_tokens", "malformed_model_output"})

_AUTH_ERROR_CODES = frozenset(
    {
        "AccessDeniedException",
        "UnrecognizedClientException",
        "InvalidSignatureException",
        "ExpiredTokenException",
        "IncompleteSignature",
        "MissingAuthenticationTokenException",
    }
)
_RATE_LIMIT_ERROR_CODES = frozenset({"ThrottlingException", "ServiceQuotaExceededException"})
_UNAVAILABLE_ERROR_CODES = frozenset(
    {
        "ServiceUnavailableException",
        "ModelNotReadyException",
        "InternalServerException",
        "ModelErrorException",
    }
)


@lru_cache(maxsize=8)
def _shared_client(region: str | None, connect_timeout: float, read_timeout: float) -> Any:
    """One bedrock-runtime client per region and timeout pair, reused across requests.

    Safe to share: the client holds only the Lambda role's credentials, never
    a user's, and boto3 clients are thread-safe.
    """
    config = Config(
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        # One attempt in total: no hidden retries inside the Lambda's time budget.
        retries={"mode": "standard", "total_max_attempts": 1},
    )
    return boto3.client("bedrock-runtime", region_name=region, config=config)


class BedrockProvider(AIProvider):
    """A model on Amazon Bedrock, called through Converse with the Lambda's IAM role.

    The read timeout is fixed per client, not per request, because botocore
    cannot change it per call. `read_timeout_seconds` bounds each call, not
    `GenerationRequest.timeout_seconds`.
    """

    name = "bedrock"

    def __init__(  # pylint: disable=too-many-arguments
        self,
        *,
        model: str = DEFAULT_BEDROCK_MODEL,
        region: str | None = None,
        connect_timeout_seconds: float = DEFAULT_CONNECT_TIMEOUT_SECONDS,
        read_timeout_seconds: float = DEFAULT_READ_TIMEOUT_SECONDS,
        structured_output: bool = True,
        client: Any = None,
    ):
        if not model or not model.strip():
            raise ValueError("model must not be empty")
        if connect_timeout_seconds <= 0 or read_timeout_seconds <= 0:
            raise ValueError("timeouts must be positive")
        self.model = model.strip()
        self.structured_output = structured_output
        if client is None:
            try:
                client = _shared_client(region, connect_timeout_seconds, read_timeout_seconds)
            except NoRegionError:
                raise UnsupportedProviderError(
                    "No AWS region is set for Bedrock", provider=self.name
                ) from None
        self._client = client

    def _build_request(self, request: GenerationRequest) -> dict[str, Any]:
        params: dict[str, Any] = {
            "modelId": self.model,
            "system": [{"text": request.system}],
            "messages": [{"role": "user", "content": [{"text": request.user}]}],
            "inferenceConfig": {
                "maxTokens": request.max_output_tokens,
                "temperature": request.temperature,
            },
        }
        schema = (
            to_bedrock_schema(request.response_schema)
            if self.structured_output and request.response_schema
            else None
        )
        if schema is not None:
            params["outputConfig"] = {
                "textFormat": {
                    "type": "json_schema",
                    "structure": {
                        "jsonSchema": {
                            "schema": json.dumps(schema, separators=(",", ":")),
                            "name": _schema_name(request.purpose),
                        }
                    },
                }
            }
        return params

    def _generate(self, request: GenerationRequest) -> GenerationResponse:
        try:
            response = self._client.converse(**self._build_request(request))
        except (ClientError, BotoCoreError) as exc:
            raise _translate_error(exc) from None
        return self._to_response(response)

    def _to_response(self, response: dict[str, Any]) -> GenerationResponse:
        stop_reason = response.get("stopReason")
        if stop_reason in _BLOCKED_STOP_REASONS:
            raise ProviderUnavailableError(
                "Amazon Bedrock stopped the answer with its content filters", provider=self.name
            )
        if stop_reason == "model_context_window_exceeded":
            raise ProviderUnavailableError(
                "The documents are too long for the Bedrock model", provider=self.name
            )
        if stop_reason in _MALFORMED_STOP_REASONS:
            raise ProviderMalformedOutputError(
                "The Bedrock model's answer was cut off or malformed", provider=self.name
            )

        text = _message_text(response)
        if not text:
            raise ProviderUnavailableError(
                "Amazon Bedrock returned an empty answer", provider=self.name
            )

        usage = response.get("usage") or {}
        return GenerationResponse(
            text=text,
            provider=self.name,
            model=self.model,
            usage=TokenUsage(
                input_tokens=usage.get("inputTokens"),
                output_tokens=usage.get("outputTokens"),
            ),
            finish_reason=stop_reason,
        )


def _message_text(response: dict[str, Any]) -> str:
    """Join the reply's text blocks, skipping reasoning and other block types."""
    message = (response.get("output") or {}).get("message") or {}
    return "".join(
        block["text"]
        for block in message.get("content") or []
        if isinstance(block.get("text"), str)
    )


def _schema_name(purpose: str) -> str:
    """A schema name Bedrock accepts: letters, digits, underscores and hyphens."""
    cleaned = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in purpose)
    return (cleaned or "response")[:64]


def to_bedrock_schema(schema: dict[str, Any]) -> dict[str, Any] | None:
    """Rewrite a Pydantic JSON schema into the subset Bedrock structured output accepts.

    - Drops length, size and numeric limits and unsupported string formats.
    - Keeps `minItems` only when it is 0 or 1.
    - Sets `additionalProperties: false` on every object.
    - Lists every property in `required`. Optional fields in our models are
      nullable or have list defaults, so the model writes null or [] instead
      of leaving them out, which keeps the schema under the optional limit.

    Returns None when the result still exceeds Bedrock's union-typed
    property limit, so the caller can send the request without it.
    """
    converted = _convert(schema)
    if _count_union_properties(converted) > MAX_UNION_PROPERTIES:
        return None
    return converted


def _convert(node: Any) -> Any:
    if isinstance(node, list):
        return [_convert(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in _UNSUPPORTED_KEYWORDS:
            continue
        if key == "format" and value not in _SUPPORTED_FORMATS:
            continue
        if key == "minItems" and value not in (0, 1):
            out[key] = 1
            continue
        if key in ("properties", "$defs", "definitions") and isinstance(value, dict):
            out[key] = {name: _convert(sub) for name, sub in value.items()}
        else:
            out[key] = _convert(value)
    if out.get("type") == "object" or "properties" in out:
        out["additionalProperties"] = False
        out["required"] = list(out.get("properties", {}))
    return out


def _count_union_properties(schema: dict[str, Any]) -> int:
    """Count properties typed as a union (anyOf or a type array), across all objects."""
    count = 0
    stack: list[Any] = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
            continue
        if not isinstance(node, dict):
            continue
        for prop in (node.get("properties") or {}).values():
            if isinstance(prop, dict) and ("anyOf" in prop or isinstance(prop.get("type"), list)):
                count += 1
        stack.extend(node.values())
    return count


def _translate_error(exc: Exception) -> ProviderError:  # pylint: disable=too-many-return-statements
    """Map a botocore exception to a provider error with a fixed message."""
    provider = BedrockProvider.name

    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code", "")
        if code in _AUTH_ERROR_CODES:
            return ProviderAuthError(
                "The service is not allowed to call this Amazon Bedrock model. Check the "
                "Lambda role's bedrock:InvokeModel permission and the model access settings.",
                provider=provider,
            )
        if code in _RATE_LIMIT_ERROR_CODES:
            return ProviderRateLimitError(
                "Amazon Bedrock rate limit or quota reached. Try again shortly.",
                provider=provider,
            )
        if code == "ModelTimeoutException":
            return _timeout()
        if code in _UNAVAILABLE_ERROR_CODES:
            return ProviderUnavailableError(
                "Amazon Bedrock is unavailable right now. Try again shortly.", provider=provider
            )
        if code == "ResourceNotFoundException":
            return UnsupportedProviderError(
                "The configured Bedrock model was not found in this region", provider=provider
            )
        if code == "ValidationException":
            return UnsupportedProviderError(
                "Amazon Bedrock rejected the request for the configured model. Check the "
                "model id, region and that it supports structured output.",
                provider=provider,
            )
        return ProviderUnavailableError("Amazon Bedrock rejected the request", provider=provider)

    if isinstance(exc, (ReadTimeoutError, ConnectTimeoutError)):
        return _timeout()
    if isinstance(exc, (NoCredentialsError, PartialCredentialsError)):
        return ProviderAuthError("No AWS credentials are available for Bedrock", provider=provider)
    if isinstance(exc, EndpointConnectionError):
        return ProviderUnavailableError("Could not reach Amazon Bedrock", provider=provider)
    return ProviderUnavailableError("Amazon Bedrock call failed", provider=provider)


def _timeout() -> ProviderTimeoutError:
    return ProviderTimeoutError(
        "Amazon Bedrock did not respond in time", provider=BedrockProvider.name
    )
