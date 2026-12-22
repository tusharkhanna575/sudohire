"""Vertex AI Gemini adapter (Adapter pattern over the Google Gen AI SDK).

Why google-genai and not the older `vertexai` package: Google deprecated the
generative AI module of the Vertex AI SDK on 2025-06-24 and removed it on
2026-06-24, and points to the Google Gen AI SDK (`google-genai`) instead. That
SDK talks to Vertex AI when built with `vertexai=True`, and it accepts any
`google.auth` credentials object, so it can run as the signed-in user.

How a call is authenticated:

- The user's short-lived access token (from their Google sign-in) is wrapped
  in `google.oauth2.credentials.Credentials(token=...)`. It has no refresh
  token, so the SDK cannot refresh it; when it expires Google answers 401
  and the user signs in again.
- The call runs in the user's own Google Cloud project and region, so the
  user's IAM role (roles/aiplatform.user) and billing apply.
- No service account, API key or Application Default Credentials are used.

The adapter asks for JSON (`response_mime_type="application/json"`) and
passes the prompt's JSON schema when there is one. The base class still
validates the reply with Pydantic, because the schema is guidance to the
model, not a guarantee.

Errors from the SDK, httpx and google.auth are turned into the
providers.exceptions types with fixed messages. The SDK's own messages are
dropped (`from None`) because Google can echo request details in them.
Nothing here logs: the base class logs metadata only.
"""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
from google import genai
from google.auth import exceptions as auth_exceptions
from google.genai import errors as genai_errors
from google.genai import types
from google.oauth2.credentials import Credentials

from providers.base import AIProvider, GenerationRequest, GenerationResponse, TokenUsage
from providers.credentials import VertexCredentials
from providers.exceptions import (
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)

DEFAULT_VERTEX_MODEL = "gemini-3.8-flash"
VERTEX_API_VERSION = "v1"

#: Finish reasons that mean the model refused or was stopped by a filter.
_BLOCKED_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "MODEL_ARMOR",
    }
)

#: Exceptions the SDK and its transport raise. Anything else is a bug and propagates.
_SDK_ERRORS = (
    genai_errors.APIError,
    httpx.HTTPError,
    auth_exceptions.GoogleAuthError,
    TimeoutError,
)


class VertexAIProvider(AIProvider):
    """Gemini on Vertex AI, called with the user's own OAuth token and project.

    Build one per request (the factory does). Call `close()` when done to
    release the HTTP connection pool.
    """

    name = "vertex_ai"

    def __init__(
        self,
        credentials: VertexCredentials,
        *,
        model: str = DEFAULT_VERTEX_MODEL,
        client: genai.Client | None = None,
        http_options: types.HttpOptions | None = None,
    ):
        if not model or not model.strip():
            raise ValueError("model must not be empty")
        self.model = model
        self.project_id = credentials.project_id
        self.location = credentials.location
        self._client = client or self._build_client(credentials, http_options)

    @staticmethod
    def _build_client(
        credentials: VertexCredentials, http_options: types.HttpOptions | None
    ) -> genai.Client:
        user_credentials = Credentials(token=credentials.access_token.get_secret_value())
        options = http_options or types.HttpOptions()
        options = options.model_copy(
            update={
                "api_version": options.api_version or VERTEX_API_VERSION,
                # One attempt: the analysis runs inside a Lambda with a fixed
                # time budget, and the caller decides whether to retry.
                "retry_options": options.retry_options or types.HttpRetryOptions(attempts=1),
            }
        )
        return genai.Client(
            vertexai=True,
            credentials=user_credentials,
            project=credentials.project_id,
            location=credentials.location,
            http_options=options,
        )

    def close(self) -> None:
        """Release the SDK's HTTP client."""
        self._client.close()

    def _build_config(self, request: GenerationRequest) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=request.system,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
            candidate_count=1,
            response_mime_type="application/json",
            response_json_schema=request.response_schema,
            # HttpOptions.timeout is in milliseconds.
            http_options=types.HttpOptions(timeout=int(request.timeout_seconds * 1000)),
        )

    def _generate(self, request: GenerationRequest) -> GenerationResponse:
        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=request.user,
                config=self._build_config(request),
            )
        except _SDK_ERRORS as exc:
            raise _translate_error(exc, request) from None
        return self._to_response(response)

    def _to_response(self, response: types.GenerateContentResponse) -> GenerationResponse:
        feedback = response.prompt_feedback
        if feedback is not None and feedback.block_reason is not None:
            raise ProviderUnavailableError(
                "Vertex AI blocked the request with its safety filters", provider=self.name
            )
        if not response.candidates:
            raise ProviderUnavailableError("Vertex AI returned no answer", provider=self.name)

        candidate = response.candidates[0]
        finish_reason = _enum_name(candidate.finish_reason)
        text = _candidate_text(candidate)
        if finish_reason in _BLOCKED_FINISH_REASONS:
            raise ProviderUnavailableError(
                "Vertex AI stopped the answer with its safety filters", provider=self.name
            )
        if not text:
            raise ProviderUnavailableError("Vertex AI returned an empty answer", provider=self.name)

        usage = response.usage_metadata
        return GenerationResponse(
            text=text,
            provider=self.name,
            model=self.model,
            usage=TokenUsage(
                input_tokens=usage.prompt_token_count if usage else None,
                output_tokens=usage.candidates_token_count if usage else None,
            ),
            finish_reason=finish_reason.lower() if finish_reason else None,
        )


def _candidate_text(candidate: types.Candidate) -> str:
    """Join the answer's text parts, skipping the model's 'thought' parts."""
    if candidate.content is None or not candidate.content.parts:
        return ""
    return "".join(part.text for part in candidate.content.parts if part.text and not part.thought)


def _enum_name(value: Any) -> str | None:
    if value is None:
        return None
    return str(getattr(value, "value", value)).upper()


def _retry_after_seconds(exc: genai_errors.APIError) -> float | None:
    """Read Retry-After (seconds or HTTP date) from the response, if Google sent it."""
    headers = getattr(exc.response, "headers", None)
    raw = headers.get("retry-after") if headers is not None else None
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        delta = parsedate_to_datetime(raw) - datetime.now(timezone.utc)
        return max(0.0, delta.total_seconds())
    except (TypeError, ValueError):
        return None


def _translate_error(  # pylint: disable=too-many-return-statements
    exc: Exception, request: GenerationRequest
) -> Exception:
    """Map an SDK, transport or auth exception to a provider error with a fixed message."""
    provider = VertexAIProvider.name

    if isinstance(exc, genai_errors.APIError):
        code = exc.code
        if code == 401:
            return ProviderAuthError(
                "Your Google sign-in for Vertex AI has expired or is invalid. Connect again.",
                provider=provider,
            )
        if code == 403:
            return ProviderAuthError(
                "Your Google account cannot use Vertex AI in this project. Check that the "
                "Vertex AI API is enabled and that you have the Vertex AI User role.",
                provider=provider,
            )
        if code == 429:
            return ProviderRateLimitError(
                "Vertex AI quota or rate limit reached. Try again shortly.",
                provider=provider,
                retry_after_seconds=_retry_after_seconds(exc),
            )
        if code in (408, 504):
            return _timeout(request)
        if code == 404:
            return ProviderUnavailableError(
                "The Gemini model is not available in this project or region", provider=provider
            )
        if code is not None and code >= 500:
            return ProviderUnavailableError(
                "Vertex AI is unavailable right now. Try again shortly.", provider=provider
            )
        return ProviderUnavailableError("Vertex AI rejected the request", provider=provider)

    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return _timeout(request)
    if isinstance(exc, (auth_exceptions.RefreshError, auth_exceptions.DefaultCredentialsError)):
        return ProviderAuthError(
            "Your Google sign-in for Vertex AI has expired. Connect again.", provider=provider
        )
    if isinstance(exc, (httpx.TransportError, auth_exceptions.TransportError)):
        return ProviderUnavailableError("Could not reach Vertex AI", provider=provider)
    if isinstance(exc, auth_exceptions.GoogleAuthError):
        return ProviderAuthError("Google sign-in for Vertex AI failed", provider=provider)
    return ProviderUnavailableError("Vertex AI call failed", provider=provider)


def _timeout(request: GenerationRequest) -> ProviderTimeoutError:
    return ProviderTimeoutError(
        f"vertex_ai did not respond within {request.timeout_seconds:g}s",
        provider=VertexAIProvider.name,
    )
