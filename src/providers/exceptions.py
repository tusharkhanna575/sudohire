"""Provider-agnostic errors.

Each vendor adapter (Vertex AI in step 9, Bedrock in step 10) translates its
SDK's exceptions into these, so the analysis service and the API layer
handle one set of errors whichever provider ran.

Messages are fixed, safe text. They never include prompts, model output,
resume content or credentials, because they are logged and may be returned
to the client.
"""


class ProviderError(Exception):
    """Base class for every AI provider failure."""

    #: Whether retrying the same request later could succeed.
    retryable: bool = False
    #: Suggested HTTP status when this error reaches the API layer.
    http_status: int = 502
    #: Stable machine-readable code for API responses.
    code: str = "PROVIDER_ERROR"

    def __init__(self, message: str, *, provider: str | None = None):
        self.provider = provider
        super().__init__(message)


class ProviderTimeoutError(ProviderError):
    """The provider did not answer within the request timeout."""

    retryable = True
    http_status = 504
    code = "PROVIDER_TIMEOUT"


class ProviderAuthError(ProviderError):
    """Missing, invalid or expired credentials, or missing permissions.

    For Vertex AI this usually means the user's Google access token expired
    or their account lacks roles/aiplatform.user on their project. For
    Bedrock it means the Lambda role cannot invoke the model.
    """

    http_status = 401
    code = "PROVIDER_AUTH_ERROR"


class ProviderRateLimitError(ProviderError):
    """The provider throttled the request or a quota was exhausted."""

    retryable = True
    http_status = 429
    code = "PROVIDER_RATE_LIMITED"

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        retry_after_seconds: float | None = None,
    ):
        super().__init__(message, provider=provider)
        self.retry_after_seconds = retry_after_seconds


class ProviderMalformedOutputError(ProviderError):
    """The model answered, but not with JSON matching the expected schema.

    `errors` holds field locations and error types only, never values.
    """

    code = "PROVIDER_MALFORMED_OUTPUT"

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        errors: list[dict] | None = None,
    ):
        super().__init__(message, provider=provider)
        self.errors = errors or []


class ProviderUnavailableError(ProviderError):
    """The provider failed for another reason (outage, content filter, bad request)."""

    retryable = True
    http_status = 503
    code = "PROVIDER_UNAVAILABLE"


class UnsupportedProviderError(ProviderError):
    """The requested provider name is unknown or has no implementation yet."""

    http_status = 400
    code = "UNSUPPORTED_PROVIDER"


class ProviderDisabledError(UnsupportedProviderError):
    """The provider exists but this deployment turned it off (ENABLED_PROVIDERS)."""

    http_status = 403
    code = "PROVIDER_DISABLED"
