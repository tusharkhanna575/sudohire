"""AI provider abstraction: one interface for Vertex AI Gemini and AWS Bedrock.

- base: AIProvider (Strategy), GenerationRequest/Response
- exceptions: provider-agnostic errors (timeout, auth, rate limit, malformed output)
- credentials: the user's per-request Vertex AI token, kept as a secret
- factory: picks and builds a provider by name
- fake: offline scripted provider for tests
"""

from providers.base import (
    AIProvider,
    GenerationRequest,
    GenerationResponse,
    ProviderName,
    TokenUsage,
)
from providers.credentials import VertexCredentials
from providers.exceptions import (
    ProviderAuthError,
    ProviderError,
    ProviderMalformedOutputError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedProviderError,
)
from providers.factory import ProviderContext, ProviderFactory, get_provider_factory

__all__ = [
    "AIProvider",
    "GenerationRequest",
    "GenerationResponse",
    "ProviderAuthError",
    "ProviderContext",
    "ProviderError",
    "ProviderFactory",
    "ProviderMalformedOutputError",
    "ProviderName",
    "ProviderRateLimitError",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    "TokenUsage",
    "UnsupportedProviderError",
    "VertexCredentials",
    "get_provider_factory",
]
