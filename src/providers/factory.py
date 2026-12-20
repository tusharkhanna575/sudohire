"""Pick and build the AIProvider for one request (Factory pattern).

The caller passes the provider name the user chose. The factory checks the
credentials that provider needs before building it:

- vertex_ai: the user's VertexCredentials (OAuth access token + project) are
  required. Missing credentials raise ProviderAuthError.
- bedrock: runs with the Lambda's IAM role. User credentials are never passed
  to it, even when the caller has them.

The default factory registers the Vertex AI adapter (step 9) and the Bedrock
adapter (step 10). Tests build a ProviderFactory with their own builders (for
example one that returns FakeProvider).
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from core.config import Settings, get_settings
from providers.base import AIProvider, ProviderName
from providers.bedrock import BedrockProvider
from providers.credentials import VertexCredentials
from providers.exceptions import (
    ProviderAuthError,
    ProviderDisabledError,
    UnsupportedProviderError,
)
from providers.vertex_ai import VertexAIProvider


@dataclass(frozen=True)
class ProviderContext:
    """Everything a builder may use. `vertex_credentials` is set only for Vertex AI."""

    settings: Settings
    vertex_credentials: VertexCredentials | None = None


ProviderBuilder = Callable[[ProviderContext], AIProvider]

#: Providers that act as the signed-in user and need their OAuth token.
USER_TOKEN_PROVIDERS = frozenset({ProviderName.VERTEX_AI})


def parse_provider_name(name: str | ProviderName) -> ProviderName:
    """Turn user input into a ProviderName, or raise UnsupportedProviderError."""
    if isinstance(name, ProviderName):
        return name
    try:
        return ProviderName(str(name).strip().lower())
    except ValueError:
        allowed = ", ".join(p.value for p in ProviderName)
        raise UnsupportedProviderError(f"Unknown AI provider. Choose one of: {allowed}") from None


class ProviderFactory:
    """Maps provider names to builders and enforces each provider's credential rules."""

    def __init__(
        self,
        builders: Mapping[ProviderName, ProviderBuilder] | None = None,
        settings: Settings | None = None,
    ):
        self._builders = dict(builders or {})
        self._settings = settings or get_settings()

    def available(self) -> list[ProviderName]:
        """Providers that are registered and enabled, the default first."""
        enabled = [ProviderName(name) for name in self._settings.enabled_providers]
        return [p for p in enabled if p in self._builders]

    def create(
        self,
        name: str | ProviderName,
        *,
        vertex_credentials: VertexCredentials | None = None,
    ) -> AIProvider:
        """Build a provider for one request. Do not cache the result across users."""
        provider = parse_provider_name(name)
        if provider.value not in self._settings.enabled_providers:
            raise ProviderDisabledError(
                f"The {provider.value} provider is turned off on this server",
                provider=provider.value,
            )
        builder = self._builders.get(provider)
        if builder is None:
            raise UnsupportedProviderError(
                f"The {provider.value} provider is not available yet", provider=provider.value
            )
        if provider in USER_TOKEN_PROVIDERS:
            if vertex_credentials is None:
                raise ProviderAuthError(
                    "Connect your Google account to use Vertex AI", provider=provider.value
                )
            context = ProviderContext(self._settings, vertex_credentials)
        else:
            context = ProviderContext(self._settings)
        return builder(context)


def build_vertex_ai(context: ProviderContext) -> AIProvider:
    """Vertex AI Gemini as the signed-in user, in their own project and region."""
    if context.vertex_credentials is None:  # the factory checks first; this guards direct use
        raise ProviderAuthError(
            "Connect your Google account to use Vertex AI", provider=ProviderName.VERTEX_AI.value
        )
    return VertexAIProvider(context.vertex_credentials, model=context.settings.vertex_model)


def build_bedrock(context: ProviderContext) -> AIProvider:
    """Bedrock with the Lambda's IAM role. Only settings are read; never user credentials."""
    settings = context.settings
    return BedrockProvider(
        model=settings.bedrock_model,
        region=settings.bedrock_region,
        connect_timeout_seconds=settings.bedrock_connect_timeout_seconds,
        read_timeout_seconds=settings.bedrock_read_timeout_seconds,
        structured_output=settings.bedrock_structured_output,
    )


#: Builders for the providers that are implemented.
DEFAULT_BUILDERS: Mapping[ProviderName, ProviderBuilder] = {
    ProviderName.VERTEX_AI: build_vertex_ai,
    ProviderName.BEDROCK: build_bedrock,
}


def get_provider_factory() -> ProviderFactory:
    """Factory with the production builders. FastAPI dependency; override it in tests."""
    return ProviderFactory(DEFAULT_BUILDERS)
