"""The common AIProvider interface (Strategy pattern) and its request/response types.

The analysis service talks to every model through AIProvider. A vendor
adapter only implements `_generate()`, which sends one system + user message
pair and returns raw text. The base class adds what every provider must do
the same way:

- `generate()`: validates the request, times the call, turns a stray
  TimeoutError into ProviderTimeoutError, and logs metadata only (provider,
  model, latency, token counts, outcome). It never logs prompts, output or
  credentials.
- `generate_structured()`: sends a PromptSpec and validates the reply with
  its Pydantic model, raising ProviderMalformedOutputError on bad JSON.

Requests and responses hide their text from repr(), so they cannot leak
resume content through a debugger, a traceback or an accidental log line.
"""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, TypeVar

from pydantic import BaseModel

from prompts.system import PromptSpec
from providers.exceptions import (
    ProviderError,
    ProviderMalformedOutputError,
    ProviderTimeoutError,
)
from utils.json_parser import JSONExtractionError, JSONValidationError, parse_llm_json

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_OUTPUT_TOKENS = 4096


class ProviderName(str, Enum):
    """Providers a user can choose. The value is what clients send."""

    VERTEX_AI = "vertex_ai"
    BEDROCK = "bedrock"


@dataclass(frozen=True)
class GenerationRequest:
    """One provider-neutral LLM call.

    Temperature defaults to 0 so the same documents give the same analysis
    as far as the provider allows.
    """

    system: str = field(repr=False)
    user: str = field(repr=False)
    response_schema: dict[str, Any] | None = field(default=None, repr=False)
    temperature: float = 0.0
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    #: Prompt name, for logs and metrics only.
    purpose: str = "unspecified"

    def __post_init__(self) -> None:
        if not self.system.strip() or not self.user.strip():
            raise ValueError("system and user messages must not be empty")
        if not 0.0 <= self.temperature <= 1.0:
            raise ValueError("temperature must be between 0 and 1")
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

    @classmethod
    def from_prompt(cls, spec: PromptSpec, **overrides: Any) -> "GenerationRequest":
        """Build a request from a prompts-module PromptSpec."""
        return cls(
            system=spec.system,
            user=spec.user,
            response_schema=spec.response_schema(),
            purpose=spec.name,
            **overrides,
        )


@dataclass(frozen=True)
class TokenUsage:
    """Token counts as reported by the provider; None when it does not report them."""

    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class GenerationResponse:
    """Raw text reply plus metadata that is safe to log."""

    text: str = field(repr=False)
    provider: str
    model: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    finish_reason: str | None = None
    latency_ms: float | None = None


class AIProvider(ABC):
    """Interface every LLM provider implements.

    Subclasses set `name` and `model`, implement `_generate()`, and must
    translate their SDK's errors into providers.exceptions types. They must
    not store credentials beyond the lifetime of the instance, and an
    instance that holds a user's token must be created per request.
    """

    name: str
    model: str

    @abstractmethod
    def _generate(self, request: GenerationRequest) -> GenerationResponse:
        """Send the request to the vendor and return its raw reply."""

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Call the provider with timing, error mapping and metadata-only logging."""
        started = time.perf_counter()
        outcome = "ok"
        try:
            response = self._generate(request)
        except ProviderError as exc:
            outcome = exc.code
            if exc.provider is None:
                exc.provider = self.name
            raise
        except TimeoutError:
            outcome = ProviderTimeoutError.code
            raise ProviderTimeoutError(
                f"{self.name} did not respond within {request.timeout_seconds:g}s",
                provider=self.name,
            ) from None
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000
            logger.info(
                "LLM call | provider=%s | model=%s | purpose=%s | outcome=%s | latency_ms=%.0f",
                self.name,
                self.model,
                request.purpose,
                outcome,
                elapsed_ms,
            )
        if response.latency_ms is None:
            response = replace(response, latency_ms=elapsed_ms)
        return response

    def generate_structured(self, spec: PromptSpec[T], **overrides: Any) -> T:
        """Send a PromptSpec and return its reply validated against spec.output_model."""
        response = self.generate(GenerationRequest.from_prompt(spec, **overrides))
        try:
            return parse_llm_json(response.text, spec.output_model)
        except JSONValidationError as exc:
            logger.warning(
                "LLM reply failed validation | provider=%s | purpose=%s | errors=%d",
                self.name,
                spec.name,
                len(exc.errors),
            )
            raise ProviderMalformedOutputError(
                str(exc), provider=self.name, errors=exc.errors
            ) from None
        except JSONExtractionError as exc:
            logger.warning(
                "LLM reply was not JSON | provider=%s | purpose=%s", self.name, spec.name
            )
            raise ProviderMalformedOutputError(str(exc), provider=self.name) from None
