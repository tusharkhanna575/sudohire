"""Pre-compile Bedrock's structured-output grammars so user requests never pay for it.

The problem: with structured output on, Bedrock compiles each new JSON schema
into a grammar the first time it sees it. That can take up to ~90 s, while
API Gateway cuts a synchronous request at 29 s. The compiled grammar is
cached by Bedrock for about 24 hours, after which the next call compiles
again.

The fix: a separate warm-up Lambda (infra/template.yaml, WarmupFunction) with
a long timeout sends one tiny request per analysis schema, using exactly the
schema and name the analysis sends. It runs after each deploy and on a
schedule shorter than the cache lifetime. The API Lambda keeps its short
timeout.

The requests contain no user data: a fixed instruction and a fixed message.
A cut-off or invalid reply still counts as warmed, because the grammar is
compiled before any token is generated. Nothing here logs prompts or output.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from pydantic import BaseModel

from prompts import jd_extraction, resume_extraction, resume_feedback, skills_analysis
from providers.base import AIProvider, GenerationRequest
from providers.bedrock import to_bedrock_schema
from providers.exceptions import ProviderError, ProviderMalformedOutputError
from schemas.llm_outputs import JobProfile, ResumeFeedback, ResumeProfile, SkillsInterpretation

logger = logging.getLogger(__name__)

#: Every structured prompt the analysis sends to Bedrock: (prompt name, reply model).
#: The prompt name becomes the schema name, so it must match the real prompt's.
WARMUP_PROMPTS: tuple[tuple[str, type[BaseModel]], ...] = (
    (resume_extraction.NAME, ResumeProfile),
    (jd_extraction.NAME, JobProfile),
    (skills_analysis.NAME, SkillsInterpretation),
    (resume_feedback.NAME, ResumeFeedback),
)

_SYSTEM = "This is a warm-up request. Reply with the smallest JSON object the schema allows."
_USER = "Warm-up. No document is attached."
#: Enough for a minimal object; a cut-off reply still warms the grammar.
_MAX_OUTPUT_TOKENS = 256

#: Outcomes in the summary.
WARMED = "warmed"
UNCONSTRAINED = "unconstrained"  # the schema is sent without the constraint; nothing to warm


@dataclass(frozen=True)
class WarmupResult:
    """Outcome per prompt name: warmed, unconstrained, or a provider error code."""

    outcomes: dict[str, str]

    @property
    def ok(self) -> bool:
        """True when every schema is warmed or needs no warming."""
        return all(o in (WARMED, UNCONSTRAINED) for o in self.outcomes.values())

    def as_dict(self) -> dict:
        """JSON-safe summary for the Lambda response."""
        return {"ok": self.ok, "outcomes": dict(self.outcomes)}


def warmup_request(name: str, model: type[BaseModel], timeout_seconds: float) -> GenerationRequest:
    """The request for one schema: same schema and purpose as the real prompt, no user data."""
    return GenerationRequest(
        system=_SYSTEM,
        user=_USER,
        response_schema=model.model_json_schema(),
        purpose=name,
        max_output_tokens=_MAX_OUTPUT_TOKENS,
        timeout_seconds=timeout_seconds,
    )


def _warm_one(provider: AIProvider, name: str, model: type[BaseModel], timeout: float) -> str:
    if to_bedrock_schema(model.model_json_schema()) is None:
        return UNCONSTRAINED
    try:
        provider.generate(warmup_request(name, model, timeout))
    except ProviderMalformedOutputError:
        return WARMED  # cut off or invalid JSON: the grammar was still compiled
    except ProviderError as exc:
        return exc.code
    return WARMED


def warm_bedrock_schemas(provider: AIProvider, timeout_seconds: float) -> WarmupResult:
    """Send one warm-up request per schema, in parallel, and report the outcomes."""
    with ThreadPoolExecutor(max_workers=len(WARMUP_PROMPTS), thread_name_prefix="warm") as pool:
        futures = {
            name: pool.submit(_warm_one, provider, name, model, timeout_seconds)
            for name, model in WARMUP_PROMPTS
        }
        outcomes = {name: future.result() for name, future in futures.items()}
    result = WarmupResult(outcomes)
    log = logger.info if result.ok else logger.error
    log(
        "Bedrock warm-up | model=%s | %s",
        provider.model,
        " | ".join(f"{name}={outcome}" for name, outcome in outcomes.items()),
    )
    return result
