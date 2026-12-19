"""AnalysisService: one entry point for the whole resume-vs-JD analysis (Facade).

Pipeline, all in memory:

1. Validate: provider name, then the resume PDF (ResumeService) and the job
   description text (JobDescriptionService).
2. Parse: PyMuPDF extracts the resume text.
3. Match (Python, deterministic): skills are extracted from both documents
   and matched; keyword coverage is computed.
4. LLM round 1, three calls in parallel. None depends on another:
   - resume_extraction -> ResumeProfile
   - jd_extraction -> JobProfile
   - skills_analysis -> categorical ratings for experience, projects and
     education, kept only when their resume quotes are real
5. Score (Python, deterministic): score_fit() turns the match, the keyword
   coverage and the verified ratings into the job-fit estimate.
6. LLM round 2: resume_feedback, then verify_feedback() drops any strength,
   rewrite or suggestion that is not supported by the resume.

The provider comes from the injected ProviderFactory (Strategy + Factory), so
tests pass a factory that builds FakeProvider.

Time budget. The API runs synchronously behind API Gateway, which ends a
request at about 29 s. The service works to a deadline
(`analysis_time_budget_seconds`, default 25 s): round 1 may use the budget
minus `feedback_reserve_seconds`, and round 2 gets what is left. Each call
gets a per-call timeout (passed to the SDK, which Vertex AI honours) and the
service also stops waiting for it at the deadline, which matters for Bedrock:
its botocore read timeout is fixed per client and is longer than the budget.
A call still running at the deadline is abandoned, not cancelled; its result
is discarded.

Bedrock first-compile issue: Bedrock compiles each new JSON schema into a
grammar the first time it sees it, which can take up to ~90 s, and caches it
for 24 h. In this synchronous path a cold schema shows up as a timed-out
stage. Warm the four schemas after each deploy, or set
BEDROCK_STRUCTURED_OUTPUT=false.

Failure policy:
- Auth, rate-limit and unsupported-provider errors stop the analysis: no
  other call can succeed, and the API maps them to 401, 429 and 400.
- Timeouts, malformed output and outages in one stage are reported in
  `warnings`, and the stage is left out. An unscored stage leaves its
  component "not evaluated" in the estimate rather than counting it as zero.
- If no LLM call succeeds at all, the first error is raised, because a
  result without any of the requested AI analysis would be misleading.

Nothing is stored and nothing about the documents or credentials is logged:
the summary log line carries counts and timings only.
"""

import logging
import time
from collections import defaultdict
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError

from core.config import Settings, get_settings
from prompts import (
    PROMPT_VERSION,
    PromptSpec,
    build_jd_extraction_prompt,
    build_resume_extraction_prompt,
    build_resume_feedback_prompt,
    build_skills_analysis_prompt,
    to_component_signals,
    verified_transferable_skills,
    verify_feedback,
)
from prompts.resume_feedback import mentions_ats_score
from prompts.system import quote_in_text
from providers.base import AIProvider
from providers.credentials import VertexCredentials
from providers.exceptions import (
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    UnsupportedProviderError,
)
from providers.factory import ProviderFactory, parse_provider_name
from schemas.analysis import (
    AnalysisMetadata,
    AnalysisResponse,
    AnalysisWarning,
    CategoryScore,
    Feedback,
    Interpretation,
)
from schemas.job_description import JobDescriptionRequest
from schemas.llm_outputs import (
    JobProfile,
    RelevanceAssessment,
    ResumeFeedback,
    ResumeProfile,
    SkillsInterpretation,
)
from schemas.skills import SkillMatchResult
from services.job_description_service import JobDescriptionService
from services.resume_service import ResumeService
from skills import compute_keyword_coverage, extract_requirements, extract_skills, match_skills
from skills.scorer import score_fit

logger = logging.getLogger(__name__)

#: Errors that make every other call fail too, so the analysis stops.
FATAL_PROVIDER_ERRORS: tuple[type[ProviderError], ...] = (
    ProviderAuthError,
    ProviderRateLimitError,
    UnsupportedProviderError,
)

#: Extra time to wait past a call's own timeout before abandoning it.
_GRACE_SECONDS = 0.5

STAGE_RESUME = "resume_extraction"
STAGE_JD = "jd_extraction"
STAGE_SKILLS = "skills_analysis"
STAGE_FEEDBACK = "resume_feedback"


class AnalysisInputError(ValueError):
    """The resume or the job description failed validation. Maps to HTTP 400."""


class Deadline:
    """Seconds left until a fixed point on a monotonic clock."""

    def __init__(self, budget_seconds: float, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._start = clock()
        self._end = self._start + budget_seconds

    def remaining(self) -> float:
        """Seconds left, never negative."""
        return max(0.0, self._end - self._clock())

    def elapsed_ms(self) -> float:
        """Milliseconds since the deadline was created."""
        return (self._clock() - self._start) * 1000


@dataclass
class _RoundResult:
    values: dict[str, BaseModel] = field(default_factory=dict)
    errors: dict[str, ProviderError] = field(default_factory=dict)
    calls: int = 0


class AnalysisService:
    """Facade over validation, parsing, matching, scoring and the LLM stages."""

    def __init__(
        self,
        provider_factory: ProviderFactory,
        *,
        resume_service: ResumeService | None = None,
        jd_service: JobDescriptionService | None = None,
        settings: Settings | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._factory = provider_factory
        self._resume_service = resume_service or ResumeService()
        self._jd_service = jd_service or JobDescriptionService()
        self._settings = settings or get_settings()
        self._clock = clock

    # --- public ---------------------------------------------------------------

    def analyze(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        *,
        file_bytes: bytes,
        filename: str,
        content_type: str,
        jd_text: str,
        provider_name: str,
        vertex_credentials: VertexCredentials | None = None,
    ) -> AnalysisResponse:
        """Run the full analysis for one request and return the result.

        Raises AnalysisInputError for invalid documents, ProviderError for
        fatal provider failures. Nothing is kept after it returns.
        """
        deadline = Deadline(self._settings.analysis_time_budget_seconds, self._clock)

        # 1-2. Validate cheaply first, then parse.
        provider_choice = parse_provider_name(provider_name)
        resume_text, page_count = self._parse_resume(file_bytes, filename, content_type)
        jd_clean = self._validate_jd(jd_text)

        # 3. Deterministic match.
        match = match_skills(extract_skills(resume_text), extract_requirements(jd_clean))
        coverage = compute_keyword_coverage(resume_text, jd_clean)

        provider = self._factory.create(provider_choice, vertex_credentials=vertex_credentials)
        try:
            return self._run_pipeline(
                provider, resume_text, jd_clean, page_count, match, coverage, deadline
            )
        finally:
            close = getattr(provider, "close", None)
            if callable(close):
                close()

    # --- pipeline -------------------------------------------------------------

    def _run_pipeline(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self, provider, resume_text, jd_clean, page_count, match, coverage, deadline
    ) -> AnalysisResponse:
        settings = self._settings
        warnings: list[AnalysisWarning] = []

        # 4. Round 1: three independent calls in parallel.
        round1_timeout = min(
            settings.llm_call_timeout_seconds,
            deadline.remaining() - settings.feedback_reserve_seconds,
        )
        round1 = self._run_round(
            provider,
            {
                STAGE_RESUME: build_resume_extraction_prompt(resume_text),
                STAGE_JD: build_jd_extraction_prompt(jd_clean),
                STAGE_SKILLS: build_skills_analysis_prompt(resume_text, jd_clean, match),
            },
            round1_timeout,
            warnings,
        )

        # 5. Deterministic score, with LLM signals only where quotes are verified.
        interpretation = round1.values.get(STAGE_SKILLS)
        signals = {}
        if isinstance(interpretation, SkillsInterpretation):
            interpretation = verified_transferable_skills(interpretation, resume_text, match)
            signals = to_component_signals(interpretation, resume_text)
        fit = score_fit(match, coverage, **signals)

        # 6. Round 2: feedback, with whatever time is left.
        feedback_timeout = min(settings.llm_call_timeout_seconds, deadline.remaining())
        round2 = self._run_round(
            provider,
            {STAGE_FEEDBACK: build_resume_feedback_prompt(resume_text, jd_clean, match, fit)},
            feedback_timeout,
            warnings,
        )
        raw_feedback = round2.values.get(STAGE_FEEDBACK)
        feedback = None
        if isinstance(raw_feedback, ResumeFeedback):
            feedback = Feedback(**verify_feedback(raw_feedback, resume_text).model_dump())

        succeeded = len(round1.values) + len(round2.values)
        if not succeeded:
            first_error = next(iter({**round1.errors, **round2.errors}.values()), None)
            raise first_error or ProviderTimeoutError(
                "The analysis ran out of time before the AI provider could answer",
                provider=provider.name,
            )

        result = AnalysisResponse(
            job_fit=fit,
            skills=match,
            category_scores=category_scores(match),
            keyword_coverage=coverage,
            resume_profile=_as(round1.values.get(STAGE_RESUME), ResumeProfile),
            job_profile=_as(round1.values.get(STAGE_JD), JobProfile),
            interpretation=_interpretation(interpretation, resume_text),
            feedback=feedback,
            warnings=warnings,
            metadata=AnalysisMetadata(
                provider=provider.name,
                model=provider.model,
                prompt_version=PROMPT_VERSION,
                page_count=page_count,
                llm_calls=round1.calls + round2.calls,
                elapsed_ms=round(deadline.elapsed_ms(), 1),
            ),
        )
        # Counts and timings only: never content, filenames, scores or tokens.
        logger.info(
            "Analysis complete | provider=%s | pages=%d | llm_calls=%d | warnings=%d | "
            "elapsed_ms=%.0f",
            provider.name,
            page_count,
            result.metadata.llm_calls,
            len(warnings),
            result.metadata.elapsed_ms,
        )
        return result

    def _run_round(
        self,
        provider: AIProvider,
        specs: Mapping[str, PromptSpec],
        timeout: float,
        warnings: list[AnalysisWarning],
    ) -> _RoundResult:
        """Run the calls in parallel, each with `timeout`, and stop waiting after it.

        Fatal provider errors are raised; other failures become warnings.
        """
        result = _RoundResult()
        if timeout < self._settings.min_llm_call_seconds:
            for stage in specs:
                warnings.append(
                    AnalysisWarning(
                        stage=stage,
                        code="TIME_BUDGET_EXHAUSTED",
                        message="Skipped: not enough time left in the request budget",
                    )
                )
            return result

        executor = ThreadPoolExecutor(max_workers=len(specs), thread_name_prefix="llm")
        try:
            futures = {
                stage: executor.submit(provider.generate_structured, spec, timeout_seconds=timeout)
                for stage, spec in specs.items()
            }
            result.calls = len(futures)
            done, _ = wait(futures.values(), timeout=timeout + _GRACE_SECONDS)
            for stage, future in futures.items():
                if future not in done:
                    error: BaseException | None = ProviderTimeoutError(
                        f"{provider.name} did not respond within {timeout:.0f}s",
                        provider=provider.name,
                    )
                else:
                    error = future.exception()
                if error is None:
                    result.values[stage] = future.result()
                    continue
                if not isinstance(error, ProviderError) or isinstance(error, FATAL_PROVIDER_ERRORS):
                    raise error
                result.errors[stage] = error
                warnings.append(AnalysisWarning(stage=stage, code=error.code, message=str(error)))
        finally:
            # Do not block on an abandoned call; its result is discarded.
            executor.shutdown(wait=False, cancel_futures=True)
        return result

    # --- validation -----------------------------------------------------------

    def _parse_resume(self, file_bytes: bytes, filename: str, content_type: str) -> tuple[str, int]:
        try:
            extracted = self._resume_service.process_resume(
                filename=filename, content_type=content_type, file_bytes=file_bytes
            )
        except ValueError as exc:
            raise AnalysisInputError(str(exc)) from None
        return extracted.extracted_text, extracted.page_count

    def _validate_jd(self, jd_text: str) -> str:
        if not jd_text or not jd_text.strip():
            raise AnalysisInputError("Job description cannot be empty")
        try:
            processed = self._jd_service.process_job_description(
                JobDescriptionRequest(text=jd_text)
            )
        except ValidationError:
            raise AnalysisInputError("Invalid job description") from None
        except ValueError as exc:
            raise AnalysisInputError(str(exc)) from None
        return processed.cleaned_text


# --- helpers -------------------------------------------------------------------


def category_scores(match: SkillMatchResult) -> list[CategoryScore]:
    """Matched share of the job description's skills (required and preferred) per category."""
    totals: dict = defaultdict(lambda: [0, 0])
    for skill in (*match.matched_required, *match.matched_preferred):
        totals[skill.category][0] += 1
        totals[skill.category][1] += 1
    for skill in (*match.missing_required, *match.missing_preferred):
        totals[skill.category][1] += 1
    return [
        CategoryScore(category=cat, matched=m, total=t, score=round(m / t, 4))
        for cat, (m, t) in sorted(totals.items(), key=lambda kv: kv[0].value)
    ]


def _as(value: BaseModel | None, model: type[BaseModel]):
    return value if isinstance(value, model) else None


def _verified(assessment: RelevanceAssessment, resume_text: str) -> RelevanceAssessment:
    quotes = [q for q in assessment.evidence if quote_in_text(q, resume_text)]
    return assessment.model_copy(update={"evidence": quotes})


def _interpretation(interpretation: BaseModel | None, resume_text: str) -> Interpretation | None:
    """Expose the LLM interpretation with any unverifiable evidence quotes removed."""
    if not isinstance(interpretation, SkillsInterpretation):
        return None
    return Interpretation(
        experience_relevance=_verified(interpretation.experience_relevance, resume_text),
        project_relevance=_verified(interpretation.project_relevance, resume_text),
        education_relevance=_verified(interpretation.education_relevance, resume_text),
        transferable_skills=interpretation.transferable_skills,
        summary=("" if mentions_ats_score(interpretation.summary) else interpretation.summary),
    )
