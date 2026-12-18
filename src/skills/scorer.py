"""Deterministic, explainable job-fit estimate.

The estimate is a weighted sum of five 0..1 components, scaled to 0..100.
The default weights (35/25/20/10/10) are illustrative, not an industry
standard, and the result is NOT an ATS score.

Two components come from this module:
- required skills: share of required JD skills the resume proves
- keyword coverage: share of the JD's most frequent keywords the resume uses

The other three (experience, project and education relevance) need context
that keyword matching cannot judge. They are passed in as ComponentSignal
values, for example from validated LLM output. A component that is not
supplied is reported as "not evaluated" and its weight is shared out
proportionally among the evaluated ones, so a missing signal never counts
as a zero and never silently inflates the estimate either: the breakdown
shows exactly which weights were applied.
"""

import re
from collections import Counter

from schemas.skills import (
    ComponentSignal,
    FitScore,
    KeywordCoverage,
    ScoreComponent,
    ScoringWeights,
    SkillMatchResult,
)
from skills.normalizer import normalize_text

DEFAULT_WEIGHTS = ScoringWeights()
DEFAULT_KEYWORD_LIMIT = 30

_TOKEN = re.compile(r"[a-z][a-z0-9+#]*(?:\.[a-z0-9]+)*")

# Common English words plus job-ad boilerplate that says nothing about fit.
_STOPWORD_TEXT = """
a about above across after again against all also among an and any are as at be because
been before being below between both but by can could did do does doing down during each
either etc few for from further had has have having he her here hers him his how if in into
is it its itself just may me might more most must my no nor not now of off on once only or
other our ours out over own per same she should so some such than that the their them then
there these they this those through to too under until up upon us very via was we were what
when where which while who whom why will with within without would you your yours
ability able along apply based candidate candidates company degree environment excellent
experience familiar good great help ideal including join knowledge level like looking make
new opportunity plus preferred proficiency proficient related relevant required requirement
requirements responsibilities role skills strong team teams understanding using well work
working year years
"""
STOPWORDS = frozenset(_STOPWORD_TEXT.split())


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(normalize_text(text)) if len(t) >= 3 and t not in STOPWORDS]


def compute_keyword_coverage(
    resume_text: str, jd_text: str, limit: int = DEFAULT_KEYWORD_LIMIT
) -> KeywordCoverage | None:
    """Share of the JD's top `limit` keywords (by frequency, then alphabetically)
    that also appear in the resume. None if the JD has no usable keywords."""
    counts = Counter(_tokens(jd_text))
    if not counts:
        return None
    keywords = [k for k, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]]
    resume_tokens = set(_tokens(resume_text))
    matched = [k for k in keywords if k in resume_tokens]
    missing = [k for k in keywords if k not in resume_tokens]
    return KeywordCoverage(
        score=len(matched) / len(keywords),
        matched_keywords=sorted(matched),
        missing_keywords=sorted(missing),
    )


def _required_skills_signal(match: SkillMatchResult) -> ComponentSignal | None:
    required_total = len(match.matched_required) + len(match.missing_required)
    if required_total:
        matched, missing, label = match.matched_required, match.missing_required, "required"
    else:
        # No required skills detected: fall back to preferred ones.
        matched, missing, label = match.matched_preferred, match.missing_preferred, "preferred"
    total = len(matched) + len(missing)
    if total == 0:
        return None
    rationale = f"Resume shows {len(matched)} of {total} {label} job-description skills"
    if missing:
        rationale += f"; missing: {', '.join(r.name for r in missing)}"
    return ComponentSignal(score=len(matched) / total, rationale=rationale + ".")


def _keyword_signal(coverage: KeywordCoverage | None) -> ComponentSignal | None:
    if coverage is None:
        return None
    total = len(coverage.matched_keywords) + len(coverage.missing_keywords)
    rationale = f"Resume uses {len(coverage.matched_keywords)} of the job description's top {total} keywords"
    if coverage.missing_keywords:
        rationale += f"; not found: {', '.join(coverage.missing_keywords[:10])}"
    return ComponentSignal(score=coverage.score, rationale=rationale + ".")


def score_fit(
    match: SkillMatchResult,
    keyword_coverage: KeywordCoverage | None = None,
    *,
    experience: ComponentSignal | None = None,
    projects: ComponentSignal | None = None,
    education: ComponentSignal | None = None,
    weights: ScoringWeights = DEFAULT_WEIGHTS,
) -> FitScore:
    """Build the job-fit estimate and its per-component explanation.

    Raises ValueError if no component with a non-zero weight can be evaluated.
    """
    signals: list[tuple[str, float, ComponentSignal | None]] = [
        ("required_skills", weights.required_skills, _required_skills_signal(match)),
        ("experience_relevance", weights.experience_relevance, experience),
        ("project_relevance", weights.project_relevance, projects),
        ("education", weights.education, education),
        ("keyword_coverage", weights.keyword_coverage, _keyword_signal(keyword_coverage)),
    ]

    evaluated_weight = sum(w for _, w, s in signals if s is not None)
    if evaluated_weight <= 0:
        raise ValueError("No scoring component with a non-zero weight could be evaluated")

    components: list[ScoreComponent] = []
    total = 0.0
    for name, weight, signal in signals:
        if signal is None:
            components.append(
                ScoreComponent(
                    name=name,
                    weight=weight,
                    effective_weight=0.0,
                    evaluated=False,
                    points=0.0,
                    explanation="Not evaluated: no signal available; "
                    "its weight was shared among the evaluated components.",
                )
            )
            continue
        effective = weight / evaluated_weight
        points = effective * signal.score * 100
        total += points
        components.append(
            ScoreComponent(
                name=name,
                weight=weight,
                effective_weight=round(effective, 4),
                evaluated=True,
                raw_score=round(signal.score, 4),
                points=round(points, 2),
                explanation=signal.rationale,
            )
        )

    return FitScore(estimate=round(min(max(total, 0.0), 100.0), 1), components=components)
