"""Prompt for contextual interpretation of the deterministic skill match.

Python has already decided which skills match and which are missing. The
LLM is asked only for what keyword matching cannot judge: how relevant the
candidate's experience, projects and education are to this role, and which
missing skills have related (transferable) evidence.

The LLM returns a categorical rating, never a number. `to_component_signals`
maps each rating to a fixed value in Python and feeds it to
skills.scorer.score_fit, so the job-fit estimate stays deterministic for a
given set of ratings. A rating above "none" counts only if at least one of
its evidence quotes is really in the resume; otherwise that component is
left unevaluated rather than trusted.
"""

from prompts.system import (
    PromptSpec,
    build_system_prompt,
    facts_block,
    new_boundary,
    quote_in_text,
    wrap_untrusted,
)
from schemas.llm_outputs import RelevanceAssessment, RelevanceRating, SkillsInterpretation
from schemas.skills import ComponentSignal, SkillMatchResult

NAME = "skills_analysis"

# Illustrative, fixed mapping from rating to a 0..1 component score.
RATING_SCORES: dict[RelevanceRating, float | None] = {
    RelevanceRating.STRONG: 1.0,
    RelevanceRating.PARTIAL: 0.65,
    RelevanceRating.WEAK: 0.35,
    RelevanceRating.NONE: 0.0,
    RelevanceRating.NOT_ASSESSABLE: None,
}

TASK_RULES = """\
- The FACTS block lists skills that code has already matched and found missing. Treat it \
as correct. Do not add skills to the matched list or remove any from the missing list.
- Rate three things against the job description, each as one of: strong, partial, weak, \
none, not_assessable.
  * experience_relevance: how closely the candidate's roles and responsibilities match the \
role's responsibilities and seniority.
  * project_relevance: how closely the candidate's projects match the work in the role.
  * education_relevance: how well stated education meets the stated education requirement.
- Use not_assessable when the needed information is absent from either document (for \
example, the job description states no education requirement). Absence of information is \
not evidence of a poor fit.
- Every rating other than none and not_assessable needs at least one evidence quote copied \
verbatim from the RESUME block. A rating without real evidence will be discarded.
- transferable_skills: only for skills in FACTS.missing_required or \
FACTS.missing_preferred, and only when the resume shows clearly related work. Quote it. \
Do not claim the candidate has the missing skill.
- Do not output any numeric score.
- summary: two or three neutral sentences on fit, consistent with the facts.
"""


def _facts(match: SkillMatchResult) -> dict:
    return {
        "matched_required": [m.name for m in match.matched_required],
        "matched_preferred": [m.name for m in match.matched_preferred],
        "missing_required": [r.name for r in match.missing_required],
        "missing_preferred": [r.name for r in match.missing_preferred],
        "additional_resume_skills": [s.name for s in match.additional],
    }


def build_skills_analysis_prompt(
    resume_text: str, jd_text: str, match: SkillMatchResult
) -> PromptSpec[SkillsInterpretation]:
    boundary = new_boundary()
    user = (
        "FACTS (computed by code, trusted):\n"
        f"{facts_block(_facts(match))}\n\n"
        f"{wrap_untrusted(resume_text, 'RESUME', boundary)}\n\n"
        f"{wrap_untrusted(jd_text, 'JOB_DESCRIPTION', boundary)}\n\n"
        "Interpret the fit as instructed. Reply with the JSON object only."
    )
    return PromptSpec(
        name=NAME,
        system=build_system_prompt(TASK_RULES, SkillsInterpretation),
        user=user,
        output_model=SkillsInterpretation,
    )


def _signal(assessment: RelevanceAssessment, resume_text: str) -> ComponentSignal | None:
    score = RATING_SCORES[assessment.rating]
    if score is None:
        return None
    verified = [q for q in assessment.evidence if quote_in_text(q, resume_text)]
    if assessment.rating is not RelevanceRating.NONE and not verified:
        return None
    return ComponentSignal(score=score, rationale=assessment.rationale)


def to_component_signals(
    interpretation: SkillsInterpretation, resume_text: str
) -> dict[str, ComponentSignal | None]:
    """Keyword arguments for score_fit(): experience, projects, education."""
    return {
        "experience": _signal(interpretation.experience_relevance, resume_text),
        "projects": _signal(interpretation.project_relevance, resume_text),
        "education": _signal(interpretation.education_relevance, resume_text),
    }


def verified_transferable_skills(
    interpretation: SkillsInterpretation, resume_text: str, match: SkillMatchResult
) -> SkillsInterpretation:
    """Drop transferable-skill notes whose skill is not missing or whose quote is not real."""
    missing = {r.name.casefold() for r in (*match.missing_required, *match.missing_preferred)}
    kept = [
        t
        for t in interpretation.transferable_skills
        if t.missing_skill.casefold() in missing and quote_in_text(t.related_evidence, resume_text)
    ]
    return interpretation.model_copy(update={"transferable_skills": kept})
