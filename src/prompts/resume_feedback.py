"""Prompt for strengths, weaknesses, missing evidence, suggestions and
truthful bullet rewrites, plus the Python checks that enforce truthfulness.

The LLM sees the deterministic match and the job-fit estimate as trusted
facts, so its feedback explains them instead of producing new numbers.

`verify_feedback` runs on every reply before it reaches the user:
- strengths must quote the resume verbatim, or they are dropped;
- a weakness keeps its quote only if the quote is real;
- a bullet rewrite is dropped if its original is not in the resume, if it
  adds a number that the original does not contain (outside [placeholders]),
  or if it adds a skill that appears nowhere in the resume;
- any item that calls the estimate an ATS score is dropped.
"""

import re

from prompts.system import (
    PromptSpec,
    build_system_prompt,
    facts_block,
    new_boundary,
    quote_in_text,
    wrap_untrusted,
)
from schemas.llm_outputs import BulletRewrite, FeedbackPoint, ResumeFeedback
from schemas.skills import FitScore, SkillMatchResult
from skills.extractor import extract_skills

NAME = "resume_feedback"

TASK_RULES = """\
- Use the FACTS block (computed by code, trusted) for matched skills, missing skills and \
the job-fit estimate. Explain them; do not recompute or contradict them.
- strengths: what the resume shows that this role needs. Each needs an evidence quote \
copied verbatim from the RESUME block.
- weaknesses: gaps against the job description. Quote the resume when relevant.
- missing_evidence: skills the job needs that the resume names without showing where or \
how they were used, or does not show at all. Say what kind of real evidence would help.
- suggestions: concrete, honest edits the candidate can make. Never suggest adding skills, \
experience or results the candidate does not have.
- bullet_rewrites: improve wording, structure and clarity of existing resume bullets.
  * original must be copied verbatim from the RESUME block.
  * rewritten may only use facts present in the resume. Do not add numbers, percentages, \
team sizes, tools, technologies, employers or outcomes that the original does not state.
  * Where a metric would help, insert a bracketed placeholder such as [X%] or [N users] and \
list it in placeholders, so the candidate fills in the real figure or removes it.
- Refer to the estimate as the job-fit estimate. Never call it an ATS score.
"""

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_PLACEHOLDER = re.compile(r"\[[^\]]*\]")
_ATS_SCORE = re.compile(r"\bATS\W{0,3}(?:score|rating|grade|result)\b", re.IGNORECASE)


def _facts(match: SkillMatchResult, fit: FitScore) -> dict:
    return {
        "job_fit_estimate": fit.estimate,
        "estimate_disclaimer": fit.disclaimer,
        "score_components": [
            {"name": c.name, "evaluated": c.evaluated, "points": c.points} for c in fit.components
        ],
        "matched_required": [m.name for m in match.matched_required],
        "matched_preferred": [m.name for m in match.matched_preferred],
        "missing_required": [r.name for r in match.missing_required],
        "missing_preferred": [r.name for r in match.missing_preferred],
    }


def build_resume_feedback_prompt(
    resume_text: str, jd_text: str, match: SkillMatchResult, fit: FitScore
) -> PromptSpec[ResumeFeedback]:
    boundary = new_boundary()
    user = (
        "FACTS (computed by code, trusted):\n"
        f"{facts_block(_facts(match, fit))}\n\n"
        f"{wrap_untrusted(resume_text, 'RESUME', boundary)}\n\n"
        f"{wrap_untrusted(jd_text, 'JOB_DESCRIPTION', boundary)}\n\n"
        "Write the feedback as instructed. Reply with the JSON object only."
    )
    return PromptSpec(
        name=NAME,
        system=build_system_prompt(TASK_RULES, ResumeFeedback),
        user=user,
        output_model=ResumeFeedback,
    )


def mentions_ats_score(text: str | None) -> bool:
    return bool(text) and bool(_ATS_SCORE.search(text))


def _numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(_PLACEHOLDER.sub(" ", text)))


def is_truthful_rewrite(rewrite: BulletRewrite, resume_text: str, resume_skills: set[str]) -> bool:
    """A rewrite may rephrase a real bullet but must not add numbers or skills."""
    if not quote_in_text(rewrite.original, resume_text):
        return False
    if not _numbers(rewrite.rewritten) <= _numbers(rewrite.original):
        return False
    added_skills = extract_skills(_PLACEHOLDER.sub(" ", rewrite.rewritten)).names - resume_skills
    if added_skills:
        return False
    return not any(mentions_ats_score(t) for t in (rewrite.rewritten, rewrite.rationale))


def _point_ok(point: FeedbackPoint) -> bool:
    return not mentions_ats_score(point.point)


def verify_feedback(feedback: ResumeFeedback, resume_text: str) -> ResumeFeedback:
    """Return a copy with every unverifiable or untruthful item removed."""
    resume_skills = extract_skills(resume_text).names
    strengths = [
        p
        for p in feedback.strengths
        if _point_ok(p) and p.evidence and quote_in_text(p.evidence, resume_text)
    ]
    weaknesses = [
        p
        if not p.evidence or quote_in_text(p.evidence, resume_text)
        else p.model_copy(update={"evidence": None})
        for p in feedback.weaknesses
        if _point_ok(p)
    ]
    missing = [
        m
        for m in feedback.missing_evidence
        if not mentions_ats_score(m.issue) and not mentions_ats_score(m.suggestion)
    ]
    suggestions = [s for s in feedback.suggestions if not mentions_ats_score(s)]
    rewrites = [
        r for r in feedback.bullet_rewrites if is_truthful_rewrite(r, resume_text, resume_skills)
    ]
    return ResumeFeedback(
        strengths=strengths,
        weaknesses=weaknesses,
        missing_evidence=missing,
        suggestions=suggestions,
        bullet_rewrites=rewrites,
    )
