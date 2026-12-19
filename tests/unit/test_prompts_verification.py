import pytest

from prompts.resume_feedback import is_truthful_rewrite, mentions_ats_score, verify_feedback
from prompts.skills_analysis import (
    RATING_SCORES,
    to_component_signals,
    verified_transferable_skills,
)
from schemas.llm_outputs import (
    BulletRewrite,
    FeedbackPoint,
    RelevanceRating,
    ResumeFeedback,
    SkillsInterpretation,
)
from skills import extract_requirements, extract_skills, match_skills, score_fit

RESUME = (
    "Python Developer, TCS\n"
    "- Built REST APIs with Python and FastAPI on AWS Lambda\n"
    "- Reduced report generation time by 30% for 5 clients\n"
    "B.Tech in Computer Science"
)
JD = "Required: Python, Docker. Preferred: Kubernetes. Bachelor's degree in CS."


def assessment(rating, evidence=()):
    return {"rating": rating, "rationale": f"{rating} fit", "evidence": list(evidence)}


def interpretation(exp, proj, edu, transferable=()):
    return SkillsInterpretation.model_validate(
        {
            "experience_relevance": exp,
            "project_relevance": proj,
            "education_relevance": edu,
            "transferable_skills": list(transferable),
            "summary": "Partial fit.",
        }
    )


# --- skills_analysis ---------------------------------------------------------


def test_rating_scores_are_fixed_and_bounded():
    assert RATING_SCORES[RelevanceRating.STRONG] == 1.0
    assert RATING_SCORES[RelevanceRating.NONE] == 0.0
    assert RATING_SCORES[RelevanceRating.NOT_ASSESSABLE] is None
    assert all(v is None or 0 <= v <= 1 for v in RATING_SCORES.values())


def test_verified_ratings_become_signals():
    interp = interpretation(
        assessment("strong", ["built rest apis with python and fastapi"]),
        assessment("none"),
        assessment("partial", ["B.Tech in Computer Science"]),
    )
    signals = to_component_signals(interp, RESUME)
    assert signals["experience"].score == 1.0
    assert signals["projects"].score == 0.0
    assert signals["education"].score == 0.65


def test_rating_with_fabricated_evidence_is_not_evaluated():
    interp = interpretation(
        assessment("strong", ["Led a team of 20 engineers at Google"]),
        assessment("weak", []),
        assessment("not_assessable"),
    )
    signals = to_component_signals(interp, RESUME)
    assert signals == {"experience": None, "projects": None, "education": None}


def test_signals_feed_the_deterministic_scorer():
    match = match_skills(extract_skills(RESUME), extract_requirements(JD))
    interp = interpretation(
        assessment("partial", ["Built REST APIs with Python"]),
        assessment("not_assessable"),
        assessment("strong", ["B.Tech in Computer Science"]),
    )
    signals = to_component_signals(interp, RESUME)
    first = score_fit(match, **signals)
    second = score_fit(match, **to_component_signals(interp, RESUME))
    assert first == second
    evaluated = {c.name for c in first.components if c.evaluated}
    assert evaluated == {"required_skills", "experience_relevance", "education"}


def test_transferable_skills_must_be_missing_and_quoted():
    match = match_skills(extract_skills(RESUME), extract_requirements(JD))
    interp = interpretation(
        assessment("none"),
        assessment("none"),
        assessment("none"),
        transferable=[
            {
                "missing_skill": "Docker",
                "related_evidence": "on AWS Lambda",
                "explanation": "Serverless deployment is related.",
            },
            {
                "missing_skill": "Python",
                "related_evidence": "Built REST APIs",
                "explanation": "Not missing, should be dropped.",
            },
            {
                "missing_skill": "Kubernetes",
                "related_evidence": "Ran 50 EKS clusters",
                "explanation": "Fabricated quote, should be dropped.",
            },
        ],
    )
    kept = verified_transferable_skills(interp, RESUME, match).transferable_skills
    assert [t.missing_skill for t in kept] == ["Docker"]


# --- resume_feedback ---------------------------------------------------------

RESUME_SKILLS = extract_skills(RESUME).names


def rewrite(original, rewritten, placeholders=()):
    return BulletRewrite(
        original=original, rewritten=rewritten, rationale="clearer", placeholders=list(placeholders)
    )


def test_rephrasing_a_real_bullet_is_truthful():
    r = rewrite(
        "Built REST APIs with Python and FastAPI on AWS Lambda",
        "Designed and delivered REST APIs in Python (FastAPI) running on AWS Lambda",
    )
    assert is_truthful_rewrite(r, RESUME, RESUME_SKILLS)


def test_placeholders_may_hold_metrics():
    r = rewrite(
        "Built REST APIs with Python and FastAPI on AWS Lambda",
        "Built REST APIs with Python and FastAPI on AWS Lambda serving [N] requests per day",
        ["[N]"],
    )
    assert is_truthful_rewrite(r, RESUME, RESUME_SKILLS)


@pytest.mark.parametrize(
    "original, rewritten",
    [
        # invented metric
        (
            "Built REST APIs with Python and FastAPI on AWS Lambda",
            "Built REST APIs with Python and FastAPI on AWS Lambda, cutting costs by 40%",
        ),
        # changed metric
        (
            "Reduced report generation time by 30% for 5 clients",
            "Reduced report generation time by 50% for 5 clients",
        ),
        # invented skill
        (
            "Built REST APIs with Python and FastAPI on AWS Lambda",
            "Built REST APIs with Python and FastAPI on AWS Lambda using Kubernetes",
        ),
        # original not in resume
        ("Led a team of engineers", "Led a cross-functional team of engineers"),
        # ATS framing
        (
            "Built REST APIs with Python and FastAPI on AWS Lambda",
            "Built Python FastAPI APIs on AWS Lambda to raise your ATS score",
        ),
    ],
)
def test_untruthful_rewrites_are_rejected(original, rewritten):
    assert not is_truthful_rewrite(rewrite(original, rewritten), RESUME, RESUME_SKILLS)


def test_keeping_existing_numbers_is_allowed():
    r = rewrite(
        "Reduced report generation time by 30% for 5 clients",
        "Cut report generation time 30% across 5 client accounts",
    )
    assert is_truthful_rewrite(r, RESUME, RESUME_SKILLS)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Your ATS score is 80", True),
        ("ats-score", True),
        ("ATS rating", True),
        ("Use standard headings so ATS parsers read them", False),
        (None, False),
    ],
)
def test_mentions_ats_score(text, expected):
    assert mentions_ats_score(text) is expected


def test_verify_feedback_filters_each_section():
    feedback = ResumeFeedback(
        strengths=[
            FeedbackPoint(point="Serverless APIs", evidence="on AWS Lambda"),
            FeedbackPoint(point="Leadership", evidence="Managed 12 engineers"),
            FeedbackPoint(point="No quote at all"),
        ],
        weaknesses=[
            FeedbackPoint(point="No Docker shown", evidence="Docker expert"),
            FeedbackPoint(point="Your ATS score is low"),
        ],
        suggestions=["Describe how APIs were deployed", "Boost your ATS score with keywords"],
        bullet_rewrites=[
            rewrite(
                "Built REST APIs with Python and FastAPI on AWS Lambda",
                "Delivered REST APIs in Python and FastAPI on AWS Lambda",
            ),
            rewrite("Built REST APIs with Python", "Built REST APIs with Python and Terraform"),
        ],
    )
    out = verify_feedback(feedback, RESUME)
    assert [p.point for p in out.strengths] == ["Serverless APIs"]
    assert len(out.weaknesses) == 1 and out.weaknesses[0].evidence is None
    assert out.suggestions == ["Describe how APIs were deployed"]
    assert len(out.bullet_rewrites) == 1
