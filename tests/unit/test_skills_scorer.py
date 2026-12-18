import pytest
from pydantic import ValidationError

from schemas.skills import (
    ComponentSignal,
    KeywordCoverage,
    RequirementLevel,
    ScoringWeights,
    SkillCategory,
    SkillRequirement,
)
from skills.extractor import extract_requirements, extract_skills
from skills.matcher import match_skills
from skills.scorer import compute_keyword_coverage, score_fit


def req(name, level=RequirementLevel.REQUIRED):
    return SkillRequirement(name=name, category=SkillCategory.LANGUAGE, level=level)


def component(fit, name):
    return next(c for c in fit.components if c.name == name)


def test_default_weights_are_35_25_20_10_10():
    w = ScoringWeights()
    weights = (
        w.required_skills,
        w.experience_relevance,
        w.project_relevance,
        w.education,
        w.keyword_coverage,
    )
    assert weights == (0.35, 0.25, 0.20, 0.10, 0.10)


def test_weights_must_sum_to_one():
    with pytest.raises(ValidationError):
        ScoringWeights(required_skills=0.5)


def test_all_components_supplied_gives_weighted_sum():
    match = match_skills(extract_skills("Python"), [req("Python"), req("Rust")])  # 0.5
    fit = score_fit(
        match,
        KeywordCoverage(score=1.0, matched_keywords=["python"]),
        experience=ComponentSignal(score=1.0, rationale="5 years backend"),
        projects=ComponentSignal(score=0.5, rationale="one relevant project"),
        education=ComponentSignal(score=0.0, rationale="no degree listed"),
    )
    # 0.35*0.5 + 0.25*1 + 0.20*0.5 + 0.10*0 + 0.10*1 = 0.625
    assert fit.estimate == 62.5
    assert all(c.evaluated for c in fit.components)
    assert sum(c.points for c in fit.components) == pytest.approx(62.5)


def test_missing_signals_redistribute_weight_not_zero():
    match = match_skills(extract_skills("Python"), [req("Python")])  # 1.0
    fit = score_fit(match, KeywordCoverage(score=0.5, missing_keywords=["x"]))
    # Only required (0.35) and keywords (0.10) evaluated: (0.35*1 + 0.10*0.5) / 0.45
    assert fit.estimate == pytest.approx(88.9)
    experience = component(fit, "experience_relevance")
    assert experience.evaluated is False
    assert experience.points == 0.0
    assert experience.raw_score is None
    assert component(fit, "required_skills").effective_weight == pytest.approx(0.7778, abs=1e-4)


def test_explanation_lists_missing_required_skills():
    match = match_skills(extract_skills("Python"), [req("Python"), req("Rust")])
    explanation = component(score_fit(match), "required_skills").explanation
    assert "1 of 2 required" in explanation
    assert "Rust" in explanation


def test_falls_back_to_preferred_when_no_required():
    pref = RequirementLevel.PREFERRED
    match = match_skills(extract_skills("Python"), [req("Python", pref), req("Rust", pref)])
    fit = score_fit(match)
    assert "preferred" in component(fit, "required_skills").explanation
    assert fit.estimate == 50.0


def test_nothing_evaluable_raises():
    with pytest.raises(ValueError):
        score_fit(match_skills(extract_skills(""), []))


def test_disclaimer_says_not_ats():
    fit = score_fit(match_skills(extract_skills("Python"), [req("Python")]))
    assert "not an ATS score" in fit.disclaimer


def test_duplicate_skills_do_not_inflate_score():
    reqs = extract_requirements("Requirements: Python and Docker.")
    once = score_fit(match_skills(extract_skills("Python"), reqs))
    many = score_fit(match_skills(extract_skills("Python " * 50), reqs))
    assert once.estimate == many.estimate == 50.0


def test_keyword_coverage_ignores_stopwords_and_is_deterministic():
    jd = "We are looking for experience with kafka, kafka streams and terraform."
    coverage = compute_keyword_coverage("Built kafka pipelines", jd)
    assert coverage.matched_keywords == ["kafka"]
    assert coverage.missing_keywords == ["streams", "terraform"]
    assert coverage.score == pytest.approx(1 / 3)
    assert compute_keyword_coverage("Built kafka pipelines", jd) == coverage


def test_keyword_coverage_none_for_empty_jd():
    assert compute_keyword_coverage("anything", "   ") is None


def test_end_to_end_is_reproducible():
    resume = "Python developer with FastAPI, AWS Lambda, S3, Docker and PostgreSQL."
    jd = "Requirements:\n- Python, FastAPI, AWS\n- Kubernetes\nNice to have:\n- Terraform"

    def run():
        reqs = extract_requirements(jd)
        return score_fit(
            match_skills(extract_skills(resume), reqs), compute_keyword_coverage(resume, jd)
        )

    first = run()
    assert first == run()
    assert 0 <= first.estimate <= 100
    assert component(first, "required_skills").raw_score == pytest.approx(0.75)
