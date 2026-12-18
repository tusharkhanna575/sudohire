from schemas.skills import RequirementLevel, SkillCategory, SkillRequirement
from skills.extractor import extract_skills
from skills.matcher import match_skills


def req(name: str, category=SkillCategory.LANGUAGE, level=RequirementLevel.REQUIRED):
    return SkillRequirement(name=name, category=category, level=level)


def test_matched_missing_and_additional():
    resume = extract_skills("Python, FastAPI, Redis")
    result = match_skills(
        resume,
        [
            req("Python"),
            req("FastAPI", SkillCategory.FRAMEWORK),
            req("Docker", SkillCategory.DEVOPS),
            req("Kubernetes", SkillCategory.DEVOPS, RequirementLevel.PREFERRED),
        ],
    )
    assert [m.name for m in result.matched_required] == ["FastAPI", "Python"]
    assert [m.name for m in result.missing_required] == ["Docker"]
    assert [m.name for m in result.missing_preferred] == ["Kubernetes"]
    assert [m.name for m in result.additional] == ["Redis"]


def test_match_carries_resume_evidence():
    result = match_skills(extract_skills("python3 developer"), [req("Python")])
    assert result.matched_required[0].resume_evidence == ["python3"]


def test_parent_skill_is_proved_by_child():
    resume = extract_skills("Deployed on AWS Lambda and S3")
    result = match_skills(resume, [req("AWS", SkillCategory.CLOUD)])
    matched = result.matched_required[0]
    assert matched.name == "AWS"
    assert matched.implied_by == ["AWS Lambda", "Amazon S3"]


def test_child_skill_is_not_proved_by_parent():
    # Knowing "AWS" in general does not prove Lambda experience.
    result = match_skills(extract_skills("AWS"), [req("AWS Lambda", SkillCategory.CLOUD)])
    assert [m.name for m in result.missing_required] == ["AWS Lambda"]


def test_duplicate_requirements_count_once():
    result = match_skills(extract_skills("Python"), [req("Python"), req("Python")])
    assert len(result.matched_required) == 1


def test_empty_resume_matches_nothing():
    result = match_skills(extract_skills(""), [req("Python")])
    assert result.matched_required == []
    assert [m.name for m in result.missing_required] == ["Python"]
    assert result.additional == []
