"""Compare resume skills with job description requirements.

A requirement counts as matched only when the resume itself contains the
skill, or a more specific skill that proves it (AWS Lambda proves AWS).
Nothing is inferred beyond that, so no skill is ever credited without
evidence from the resume text.
"""

from schemas.skills import (
    ExtractedSkills,
    MatchedSkill,
    RequirementLevel,
    SkillMatchResult,
    SkillRequirement,
)
from skills.taxonomy import children_of


def _match_one(requirement: SkillRequirement, resume: ExtractedSkills) -> MatchedSkill | None:
    direct = resume.get(requirement.name)
    if direct is not None:
        return MatchedSkill(
            name=requirement.name,
            category=requirement.category,
            level=requirement.level,
            resume_evidence=direct.aliases_found,
        )

    children = [m for child in children_of(requirement.name) if (m := resume.get(child))]
    if not children:
        return None
    return MatchedSkill(
        name=requirement.name,
        category=requirement.category,
        level=requirement.level,
        resume_evidence=sorted({alias for m in children for alias in m.aliases_found}),
        implied_by=sorted(m.name for m in children),
    )


def match_skills(resume: ExtractedSkills, requirements: list[SkillRequirement]) -> SkillMatchResult:
    """Split requirements into matched and missing, and list extra resume skills."""
    result = SkillMatchResult()
    seen: set[str] = set()

    for requirement in sorted(requirements, key=lambda r: r.name.lower()):
        if requirement.name in seen:  # duplicate requirement: count it once
            continue
        seen.add(requirement.name)

        matched = _match_one(requirement, resume)
        required = requirement.level == RequirementLevel.REQUIRED
        if matched is not None:
            (result.matched_required if required else result.matched_preferred).append(matched)
        else:
            (result.missing_required if required else result.missing_preferred).append(requirement)

    result.additional = [m for m in resume.skills if m.name not in seen]
    return result
