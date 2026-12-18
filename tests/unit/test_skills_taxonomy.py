import pytest

from schemas.skills import SkillCategory
from skills.taxonomy import (
    ALIAS_INDEX,
    SKILLS,
    SKILLS_BY_NAME,
    SkillDefinition,
    _build_alias_index,
    children_of,
)


def test_canonical_names_are_unique():
    names = [s.name for s in SKILLS]
    assert len(names) == len(set(names))


def test_alias_collision_between_skills_is_rejected():
    with pytest.raises(ValueError, match="maps to both"):
        _build_alias_index(
            (
                SkillDefinition("Alpha", SkillCategory.TOOL, ("shared",)),
                SkillDefinition("Beta", SkillCategory.TOOL, ("shared",)),
            )
        )


def test_aliases_are_lowercase_keys():
    assert all(alias == alias.lower() for alias in ALIAS_INDEX)


def test_ambiguous_english_words_are_not_aliases():
    for word in ("go", "c", "r", "spring", "express", "node", "rest"):
        assert word not in ALIAS_INDEX


def test_parent_links_point_at_real_skills():
    for skill in SKILLS:
        if skill.parent:
            assert skill.parent in SKILLS_BY_NAME


def test_children_of_aws_includes_lambda():
    assert "AWS Lambda" in children_of("AWS")
    assert children_of("Python") == ()
