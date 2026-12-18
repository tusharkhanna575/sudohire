"""Deterministic skill extraction from resume and job description text.

All aliases are compiled into one regular expression, longest alias first,
so "React Native" wins over "React" and "PostgreSQL" over "SQL" at the same
position. Matches never overlap, and each canonical skill is reported once
with a count of how often it appeared.
"""

import re
from collections import defaultdict
from functools import lru_cache

from schemas.skills import (
    ExtractedSkills,
    RequirementLevel,
    SkillCategory,
    SkillMention,
    SkillRequirement,
)
from skills.normalizer import normalize_text
from skills.taxonomy import ALIAS_INDEX, SkillDefinition

# A skill must not be glued to a neighbouring word character. "+", "#" and "."
# count as word characters so "C++" and "Node.js" are not split, but a
# sentence-ending period ("...and Python.") is still a boundary.
_LEFT = r"(?<![a-z0-9+#])"
_RIGHT = r"(?![a-z0-9+#]|\.[a-z0-9])"

_PREFERRED_HEADING = re.compile(
    r"^\W*(nice[\s-]to[\s-]have|preferred|bonus|good[\s-]to[\s-]have|"
    r"desirable|plus|optional|additional)\b.*:?\s*$"
)
_REQUIRED_HEADING = re.compile(
    r"^\W*(requirements?|required|must[\s-]have|qualifications?|"
    r"what you('ll)? need|skills|responsibilities|about the role|minimum)\b.*:?\s*$"
)
_PREFERRED_INLINE = re.compile(
    r"\b(nice[\s-]to[\s-]have|preferred|is a plus|a plus|bonus|good[\s-]to[\s-]have|"
    r"desirable|optional|familiarity with)\b"
)

_CLAUSE_SPLIT = re.compile(r"(?<=[.;])\s+")


def _alias_pattern(alias: str) -> str:
    # Spaces and hyphens inside multi-word aliases are interchangeable.
    return r"[\s\-_]+".join(re.escape(part) for part in re.split(r"[\s\-_]+", alias))


@lru_cache(maxsize=1)
def _skill_regex() -> re.Pattern[str]:
    aliases = sorted(ALIAS_INDEX, key=lambda a: (-len(a), a))
    body = "|".join(_alias_pattern(a) for a in aliases)
    return re.compile(f"{_LEFT}(?:{body}){_RIGHT}")


def _key(surface: str) -> str:
    return re.sub(r"[\s\-_]+", " ", surface)


@lru_cache(maxsize=1)
def _keyed_index() -> dict[str, SkillDefinition]:
    """Alias index keyed with spaces, hyphens and underscores folded together."""
    index: dict[str, SkillDefinition] = {}
    for alias, skill in ALIAS_INDEX.items():
        existing = index.setdefault(_key(alias), skill)
        if existing.name != skill.name:
            raise ValueError(f"Aliases for '{existing.name}' and '{skill.name}' collide")
    return index


def extract_skills(text: str) -> ExtractedSkills:
    """Find every taxonomy skill in the text, deduplicated by canonical name."""
    normalized = normalize_text(text)
    counts: dict[str, int] = defaultdict(int)
    aliases: dict[str, set[str]] = defaultdict(set)
    categories: dict[str, SkillCategory] = {}

    for match in _skill_regex().finditer(normalized):
        surface = match.group(0)
        skill = _keyed_index()[_key(surface)]
        counts[skill.name] += 1
        aliases[skill.name].add(_key(surface))
        categories[skill.name] = skill.category

    mentions = [
        SkillMention(
            name=name,
            category=categories[name],
            aliases_found=sorted(aliases[name]),
            occurrences=counts[name],
        )
        for name in sorted(counts, key=str.lower)
    ]
    return ExtractedSkills(skills=mentions)


def extract_requirements(jd_text: str) -> list[SkillRequirement]:
    """Extract skills from a job description and tag each as required or preferred.

    Heuristic, line by line:
    - A heading like "Nice to have:" or "Preferred:" switches following lines to
      preferred; a heading like "Requirements:" switches back to required.
    - A sentence that itself says "preferred", "a plus", "nice to have" and so on is
      preferred regardless of section.
    - Everything else is required.
    If a skill appears as both, required wins: the stronger signal is kept.
    """
    levels: dict[str, RequirementLevel] = {}
    categories: dict[str, SkillCategory] = {}
    section = RequirementLevel.REQUIRED

    for raw_line in jd_text.splitlines():
        line = normalize_text(raw_line)
        if not line:
            continue
        if len(line) <= 60 and _PREFERRED_HEADING.match(line):
            section = RequirementLevel.PREFERRED
        elif len(line) <= 60 and _REQUIRED_HEADING.match(line):
            section = RequirementLevel.REQUIRED

        # Judge "is a plus" per sentence, so one clause cannot demote a whole line.
        for clause in _CLAUSE_SPLIT.split(line):
            is_preferred = _PREFERRED_INLINE.search(clause)
            clause_level = RequirementLevel.PREFERRED if is_preferred else section
            for mention in extract_skills(clause).skills:
                categories[mention.name] = mention.category
                if levels.get(mention.name) != RequirementLevel.REQUIRED:
                    levels[mention.name] = clause_level

    return [
        SkillRequirement(name=name, category=categories[name], level=levels[name])
        for name in sorted(levels, key=str.lower)
    ]
