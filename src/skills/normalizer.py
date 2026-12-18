"""Text and skill-name normalization.

Normalization is what makes "PYTHON", "python3" and "Python" count as one
skill: text is lowercased and its punctuation variants unified, then each
surface form is resolved to a canonical taxonomy entry.
"""

import re
import unicodedata
from collections.abc import Iterable

from skills.taxonomy import ALIAS_INDEX, SkillDefinition

_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")
_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, NFKC-normalize, unify dashes and collapse whitespace."""
    text = unicodedata.normalize("NFKC", text).translate(_DASHES).lower()
    return _WHITESPACE.sub(" ", text).strip()


def normalize_alias(alias: str) -> str:
    """Normalize a surface form so it can be looked up in the alias index.

    Hyphens and underscores between words count as spaces, so "scikit_learn",
    "test-driven development" and "test driven development" resolve alike.
    """
    text = normalize_text(alias)
    text = re.sub(r"(?<=\w)[-_](?=\w)", " ", text)
    return _WHITESPACE.sub(" ", text)


def resolve_skill(alias: str) -> SkillDefinition | None:
    """Map a surface form to its canonical skill, or None if unknown."""
    normalized = normalize_text(alias)
    return ALIAS_INDEX.get(normalized) or ALIAS_INDEX.get(normalize_alias(alias))


def canonicalize(names: Iterable[str]) -> list[str]:
    """Resolve names to canonical skills, dropping unknowns and duplicates.

    Output is sorted case-insensitively so the result never depends on input order.
    """
    found = {skill.name for name in names if (skill := resolve_skill(name)) is not None}
    return sorted(found, key=str.lower)
