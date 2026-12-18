"""Deterministic skills engine: extract, normalize, match and score skills.

Pure Python, no I/O and no LLM calls, so every result is reproducible and testable.
"""

from skills.extractor import extract_requirements, extract_skills
from skills.matcher import match_skills
from skills.normalizer import canonicalize, normalize_text, resolve_skill
from skills.scorer import DEFAULT_WEIGHTS, compute_keyword_coverage, score_fit

__all__ = [
    "DEFAULT_WEIGHTS",
    "canonicalize",
    "compute_keyword_coverage",
    "extract_requirements",
    "extract_skills",
    "match_skills",
    "normalize_text",
    "resolve_skill",
    "score_fit",
]
