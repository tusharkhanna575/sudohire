import pytest

from skills.normalizer import canonicalize, normalize_alias, normalize_text, resolve_skill


def test_normalize_text_lowercases_and_collapses_whitespace():
    assert normalize_text("  Python\n\tAND   FastAPI ") == "python and fastapi"


def test_normalize_text_unifies_unicode_dashes():
    assert normalize_text("Test\u2013Driven") == "test-driven"


def test_normalize_alias_folds_hyphens_and_underscores():
    assert normalize_alias("Scikit_Learn") == "scikit learn"


@pytest.mark.parametrize(
    "alias, canonical",
    [
        ("python", "Python"),
        ("PYTHON3", "Python"),
        ("Postgres", "PostgreSQL"),
        ("k8s", "Kubernetes"),
        ("golang", "Go"),
        ("scikit_learn", "scikit-learn"),
        ("Test-Driven Development", "Test-Driven Development"),
        ("test driven development", "Test-Driven Development"),
    ],
)
def test_resolve_skill_maps_aliases_to_canonical(alias, canonical):
    skill = resolve_skill(alias)
    assert skill is not None
    assert skill.name == canonical


def test_resolve_skill_unknown_returns_none():
    assert resolve_skill("underwater basket weaving") is None


def test_canonicalize_removes_duplicates_and_unknowns():
    names = ["Python", "python", "PYTHON3", "py-thon", "AWS", "amazon web services", "Docker"]
    assert canonicalize(names) == ["AWS", "Docker", "Python"]


def test_canonicalize_is_order_independent():
    assert canonicalize(["docker", "python", "aws"]) == canonicalize(["aws", "docker", "python"])
