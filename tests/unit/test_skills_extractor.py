from schemas.skills import RequirementLevel
from skills.extractor import extract_requirements, extract_skills


def names(text: str) -> list[str]:
    return [s.name for s in extract_skills(text).skills]


def test_duplicate_skills_are_reported_once_with_count():
    result = extract_skills("Python, python, PYTHON and python3. I love Python.")
    assert [s.name for s in result.skills] == ["Python"]
    python = result.get("Python")
    assert python.occurrences == 5
    assert python.aliases_found == ["python", "python3"]


def test_longest_alias_wins():
    assert names("React Native apps") == ["React Native"]
    assert names("PostgreSQL only") == ["PostgreSQL"]


def test_word_boundaries_prevent_false_matches():
    # "Java" must not match inside "JavaScript", "SQL" not inside "MySQL".
    assert names("JavaScript and MySQL") == ["JavaScript", "MySQL"]


def test_symbol_skills_are_matched():
    assert names("C++, C# and Node.js") == ["C#", "C++", "Node.js"]


def test_sentence_ending_period_is_a_boundary():
    assert names("I write Python.") == ["Python"]


def test_ambiguous_english_is_ignored():
    assert names("Let's go and rest in spring, then express our thanks.") == []


def test_multiword_alias_tolerates_hyphens_and_spaces():
    assert names("test-driven development") == ["Test-Driven Development"]
    assert names("test driven  development") == ["Test-Driven Development"]


def test_empty_text_yields_no_skills():
    assert extract_skills("").skills == []
    assert extract_skills("   \n").skills == []


def test_output_is_sorted_and_deterministic():
    text = "Docker, AWS, Python, FastAPI"
    assert names(text) == ["AWS", "Docker", "FastAPI", "Python"]
    assert extract_skills(text) == extract_skills(text)


JD = """
Backend Engineer

Requirements:
- Python and FastAPI
- AWS Lambda
- Build REST APIs. Terraform is a plus.

Nice to have:
- Docker, Kubernetes
- Python (again)
"""


def test_requirements_split_by_section_and_inline_cue():
    levels = {r.name: r.level for r in extract_requirements(JD)}
    assert levels == {
        "AWS Lambda": RequirementLevel.REQUIRED,
        "Docker": RequirementLevel.PREFERRED,
        "FastAPI": RequirementLevel.REQUIRED,
        "Kubernetes": RequirementLevel.PREFERRED,
        "Python": RequirementLevel.REQUIRED,  # required wins over the later preferred mention
        "REST APIs": RequirementLevel.REQUIRED,
        "Terraform": RequirementLevel.PREFERRED,
    }


def test_requirements_default_to_required_without_headings():
    reqs = extract_requirements("We use Python and Docker every day in our team.")
    assert {r.level for r in reqs} == {RequirementLevel.REQUIRED}


def test_requirements_have_no_duplicates():
    reqs = extract_requirements("Python. Python3. python. Must know PYTHON.")
    assert [r.name for r in reqs] == ["Python"]
