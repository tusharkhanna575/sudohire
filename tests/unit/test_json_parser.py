import pytest
from pydantic import BaseModel, ConfigDict

from utils.json_parser import (
    MAX_LLM_OUTPUT_CHARS,
    JSONExtractionError,
    JSONValidationError,
    extract_json_object,
    parse_llm_json,
)


class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    skill: str
    years: int


@pytest.mark.parametrize(
    "text",
    [
        '{"skill": "python", "years": 3}',
        '\ufeff  {"skill": "python", "years": 3}\n',
        '```json\n{"skill": "python", "years": 3}\n```',
        '```\n{"skill": "python", "years": 3}\n```',
        'Here is the JSON:\n```json\n{"skill": "python", "years": 3}\n```\nHope this helps!',
        'Sure! {"skill": "python", "years": 3} Let me know.',
        'Note {not json} then {"skill": "python", "years": 3}',
    ],
)
def test_extracts_object_from_common_wrappings(text):
    assert extract_json_object(text) == {"skill": "python", "years": 3}


def test_nested_braces_and_braces_in_strings():
    text = 'x {"skill": "c{++}", "years": 1, "meta": {"a": [1, {"b": 2}]}} y'
    assert extract_json_object(text)["meta"] == {"a": [1, {"b": 2}]}


def test_returns_first_object_when_several():
    assert extract_json_object('{"a": 1} {"b": 2}') == {"a": 1}


@pytest.mark.parametrize("text", ["", "   ", "no json here", "{broken", '{"a": 1,}'])
def test_no_object_raises(text):
    with pytest.raises(JSONExtractionError):
        extract_json_object(text)


@pytest.mark.parametrize("text", ["[1, 2]", '"just a string"', "42", "null"])
def test_top_level_non_object_rejected(text):
    with pytest.raises(JSONExtractionError, match="Expected a JSON object"):
        extract_json_object(text)


def test_non_string_rejected():
    with pytest.raises(JSONExtractionError):
        extract_json_object(None)  # type: ignore[arg-type]


def test_oversized_output_rejected():
    with pytest.raises(JSONExtractionError, match="exceeds"):
        extract_json_object("{" + " " * MAX_LLM_OUTPUT_CHARS + "}")


def test_many_stray_braces_give_up_quickly():
    with pytest.raises(JSONExtractionError):
        extract_json_object("{ " * 10_000)


def test_parse_llm_json_validates():
    result = parse_llm_json('```json\n{"skill": "aws", "years": 2}\n```', Reply)
    assert result == Reply(skill="aws", years=2)


def test_validation_error_lists_fields_without_values():
    secret = "SECRET-RESUME-LINE"
    with pytest.raises(JSONValidationError) as info:
        parse_llm_json(f'{{"skill": "aws", "years": "{secret}", "extra": "{secret}"}}', Reply)
    err = info.value
    assert err.model_name == "Reply"
    assert {e["loc"] for e in err.errors} == {("years",), ("extra",)}
    assert all(set(e) == {"loc", "type"} for e in err.errors)
    assert secret not in str(err)
    assert err.__cause__ is None


def test_errors_are_value_errors():
    assert issubclass(JSONExtractionError, ValueError)
    assert issubclass(JSONValidationError, ValueError)
