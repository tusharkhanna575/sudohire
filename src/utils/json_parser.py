"""Pull one JSON object out of LLM output and validate it with Pydantic.

Models are told to reply with bare JSON, but replies still arrive wrapped in
Markdown code fences, prefixed with "Here is the JSON:", or followed by a
closing remark. This module tolerates that wrapping and nothing more: it
never repairs broken JSON (missing quotes, trailing commas), because a
guessed repair could change what the model said.

Error messages never contain the model's text. A reply can echo resume
content, and these errors end up in logs.
"""

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

# A structured reply is a few KB. The cap bounds the work done on hostile or
# runaway output.
MAX_LLM_OUTPUT_CHARS = 200_000
# How many "{" positions to try before giving up on prose-heavy output.
_MAX_START_ATTEMPTS = 50

_FENCE = re.compile(r"```[ \t]*(?:json|JSON)?[ \t]*\r?\n(.*?)\r?\n?[ \t]*```", re.DOTALL)
_decoder = json.JSONDecoder()


class JSONExtractionError(ValueError):
    """No JSON object could be found in the text."""


class JSONValidationError(ValueError):
    """A JSON object was found but does not match the expected model.

    `errors` lists each failing field as {"loc": ..., "type": ...}, without
    the offending values.
    """

    def __init__(self, model_name: str, errors: list[dict]):
        self.model_name = model_name
        self.errors = errors
        fields = ", ".join(".".join(map(str, e["loc"])) or "<root>" for e in errors[:5])
        super().__init__(f"Reply does not match {model_name} ({len(errors)} error(s): {fields})")


def _first_object(text: str) -> dict | None:
    """Decode the first complete top-level JSON object found in `text`."""
    start = text.find("{")
    attempts = 0
    while start != -1 and attempts < _MAX_START_ATTEMPTS:
        attempts += 1
        try:
            value, _ = _decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
            continue
        if isinstance(value, dict):
            return value
        start = text.find("{", start + 1)
    return None


def extract_json_object(text: str) -> dict:
    """Return the first JSON object in `text`.

    Tries, in order: the whole text, the contents of each fenced code block,
    then the first decodable object embedded in surrounding prose.
    """
    if not isinstance(text, str):
        raise JSONExtractionError("LLM output is not text")
    text = text.lstrip("\ufeff").strip()
    if not text:
        raise JSONExtractionError("LLM output is empty")
    if len(text) > MAX_LLM_OUTPUT_CHARS:
        raise JSONExtractionError(f"LLM output exceeds {MAX_LLM_OUTPUT_CHARS} characters")

    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        pass
    else:
        if isinstance(value, dict):
            return value
        raise JSONExtractionError(f"Expected a JSON object, got {type(value).__name__}")

    for block in _FENCE.findall(text):
        found = _first_object(block)
        if found is not None:
            return found

    found = _first_object(text)
    if found is not None:
        return found
    raise JSONExtractionError("No JSON object found in LLM output")


def parse_llm_json(text: str, model: type[T]) -> T:
    """Extract the JSON object from `text` and validate it against `model`.

    Raises JSONExtractionError or JSONValidationError (both ValueError).
    """
    data = extract_json_object(text)
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        errors = [
            {"loc": tuple(e["loc"]), "type": e["type"]}
            for e in exc.errors(include_url=False, include_input=False, include_context=False)
        ]
        raise JSONValidationError(model.__name__, errors) from None
