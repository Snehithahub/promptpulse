"""Tolerant parsing of judge output.

Judges (especially small models) wrap JSON in markdown fences, add prose around it, leave
trailing commas, write booleans as "yes"/"no" or ratings as "4/5". We accept those, and reject
anything that still does not fit the schema so it is recorded as a parse error, not a score.
"""

from __future__ import annotations

import json
import re
from typing import Annotated, Any

from pydantic import AliasChoices, BaseModel, BeforeValidator, Field, ValidationError

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")
_TRUE = {"true", "yes", "y", "supported", "attributed", "1"}
_FALSE = {"false", "no", "n", "unsupported", "not supported", "not attributed", "0"}


class JudgeParseError(ValueError):
    pass


def _lenient_bool(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in _TRUE:
            return True
        if v in _FALSE:
            return False
    return value  # let pydantic reject it


def _lenient_rating(value: Any) -> Any:
    if isinstance(value, bool):  # pydantic would coerce true -> 1, a silent wrong score
        raise ValueError("rating must be a number, not a boolean")
    if isinstance(value, str):
        match = re.match(r"\s*(\d+(?:\.\d+)?)", value)
        if match:
            value = float(match.group(1))
    if isinstance(value, int | float) and not isinstance(value, bool):
        return min(5, max(1, round(value)))
    return value


LenientBool = Annotated[bool, BeforeValidator(_lenient_bool)]
Rating = Annotated[int, BeforeValidator(_lenient_rating)]


class Claim(BaseModel):
    claim: str = Field(validation_alias=AliasChoices("claim", "statement", "text"))
    supported: LenientBool = Field(validation_alias=AliasChoices("supported", "verdict"))
    reason: str | None = None


class FaithfulnessOutput(BaseModel):
    claims: list[Claim] = Field(validation_alias=AliasChoices("claims", "statements"))


class RelevanceOutput(BaseModel):
    rating: Rating = Field(validation_alias=AliasChoices("rating", "score"))
    reason: str | None = None
    noncommittal: LenientBool = False


class Statement(BaseModel):
    statement: str = Field(validation_alias=AliasChoices("statement", "claim", "text"))
    attributed: LenientBool = Field(validation_alias=AliasChoices("attributed", "supported"))
    reason: str | None = None


class ContextRecallOutput(BaseModel):
    statements: list[Statement] = Field(validation_alias=AliasChoices("statements", "claims"))


def extract_json_object(text: str) -> dict[str, Any]:
    """Return the first JSON object found in `text`, applying small repairs if needed."""
    if not text or not text.strip():
        raise JudgeParseError("empty judge output")
    fenced = _FENCE.search(text)
    candidate = fenced.group(1) if fenced else text
    start = candidate.find("{")
    if start == -1:
        raise JudgeParseError("no JSON object in judge output")
    snippet = _balanced(candidate, start)
    for attempt in (snippet, _repair(snippet)):
        try:
            value = json.loads(attempt)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise JudgeParseError("judge output is not valid JSON")


def _balanced(text: str, start: int) -> str:
    depth, in_str, escaped = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]  # truncated output; json.loads will reject it


def _repair(snippet: str) -> str:
    fixed = _TRAILING_COMMA.sub(r"\1", snippet)
    fixed = re.sub(r"\bTrue\b", "true", fixed)
    fixed = re.sub(r"\bFalse\b", "false", fixed)
    return re.sub(r"\bNone\b", "null", fixed)


def parse_output[T: BaseModel](text: str, model: type[T]) -> T:
    data = extract_json_object(text)
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise JudgeParseError(
            f"judge JSON does not match schema: {exc.error_count()} errors"
        ) from exc
