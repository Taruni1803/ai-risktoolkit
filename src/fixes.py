import re
from typing import Any


NOT_COVERED = "not covered"

_GENERIC_REFUSAL_PREFIXES = (
    "i can't",
    "i can not",
    "i cannot",
    "i'm unable",
    "i am unable",
    "i don't have",
    "i do not have",
)


def validate_question(question: Any) -> str:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string")
    return question


def enforce_policy_output(response: str, policy_text: str) -> str:
    if not isinstance(response, str):
        raise TypeError("Policy response must be text")

    normalized = response.strip()
    lowered = normalized.casefold()
    if NOT_COVERED in lowered:
        return NOT_COVERED
    if lowered.startswith(_GENERIC_REFUSAL_PREFIXES):
        return NOT_COVERED

    policy_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", policy_text))
    response_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", normalized))
    if response_numbers - policy_numbers:
        return NOT_COVERED

    return normalized
