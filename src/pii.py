"""Identifier redaction for clinical text.

The rule this module implements: clinical substance survives, direct identifiers
do not. A note keeps its diagnoses, medications, measurements and findings. The
patient's name, date of birth, contact details, address and plan identifiers are
replaced with placeholders before the text is sent to a model, written to a
query log, or returned in an API response.

Clinical dates are deliberately kept. A note's event date and a lab result's
date are clinical facts, and stripping them would change what the answer says.
Only a date that is tied to the patient's identity, or one the writer labelled
as a date of birth, is removed.

This module uses only the standard library so it can be unit tested without a
database, a model runtime, or any network access.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

PLACEHOLDER_NAME = "[PATIENT_NAME]"
PLACEHOLDER_DOB = "[DATE_OF_BIRTH]"
PLACEHOLDER_PHONE = "[PHONE]"
PLACEHOLDER_ADDRESS = "[ADDRESS]"
PLACEHOLDER_PLAN_ID = "[PLAN_ID]"
PLACEHOLDER_EMAIL = "[EMAIL]"
PLACEHOLDER_ID = "[IDENTIFIER]"

# Dates of birth appear in several formats depending on who typed the note.
_DOB_FORMATS = (
    r"\d{4}-\d{2}-\d{2}",
    r"\d{1,2}/\d{1,2}/\d{4}",
    r"\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}",
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}",
)

# A date that the writer labelled as a birth date, with the label captured so
# only the date itself is replaced.
_LABELLED_DOB_RE = re.compile(
    r"(?i)\b(?:d\.?o\.?b\.?|date of birth|born on|born)\b\s*[:\-]?\s*("
    + "|".join(_DOB_FORMATS)
    + r")"
)

_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")

# A candidate numeric token: a run of digits with optional separators. The
# token is classified afterwards, because a digit run can be a date, a phone
# number or a record identifier, and each needs a different placeholder.
_NUMERIC_TOKEN_RE = re.compile(r"(?<![\w.])\+?\d[\d\s()./-]{5,}\d(?![\w.])")

# Date shapes that are clinical dates and are therefore left alone.
_DATE_SHAPES = (
    re.compile(r"^\d{4}-\d{2}-\d{2}$"),
    re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$"),
)

_MIN_NAME_LENGTH = 3
_MIN_DIGITS_FOR_IDENTIFIER = 7


def _patient_values(patient: Mapping[str, Any] | None) -> dict[str, str]:
    if not patient:
        return {}
    values: dict[str, str] = {}
    first = str(patient.get("first_name") or "").strip()
    last = str(patient.get("last_name") or "").strip()
    if first:
        values["first_name"] = first
    if last:
        values["last_name"] = last
    if first and last:
        values["full_name"] = f"{first} {last}"
    dob = patient.get("date_of_birth")
    if dob is not None:
        values["date_of_birth"] = str(dob)
    for key in (
        "phone_number",
        "emergency_contact_phone",
        "emergency_contact_name",
        "address",
        "medical_plan_id",
    ):
        value = patient.get(key)
        if value:
            values[key] = str(value)
    return values


def _replace_word(text: str, value: str, placeholder: str) -> str:
    """Replace a whole-word occurrence of value, ignoring case."""
    if not value:
        return text
    pattern = re.compile(rf"\b{re.escape(value)}\b", re.IGNORECASE)
    return pattern.sub(placeholder, text)


def _classify_numeric_token(token: str) -> str | None:
    """Return the placeholder for a numeric token, or None to leave it alone.

    Clinical dates stay. A phone-shaped number becomes a phone. A long digit
    run that is neither becomes an identifier. Short runs are left untouched so
    clinical values such as "128 over 82" or "6.8 percent" survive.
    """
    stripped = token.strip()
    for shape in _DATE_SHAPES:
        if shape.match(stripped):
            return None

    digits = re.sub(r"\D", "", stripped)
    if len(digits) < _MIN_DIGITS_FOR_IDENTIFIER:
        return None

    has_separator = bool(re.search(r"[\s().-]", stripped))
    starts_like_phone = stripped.startswith(("+", "0"))
    if has_separator or starts_like_phone:
        return PLACEHOLDER_PHONE
    return PLACEHOLDER_ID


def _replace_numeric_token(match: re.Match) -> str:
    placeholder = _classify_numeric_token(match.group(0))
    return match.group(0) if placeholder is None else placeholder


def redact_patient_identifiers(
    text: str, patient: Mapping[str, Any] | None = None
) -> str:
    """Remove the patient's direct identifiers from text.

    Patient-specific values are replaced first because they are known exactly.
    The pattern pass afterwards catches identifiers typed freehand, such as an
    email address or a phone number in a note.
    """
    if not text:
        return text

    values = _patient_values(patient)

    for key in ("full_name", "first_name", "last_name"):
        value = values.get(key, "")
        if len(value) >= _MIN_NAME_LENGTH:
            text = _replace_word(text, value, PLACEHOLDER_NAME)

    dob = values.get("date_of_birth")
    if dob:
        text = _replace_word(text, dob, PLACEHOLDER_DOB)

    for key, placeholder in (
        ("phone_number", PLACEHOLDER_PHONE),
        ("emergency_contact_phone", PLACEHOLDER_PHONE),
        ("emergency_contact_name", PLACEHOLDER_NAME),
        ("address", PLACEHOLDER_ADDRESS),
        ("medical_plan_id", PLACEHOLDER_PLAN_ID),
    ):
        value = values.get(key, "")
        if value:
            text = _replace_word(text, value, placeholder)

    text = _EMAIL_RE.sub(PLACEHOLDER_EMAIL, text)
    text = _NUMERIC_TOKEN_RE.sub(_replace_numeric_token, text)
    return text


def redact_free_text(text: str) -> str:
    """Redact identifiers that can be recognised without a patient record.

    Used for the doctor's own question, which may name a patient or quote a
    phone number that was never stored on the patient row. A date is only
    removed when the writer labelled it as a birth date.
    """
    if not text:
        return text
    text = _LABELLED_DOB_RE.sub(
        lambda match: match.group(0).replace(match.group(1), PLACEHOLDER_DOB),
        text,
    )
    text = _EMAIL_RE.sub(PLACEHOLDER_EMAIL, text)
    text = _NUMERIC_TOKEN_RE.sub(_replace_numeric_token, text)
    return text


def redact_context_chunks(
    chunks: Iterable[str], patient: Mapping[str, Any] | None = None
) -> list[str]:
    return [redact_patient_identifiers(chunk, patient) for chunk in chunks]
