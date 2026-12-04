"""Tests for identifier redaction.

These exercise src/pii.py directly, so they need no database or model.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pii import (
    PLACEHOLDER_ADDRESS,
    PLACEHOLDER_DOB,
    PLACEHOLDER_EMAIL,
    PLACEHOLDER_ID,
    PLACEHOLDER_NAME,
    PLACEHOLDER_PHONE,
    PLACEHOLDER_PLAN_ID,
    redact_free_text,
    redact_patient_identifiers,
)

PATIENT = {
    "first_name": "Ada",
    "last_name": "Lovelace",
    "date_of_birth": "1990-03-02",
    "phone_number": "0871234567",
    "address": "12 Analytical Way",
    "medical_plan_id": "PLAN-8891",
    "emergency_contact_name": "Charles Babbage",
    "emergency_contact_phone": "0877654321",
}


def test_full_name_is_removed():
    text = "Patient Ada Lovelace presented today."
    out = redact_patient_identifiers(text, PATIENT)
    assert "Ada Lovelace" not in out
    assert "Lovelace" not in out
    assert PLACEHOLDER_NAME in out


def test_name_matching_is_case_insensitive():
    out = redact_patient_identifiers("ADA LOVELACE seen today", PATIENT)
    assert "Lovelace" not in out


def test_date_of_birth_is_removed():
    out = redact_patient_identifiers("DOB 1990-03-02 recorded", PATIENT)
    assert "1990-03-02" not in out
    assert PLACEHOLDER_DOB in out


def test_phone_is_removed():
    out = redact_patient_identifiers("Call 0871234567 today", PATIENT)
    assert "0871234567" not in out
    assert PLACEHOLDER_PHONE in out


def test_address_is_removed():
    out = redact_patient_identifiers("Lives at 12 Analytical Way", PATIENT)
    assert "Analytical Way" not in out
    assert PLACEHOLDER_ADDRESS in out


def test_plan_id_is_removed():
    out = redact_patient_identifiers("Plan PLAN-8891 active", PATIENT)
    assert "PLAN-8891" not in out
    assert PLACEHOLDER_PLAN_ID in out


def test_emergency_contact_is_removed():
    out = redact_patient_identifiers(
        "Emergency contact Charles Babbage, 0877654321", PATIENT
    )
    assert "Charles Babbage" not in out
    assert "0877654321" not in out


def test_clinical_substance_survives():
    text = (
        "Type 2 diabetes, HbA1c 6.8 percent. Metformin 500mg twice daily. "
        "Blood pressure 128 over 82. Migraine with photophobia."
    )
    out = redact_patient_identifiers(text, PATIENT)
    for clinical_fact in (
        "Type 2 diabetes",
        "HbA1c 6.8 percent",
        "Metformin 500mg",
        "128 over 82",
        "photophobia",
    ):
        assert clinical_fact in out


def test_free_text_redacts_email_phone_and_long_ids():
    text = "Mail ada@example.com or call 0871234567, MRN 123456789"
    out = redact_free_text(text)
    assert "ada@example.com" not in out
    assert "0871234567" not in out
    assert "123456789" not in out
    assert PLACEHOLDER_EMAIL in out
    assert PLACEHOLDER_PHONE in out
    assert PLACEHOLDER_ID in out


def test_short_clinical_numbers_survive():
    out = redact_free_text("BP 128 over 82, HbA1c 6.8 percent, dose 500mg")
    assert "128 over 82" in out
    assert "6.8 percent" in out
    assert "500mg" in out


def test_free_text_redacts_a_labelled_birth_date():
    for dob in ("1990-03-02", "02/03/1990", "2 March 1990", "March 2, 1990"):
        out = redact_free_text(f"DOB: {dob}")
        assert dob not in out
        assert PLACEHOLDER_DOB in out


def test_clinical_event_dates_are_kept():
    # A note's event date is a clinical fact. Stripping it would change the
    # answer the model is able to give.
    out = redact_free_text("Seen on 2024-01-10, blood pressure 128 over 82")
    assert "2024-01-10" in out
    assert "128 over 82" in out


def test_patient_record_dates_are_kept_unless_they_are_the_dob():
    out = redact_patient_identifiers(
        "Seen on 2024-01-10, date of birth 1990-03-02", PATIENT
    )
    assert "2024-01-10" in out
    assert "1990-03-02" not in out


def test_redaction_without_a_patient_record_still_works():
    out = redact_patient_identifiers("Contact 0871234567", None)
    assert "0871234567" not in out


def test_empty_input_is_handled():
    assert redact_patient_identifiers("", PATIENT) == ""
    assert redact_free_text("") == ""
