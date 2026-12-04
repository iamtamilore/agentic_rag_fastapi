"""Tests for the doctor-to-patient access decision logic.

These exercise src/auth/access.py directly, so they need no database.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest

from src.auth.access import READ, READ_WRITE, resolve_access


class _Store:
    def __init__(self, assignments=None):
        self.assignments = assignments or {}

    def get_patient_assignment(self, doctor_id, patient_id):
        return self.assignments.get((doctor_id, patient_id))


def test_no_assignment_denies_access():
    decision = resolve_access(
        _Store(), doctor_id=1, doctor_role="clinician", patient_id=100
    )
    assert decision.allowed is False
    assert decision.scope is None
    assert "no care-team assignment" in decision.reason


def test_read_scope_grants_read():
    store = _Store({(1, 100): {"scope": "read"}})
    decision = resolve_access(
        store, doctor_id=1, doctor_role="clinician", patient_id=100
    )
    assert decision.allowed is True
    assert decision.scope == READ
    assert decision.can_write is False


def test_read_scope_denies_write():
    store = _Store({(1, 100): {"scope": "read"}})
    decision = resolve_access(
        store,
        doctor_id=1,
        doctor_role="clinician",
        patient_id=100,
        required_scope=READ_WRITE,
    )
    assert decision.allowed is False
    assert decision.scope == READ
    assert "read access only" in decision.reason


def test_read_write_scope_grants_write():
    store = _Store({(1, 100): {"scope": "read_write"}})
    decision = resolve_access(
        store,
        doctor_id=1,
        doctor_role="clinician",
        patient_id=100,
        required_scope=READ_WRITE,
    )
    assert decision.allowed is True
    assert decision.can_write is True


def test_assignment_does_not_leak_to_another_patient():
    store = _Store({(1, 100): {"scope": "read_write"}})
    decision = resolve_access(
        store, doctor_id=1, doctor_role="clinician", patient_id=999
    )
    assert decision.allowed is False


def test_assignment_does_not_leak_to_another_doctor():
    store = _Store({(1, 100): {"scope": "read_write"}})
    decision = resolve_access(
        store, doctor_id=2, doctor_role="clinician", patient_id=100
    )
    assert decision.allowed is False


def test_admin_role_grants_full_access():
    decision = resolve_access(
        _Store(),
        doctor_id=3,
        doctor_role="admin",
        patient_id=100,
        required_scope=READ_WRITE,
    )
    assert decision.allowed is True
    assert decision.can_write is True


def test_unknown_scope_is_denied():
    store = _Store({(1, 100): {"scope": "god_mode"}})
    decision = resolve_access(
        store, doctor_id=1, doctor_role="clinician", patient_id=100
    )
    assert decision.allowed is False
    assert "unknown scope" in decision.reason


def test_invalid_required_scope_raises():
    with pytest.raises(ValueError):
        resolve_access(
            _Store(),
            doctor_id=1,
            doctor_role="clinician",
            patient_id=100,
            required_scope="delete_everything",
        )
