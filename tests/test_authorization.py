"""Tests for the HTTP layer's authorization behaviour.

These drive the real FastAPI app with an in-memory data layer, so they cover
the wiring as well as the decision logic: the dependency, the status codes,
and the audit trail.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest

from src.auth.security import create_access_token


def _token(username, role="clinician"):
    return create_access_token(data={"sub": username, "role": role})


def _auth(username, role="clinician"):
    return {"Authorization": f"Bearer {_token(username, role)}"}


def test_ask_without_token_is_rejected(client):
    response = client.post("/ask", json={"patient_id": 100, "question": "any"})
    assert response.status_code == 401


def test_ask_for_unassigned_patient_is_forbidden(client):
    response = client.post(
        "/ask",
        json={"patient_id": 100, "question": "any medication reactions?"},
        headers=_auth("dr.stranger"),
    )
    assert response.status_code == 403
    assert "not assigned" in response.json()["detail"].lower()


def test_ask_for_assigned_patient_succeeds(client):
    response = client.post(
        "/ask",
        json={"patient_id": 200, "question": "any medication reactions?"},
        headers=_auth("dr.stranger"),
    )
    assert response.status_code == 200
    assert "answer" in response.json()


def test_denied_access_is_written_to_the_audit_log(client, fake_db):
    client.post(
        "/ask",
        json={"patient_id": 100, "question": "any medication reactions?"},
        headers=_auth("dr.stranger"),
    )
    denied = [
        entry
        for entry in fake_db.audit_entries
        if entry["outcome"] == "denied" and entry["patient_id"] == 100
    ]
    assert denied, "a denied cross-patient attempt must leave an audit entry"
    assert denied[0]["action"].startswith("DENIED_")


def test_granted_access_is_audited_as_success(client, fake_db):
    client.post(
        "/ask",
        json={"patient_id": 100, "question": "any medication reactions?"},
        headers=_auth("dr.clinician"),
    )
    granted = [
        entry
        for entry in fake_db.audit_entries
        if entry["action"] == "ASKED_QUESTION" and entry["patient_id"] == 100
    ]
    assert granted
    assert granted[0]["outcome"] == "success"


def test_read_only_assignment_cannot_create_a_note(client):
    response = client.post(
        "/patients/200/notes",
        json={
            "subjective": "s",
            "objective": "o",
            "assessment": "a",
            "plan": "p",
        },
        headers=_auth("dr.stranger"),
    )
    assert response.status_code == 403


def test_read_write_assignment_can_create_a_note(client, fake_db):
    response = client.post(
        "/patients/100/notes",
        json={
            "subjective": "s",
            "objective": "o",
            "assessment": "a",
            "plan": "p",
        },
        headers=_auth("dr.clinician"),
    )
    assert response.status_code == 200
    assert fake_db.notes, "the note must reach the data layer"
    assert fake_db.notes[0]["patient_id"] == 100


def test_find_patient_is_scoped_to_the_care_team(client):
    # Dr Stranger is assigned to patient 200 only.
    response = client.post(
        "/find-patient",
        json={"first_name": "Ada", "last_name": "Lovelace", "date_of_birth": "1990-03-02"},
        headers=_auth("dr.stranger"),
    )
    assert response.status_code == 404


def test_find_patient_returns_an_assigned_patient(client):
    response = client.post(
        "/find-patient",
        json={"first_name": "Ada", "last_name": "Lovelace", "date_of_birth": "1990-03-02"},
        headers=_auth("dr.clinician"),
    )
    assert response.status_code == 200
    assert response.json()["patient_id"] == 100


def test_admin_can_find_any_patient(client):
    response = client.post(
        "/find-patient",
        json={"first_name": "Grace", "last_name": "Hopper", "date_of_birth": "1985-07-19"},
        headers=_auth("dr.admin", role="admin"),
    )
    assert response.status_code == 200
    assert response.json()["patient_id"] == 200


def test_identifiers_are_redacted_before_the_model_sees_the_context(
    client, fake_db
):
    response = client.post(
        "/ask",
        json={"patient_id": 100, "question": "what did you find?"},
        headers=_auth("dr.clinician"),
    )
    assert response.status_code == 200

    logged = fake_db.query_entries[-1]
    assert "Lovelace" not in logged["context"]
    assert "0871234567" not in logged["context"]
    # Clinical substance survives redaction.
    assert "HbA1c" in logged["context"]


def test_returned_context_is_redacted(client):
    response = client.post(
        "/ask",
        json={"patient_id": 100, "question": "what did you find?"},
        headers=_auth("dr.clinician"),
    )
    body = response.json()
    joined = " ".join(body["retrieved_context"])
    assert "Lovelace" not in joined
    assert "0871234567" not in joined


def test_login_rejects_a_wrong_password(client):
    response = client.post(
        "/token",
        data={"username": "dr.clinician", "password": "wrong"},
    )
    assert response.status_code == 401
