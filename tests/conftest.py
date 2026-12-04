"""Shared test fixtures.

The test suite runs without a database, without a model runtime and without
network access. The data layer is replaced by an in-memory fake that mirrors
the access-control behaviour the production queries implement.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest

# The security module reads SECRET_KEY at import time.
os.environ.setdefault("SECRET_KEY", "test-secret-key-not-used-outside-tests")
os.environ.setdefault("DB_PASSWORD", "test-password-not-used-outside-tests")


class FakeDatabaseManager:
    """In-memory stand-in for DatabaseManager.

    Only the methods the API touches are implemented, and they behave the way
    the SQL does: an assignment row must exist for access to be granted, and
    the scope on that row decides whether writes are allowed.
    """

    def __init__(self, doctors=None, assignments=None, patients=None):
        self.doctors = doctors or {}
        self.assignments = assignments or {}
        self.patients = patients or {}
        self.audit_entries = []
        self.query_entries = []
        self.notes = []

    # --- doctors ---
    def get_doctor_by_username(self, username):
        return self.doctors.get(username)

    def get_doctor_by_id(self, doctor_id):
        for doctor in self.doctors.values():
            if doctor["id"] == doctor_id:
                return doctor
        return None

    # --- assignments ---
    def get_patient_assignment(self, doctor_id, patient_id):
        return self.assignments.get((doctor_id, patient_id))

    def assign_patient_to_doctor(
        self, doctor_id, patient_id, scope="read_write", assigned_by=None
    ):
        self.assignments[(doctor_id, patient_id)] = {"scope": scope}

    def list_patient_assignments_for_doctor(self, doctor_id):
        return [
            {"patient_id": pid, "scope": a["scope"]}
            for (did, pid), a in self.assignments.items()
            if did == doctor_id
        ]

    # --- patients ---
    def get_patient_by_id(self, patient_id):
        return self.patients.get(patient_id)

    def find_patient_by_details(self, first_name, last_name, dob):
        for pid, patient in self.patients.items():
            if (
                patient["first_name"] == first_name
                and patient["last_name"] == last_name
                and str(patient["date_of_birth"]) == dob
            ):
                return pid
        return None

    def find_assigned_patient_by_details(self, doctor_id, first_name, last_name, dob):
        pid = self.find_patient_by_details(first_name, last_name, dob)
        if pid is None:
            return None
        if (doctor_id, pid) in self.assignments:
            return pid
        return None

    # --- clinical data ---
    def find_similar_chunks(self, patient_id, question_embedding, k=3):
        return self.patients.get(patient_id, {}).get("notes", [])[:k]

    def insert_new_soap_note(self, patient_id, **kwargs):
        self.notes.append({"patient_id": patient_id, **kwargs})

    # --- logging ---
    def log_action(self, doctor_id, action, patient_id=None, outcome="success"):
        self.audit_entries.append(
            {
                "doctor_id": doctor_id,
                "action": action,
                "patient_id": patient_id,
                "outcome": outcome,
            }
        )

    def log_query(self, patient_id, question, context, answer):
        self.query_entries.append(
            {
                "patient_id": patient_id,
                "question": question,
                "context": context,
                "answer": answer,
            }
        )


@pytest.fixture
def fake_db():
    return FakeDatabaseManager(
        doctors={
            "dr.clinician": {
                "id": 1,
                "username": "dr.clinician",
                "full_name": "Dr Assigned Clinician",
                "role": "clinician",
                "hashed_password": "not-used",
            },
            "dr.stranger": {
                "id": 2,
                "username": "dr.stranger",
                "full_name": "Dr Unassigned Clinician",
                "role": "clinician",
                "hashed_password": "not-used",
            },
            "dr.admin": {
                "id": 3,
                "username": "dr.admin",
                "full_name": "Dr Administrator",
                "role": "admin",
                "hashed_password": "not-used",
            },
        },
        assignments={
            (1, 100): {"scope": "read_write"},
            (2, 200): {"scope": "read"},
        },
        patients={
            100: {
                "id": 100,
                "first_name": "Ada",
                "last_name": "Lovelace",
                "date_of_birth": "1990-03-02",
                "phone_number": "0871234567",
                "address": "12 Analytical Way",
                "medical_plan_id": "PLAN-8891",
                "notes": [
                    {
                        "event_date": "2024-01-10",
                        "attending_physician": "Dr Assigned Clinician",
                        "content": (
                            "Ada Lovelace reports migraine with photophobia. "
                            "Blood pressure 128 over 82. Type 2 diabetes, "
                            "HbA1c 6.8 percent."
                        ),
                    }
                ],
            },
            200: {
                "id": 200,
                "first_name": "Grace",
                "last_name": "Hopper",
                "date_of_birth": "1985-07-19",
                "notes": [
                    {
                        "event_date": "2024-02-02",
                        "attending_physician": "Dr Unassigned Clinician",
                        "content": "Grace Hopper reports recurrent migraine.",
                    }
                ],
            },
        },
    )


@pytest.fixture
def client(fake_db):
    """A TestClient wired to the fake data layer."""
    from fastapi.testclient import TestClient

    from src import main

    main._db_manager = fake_db
    main._embeddings_model = _StubEmbeddings()
    main._llm = _StubLLM()

    with TestClient(main.app) as test_client:
        yield test_client

    main._db_manager = None
    main._embeddings_model = None
    main._llm = None


class _StubEmbeddings:
    def embed_query(self, text):
        return [0.0] * 768


class _StubLLM:
    def invoke(self, prompt):
        # Echo enough for tests to assert the prompt carried redacted text.
        return "Answer derived from: " + prompt.split("ANSWER:")[0][-200:]
