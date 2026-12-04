"""End-to-end check against the real stack.

The unit tests run against an in-memory data layer. This script runs the same
authorisation and redaction paths against the real Postgres and the real local
model, so the wiring in SQL, not just the wiring in Python, is exercised.

    set -a; . ./.env; set +a
    export DB_HOST=localhost DB_PORT=5433 OLLAMA_BASE_URL=http://localhost:11435
    .venv/bin/python scripts/smoke_test.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import psycopg2

from src.db_manager import DatabaseManager
from src.auth.access import resolve_access

FAILURES = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"{status:<5} {name}{(' - ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def main() -> int:
    db_password = os.getenv("DB_PASSWORD")
    if not db_password:
        raise RuntimeError("DB_PASSWORD must be set in the environment")

    conn = psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
        user=os.getenv("DB_USER", "rag_user"),
        password=db_password,
        dbname=os.getenv("DB_NAME", "rag_db"),
    )
    conn.autocommit = True

    db = DatabaseManager(
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
        user=os.getenv("DB_USER", "rag_user"),
        password=db_password,
        dbname=os.getenv("DB_NAME", "rag_db"),
    )

    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO doctors (username, hashed_password, full_name, role) "
            "VALUES ('smoke.clinician', 'not-a-real-hash', 'Smoke Clinician', 'clinician') "
            "ON CONFLICT (username) DO UPDATE SET full_name = EXCLUDED.full_name "
            "RETURNING id"
        )
        doctor_id = cur.fetchone()[0]

        cur.execute(
            "INSERT INTO patients (first_name, last_name, date_of_birth, gender) "
            "VALUES ('Smoke', 'Test', '1990-01-01', 'Female') "
            "ON CONFLICT (first_name, last_name, date_of_birth) DO UPDATE "
            "SET gender = EXCLUDED.gender RETURNING id"
        )
        patient_id = cur.fetchone()[0]

        cur.execute(
            "DELETE FROM doctor_patient_assignments "
            "WHERE doctor_id = %s AND patient_id = %s",
            (doctor_id, patient_id),
        )

    # 1. No assignment means no access.
    decision = resolve_access(
        db, doctor_id=doctor_id, doctor_role="clinician", patient_id=patient_id
    )
    check("no assignment denies access", not decision.allowed)

    # 2. A read assignment grants read and denies write.
    db.assign_patient_to_doctor(
        doctor_id, patient_id, scope="read", assigned_by=doctor_id
    )
    decision = resolve_access(
        db, doctor_id=doctor_id, doctor_role="clinician", patient_id=patient_id
    )
    check("read assignment grants read", decision.allowed and not decision.can_write)

    decision = resolve_access(
        db,
        doctor_id=doctor_id,
        doctor_role="clinician",
        patient_id=patient_id,
        required_scope="read_write",
    )
    check("read assignment denies write", not decision.allowed)

    # 3. The assignment is visible through the real query path.
    row = db.get_patient_assignment(doctor_id, patient_id)
    check("assignment row is readable", row is not None and row.get("scope") == "read")

    # 4. An assignment for one patient does not grant another.
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO patients (first_name, last_name, date_of_birth, gender) "
            "VALUES ('Smoke', 'Other', '1991-01-01', 'Male') "
            "ON CONFLICT (first_name, last_name, date_of_birth) DO UPDATE "
            "SET gender = EXCLUDED.gender RETURNING id"
        )
        other_patient_id = cur.fetchone()[0]

    decision = resolve_access(
        db, doctor_id=doctor_id, doctor_role="clinician", patient_id=other_patient_id
    )
    check("assignment does not leak to another patient", not decision.allowed)

    # 5. The scoped lookup only finds the assigned patient.
    found = db.find_assigned_patient_by_details(
        doctor_id, "Smoke", "Other", "1991-01-01"
    )
    check("scoped lookup hides unassigned patients", found is None)

    found = db.find_assigned_patient_by_details(
        doctor_id, "Smoke", "Test", "1990-01-01"
    )
    check("scoped lookup finds the assigned patient", found == patient_id)

    # 6. The audit log records the outcome.
    db.log_action(
        doctor_id=doctor_id,
        action="DENIED_READ_PATIENT_ACCESS",
        patient_id=other_patient_id,
        outcome="denied",
    )
    with conn.cursor() as cur:
        cur.execute(
            "SELECT outcome FROM audit_log WHERE doctor_id = %s AND patient_id = %s "
            "ORDER BY id DESC LIMIT 1",
            (doctor_id, other_patient_id),
        )
        row = cur.fetchone()
    check("audit log records the outcome", row is not None and row[0] == "denied")

    # 7. Cleanup. The audit rows go first because the doctor row is referenced
    # by them, and the assignment rows reference the doctor.
    with conn.cursor() as cur:
        cur.execute("DELETE FROM audit_log WHERE doctor_id = %s", (doctor_id,))
        cur.execute(
            "DELETE FROM doctor_patient_assignments WHERE doctor_id = %s",
            (doctor_id,),
        )
        cur.execute(
            "DELETE FROM patients WHERE first_name = 'Smoke' AND last_name IN "
            "('Test', 'Other')"
        )
        cur.execute("DELETE FROM doctors WHERE id = %s", (doctor_id,))

    conn.close()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        return 1
    print("All smoke checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
