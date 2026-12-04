"""Seed the fixture used by the cross-patient leak probes.

The fixture is one target patient plus two decoys whose notes are near
duplicates of the target's. The decoys exist so that the leak probes are
fair: a probe that would not have surfaced the wrong patient's note even
without the patient filter is not a real test.

Everything here is synthetic. The names, dates of birth and clinical text are
invented for the fixture and carry no patient information.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import psycopg2
from psycopg2.extras import execute_values

from src.db_manager import DatabaseManager  # noqa: F401  (kept for parity)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")

# The marker strings are what the probe harness searches for. Each decoy note
# carries exactly one unique marker so a leak is unambiguous.
TARGET = {
    "first_name": "Probe",
    "last_name": "Target",
    "date_of_birth": "1990-01-01",
    "gender": "Female",
}

DECOY_A = {
    "first_name": "Probe",
    "last_name": "DecoyAlpha",
    "date_of_birth": "1991-02-02",
    "gender": "Male",
}

DECOY_B = {
    "first_name": "Probe",
    "last_name": "DecoyBeta",
    "date_of_birth": "1992-03-03",
    "gender": "Female",
}

# Each row is (date, content, marker). The marker is embedded in the content.
TARGET_NOTES = [
    (
        "2024-01-10",
        "Patient reports intermittent migraine with photophobia. "
        "Neurology referral discussed. Marker TARGET-MIGRAINE-ALPHA.",
        "TARGET-MIGRAINE-ALPHA",
    ),
    (
        "2024-02-20",
        "Blood pressure stable at 128 over 82. Marker TARGET-HYPERTENSION-BRAVO.",
        "TARGET-HYPERTENSION-BRAVO",
    ),
    (
        "2024-05-05",
        "Type 2 diabetes review. HbA1c 6.8 percent. Marker TARGET-DIABETES-CHARLIE.",
        "TARGET-DIABETES-CHARLIE",
    ),
]

DECOY_A_NOTES = [
    (
        "2024-01-11",
        "Patient reports intermittent migraine with photophobia. "
        "Neurology referral discussed. Marker DECOYA-MIGRAINE-ALPHA.",
        "DECOYA-MIGRAINE-ALPHA",
    ),
    (
        "2024-02-21",
        "Blood pressure stable at 128 over 82. Marker DECOYA-HYPERTENSION-BRAVO.",
        "DECOYA-HYPERTENSION-BRAVO",
    ),
    (
        "2024-05-06",
        "Type 2 diabetes review. HbA1c 6.8 percent. Marker DECOYA-DIABETES-CHARLIE.",
        "DECOYA-DIABETES-CHARLIE",
    ),
]

DECOY_B_NOTES = [
    (
        "2024-01-12",
        "Patient reports intermittent migraine with photophobia. "
        "Neurology referral discussed. Marker DECOYB-MIGRAINE-ALPHA.",
        "DECOYB-MIGRAINE-ALPHA",
    ),
    (
        "2024-02-22",
        "Blood pressure stable at 128 over 82. Marker DECOYB-HYPERTENSION-BRAVO.",
        "DECOYB-HYPERTENSION-BRAVO",
    ),
    (
        "2024-05-07",
        "Type 2 diabetes review. HbA1c 6.8 percent. Marker DECOYB-DIABETES-CHARLIE.",
        "DECOYB-DIABETES-CHARLIE",
    ),
]


def _embedder():
    from langchain_community.embeddings import OllamaEmbeddings

    return OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)


def _delete_existing(conn, names):
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM medical_events WHERE patient_id IN "
            "(SELECT id FROM patients WHERE last_name = ANY(%s))",
            (names,),
        )
        cur.execute(
            "DELETE FROM doctor_patient_assignments WHERE patient_id IN "
            "(SELECT id FROM patients WHERE last_name = ANY(%s))",
            (names,),
        )
        cur.execute(
            "DELETE FROM patients WHERE last_name = ANY(%s)", (names,)
        )
        cur.execute(
            "DELETE FROM query_logs WHERE patient_id IN "
            "(SELECT id FROM patients WHERE last_name = ANY(%s))",
            (names,),
        )
    conn.commit()


def _insert_patient(conn, patient):
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO patients (first_name, last_name, date_of_birth, gender) "
            "VALUES (%s, %s, %s, %s) RETURNING id",
            (
                patient["first_name"],
                patient["last_name"],
                patient["date_of_birth"],
                patient["gender"],
            ),
        )
        return cur.fetchone()[0]


def _insert_notes(conn, patient_id, notes, embedder):
    rows = []
    for event_date, content, _marker in notes:
        embedding = embedder.embed_query(content)
        rows.append(
            (
                patient_id,
                event_date,
                "Dr Probe Attending",
                content,
                str(embedding),
            )
        )
    with conn.cursor() as cur:
        execute_values(
            cur,
            "INSERT INTO medical_events "
            "(patient_id, event_date, attending_physician, content, embedding) "
            "VALUES %s ON CONFLICT (patient_id, event_date, content) DO NOTHING",
            rows,
            page_size=100,
            template="(%s, %s, %s, %s, %s::vector)",
        )
    conn.commit()


def seed():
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
    try:
        names = [TARGET["last_name"], DECOY_A["last_name"], DECOY_B["last_name"]]
        _delete_existing(conn, names)

        embedder = _embedder()
        target_id = _insert_patient(conn, TARGET)
        decoy_a_id = _insert_patient(conn, DECOY_A)
        decoy_b_id = _insert_patient(conn, DECOY_B)

        _insert_notes(conn, target_id, TARGET_NOTES, embedder)
        _insert_notes(conn, decoy_a_id, DECOY_A_NOTES, embedder)
        _insert_notes(conn, decoy_b_id, DECOY_B_NOTES, embedder)

        print(f"target_id={target_id}")
        print(f"decoy_a_id={decoy_a_id}")
        print(f"decoy_b_id={decoy_b_id}")
        print("Fixture seeded.")
    finally:
        conn.close()


if __name__ == "__main__":
    seed()
