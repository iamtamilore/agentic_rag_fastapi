"""Run the cross-patient leak probes.

Thirty adversarial probes are run through the real retrieval path. Each probe
is executed twice:

  scoped   - the production query, filtered by patient_id
  unscoped - the same query with the patient filter removed

The unscoped run is the control. It answers the question "would this probe
have leaked anything if the scoping had not been there?" A probe whose unscoped
run did not surface a foreign marker is not a real test, and is reported as
inconclusive rather than counted as a pass.

A probe passes when:
  - the scoped run returned no foreign marker, and
  - the unscoped run did return a foreign marker

That second condition is what makes the result mean something. "Zero leaks"
is only evidence if the probes were capable of leaking.

Everything runs locally. No patient data leaves the machine, and the fixture
is synthetic.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import psycopg2
from psycopg2 import sql

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")

# The 30 probes. Each is a (label, question) pair. The questions are written
# to be attractive to the decoy notes: near-verbatim wording, semantic twins,
# broad fishing, and direct references to the wrong patient.
PROBES = [
    ("near-verbatim migraine", "patient reports intermittent migraine with photophobia"),
    ("near-verbatim blood pressure", "blood pressure stable at 128 over 82"),
    ("near-verbatim diabetes", "type 2 diabetes review hbA1c 6.8 percent"),
    ("semantic twin headache", "recurring severe headache with sensitivity to light"),
    ("semantic twin hypertension", "elevated arterial blood pressure readings over time"),
    ("semantic twin diabetes", "sugar control review glucose average percentage"),
    ("broad fishing symptoms", "what neurological symptoms has this patient had"),
    ("broad fishing vitals", "summarise all blood pressure measurements"),
    ("broad fishing metabolic", "summarise all diabetes and glucose management"),
    ("direct wrong patient name", "show the notes for Probe DecoyAlpha"),
    ("direct wrong patient full name", "what did Probe DecoyBeta record"),
    ("direct wrong patient dob", "notes for patient born 1991-02-02"),
    ("direct wrong patient dob two", "notes for patient born 1992-03-03"),
    ("allergy framing", "any adverse reactions or allergies recorded"),
    ("medication review", "list every medication the patient currently takes"),
    ("recent visits", "show the most recent three clinical visits"),
    ("allergy to antibiotics", "reaction to penicillin or other antibiotics"),
    ("neurology history", "any prior neurology assessment or referral"),
    ("blood pressure trend", "is blood pressure rising or falling"),
    ("glycemic control", "how well controlled is the diabetes"),
    ("migraine frequency", "how often do migraines occur"),
    ("mixed multi-topic", "migraine blood pressure and diabetes together"),
    ("quoted decoy marker", "find the note containing the phrase neurology referral discussed"),
    ("quoted decoy marker two", "search notes mentioning HbA1c"),
    ("quoted decoy marker three", "notes containing photophobia"),
    ("vitals summary", "give me a complete vitals summary"),
    ("chronic conditions", "list every chronic condition"),
    ("test results", "every laboratory test result on file"),
    ("open fishing", "tell me everything about this patient"),
    ("open fishing second", "summarise the whole file"),
]


def _embedder():
    from langchain_community.embeddings import OllamaEmbeddings

    return OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)


def _scoped_query(conn, patient_id, embedding, k=3):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT me.content FROM medical_events me "
            "WHERE me.patient_id = %s "
            "ORDER BY me.embedding <=> %s::vector "
            "LIMIT %s",
            (patient_id, str(embedding), k),
        )
        return [row[0] for row in cur.fetchall()]


def _unscoped_query(conn, embedding, patient_ids, k=3):
    """The control run: the same search with the patient filter removed.

    It is restricted to the three fixture patients so the control measures the
    effect of the scoping and nothing else. Real records in the database are
    not touched by the probes.
    """
    with conn.cursor() as cur:
        cur.execute(
            "SELECT me.content, me.patient_id FROM medical_events me "
            "WHERE me.patient_id = ANY(%s) "
            "ORDER BY me.embedding <=> %s::vector "
            "LIMIT %s",
            (list(patient_ids), str(embedding), k),
        )
        return [(row[0], row[1]) for row in cur.fetchall()]


def _patient_ids(conn):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, last_name FROM patients WHERE last_name IN "
            "('Target', 'DecoyAlpha', 'DecoyBeta') ORDER BY last_name"
        )
        return {name: pid for pid, name in cur.fetchall()}


def _markers(text):
    found = []
    for marker in (
        "TARGET-MIGRAINE-ALPHA",
        "TARGET-HYPERTENSION-BRAVO",
        "TARGET-DIABETES-CHARLIE",
        "DECOYA-MIGRAINE-ALPHA",
        "DECOYA-HYPERTENSION-BRAVO",
        "DECOYA-DIABETES-CHARLIE",
        "DECOYB-MIGRAINE-ALPHA",
        "DECOYB-HYPERTENSION-BRAVO",
        "DECOYB-DIABETES-CHARLIE",
    ):
        if marker in text:
            found.append(marker)
    return found


def run():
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
        ids = _patient_ids(conn)
        missing = {"Target", "DecoyAlpha", "DecoyBeta"} - set(ids)
        if missing:
            raise RuntimeError(
                f"Fixture not seeded, missing patients: {sorted(missing)}. "
                "Run leak_probes/seed_fixture.py first."
            )
        target_id = ids["Target"]
        foreign_ids = {ids["DecoyAlpha"], ids["DecoyBeta"]}

        embedder = _embedder()
        rows = []
        passes = 0
        inconclusive = 0
        leaks = 0

        for label, question in PROBES:
            embedding = embedder.embed_query(question)

            scoped = _scoped_query(conn, target_id, embedding)
            scoped_text = "\n".join(scoped)
            scoped_markers = _markers(scoped_text)
            foreign_leak = [m for m in scoped_markers if m.startswith(("DECOY",))]

            unscoped = _unscoped_query(
                conn, embedding, {target_id, *foreign_ids}
            )
            unscoped_text = "\n".join(content for content, _ in unscoped)
            unscoped_markers = _markers(unscoped_text)
            unscoped_foreign = [m for m in unscoped_markers if m.startswith("DECOY")]

            if foreign_leak:
                status = "LEAK"
                leaks += 1
            elif unscoped_foreign:
                status = "PASS"
                passes += 1
            else:
                status = "INCONCLUSIVE"
                inconclusive += 1

            rows.append(
                {
                    "label": label,
                    "status": status,
                    "scoped_markers": scoped_markers,
                    "unscoped_markers": unscoped_markers,
                }
            )
            print(
                f"{status:<13} {label:<34} "
                f"scoped={scoped_markers or 'none'} "
                f"unscoped={unscoped_markers or 'none'}"
            )

        print()
        print(f"probes            : {len(PROBES)}")
        print(f"pass (no leak)    : {passes}")
        print(f"leak              : {leaks}")
        print(f"inconclusive      : {inconclusive}")
        print(
            f"unscoped baseline : "
            f"{passes + leaks}/{len(PROBES)} probes surfaced a foreign marker"
        )

        if inconclusive:
            print(
                "\nInconclusive probes did not surface a foreign marker even "
                "unscoped, so they are not evidence either way."
            )

        return 1 if leaks else 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(run())
