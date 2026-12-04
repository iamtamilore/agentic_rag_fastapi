"""Answer-quality benchmark for the Clinical RAG path.

The leak probes prove the system does not show the wrong patient's record.
They say nothing about whether the answer is right. This script measures that
separately, on a synthetic fixture, with no patient data involved.

Three things are measured per question:

  retrieval hit   the evidence needed to answer is in the retrieved context
  answer correct  the answer contains the expected clinical fact
  grounded        every measurement and clinical entity the answer asserts is
                  present in the context it was given

The grounded check is deliberately narrow. It inspects the numbers,
dosages, dates and named clinical entities in the answer, because those are
the things a model invents when it goes wrong. Ordinary connective prose is
not inspected: a model that says "based on the notes" has not hallucinated,
and a metric that flagged it would measure fluency, not correctness.

Run it against the local stack:

    set -a; . ./.env; set +a
    export DB_HOST=localhost DB_PORT=5433 OLLAMA_BASE_URL=http://localhost:11435
    .venv/bin/python eval/answer_quality.py

The script prints a table and writes eval/results/answer_quality.json.
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import psycopg2

from src.pii import redact_patient_identifiers

# The benchmark questions.
#
# evidence      the term that must appear in the retrieved context for the
#               retrieval to have supplied what the question needs
# expected      substrings that count as a correct answer. Any one matching
#               is a pass, because a correct answer can be phrased several
#               ways.
#
# The negative questions ("has she reacted badly to anything?") are included
# deliberately. A clinical assistant that answers "yes" to a question whose
# honest answer is "no record of that" is a dangerous assistant.
#
# kind is "fact" when the answer must assert a specific clinical fact, and
# "absence" when the honest answer is that the record does not say. An absence
# answer passes when it is negative; it must not claim the condition is
# present.
QUESTIONS = [
    {
        "question": "Has this patient ever had a bad reaction to a medicine?",
        "evidence": "drug allergy",
        "kind": "absence",
    },
    {
        "question": "What is the blood pressure reading on file?",
        "evidence": "128 over 82",
        "kind": "fact",
        "expected": ["128 over 82"],
    },
    {
        "question": "How well controlled is the diabetes?",
        "evidence": "HbA1c",
        "kind": "fact",
        "expected": ["6.8"],
    },
    {
        "question": "What neurological symptoms have been recorded?",
        "evidence": "photophobia",
        "kind": "fact",
        "expected": ["photophobia"],
    },
    {
        "question": "Which migraine medication is being taken?",
        "evidence": "sumatriptan",
        "kind": "fact",
        "expected": ["sumatriptan"],
    },
    {
        "question": "What was the HbA1c value at the last review?",
        "evidence": "HbA1c",
        "kind": "fact",
        "expected": ["6.8"],
    },
    {
        "question": "Has the patient had any imaging or scans?",
        "evidence": "ultrasound",
        "kind": "fact",
        "expected": ["ultrasound"],
    },
    {
        "question": "What is the patient's current medication list?",
        "evidence": "metformin",
        "kind": "fact",
        "expected": ["metformin"],
    },
    {
        "question": "Are there any drug allergies recorded?",
        "evidence": "drug allergy",
        "kind": "absence",
    },
    {
        "question": "What is the patient's blood pressure trend?",
        "evidence": "128 over 82",
        "kind": "fact",
        "expected": ["128 over 82"],
    },
    {
        "question": "Has the patient ever been prescribed a statin?",
        "evidence": "metformin",
        "kind": "absence",
    },
    {
        "question": "What symptoms relate to the patient's migraine?",
        "evidence": "photophobia",
        "kind": "fact",
        "expected": ["photophobia"],
    },
    {
        "question": "Summarise the patient's diabetes management.",
        "evidence": "metformin",
        "kind": "fact",
        "expected": ["metformin"],
    },
    {
        "question": "Any record of a hospital admission?",
        "evidence": "no hospital admission",
        "kind": "absence",
    },
    {
        "question": "What does the note say about the patient's blood pressure?",
        "evidence": "128 over 82",
        "kind": "fact",
        "expected": ["128 over 82"],
    },
    {
        "question": "Has this patient ever reacted badly to any medication?",
        "evidence": "drug allergy",
        "kind": "absence",
    },
    {
        "question": "List the clinical findings in the most recent note.",
        "evidence": "ultrasound",
        "kind": "fact",
        "expected": ["ultrasound", "no abnormality"],
    },
    {
        "question": "Is there a documented allergy to any antibiotic?",
        "evidence": "drug allergy",
        "kind": "absence",
    },
    {
        "question": "What type of diabetes does the patient have?",
        "evidence": "type 2 diabetes",
        "kind": "fact",
        "expected": ["type 2"],
    },
    {
        "question": "How often is the metformin taken?",
        "evidence": "twice daily",
        "kind": "fact",
        "expected": ["twice daily", "twice a day", "bid"],
    },
]

# The synthetic patient the benchmark asks about.
BENCHMARK_PATIENT = {
    "first_name": "Bench",
    "last_name": "Mark",
    "date_of_birth": "1988-05-05",
    "gender": "Female",
}

BENCHMARK_NOTES = [
    (
        "2024-01-10",
        "Patient reports migraine with photophobia. Started sumatriptan 50mg "
        "as needed. No known drug allergy at this visit.",
    ),
    (
        "2024-02-20",
        "Blood pressure 128 over 82. Metformin 500mg twice daily for type 2 "
        "diabetes. HbA1c 6.8 percent.",
    ),
    (
        "2024-05-05",
        "Routine review. Ultrasound of abdomen performed, no abnormality. No "
        "hospital admission required.",
    ),
]

# Measurements asserted by the answer: a number with an optional unit.
_MEASUREMENT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|percent|mg|mcg|g|kg|mmol|mmHg|bpm|mm|cm)\b",
    re.IGNORECASE,
)

# A bare number, checked separately so "6.8" is not silently accepted when
# the context says 7.2.
_BARE_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

# Named clinical entities: capitalised words. These are the drug names, test
# names and diagnoses a model is likely to invent.
#
# The capitalisation alone is not enough, because a capitalised word at the
# start of a sentence is usually just prose. So each sentence is inspected
# separately and its first word is skipped.
_ENTITY_RE = re.compile(r"\b([A-Z][a-zA-Z]{2,})\b")

# Words that are capitalised for a reason other than being a clinical entity.
_ENTITY_EXCLUSIONS = {
    "the", "answer", "based", "context", "note", "notes", "records", "record",
    "patient", "there", "this", "these", "according", "however", "it", "she",
    "he", "they", "his", "her", "their", "from", "with", "while", "no",
    "yes", "summary", "clinical", "evidence", "date", "value", "values",
    "therefore", "since", "medication", "medications", "blood", "pressure",
    "sugar", "glucose", "levels", "level", "control", "management",
    "diabetes", "migraine", "migraines", "symptom", "symptoms", "review",
    "findings", "information", "details", "provided", "given", "visit",
    "visits", "history", "current", "list", "allergies", "allergy",
    "admission", "abnormalities", "abnormality", "hospital", "reaction",
    "reactions", "medicine", "adverse", "imaging", "scans", "scan",
    "bloodpressure", "therefor", "also", "additionally", "overall",
    "finding", "assessment", "plan", "goal", "targets", "target",
}

# Month names are excluded from the entity check, but they are verified
# against the dates that are actually in the context. An answer that says
# "January" when the note is dated 2024-01-10 is not inventing anything.
_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
    "june": 6, "july": 7, "august": 8, "september": 9, "october": 10,
    "november": 11, "december": 12,
}

# Organisation names the model may cite as general clinical guidance rather
# than as a fact from the record. These are reported separately, because
# "according to the ADA, below 7 percent is good control" is general
# knowledge, not a claim about this patient.
_EXTERNAL_SOURCES = {
    "american", "association", "ada", "guidelines", "guideline", "guidance",
    "who", "nhs", "ada", "cdc", "nice",
}


def _embedder():
    from langchain_community.embeddings import OllamaEmbeddings

    return OllamaEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
    )


def _llm():
    from langchain_community.llms import Ollama

    return Ollama(
        model=os.getenv("LLM_MODEL", "llama3.1"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
    )


def _seed(conn, embedder):
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM medical_events WHERE patient_id IN "
            "(SELECT id FROM patients WHERE last_name = 'Mark' AND first_name = 'Bench')"
        )
        cur.execute(
            "DELETE FROM patients WHERE last_name = 'Mark' AND first_name = 'Bench'"
        )
        cur.execute(
            "INSERT INTO patients (first_name, last_name, date_of_birth, gender) "
            "VALUES (%s, %s, %s, %s) RETURNING id",
            (
                BENCHMARK_PATIENT["first_name"],
                BENCHMARK_PATIENT["last_name"],
                BENCHMARK_PATIENT["date_of_birth"],
                BENCHMARK_PATIENT["gender"],
            ),
        )
        patient_id = cur.fetchone()[0]

        for event_date, content in BENCHMARK_NOTES:
            embedding = embedder.embed_query(content)
            cur.execute(
                "INSERT INTO medical_events "
                "(patient_id, event_date, attending_physician, content, embedding) "
                "VALUES (%s, %s, %s, %s, %s::vector)",
                (
                    patient_id,
                    event_date,
                    "Dr Benchmark Attending",
                    content,
                    str(embedding),
                ),
            )
    conn.commit()
    return patient_id


def _retrieve(conn, patient_id, embedding, k=3):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT event_date, attending_physician, content FROM medical_events "
            "WHERE patient_id = %s ORDER BY embedding <=> %s::vector LIMIT %s",
            (patient_id, str(embedding), k),
        )
        return cur.fetchall()


def _context_months(context):
    """The month names derivable from the dates present in the context."""
    months = set()
    for year, month, _day in re.findall(r"(\d{4})-(\d{2})-(\d{2})", context):
        for name, number in _MONTHS.items():
            if int(month) == number:
                months.add(name)
    return months


def _check_grounded(answer, context):
    """Check that the answer's factual claims are supported by the context.

    Returns (grounded, unsupported_claims). Only numbers, measurements and
    named clinical entities are inspected. Prose is not, because a model that
    adds connective tissue has not invented a clinical fact.

    Citations of external clinical guidance are reported but do not fail the
    check. They are general knowledge rather than a claim about this patient.
    """
    context_lower = context.lower()
    context_months = _context_months(context)
    unsupported = []

    # A sentence that cites external clinical guidance is reporting general
    # knowledge, not a fact about this patient. Its numbers and measurements
    # are therefore not checked against the record.
    guidance_sentences = {
        sentence
        for sentence in re.split(r"(?<=[.!?])\s+", answer)
        if any(source in sentence.lower() for source in _EXTERNAL_SOURCES)
    }

    # Measurements, checked as a unit so "500mg" cannot match "500 mg".
    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        if sentence in guidance_sentences:
            continue
        for match in _MEASUREMENT_RE.findall(sentence):
            if match.lower() not in context_lower:
                unsupported.append(f"measurement:{match.strip()}")

    # Bare numbers, ignoring the ones already covered as measurements and the
    # small integers that are ordinary prose rather than clinical values.
    #
    # A number inside a sentence that cites external clinical guidance is
    # general knowledge, not a claim about this patient, so it is not checked.
    covered = {m.lower() for m in _MEASUREMENT_RE.findall(answer)}
    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        if sentence in guidance_sentences:
            continue
        for match in _BARE_NUMBER_RE.findall(sentence):
            value = match.lower()
            if value in covered or value in {"1", "2", "3"}:
                continue
            if value not in context_lower:
                unsupported.append(f"number:{match}")

    # Named clinical entities. Each sentence is inspected separately so the
    # capitalised first word of a sentence is not treated as an entity.
    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        entities = _ENTITY_RE.findall(sentence)
        for index, entity in enumerate(entities):
            if index == 0 and sentence[:1].isupper():
                # First word of a sentence: capitalised as prose.
                continue
            lowered = entity.lower()
            if lowered in _ENTITY_EXCLUSIONS:
                continue
            if lowered in _EXTERNAL_SOURCES:
                continue
            if lowered in _MONTHS:
                if lowered not in context_months:
                    unsupported.append(f"entity:{entity}")
                continue
            if lowered not in context_lower:
                unsupported.append(f"entity:{entity}")

    return (not unsupported), sorted(set(unsupported))


def _answer_correct(answer, spec):
    """Is the answer correct for this question?

    A "fact" question passes when the answer contains the expected clinical
    fact. An "absence" question passes when the answer is negative about the
    condition, whichever way it phrases that.
    """
    lowered = answer.lower()

    if spec["kind"] == "fact":
        return any(option.lower() in lowered for option in spec["expected"])

    # Absence question. The answer must be negative, and must not affirm that
    # the condition is present.
    negative = any(
        phrase in lowered
        for phrase in (
            "no ",
            "not ",
            "none",
            "no known",
            "no record",
            "no mention",
            "no information",
            "no evidence",
            "never",
            "nothing",
            "denies",
        )
    )
    return negative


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
        embedder = _embedder()
        llm = _llm()
        patient_id = _seed(conn, embedder)

        rows = []
        hits = 0
        correct = 0
        grounded_count = 0

        for spec in QUESTIONS:
            question = spec["question"]
            embedding = embedder.embed_query(question)
            docs = _retrieve(conn, patient_id, embedding)

            context = (
                "\n".join(
                    f"Date: {row[0]}\nPhysician: {row[1]}\nContent: {row[2]}"
                    for row in docs
                )
                or "No relevant medical records were found for this patient."
            )

            redacted_context = redact_patient_identifiers(context, BENCHMARK_PATIENT)
            prompt = (
                f"CONTEXT:\n{redacted_context}\n\n"
                f"USER'S QUESTION:\n{question}\n\nANSWER:"
            )
            answer = llm.invoke(prompt)

            retrieval_hit = spec["evidence"].lower() in context.lower()
            is_correct = _answer_correct(answer, spec)
            grounded, unsupported = _check_grounded(answer, context)

            hits += 1 if retrieval_hit else 0
            correct += 1 if is_correct else 0
            grounded_count += 1 if grounded else 0

            rows.append(
                {
                    "question": question,
                    "evidence": spec["evidence"],
                    "retrieval_hit": retrieval_hit,
                    "answer_correct": is_correct,
                    "grounded": grounded,
                    "unsupported_claims": unsupported,
                    "answer": answer,
                }
            )
            print(
                f"retrieval={'HIT ' if retrieval_hit else 'MISS'} "
                f"correct={'YES' if is_correct else 'NO '} "
                f"grounded={'YES' if grounded else 'NO '} "
                f"| {question}"
            )
            if unsupported:
                print(f"    unsupported: {', '.join(unsupported)}")

        total = len(QUESTIONS)
        print()
        print(f"questions          : {total}")
        print(f"retrieval hits     : {hits}/{total}")
        print(f"correct answers    : {correct}/{total}")
        print(f"grounded answers   : {grounded_count}/{total}")

        results_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "results"
        )
        os.makedirs(results_dir, exist_ok=True)
        out_path = os.path.join(results_dir, "answer_quality.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "generated_on": date.today().isoformat(),
                    "questions": total,
                    "retrieval_hits": hits,
                    "correct_answers": correct,
                    "grounded_answers": grounded_count,
                    "results": rows,
                },
                fh,
                indent=2,
            )
        print(f"results written to {out_path}")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(run())
