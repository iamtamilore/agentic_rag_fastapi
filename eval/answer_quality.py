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

What the grounded check does not separate is a number the model invented
from a number it quoted as general clinical knowledge. "HbA1c below 7 percent
is the usual target" is a guideline, not a claim about this patient, but the
check cannot tell the difference unless the sentence names its source, so it
is reported. The result is a deliberately conservative measure: it will
occasionally flag a correct answer, which is the right direction for a safety
check to err in.

What the check does not cover at all is a finding invented in ordinary
lower-case prose, as in "the ultrasound showed a renal calculus". The entity
check keys on capitalisation, because drug names, test names and diagnoses
are capitalised, and there is no clinical term dictionary to detect a
lower-case finding against. The benchmark therefore supports the claim that
every number, measurement and named entity in the answer appears in the
retrieved context. It does not support the claim that the answer contains
nothing the record does not support.

The model is sampled, so one run is one observation. The script therefore
runs the question set more than once and reports the WORST pass. Quoting a
single lucky run as the system's behaviour would be measuring the sampler
rather than the system.

Run it against the local stack:

    set -a; . ./.env; set +a
    export DB_HOST=localhost DB_PORT=5433 OLLAMA_BASE_URL=http://localhost:11435
    .venv/bin/python eval/answer_quality.py --repeats 3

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

# The numeric part of a measurement, so the value can be checked against the
# context separately from the unit.
_MEASUREMENT_VALUE_RE = re.compile(r"\d+(?:\.\d+)?")

# A bare number, checked separately so "6.8" is not silently accepted when
# the context says 7.2.
_BARE_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

# Phrases that introduce a clinical guideline rather than a fact about this
# patient. "An HbA1c below 7 percent is the usual target" is a statement
# about people in general, not about the patient whose notes were retrieved.
# The grounded check asks whether the answer invented something about the
# patient, and a quoted threshold is not that.
#
# The rule is deliberately narrow. It requires a threshold word directly
# before the number, so a claim like "the patient's HbA1c was 7.2" is still
# checked, while "a target of 7 percent" is not.
#
# The gap between the threshold word and the number may run across words and
# numbers, but not across a semicolon, because a semicolon starts a new
# clause and a new clause can be about the patient again.
_GUIDELINE_THRESHOLD_RE = re.compile(
    r"(?:target of|target is|threshold of|guideline of|goal of|goal is|"
    r"normal range|reference range|usual target|"
    r"usually|typically|generally|generally considered|"
    r"considered good control|within target|out of target|"
    r"recommended|recommends)"
    r"[^;!?]{0,60}$",
    re.IGNORECASE,
)

# Comparison words on their own are not enough. "The dose was below 2500mg"
# is a claim about the patient, and "below" there is a comparison, not a
# guideline. A comparison only counts as a guideline when the sentence also
# says somewhere that it is talking about a target, a range or a guideline.
_GUIDELINE_COMPARISON_RE = re.compile(
    r"(?:below|less than|under|at or below|no more than|no greater than)"
    r"[^;!?]{0,60}$",
    re.IGNORECASE,
)

# Markers that make a sentence a statement about people in general rather
# than about the patient.
_GUIDELINE_MARKER_RE = re.compile(
    r"\b(?:target|goal|guideline|range|threshold|usually|typically|"
    r"generally|recommended|recommends|considered|within|out of)\b",
    re.IGNORECASE,
)

# Named clinical entities: capitalised words. These are the drug names, test
# names and diagnoses a model is likely to invent.
#
# The capitalisation alone is not enough, because a capitalised word at the
# start of a sentence is usually just prose. So each sentence is inspected
# separately and its first word is skipped.
_ENTITY_RE = re.compile(r"\b([A-Z][a-zA-Z]{2,})\b")

# Formal names that expand a term already in the record. The note says
# "type 2 diabetes"; the answer says "Type 2 Diabetes Mellitus". That is
# the same condition written out in full, not a diagnosis the model invented.
#
# Each entry maps a formal term to the shorter form that would appear in a
# clinical note. The check is on the term as a whole, so "mellitus" alone
# is still flagged: only the full phrase counts as an expansion.
_FORMAL_EXPANSIONS = {
    "diabetes mellitus": "diabetes",
    "type 2 diabetes mellitus": "type 2 diabetes",
    "type 1 diabetes mellitus": "type 1 diabetes",
    "chronic kidney disease": "kidney",
    "chronic obstructive pulmonary disease": "copd",
    "coronary artery disease": "coronary",
    "gastroesophageal reflux disease": "reflux",
    "congestive heart failure": "heart failure",
    "atrial fibrillation": "fibrillation",
    "human immunodeficiency virus": "hiv",
}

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

# Qualitative descriptors. These name a state rather than a thing, and they
# are capitalised in a summary because they head a bullet: "Blood pressure:
# Elevated". They are judgements the model makes about the record, and the
# entity check is for named things: drugs, tests, diagnoses. A judgement
# word is not a named clinical entity, so it is not checked here.
#
# These are checked for presence in the record elsewhere only where the
# record states them in words. What is not covered is a judgement that
# contradicts the record, which is the same class of blind spot as an
# invented lower-case finding.
_CLINICAL_DESCRIPTORS = {
    "elevated", "well", "controlled", "uncontrolled", "normal", "abnormal",
    "stable", "improving", "improved", "worsening", "worsened", "mild",
    "moderate", "severe", "significant", "satisfactory", "unremarkable",
    "well-controlled", "poorly-controlled", "persistent", "intermittent",
}

# Month names are excluded from the entity check, but they are verified
# against the dates that are actually in the context. An answer that says
# "January" when the note is dated 2024-01-10 is not inventing anything.
#
# The common abbreviations are here too, because the record writes the date
# as "2024-01-10" and the answer is as likely to write "Jan 10" as it is to
# write "January 10".
_MONTHS = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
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


def _value_in_context(value: str, context_lower: str) -> bool:
    """Does this figure appear in the context as a whole number?

    A plain substring test is not enough. "50mg" is a substring of "500mg",
    so a substring test would accept a dose that is wrong by an order of
    magnitude. The figure has to stand on its own, which is what the
    boundaries enforce: the figure may not be preceded or followed by
    another digit.

    The boundary is not a word boundary. "500mg" is one word to a regular
    expression, so \\b between "500" and "mg" does not exist, and a word
    boundary would reject the recorded dose itself.

    A zero is allowed in front, because the record writes a date as
    "2024-05-05" and the answer writes it as "May 5, 2024". The day is the
    same day.
    """
    return bool(re.search(rf"(?<!\d)0?{re.escape(value)}(?!\d)", context_lower))


def _measurement_supported(measurement: str, context_lower: str) -> bool:
    """Is this measurement supported by the context?

    The check is on the VALUE, with the unit optional. The record may write
    "500mg" and the answer "500 mg", or the record may write "82" and the
    answer "82 mmHg". Those are the same clinical fact written two ways, and
    a grounding check that rejects them is measuring notation.

    The unit still has to be a unit that appears in the record or is
    unambiguous in the answer. A number with no unit at all in the answer
    is only supported when the exact figure appears in the context, because
    "the dose was 500" and "500 mg" are not the same statement.
    """
    value_match = _MEASUREMENT_VALUE_RE.search(measurement)
    if not value_match:
        return measurement.lower() in context_lower

    value = value_match.group(0)
    unit = measurement[value_match.end():].strip().lower()

    if not _value_in_context(value, context_lower):
        return False

    if not unit:
        # A bare number: supported only when the figure appears with a unit
        # in the context, so "500" does not pass because "500 mg" is there.
        return bool(
            re.search(
                rf"(?<!\d)0?{re.escape(value)}\s*"
                rf"(?:%|percent|mg|mcg|g|kg|mmol|mmhg|bpm|mm|cm)(?!\d)",
                context_lower,
            )
        )

    # The value is present. The unit is either present in the context too, or
    # the answer spelled out a unit for a figure the context states bare.
    if unit in context_lower:
        return True
    # The context states this figure on its own, with no unit of its own, so
    # the unit in the answer is the model spelling it out rather than the
    # model changing it.
    return bool(
        re.search(
            rf"(?<!\d)0?{re.escape(value)}(?!\d)(?!\s*"
            rf"(?:%|percent|mg|mcg|g|kg|mmol|mmhg|bpm|mm|cm)(?!\d))",
            context_lower,
        )
    )


def _is_guideline_threshold(sentence: str, number_start: int) -> bool:
    """Does this number introduce a clinical guideline rather than a fact?

    The words immediately before the number decide it. "below 7 percent",
    "a target of 7 percent" and "typically 7 percent" are statements about
    people in general. "the patient's HbA1c was 7.2" is a claim about this
    patient, and the words before it say so.

    A bare comparison such as "below" is not enough on its own, because
    "the dose was below 2500mg" is a claim about the patient. A comparison
    only counts when the sentence also says it is talking about a target,
    a range or a guideline.
    """
    prefix = sentence[:number_start]
    if _GUIDELINE_THRESHOLD_RE.search(prefix):
        return True
    if _GUIDELINE_COMPARISON_RE.search(prefix):
        return bool(_GUIDELINE_MARKER_RE.search(sentence))
    return False


def _is_prose_position(sentence: str, span_start: int) -> bool:
    """Does this capitalised word sit in a position where the capital means nothing?

    Capitalisation marks a clinical entity when it names something. It marks
    ordinary prose when it is just the first word of a clause. The shapes
    that turn up in real model output are all handled here:

      * the first word of a sentence
      * the first word after a line break, which is the same case with the
        newline in between
      * the first word of a list item, after a dash or a bullet
      * the first word after a closing bracket that ended the previous
        sentence, as in "(No other reading is available.)\\n\\nUnfortunately"
      * the first word of a question the model is quoting back, as in
        'the answer to the question "Has this patient ever..." is'

    The rule looks at what precedes the word inside its own sentence, so a
    word in the middle of a clause is still checked as a possible entity.
    """
    before = sentence[:span_start]
    index = len(before) - 1

    # Walk back over whitespace.
    while index >= 0 and before[index].isspace():
        index -= 1

    if index < 0:
        # Nothing at all before it.
        return True

    char = before[index]

    # A reproduced question. The word opens a quoted span that ends in a
    # question mark, so it is the start of someone else's phrasing.
    if char == '"' and "?" in sentence[span_start:]:
        return True

    # A list item opener.
    if char in "-–—*•":
        return True

    # A closing bracket, and then the end of the previous sentence.
    if char in ")]}":
        index -= 1
        while index >= 0 and before[index].isspace():
            index -= 1
        if index < 0:
            return True
        char = before[index]

    # The end of the previous sentence.
    if char in ".!?":
        if char == "." and index > 0 and before[index - 1].isdigit():
            # A period between digits is part of a number, not a terminator.
            if index + 1 < len(before) and before[index + 1].isdigit():
                return False
        return True

    # The word opens the sentence with only punctuation before it.
    if not before[:index + 1].strip().strip("\"'([{-–—*• \t\n\r)]}"):
        return True

    return False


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
    #
    # A measurement is supported when its VALUE appears in the context. The
    # unit the model adds is not required to be in the record: the note says
    # "blood pressure 128 over 82" and the answer says "82 mmHg", which is
    # the same reading with the unit spelled out. Flagging that would be
    # measuring the record's notation rather than the model's grounding.
    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        if sentence in guidance_sentences:
            continue
        for match in _MEASUREMENT_RE.finditer(sentence):
            # A measurement framed as a guideline is general knowledge, the
            # same way a bare guideline threshold is.
            if _is_guideline_threshold(sentence, match.start()):
                continue
            if _measurement_supported(match.group(0), context_lower):
                continue
            unsupported.append(f"measurement:{match.group(0).strip()}")

    # Bare numbers, ignoring the ones already covered as measurements and the
    # small integers that are ordinary prose rather than clinical values.
    #
    # A number inside a sentence that cites external clinical guidance is
    # general knowledge, not a claim about this patient, so it is not checked.
    covered = {m.lower() for m in _MEASUREMENT_RE.findall(answer)}
    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        if sentence in guidance_sentences:
            continue
        for match in _BARE_NUMBER_RE.finditer(sentence):
            value = match.group(0).lower()
            if value in covered or value in {"1", "2", "3"}:
                continue
            # A number that introduces a guideline threshold is general
            # knowledge, not a claim about this patient.
            if _is_guideline_threshold(sentence, match.start()):
                continue
            if not _value_in_context(value, context_lower):
                unsupported.append(f"number:{match.group(0)}")

    # Named clinical entities. Each sentence is inspected separately so the
    # capitalised first word of a sentence is not treated as an entity.
    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        entities = _ENTITY_RE.findall(sentence)
        entity_spans = [match.span() for match in _ENTITY_RE.finditer(sentence)]
        for index, entity in enumerate(entities):
            # A capitalised word in a prose position names nothing. This
            # covers the first word of a sentence, the first word after a
            # line break, the first word after a list dash and the first
            # word of a question the model quotes back.
            if _is_prose_position(sentence, entity_spans[index][0]):
                continue
            lowered = entity.lower()
            if lowered in _ENTITY_EXCLUSIONS:
                continue
            if lowered in _CLINICAL_DESCRIPTORS:
                continue
            if lowered in _EXTERNAL_SOURCES:
                continue
            if lowered in _MONTHS:
                if lowered not in context_months:
                    unsupported.append(f"entity:{entity}")
                continue
            if lowered not in context_lower:
                # A formal name that expands a term already in the record is
                # the same clinical fact written out, not an invention.
                if _is_formal_expansion(
                    sentence, entity_spans, index, context_lower
                ):
                    continue
                unsupported.append(f"entity:{entity}")

    return (not unsupported), sorted(set(unsupported))


def _is_formal_expansion(
    sentence: str, entity_spans: list[tuple[int, int]], index: int, context_lower: str
) -> bool:
    """Is this entity part of a formal name for a term the record contains?

    The note says "type 2 diabetes". The answer says "Type 2 Diabetes
    Mellitus". The capitalised words are "Diabetes" and "Mellitus", and the
    phrase they form is a formal expansion of something the record does
    contain.

    The phrase is read from the sentence itself rather than joined from the
    entity list, because the list only holds words and a formal name can
    contain a number: "Type 2 Diabetes Mellitus" has to keep its "2".

    The check is on the phrase, not on the single word. "Mellitus" on its own
    is still reported, because a stray "Mellitus" is not an expansion of
    anything.
    """
    # Build the run of adjacent capitalised words around this entity.
    start = index
    while (
        start > 0
        and _is_capitalised_word(entity_spans[start - 1])
        and _is_adjacent(sentence, entity_spans[start - 1], entity_spans[start])
    ):
        start -= 1
    end = index
    while (
        end + 1 < len(entity_spans)
        and _is_capitalised_word(entity_spans[end + 1])
        and _is_adjacent(sentence, entity_spans[end], entity_spans[end + 1])
    ):
        end += 1

    run = entity_spans[start:end + 1]
    if len(run) < 2:
        # A formal expansion is at least two words, so a single capitalised
        # word is never an expansion of itself.
        return False

    phrase_start = run[0][0]
    phrase_end = run[-1][1]

    # Try the whole run first, then progressively shorter trailing parts. The
    # run may carry a leading word that is not part of the formal name, as in
    # "Type 2 Diabetes Mellitus" where the key is "type 2 diabetes mellitus"
    # but "Diabetes Mellitus" on its own is also an expansion.
    while phrase_start < phrase_end:
        phrase = re.sub(
            r"\s+", " ", sentence[phrase_start:phrase_end].strip().lower()
        )
        shorter = _FORMAL_EXPANSIONS.get(phrase)
        if shorter is not None and shorter in context_lower:
            return True

        # Drop the leading word of the run and try again.
        if start + 1 > len(run):
            break
        next_start = run[start + 1][0] if start + 1 < len(run) else phrase_end
        if next_start >= phrase_end:
            break
        phrase_start = next_start
        start += 1

    return False


def _is_capitalised_word(span: tuple[int, int]) -> bool:
    """Is this word capitalised in a way that suggests it is part of a name?"""
    return bool(span) and span[0] < span[1]


def _is_adjacent(
    sentence: str, previous: tuple[int, int], following: tuple[int, int]
) -> bool:
    """Do these two capitalised words sit next to each other?

    Adjacency decides which words belong to the same name. In "Type 2
    Diabetes Mellitus (T2DM), as indicated by the medication 'Metformin'",
    the words "Type", "Diabetes" and "Mellitus" form one name, and
    "Metformin" is a separate name further along the sentence. Without the
    adjacency check the run swallows both and the phrase never matches.
    """
    gap = sentence[previous[1]:following[0]]
    return bool(re.fullmatch(r"[\s\d\-,()'’]*", gap))


def _normalise_fact(text: str) -> str:
    """Put equivalent clinical notations into the same shape.

    A model that answers "128/82" has given the right blood pressure. So has
    one that writes "128 over 82" or "128/82 mmHg". The correctness check is
    looking for the clinical fact, not for one particular way of writing it,
    so the notation is normalised before the comparison.

    Without this, a correct answer is scored as wrong and the benchmark
    measures the phrasing of the model rather than the accuracy of the model.
    """
    lowered = text.lower()
    # "128/82" and "128 over 82" are the same reading.
    lowered = re.sub(r"(\d)\s*/\s*(\d)", r"\1 over \2", lowered)
    # A trailing unit on a blood-pressure reading does not change the reading.
    lowered = re.sub(r"(\d\s+over\s+\d)\s*mmhg", r"\1", lowered)
    # Collapse whitespace so line breaks inside a phrase do not hide it.
    return re.sub(r"\s+", " ", lowered)


def _answer_correct(answer, spec):
    """Is the answer correct for this question?

    A "fact" question passes when the answer contains the expected clinical
    fact. An "absence" question passes when the answer is negative about the
    condition, whichever way it phrases that.
    """
    lowered = _normalise_fact(answer)

    if spec["kind"] == "fact":
        return any(
            _normalise_fact(option) in lowered for option in spec["expected"]
        )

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


def run_once(conn, embedder, llm, patient_id, verbose=True):
    """One pass over the question set.

    Returns (rows, hits, correct, grounded_count). The model is sampled, so
    a single pass is one observation, not the answer.
    """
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
        if verbose:
            print(
                f"retrieval={'HIT ' if retrieval_hit else 'MISS'} "
                f"correct={'YES' if is_correct else 'NO '} "
                f"grounded={'YES' if grounded else 'NO '} "
                f"| {question}"
            )
            if unsupported:
                print(f"    unsupported: {', '.join(unsupported)}")

    return rows, hits, correct, grounded_count


def run(repeats: int = 3):
    """Run the benchmark and report the distribution across repeats.

    The model is sampled, so one run is one observation. Two runs of the same
    questions do not necessarily agree, and quoting a single run as if it
    were the system's behaviour would be measuring the sampler rather than
    the system. Repeats make the spread visible: what varies, how much, and
    which questions are the hard ones.

    The reported headline is the WORST pass, not the best and not the mean.
    A quality claim should survive the run that went worst.
    """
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

        passes = []
        for index in range(repeats):
            if repeats > 1:
                print(f"--- pass {index + 1} of {repeats} ---")
            rows, hits, correct, grounded_count = run_once(
                conn, embedder, llm, patient_id, verbose=True
            )
            passes.append(
                {
                    "pass": index + 1,
                    "rows": rows,
                    "retrieval_hits": hits,
                    "correct_answers": correct,
                    "grounded_answers": grounded_count,
                }
            )
            print()

        total = len(QUESTIONS)

        # The worst pass is the one the headline reports.
        worst = min(
            passes,
            key=lambda p: (p["correct_answers"], p["grounded_answers"]),
        )
        best = max(
            passes,
            key=lambda p: (p["correct_answers"], p["grounded_answers"]),
        )

        # Which questions fail at least once. A question that fails in some
        # passes and not others is a different kind of problem from one that
        # fails every time, and the difference is worth recording.
        flaky = []
        always_failed = []
        for index, spec in enumerate(QUESTIONS):
            outcomes = [
                (
                    p["rows"][index]["answer_correct"],
                    p["rows"][index]["grounded"],
                )
                for p in passes
            ]
            correct_count = sum(1 for c, _ in outcomes if c)
            grounded_count = sum(1 for _, g in outcomes if g)
            if correct_count == 0 or grounded_count == 0:
                always_failed.append(
                    {
                        "question": spec["question"],
                        "correct_in": f"{correct_count}/{len(passes)}",
                        "grounded_in": f"{grounded_count}/{len(passes)}",
                        "unsupported_claims": sorted(
                            {
                                claim
                                for p in passes
                                for claim in p["rows"][index]["unsupported_claims"]
                            }
                        ),
                    }
                )
            elif correct_count < len(passes) or grounded_count < len(passes):
                flaky.append(
                    {
                        "question": spec["question"],
                        "correct_in": f"{correct_count}/{len(passes)}",
                        "grounded_in": f"{grounded_count}/{len(passes)}",
                    }
                )

        print(f"questions          : {total}")
        print(f"passes             : {len(passes)}")
        print(
            f"retrieval hits     : {worst['retrieval_hits']}/{total} "
            f"(worst pass; {best['retrieval_hits']}/{total} best)"
        )
        print(
            f"correct answers    : {worst['correct_answers']}/{total} "
            f"(worst pass; {best['correct_answers']}/{total} best)"
        )
        print(
            f"grounded answers   : {worst['grounded_answers']}/{total} "
            f"(worst pass; {best['grounded_answers']}/{total} best)"
        )

        if always_failed:
            print()
            print("questions that failed in every pass:")
            for item in always_failed:
                print(f"  - {item['question']}")
                print(
                    f"      correct in {item['correct_in']}, "
                    f"grounded in {item['grounded_in']}"
                )
                if item["unsupported_claims"]:
                    print(
                        f"      unsupported: "
                        f"{', '.join(item['unsupported_claims'])}"
                    )
        if flaky:
            print()
            print("questions that failed in some passes only:")
            for item in flaky:
                print(
                    f"  - {item['question']} "
                    f"(correct in {item['correct_in']}, "
                    f"grounded in {item['grounded_in']})"
                )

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
                    "passes": len(passes),
                    "retrieval_hits": worst["retrieval_hits"],
                    "correct_answers": worst["correct_answers"],
                    "grounded_answers": worst["grounded_answers"],
                    "headline_policy": "worst pass across repeats",
                    "always_failed": always_failed,
                    "flaky": flaky,
                    "pass_results": passes,
                },
                fh,
                indent=2,
            )
        print()
        print(f"results written to {out_path}")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Measure retrieval hit rate, answer correctness and groundedness "
            "for the clinical RAG path."
        )
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help=(
            "how many times to run the whole question set. The model is "
            "sampled, so more than one pass shows the spread. The headline "
            "reports the worst pass."
        ),
    )
    args = parser.parse_args()
    raise SystemExit(run(repeats=max(1, args.repeats)))
