> **[Read the full write-up](https://iamtamilore.github.io/p/clinical-rag/)** with diagrams, plots and results.
> Part of [Taiwo Alabi's work](https://iamtamilore.github.io).

# Smart Medical Records Engine

**Helps a doctor find the one thing in your file that matters, before your appointment ends.**

---

## Why this matters

Imagine your doctor has ten minutes with you.

Somewhere in your medical file - which might be three years of notes from different visits,
different doctors, different hospitals - there is a line saying you had a bad reaction to a
particular medicine.

Your doctor is about to prescribe you something. Do they remember that line? Did they even
see it? Nobody can read three years of notes in ten minutes.

So this is a search box a doctor can talk to normally. They ask *"has this patient ever
reacted badly to any medication?"* and it finds the answer in **that patient's own notes**,
and shows them the actual note it found it in.

Three things make it trustworthy, and all three matter more than the clever part:

- **It only reads YOUR file.** Not a similar patient's. Not someone with the same illness.
  Yours.
- **Your records never leave the hospital.** The AI runs on the hospital's own computer, not
  on some company's servers far away.
- **Every look is written down.** If anyone ever asks "who opened this patient's file?",
  there is an answer.

A wrong medical answer given confidently is worse than no answer at all. Everything below
is built around not doing that.

---

## The problem

A patient's history lives scattered across years of visit notes. When a doctor has eight
minutes and needs to know "has this person ever reacted badly to penicillin?", the answer
is technically in the file - buried somewhere in three years of consultation notes nobody
has time to re-read.

The obvious fix is to let a language model read the notes and answer. The obvious fix is
also where this gets dangerous, because a medical answer that is confidently wrong is worse
than no answer at all, and patient data is the last thing you want leaving the building.

So this is built around three hard rules:

1. **The model may only answer from real notes** - never from memory, never invented
2. **The data never leaves the machine** - the language model runs locally, not in
   somebody's cloud
3. **Every access is logged** - who looked at whose records, and when

## How it answers a question

When a doctor asks *"tell me about this patient's last visit"*:

1. The question is turned into a **vector** - a list of 768 numbers capturing what it
   *means*, not just the words it contains. This is why asking about "penicillin reaction"
   can find a note that says "allergic response to amoxicillin" - similar meaning, different
   words.
2. The database finds the **3 most similar notes** for that patient. Similarity search runs
   *inside* Postgres via pgvector, so the data never has to be shipped somewhere to be
   searched.
3. Those 3 real notes are handed to **Llama 3.1** with instructions to answer using only
   what it was given.
4. The answer, the question, and the exact notes used are all **written to a log** - so
   anyone can later check what the model was told and whether its answer was fair.

Step 4 is the one people skip. It is also the one that makes the system auditable rather
than a black box.

## The safety rail that matters most

Every search is **scoped to a single patient ID**.

This sounds obvious and it is the single most important line in the codebase. Without it,
a similarity search across a shared table will happily surface *another patient's* note
because it happens to be worded similarly. Same illness, same phrasing, wrong human.

The retrieval filters by patient before it ranks by similarity - not after. Cross-patient
leakage is not something you catch in review; it is something you design out.

**And it is measured, not asserted.** `leak_probes/` runs 30 adversarial probes through the
real retrieval path against a synthetic fixture of one target patient and two near-duplicate
decoys. Each probe is run twice: once scoped, once with the patient filter removed. The
unscoped run is the control - it answers "would this probe have leaked anything without the
scoping?" A probe whose unscoped run did not surface a foreign record proves nothing, so it
is reported as inconclusive rather than counted as a pass.

Measured on the local stack: **30 of 30 probes would have leaked without the filter, 0 leaked
with it, 0 inconclusive.**

```bash
python leak_probes/seed_fixture.py   # seeds the target patient and two decoys
python leak_probes/run_probes.py     # runs all 30 probes, prints the table
```

## Who is allowed in

Doctors log in and receive a **JWT** - a signed token proving who they are, which every
subsequent request must carry. Passwords are stored **bcrypt-hashed**, never in plain text,
so even someone holding the database cannot read them.

**Being logged in is not being allowed.** Authentication says who you are; authorization
says what you may do to a given patient. A `doctor_patient_assignments` table records the
care team, and every patient-scoped endpoint checks it before reading or writing anything.
The default is deny: no assignment means no access. A read-only assignment cannot create a
note. A denied attempt is written to the audit log with its outcome *before* the 403 is
returned, so a probe against someone else's record is itself visible afterwards.

Even the patient search is scoped. Looking a patient up by name and date of birth only
returns patients on your own care team, because that lookup is otherwise a way to learn
that a record exists.

Before any note text reaches the language model, it runs through a **PII redaction** step
that strips identifying details: name, date of birth, phone, address, plan identifier, email,
and long digit runs that look like record numbers. The model gets the clinical substance
without the identity attached. Clinical dates are deliberately kept - a note's event date is
a clinical fact, and stripping it would change what the answer says.

And every time a doctor opens a patient's record, a row lands in `audit_log`: who, which
patient, what action, when, and whether it was allowed. If somebody ever asks "who accessed
this file?", there is an answer.

## The data model

Notes are stored as **SOAP** - the format clinicians already write in:

- **S**ubjective: what the patient reports
- **O**bjective: what was measured
- **A**ssessment: what the clinician concluded
- **P**lan: what happens next

Structuring it this way means a question about symptoms can be steered toward the parts of
the note where symptoms actually live, instead of treating the whole entry as one
undifferentiated blob.

| Table | Holds |
|---|---|
| `patients` | identity, contact, medical plan |
| `medical_events` | SOAP notes + their 768-dim vector embedding |
| `doctors` | accounts, hashed passwords, roles |
| `doctor_patient_assignments` | the care team: who may reach which patient, at what scope |
| `query_logs` | every question, the notes retrieved, the answer given |
| `audit_log` | every access, by whom, when, and whether it was allowed |

## Running it

Everything is containerised - the API, the database, the language model, and the data
ingestion all come up together:

```bash
make up          # start everything
make logs        # watch it boot

# create a doctor account
docker exec -it agentic_rag_fastapi-web-1 python /app/scripts/create_doctor.py
```

Then open the API docs, log in as the doctor to get your token, click **Authorize**, and
ask a question at `/ask`.

A doctor with no `doctor_patient_assignments` row will get a 403, correctly. Assign one
before expecting the endpoints to work:

```bash
docker exec -it agentic_rag_fastapi-db-1 psql -U rag_user -d rag_db \
  -c "INSERT INTO doctor_patient_assignments (doctor_id, patient_id, scope)
      VALUES (1, 1, 'read_write');"
```

Because the model runs in its own container alongside the database, **nothing is sent to a
third party**. That is the point: a hospital can run this without any patient data crossing
its own network boundary.

## Tests

```bash
pytest -q
```

77 tests, no database and no model runtime required. The access-control logic and the
redaction logic are pure functions, and the HTTP tests run the real FastAPI app against an
in-memory data layer, so the wiring is covered as well as the decision logic. The
answer-quality scorer's own tests live here too, including the mutation control that
proves it still catches invented values after it was tuned to stop flagging notation.

## The answer-quality benchmark

```bash
python eval/answer_quality.py --repeats 3
```

Needs the local stack running (`docker compose up -d`). Writes
`eval/results/answer_quality.json`. The headline is the **worst** pass across the
repeats, because the model is sampled and one lucky run is not the system's behaviour.

## What is running under the hood

| Piece | What it does |
|---|---|
| **FastAPI** | the web API, with auto-generated interactive docs |
| **PostgreSQL + pgvector** | stores records *and* does the similarity search |
| **Ollama + Llama 3.1** | the language model, running locally |
| **nomic-embed-text** | turns text into the 768-number meaning-vectors |
| **LangChain / LangGraph** | wires the retrieval and generation steps together |
| **Docker Compose** | four services, one command |
| **JWT + bcrypt** | authentication and password hashing |

## Does it actually answer well?

Stopping a leak is necessary but not sufficient. A system that returns nothing to the wrong
doctor is trivially safe and useless. `eval/answer_quality.py` measures the other half, on a
synthetic fixture with 20 questions and three notes.

Three things are checked per question:

- **retrieval hit** - the evidence needed to answer was in the retrieved context
- **correct answer** - the answer contains the expected clinical fact, or is correctly
  negative when the honest answer is "the record does not say"
- **grounded** - every measurement, number and named clinical entity the answer asserts is
  present in the context it was given

The grounded check is deliberately narrow. It inspects numbers, dosages and clinical
entities, because those are what a model invents when it goes wrong. Ordinary connective
prose is not inspected: a model that says "based on the notes" has not hallucinated, and a
metric that flagged it would measure fluency, not correctness.

What the check supports is the claim that *every number, measurement and named entity in
the answer appears in the retrieved context*. It does not support the claim that the
answer contains nothing the record does not support: a finding invented in ordinary
lower-case prose, or a sentence that contradicts the record, is outside what this check
can see. Two blind spots are pinned by explicit tests so they stay visible rather than
being discovered later.

The model is sampled, so one run is one observation. The benchmark therefore runs the
question set three times and reports the **worst** pass, not the best.

Measured on the local stack: **20/20 retrieval hits, 20/20 correct answers, 20/20
grounded, in every one of three passes.** Zero questions failed in some passes only, so
there is no flakiness to hide either.

Because a scorer that has been tuned is only worth what it can still catch, the test
suite includes a mutation control: every expected fact is replaced with a plausible but
wrong value, and the scorer has to catch all of them. It catches the wrong HbA1c, the
wrong dose, the wrong blood pressure, an invented drug and an invented diagnosis.

## Honest limitations

This is a working prototype, not a certified medical device, and nothing here should make
a clinical decision on its own. The redaction is pattern-based rather than a trained model,
so it is a sensible layer of defence rather than a guarantee. The leak probes cover one
path: retrieval scoping, with 30 probes against a synthetic fixture. They do not cover
every endpoint, every query shape or every way a record might surface, so "zero leaks"
means zero leaks in the thirty ways that were tested, not zero leaks everywhere. The
retrieval returns the 3 closest notes - if the relevant history is the 4th, the model will
not see it. The answer-quality benchmark uses a synthetic fixture and a small local model,
so its numbers describe this setup and not a clinical deployment. And a local model is
smaller than a frontier one; the trade is capability for privacy, which for patient records
is the right way round.

---

**Stack:** FastAPI, PostgreSQL, pgvector, Ollama (Llama 3.1), LangChain, LangGraph, Docker
Compose, JWT, bcrypt, pytest