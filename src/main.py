from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel
import os
from typing import Annotated, Any

from .db_manager import DatabaseManager
from .auth.security import verify_password, create_access_token, verify_access_token
from .auth.access import READ, READ_WRITE, resolve_access
from .pii import redact_free_text, redact_patient_identifiers

# --- Security Setup ---
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")
app = FastAPI(title="Clinical RAG Co-pilot API", version="1.0.0")


# --- Component Providers ---
# The database, the embedding model and the language model are created on first
# use rather than at import time. Importing the app therefore does not require
# a running database or a running model server, which is what lets the test
# suite exercise the authorization and redaction logic without infrastructure.
_db_manager: DatabaseManager | None = None
_embeddings_model = None
_llm = None


def get_db_manager() -> DatabaseManager:
    global _db_manager
    if _db_manager is None:
        db_password = os.getenv("DB_PASSWORD")
        if not db_password:
            raise RuntimeError("DB_PASSWORD must be set in the environment")
        _db_manager = DatabaseManager(
            host=os.getenv("DB_HOST", "db"),
            port=os.getenv("DB_PORT", "5432"),
            user=os.getenv("DB_USER", "rag_user"),
            password=db_password,
            dbname=os.getenv("DB_NAME", "rag_db"),
        )
    return _db_manager


def get_embeddings_model():
    global _embeddings_model
    if _embeddings_model is None:
        from langchain_community.embeddings import OllamaEmbeddings

        _embeddings_model = OllamaEmbeddings(
            model=os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
        )
    return _embeddings_model


def get_llm():
    global _llm
    if _llm is None:
        from langchain_community.llms import Ollama

        _llm = Ollama(
            model=os.getenv("LLM_MODEL", "llama3.1"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
        )
    return _llm


def _format_event_date(value: Any) -> str:
    """Format an event date whether it arrived as a date or as text.

    Postgres returns a date object for a DATE column, but a row that came
    from a cache or a fixture may already be a string. Both are handled so a
    formatting difference cannot take down a clinical request.
    """
    if value is None:
        return "unknown"
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d")
    return str(value)


# --- API Data Models ---
class Token(BaseModel):
    access_token: str
    token_type: str


class Doctor(BaseModel):
    id: int
    username: str
    full_name: str
    role: str


class QueryRequest(BaseModel):
    patient_id: int
    question: str


class QueryResponse(BaseModel):
    answer: str
    retrieved_context: list[str]


class PatientLookupRequest(BaseModel):
    first_name: str
    last_name: str
    date_of_birth: str


class PatientLookupResponse(BaseModel):
    patient_id: int
    message: str


class SOAPNoteRequest(BaseModel):
    subjective: str
    objective: str
    assessment: str
    plan: str


class SOAPNoteResponse(BaseModel):
    success: bool
    message: str


# --- Security Dependency ---
async def get_current_doctor(
    token: Annotated[str, Depends(oauth2_scheme)],
    db: Annotated[DatabaseManager, Depends(get_db_manager)],
) -> Doctor:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    payload = verify_access_token(token)
    if not payload or not payload.get("sub"):
        raise credentials_exception
    doctor_data = db.get_doctor_by_username(payload.get("sub"))
    if doctor_data is None:
        raise credentials_exception
    return Doctor(**doctor_data)


def enforce_patient_access(
    db: DatabaseManager,
    current_doctor: Doctor,
    patient_id: int,
    required_scope: str = READ,
) -> None:
    """Block a request that the caller's care team does not cover.

    A denied attempt is written to the audit log with outcome 'denied' before
    the 403 is raised, so a probe against someone else's record is itself
    visible afterwards.
    """
    decision = resolve_access(
        db,
        doctor_id=current_doctor.id,
        doctor_role=current_doctor.role,
        patient_id=patient_id,
        required_scope=required_scope,
    )
    if decision.allowed:
        return

    db.log_action(
        doctor_id=current_doctor.id,
        action=f"DENIED_{required_scope.upper()}_PATIENT_ACCESS",
        patient_id=patient_id,
        outcome="denied",
    )
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You are not assigned to this patient.",
    )


def require_patient_access(
    patient_id: int,
    current_doctor: Annotated[Doctor, Depends(get_current_doctor)],
    db: Annotated[DatabaseManager, Depends(get_db_manager)],
) -> Doctor:
    """Path-parameter dependency for patient-scoped read endpoints."""
    enforce_patient_access(db, current_doctor, patient_id, required_scope=READ)
    return current_doctor


def require_patient_write_access(
    patient_id: int,
    current_doctor: Annotated[Doctor, Depends(get_current_doctor)],
    db: Annotated[DatabaseManager, Depends(get_db_manager)],
) -> Doctor:
    """Path-parameter dependency for endpoints that change clinical records."""
    enforce_patient_access(
        db, current_doctor, patient_id, required_scope=READ_WRITE
    )
    return current_doctor


# --- API Endpoints ---
@app.get("/")
def read_root():
    return {"message": "Welcome to the Clinical RAG Co-pilot API"}


@app.post("/token", response_model=Token)
async def login_for_access_token(
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
    db: Annotated[DatabaseManager, Depends(get_db_manager)],
):
    doctor = db.get_doctor_by_username(form_data.username)
    if not doctor or not verify_password(form_data.password, doctor["hashed_password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token = create_access_token(
        data={"sub": doctor["username"], "role": doctor["role"]}
    )
    db.log_action(doctor_id=doctor["id"], action="DOCTOR_LOGIN")
    return {"access_token": access_token, "token_type": "bearer"}


@app.post("/find-patient", response_model=PatientLookupResponse)
async def find_patient(
    request: PatientLookupRequest,
    current_doctor: Annotated[Doctor, Depends(get_current_doctor)],
    db: Annotated[DatabaseManager, Depends(get_db_manager)],
):
    # Lookup is scoped to the caller's care team. Searching the whole patient
    # table by name and date of birth would hand out the existence of records
    # the caller has no business seeing.
    if current_doctor.role == "admin":
        patient_id = db.find_patient_by_details(
            request.first_name, request.last_name, request.date_of_birth
        )
    else:
        patient_id = db.find_assigned_patient_by_details(
            current_doctor.id,
            request.first_name,
            request.last_name,
            request.date_of_birth,
        )
    if patient_id is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "Patient not found, details are ambiguous, or you are not "
                "assigned to this patient."
            ),
        )
    db.log_action(
        doctor_id=current_doctor.id,
        action="SEARCHED_FOR_PATIENT",
        patient_id=patient_id,
    )
    return PatientLookupResponse(
        patient_id=patient_id,
        message=f"Patient found by Dr. {current_doctor.full_name}.",
    )


@app.post("/ask", response_model=QueryResponse)
async def ask_question(
    request: QueryRequest,
    current_doctor: Annotated[Doctor, Depends(get_current_doctor)],
    db: Annotated[DatabaseManager, Depends(get_db_manager)],
):
    # Authorization first. A doctor who is not on this patient's care team does
    # not get to reach the retrieval step at all.
    enforce_patient_access(db, current_doctor, request.patient_id, required_scope=READ)

    question_embedding = get_embeddings_model().embed_query(request.question)

    retrieved_docs_with_metadata = db.find_similar_chunks(
        request.patient_id, question_embedding, k=3
    )

    retrieved_content = []
    if retrieved_docs_with_metadata:
        for doc in retrieved_docs_with_metadata:
            formatted_doc = (
                f"Date: {_format_event_date(doc.get('event_date'))}\n"
                f"Physician: {doc.get('attending_physician')}\n"
                f"Content: {doc.get('content')}"
            )
            retrieved_content.append(formatted_doc)

    context_string = (
        "\n\n".join(retrieved_content)
        if retrieved_content
        else "No relevant medical records were found for this patient."
    )

    patient_info = db.get_patient_by_id(request.patient_id)

    # Direct identifiers are stripped before the note text reaches the model.
    # The clinical substance stays: diagnoses, medications, measurements and
    # findings are what the answer is built from.
    redacted_context = redact_patient_identifiers(context_string, patient_info)
    redacted_question = redact_free_text(request.question)

    prompt_template = (
        f"CONTEXT:\n{redacted_context}\n\n"
        f"USER'S QUESTION:\n{redacted_question}\n\nANSWER:"
    )
    final_answer = get_llm().invoke(prompt_template)
    redacted_answer = redact_patient_identifiers(final_answer, patient_info)

    db.log_query(
        request.patient_id,
        redacted_question,
        redacted_context,
        redacted_answer,
    )
    db.log_action(
        doctor_id=current_doctor.id,
        action="ASKED_QUESTION",
        patient_id=request.patient_id,
    )

    # Return the redacted context for the same reason it was redacted on the way in.
    return QueryResponse(
        answer=redacted_answer,
        retrieved_context=[
            redact_patient_identifiers(chunk, patient_info) for chunk in retrieved_content
        ],
    )


@app.post("/patients/{patient_id}/notes", response_model=SOAPNoteResponse)
async def create_soap_note(
    patient_id: int,
    request: SOAPNoteRequest,
    current_doctor: Annotated[Doctor, Depends(require_patient_write_access)],
    db: Annotated[DatabaseManager, Depends(get_db_manager)],
):
    try:
        rag_content = (
            f"Subjective: {request.subjective}\n"
            f"Objective: {request.objective}\n"
            f"Assessment: {request.assessment}\n"
            f"Plan: {request.plan}"
        )
        note_embedding = get_embeddings_model().embed_query(rag_content)

        db.insert_new_soap_note(
            patient_id=patient_id,
            attending_physician=current_doctor.full_name,
            subjective=request.subjective,
            objective=request.objective,
            assessment=request.assessment,
            plan=request.plan,
            embedding=note_embedding,
        )

        db.log_action(
            doctor_id=current_doctor.id,
            action="CREATED_SOAP_NOTE",
            patient_id=patient_id,
        )
        return SOAPNoteResponse(
            success=True, message="New SOAP note successfully saved."
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail="Failed to save SOAP note."
        ) from e
