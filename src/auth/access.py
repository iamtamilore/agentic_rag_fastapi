"""Doctor-to-patient access decisions.

Authentication proves who the caller is. Authorization decides what that caller
may do to a given patient. This module holds the decision logic on its own so
it can be unit tested without a database or an HTTP client.

The rule: a clinician may reach a patient only through an assignment row. An
administrator may reach any patient. When in doubt the answer is no.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

READ = "read"
READ_WRITE = "read_write"

VALID_SCOPES = (READ, READ_WRITE)


class AssignmentStore(Protocol):
    """The slice of the data layer this module needs."""

    def get_patient_assignment(
        self, doctor_id: int, patient_id: int
    ) -> Mapping[str, Any] | None: ...


@dataclass(frozen=True)
class AccessDecision:
    allowed: bool
    scope: str | None
    reason: str

    @property
    def can_write(self) -> bool:
        return self.allowed and self.scope == READ_WRITE


def resolve_access(
    store: AssignmentStore,
    doctor_id: int,
    doctor_role: str,
    patient_id: int,
    required_scope: str = READ,
) -> AccessDecision:
    """Decide whether a doctor may act on a patient.

    required_scope is "read" for querying records and "read_write" for creating
    clinical notes.
    """
    if required_scope not in VALID_SCOPES:
        raise ValueError(f"Unknown scope: {required_scope}")

    if doctor_role == "admin":
        return AccessDecision(
            allowed=True,
            scope=READ_WRITE,
            reason="administrator role grants full patient access",
        )

    assignment = store.get_patient_assignment(doctor_id, patient_id)
    if assignment is None:
        return AccessDecision(
            allowed=False,
            scope=None,
            reason="no care-team assignment for this doctor and patient",
        )

    scope = assignment.get("scope")
    if scope not in VALID_SCOPES:
        return AccessDecision(
            allowed=False,
            scope=None,
            reason=f"assignment carries an unknown scope: {scope!r}",
        )

    if required_scope == READ_WRITE and scope != READ_WRITE:
        return AccessDecision(
            allowed=False,
            scope=scope,
            reason="assignment grants read access only",
        )

    return AccessDecision(
        allowed=True,
        scope=scope,
        reason="care-team assignment grants the requested scope",
    )
