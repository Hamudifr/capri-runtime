"""Host-owned worker dispatch contracts; no transport or execution is performed here.

The contract deliberately separates a validated host dispatch plan from worker
messages. A plan is not authorization: the host must create it only after policy,
budget and committed-reservation checks.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from .worker_protocol import (
    MAX_MESSAGE_BYTES, PROTOCOL_VERSION, WorkerProtocolError, WorkerRequest,
)

_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_PRINCIPAL_MAX = 256


class DispatchContractError(ValueError):
    """A host dispatch plan or lifecycle transition is invalid."""


class DispatchState(StrEnum):
    PLANNED = "planned"
    POLICY_CHECKED = "policy_checked"
    BUDGET_RESERVED = "budget_reserved"
    WORKER_RESERVED = "worker_reserved"
    RESERVATION_COMMITTED = "reservation_committed"
    DISPATCH_STARTED = "dispatch_started"
    RESPONSE_RECEIVED = "response_received"
    RESPONSE_VALIDATED = "response_validated"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"
    QUARANTINED = "quarantined"
    RECONCILIATION_REQUIRED = "reconciliation_required"


_TERMINAL = frozenset({
    DispatchState.COMPLETED, DispatchState.FAILED, DispatchState.TIMED_OUT,
    DispatchState.CANCELLED, DispatchState.QUARANTINED,
    DispatchState.RECONCILIATION_REQUIRED,
})
_NEXT = {
    DispatchState.PLANNED: frozenset({
        DispatchState.POLICY_CHECKED, DispatchState.FAILED,
        DispatchState.RECONCILIATION_REQUIRED,
    }),
    DispatchState.POLICY_CHECKED: frozenset({
        DispatchState.BUDGET_RESERVED, DispatchState.FAILED,
        DispatchState.RECONCILIATION_REQUIRED,
    }),
    DispatchState.BUDGET_RESERVED: frozenset({
        DispatchState.WORKER_RESERVED, DispatchState.FAILED,
        DispatchState.RECONCILIATION_REQUIRED,
    }),
    DispatchState.WORKER_RESERVED: frozenset({DispatchState.RESERVATION_COMMITTED, DispatchState.FAILED}),
    DispatchState.RESERVATION_COMMITTED: frozenset({
        DispatchState.DISPATCH_STARTED, DispatchState.FAILED,
        DispatchState.RECONCILIATION_REQUIRED,
    }),
    DispatchState.DISPATCH_STARTED: frozenset({
        DispatchState.RESPONSE_RECEIVED, DispatchState.TIMED_OUT,
        DispatchState.CANCELLED, DispatchState.FAILED,
        DispatchState.QUARANTINED, DispatchState.RECONCILIATION_REQUIRED,
    }),
    DispatchState.RESPONSE_RECEIVED: frozenset({
        DispatchState.RESPONSE_VALIDATED, DispatchState.QUARANTINED,
        DispatchState.RECONCILIATION_REQUIRED,
    }),
    DispatchState.RESPONSE_VALIDATED: frozenset({
        DispatchState.COMPLETED, DispatchState.FAILED,
        DispatchState.RECONCILIATION_REQUIRED,
    }),
}


def canonical_request_digest(request: WorkerRequest) -> str:
    """SHA-256 of the protocol's canonical UTF-8 request envelope."""
    if type(request) is not WorkerRequest:
        raise DispatchContractError("request must be an exact WorkerRequest")
    try:
        raw = request.to_json().encode("utf-8")
    except WorkerProtocolError as exc:
        raise DispatchContractError("request does not satisfy the worker protocol") from exc
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class DispatchPlan:
    """Immutable host-created binding between task, reservation and request."""

    principal_id: str
    task_id: str
    worker_id: str
    descriptor_revision: int
    capability: str
    protocol_version: int
    reservation_id_digest: str
    request: WorkerRequest
    request_digest: str

    def __post_init__(self) -> None:
        if (type(self.principal_id) is not str or not self.principal_id
                or len(self.principal_id) > _PRINCIPAL_MAX
                or any(ord(c) < 0x20 or 0xD800 <= ord(c) <= 0xDFFF for c in self.principal_id)):
            raise DispatchContractError("principal_id is invalid")
        for field in ("task_id", "worker_id"):
            value = getattr(self, field)
            if type(value) is not str or _IDENTIFIER.fullmatch(value) is None:
                raise DispatchContractError(f"{field} is invalid")
        if type(self.reservation_id_digest) is not str or not re.fullmatch(r"[0-9a-f]{64}", self.reservation_id_digest):
            raise DispatchContractError("reservation_id_digest must be a lowercase SHA-256 digest")
        if type(self.descriptor_revision) is not int or self.descriptor_revision < 1:
            raise DispatchContractError("descriptor_revision must be positive")
        if type(self.protocol_version) is not int or self.protocol_version != PROTOCOL_VERSION:
            raise DispatchContractError("protocol_version is unsupported by the current worker protocol")
        if type(self.capability) is not str or not re.fullmatch(r"[a-z][a-z0-9_.:-]{0,127}", self.capability):
            raise DispatchContractError("capability is invalid")
        if type(self.request) is not WorkerRequest:
            raise DispatchContractError("request must be an exact WorkerRequest")
        digest = canonical_request_digest(self.request)
        if type(self.request_digest) is not str or self.request_digest != digest:
            raise DispatchContractError("request_digest does not match canonical request")
        if self.request.capability != self.capability:
            raise DispatchContractError("request capability does not match dispatch plan")


@dataclass(frozen=True, slots=True)
class DispatchReceipt:
    """Append-only event value; persistence/CAS is owned by a later host adapter."""

    sequence: int
    state: DispatchState
    plan_digest: str
    elapsed_ns: int
    error_code: str | None = None

    def __post_init__(self) -> None:
        if type(self.sequence) is not int or self.sequence < 1:
            raise DispatchContractError("sequence must be positive")
        if type(self.state) is not DispatchState:
            raise DispatchContractError("state must be a DispatchState")
        if type(self.plan_digest) is not str or not re.fullmatch(r"[0-9a-f]{64}", self.plan_digest):
            raise DispatchContractError("plan_digest must be a lowercase SHA-256 digest")
        if type(self.elapsed_ns) is not int or self.elapsed_ns < 0:
            raise DispatchContractError("elapsed_ns must be non-negative")
        if self.error_code is not None and (
            type(self.error_code) is not str or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", self.error_code)
        ):
            raise DispatchContractError("error_code is invalid")


def advance_receipt(
    previous: DispatchReceipt | None,
    next_state: DispatchState,
    *,
    plan_digest: str,
    elapsed_ns: int,
    error_code: str | None = None,
) -> DispatchReceipt:
    """Create the next immutable event, rejecting skipped, duplicate or terminal transitions."""
    if type(next_state) is not DispatchState:
        raise DispatchContractError("next_state must be a DispatchState")
    if type(plan_digest) is not str or not re.fullmatch(r"[0-9a-f]{64}", plan_digest):
        raise DispatchContractError("plan_digest must be a lowercase SHA-256 digest")
    if previous is None:
        if next_state is not DispatchState.PLANNED:
            raise DispatchContractError("first dispatch event must be planned")
        sequence = 1
    else:
        if type(previous) is not DispatchReceipt:
            raise DispatchContractError("previous must be an exact DispatchReceipt")
        if previous.state in _TERMINAL:
            raise DispatchContractError("terminal dispatch receipts are immutable")
        if previous.plan_digest != plan_digest:
            raise DispatchContractError("dispatch plan digest changed during lifecycle")
        if next_state not in _NEXT.get(previous.state, frozenset()):
            raise DispatchContractError("invalid dispatch lifecycle transition")
        sequence = previous.sequence + 1
    return DispatchReceipt(sequence, next_state, plan_digest, elapsed_ns, error_code)


def validate_dispatch_plan(plan: DispatchPlan) -> None:
    """Revalidate mutable nested request data immediately before host dispatch."""
    if type(plan) is not DispatchPlan:
        raise DispatchContractError("plan must be an exact DispatchPlan")
    current_digest = canonical_request_digest(plan.request)
    if current_digest != plan.request_digest:
        raise DispatchContractError("request changed after dispatch plan creation")


def dispatch_plan_digest(plan: DispatchPlan) -> str:
    """Digest non-secret dispatch bindings; never serializes worker input or reservation token."""
    validate_dispatch_plan(plan)
    value: dict[str, Any] = {
        "principal_id": plan.principal_id,
        "task_id": plan.task_id,
        "worker_id": plan.worker_id,
        "descriptor_revision": plan.descriptor_revision,
        "capability": plan.capability,
        "protocol_version": plan.protocol_version,
        "reservation_id_digest": plan.reservation_id_digest,
        "request_digest": plan.request_digest,
    }
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_MESSAGE_BYTES:
        raise DispatchContractError("dispatch plan metadata exceeds the protocol size limit")
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "DispatchContractError", "DispatchPlan", "DispatchReceipt", "DispatchState",
    "advance_receipt", "canonical_request_digest", "dispatch_plan_digest", "validate_dispatch_plan",
]
