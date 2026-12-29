"""Host-gate decision composer (#19 + #246).

Composes the two landed pure verdicts -- approval consumption
(``APPROVED_FOR_HOST_GATE``, #446) and restore-drill evidence freshness
(``DRILL_EVIDENCE_FRESH``, #447) -- into one fail-closed gate decision so a
future host cannot wire them inconsistently (check approval, skip drill
evidence, or accept verdicts bound to different scopes/generations).

``HOST_GATE_READY`` means only that both bound verdicts are present and
match the caller's expected scope/generation. It never authorizes a write
or a restore; that remains the host/operator decision. Pure: no I/O, no
clock, no defaults, no mutation. Malformed input rejects with a distinct
reason instead of raising.
"""
from __future__ import annotations

import hmac
from dataclasses import dataclass
from enum import Enum

from .memory_replication_approval import (
    ApprovalDecision,
    ApprovalVerdict,
)
from .restore_drill_evidence import (
    DrillEvidenceDecision,
    DrillEvidenceVerdict,
)


class HostGateVerdict(Enum):
    HOST_GATE_READY = "host_gate_ready"
    REJECTED = "rejected"


class HostGateRejectReason(Enum):
    NONE = "none"
    MALFORMED = "malformed"
    APPROVAL_NOT_APPROVED = "approval_not_approved"
    DRILL_NOT_FRESH = "drill_not_fresh"
    UNBOUND_DECISION = "unbound_decision"
    APPROVAL_SCOPE_MISMATCH = "approval_scope_mismatch"
    DRILL_SCOPE_MISMATCH = "drill_scope_mismatch"
    GENERATION_MISMATCH = "generation_mismatch"


@dataclass(frozen=True)
class HostGateDecision:
    verdict: HostGateVerdict
    reason: HostGateRejectReason
    approval_scope: str = ""
    drill_scope_id: str = ""
    generation: int = 0


def _is_text(value: object) -> bool:
    return type(value) is str and 0 < len(value) <= 256


def compose_host_gate(
    *,
    approval_decision: object,
    drill_decision: object,
    expected_approval_scope: object,
    expected_drill_scope_id: object,
    expected_generation: object,
) -> HostGateDecision:
    """Compose bound approval + drill verdicts; never authorizing."""
    R = HostGateRejectReason

    def reject(reason: HostGateRejectReason) -> HostGateDecision:
        return HostGateDecision(HostGateVerdict.REJECTED, reason)

    if (
        not isinstance(approval_decision, ApprovalDecision)
        or not isinstance(drill_decision, DrillEvidenceDecision)
        or not _is_text(expected_approval_scope)
        or not _is_text(expected_drill_scope_id)
        or type(expected_generation) is not int
        or expected_generation < 1
    ):
        return reject(R.MALFORMED)
    if approval_decision.verdict is not ApprovalVerdict.APPROVED_FOR_HOST_GATE:
        return reject(R.APPROVAL_NOT_APPROVED)
    if drill_decision.verdict is not DrillEvidenceVerdict.DRILL_EVIDENCE_FRESH:
        return reject(R.DRILL_NOT_FRESH)
    if (
        not _is_text(approval_decision.scope)
        or not _is_text(drill_decision.scope_id)
        or type(drill_decision.generation) is not int
        or drill_decision.generation < 1
    ):
        return reject(R.UNBOUND_DECISION)
    if not hmac.compare_digest(
            approval_decision.scope, expected_approval_scope):
        return reject(R.APPROVAL_SCOPE_MISMATCH)
    if not hmac.compare_digest(
            drill_decision.scope_id, expected_drill_scope_id):
        return reject(R.DRILL_SCOPE_MISMATCH)
    if drill_decision.generation != expected_generation:
        return reject(R.GENERATION_MISMATCH)
    return HostGateDecision(
        HostGateVerdict.HOST_GATE_READY,
        R.NONE,
        approval_scope=approval_decision.scope,
        drill_scope_id=drill_decision.scope_id,
        generation=drill_decision.generation,
    )
