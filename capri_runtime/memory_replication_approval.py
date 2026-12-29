"""Approval expiry + single-use consumption verifier (#19).

The landed chain is plan -> fingerprint approval binding
(``memory_replication_plan.verify_plan_approval``) -> read-only dry-run ->
simulator -> [host gate]. Nothing yet made an approval *expire* or made it
*non-replayable*: a stale or replayed approval bound to an old-but-matching
plan fingerprint is the obvious failure when a host eventually wires live
sync. This module closes that gap as pure logic only:

- no secrets: the verifier never mints or signs approvals;
- no host decision: every policy value (``now``, ``max_ttl_seconds``, the
  consumed-id set, expected approver/scope/fingerprint) is a required caller
  argument with no defaults;
- no I/O: no env/file/network/random/clock reads; deterministic;
- persistence of the consumed set is the future host's phase-5 obligation.
  This module returns the updated set; it does not choose storage.

The positive verdict is ``APPROVED_FOR_HOST_GATE`` -- deliberately never a
write-authorizing verdict. Live-write authorization remains the host/operator
decision this seam cannot grant. Fail-closed: any malformed input rejects
with a distinct reason instead of raising.
"""
from __future__ import annotations

import hmac
import re
from dataclasses import dataclass
from enum import Enum

_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_ID_LEN = 256


class ApprovalVerdict(Enum):
    APPROVED_FOR_HOST_GATE = "approved_for_host_gate"
    REJECTED = "rejected"


class ApprovalRejectReason(Enum):
    NONE = "none"
    MALFORMED = "malformed"
    FINGERPRINT_MISMATCH = "fingerprint_mismatch"
    APPROVER_MISMATCH = "approver_mismatch"
    SCOPE_MISMATCH = "scope_mismatch"
    NOT_YET_VALID = "not_yet_valid"
    EXPIRED = "expired"
    TTL_EXCEEDS_CAP = "ttl_exceeds_cap"
    NON_POSITIVE_TTL = "non_positive_ttl"
    REPLAYED = "replayed"


@dataclass(frozen=True)
class ApprovalRecord:
    """A host-issued approval, as data. Issuance/signing is not done here."""

    approval_id: str
    plan_fingerprint: str
    approver: str
    scope: str
    issued_at: int  # epoch seconds
    expires_at: int  # epoch seconds


@dataclass(frozen=True)
class ApprovalDecision:
    verdict: ApprovalVerdict
    reason: ApprovalRejectReason
    consumed_approval_ids: frozenset
    # Additive binding (host-gate composition): populated from the verified
    # approval record; empty when the record itself was malformed.
    scope: str = ""
    plan_fingerprint: str = ""
    approval_id: str = ""


def _is_int(value: object) -> bool:
    return type(value) is int  # bool is not an int here


def _is_text(value: object) -> bool:
    return type(value) is str and 0 < len(value) <= _MAX_ID_LEN


def verify_approval_consumption(
    approval: object,
    *,
    expected_plan_fingerprint: object,
    expected_approver: object,
    expected_scope: object,
    now: object,
    max_ttl_seconds: object,
    consumed_approval_ids: object,
) -> ApprovalDecision:
    """Fail-closed expiry + single-use check for one approval.

    On approval the returned decision carries a *new* consumed set with this
    approval's id added; the caller's set is never mutated. On rejection the
    returned set equals the (validated) input set. No clock-skew allowance
    is baked in; a host may pass an explicit ``now`` policy later.
    """
    consumed_ok = (
        isinstance(consumed_approval_ids, (set, frozenset))
        and all(_is_text(i) for i in consumed_approval_ids)
    )
    consumed = frozenset(consumed_approval_ids) if consumed_ok else frozenset()

    def reject(reason: ApprovalRejectReason) -> ApprovalDecision:
        scope = approval.scope if isinstance(approval, ApprovalRecord) \
            and _is_text(approval.scope) else ""
        fingerprint = approval.plan_fingerprint \
            if isinstance(approval, ApprovalRecord) \
            and type(approval.plan_fingerprint) is str \
            and _DIGEST_RE.fullmatch(approval.plan_fingerprint) else ""
        approval_id = approval.approval_id \
            if isinstance(approval, ApprovalRecord) \
            and _is_text(approval.approval_id) else ""
        return ApprovalDecision(
            ApprovalVerdict.REJECTED, reason, consumed,
            scope=scope, plan_fingerprint=fingerprint,
            approval_id=approval_id)

    if not consumed_ok:
        return reject(ApprovalRejectReason.MALFORMED)
    if not isinstance(approval, ApprovalRecord):
        return reject(ApprovalRejectReason.MALFORMED)
    if not (
        _is_text(approval.approval_id)
        and _is_text(approval.approver)
        and _is_text(approval.scope)
        and type(approval.plan_fingerprint) is str
        and _DIGEST_RE.fullmatch(approval.plan_fingerprint)
        and _is_int(approval.issued_at)
        and _is_int(approval.expires_at)
        and _is_int(now)
        and _is_int(max_ttl_seconds)
        and _is_text(expected_approver)
        and _is_text(expected_scope)
        and type(expected_plan_fingerprint) is str
        and _DIGEST_RE.fullmatch(expected_plan_fingerprint)
    ):
        return reject(ApprovalRejectReason.MALFORMED)
    if not hmac.compare_digest(
            approval.plan_fingerprint, expected_plan_fingerprint):
        return reject(ApprovalRejectReason.FINGERPRINT_MISMATCH)
    if approval.approver != expected_approver:
        return reject(ApprovalRejectReason.APPROVER_MISMATCH)
    if approval.scope != expected_scope:  # exact; no prefix/wildcard
        return reject(ApprovalRejectReason.SCOPE_MISMATCH)
    ttl = approval.expires_at - approval.issued_at
    if ttl <= 0 or max_ttl_seconds <= 0:
        return reject(ApprovalRejectReason.NON_POSITIVE_TTL)
    if ttl > max_ttl_seconds:
        return reject(ApprovalRejectReason.TTL_EXCEEDS_CAP)
    if now < approval.issued_at:
        return reject(ApprovalRejectReason.NOT_YET_VALID)
    if now >= approval.expires_at:
        return reject(ApprovalRejectReason.EXPIRED)
    if approval.approval_id in consumed:
        return reject(ApprovalRejectReason.REPLAYED)
    return ApprovalDecision(
        ApprovalVerdict.APPROVED_FOR_HOST_GATE,
        ApprovalRejectReason.NONE,
        consumed | {approval.approval_id},
        scope=approval.scope,
        plan_fingerprint=approval.plan_fingerprint,
        approval_id=approval.approval_id,
    )
