"""Signed approval issuance/verification (#19).

``memory_replication_approval`` verifies consumption of an approval record
but explicitly does not issue or sign it -- a caller could fabricate the
record (the first real drill did exactly that from Hamudi's directive and
recorded the limitation). This module closes that gap: the host signs the
canonical approval bytes with its HMAC key, and consumption is verified
only after the signature checks out. Key custody stays with the host;
nothing here reads the environment or stores a key.
"""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass

from .memory_replication_approval import (
    ApprovalDecision,
    ApprovalRecord,
    ApprovalRejectReason,
    ApprovalVerdict,
    verify_approval_consumption,
)

_DOMAIN = b"capri:host-approval:v1\x00"
_MIN_KEY_BYTES = 32


@dataclass(frozen=True)
class SignedApproval:
    record: ApprovalRecord
    signature: bytes


def _lp(value: str) -> bytes:
    raw = value.encode("utf-8")
    return len(raw).to_bytes(4, "big") + raw


def canonical_approval_bytes(record: ApprovalRecord) -> bytes:
    return b"".join((
        _DOMAIN,
        _lp(record.approval_id),
        _lp(record.plan_fingerprint),
        _lp(record.approver),
        _lp(record.scope),
        record.issued_at.to_bytes(8, "big", signed=True),
        record.expires_at.to_bytes(8, "big", signed=True),
    ))


def _check_key(key: object) -> bytes:
    if type(key) is not bytes or len(key) < _MIN_KEY_BYTES:
        raise ValueError("approval HMAC key must be at least 32 bytes")
    return key


def sign_approval(record: ApprovalRecord, *, key: bytes) -> SignedApproval:
    if not isinstance(record, ApprovalRecord):
        raise ValueError("record must be an ApprovalRecord")
    signature = hmac.new(_check_key(key), canonical_approval_bytes(record),
                         hashlib.sha256).digest()
    return SignedApproval(record=record, signature=signature)


def verify_signed_approval_consumption(
    signed: object, *, key: bytes, **consumption_kwargs,
) -> ApprovalDecision:
    """Signature first, then the existing fail-closed consumption check."""
    consumed = consumption_kwargs.get("consumed_approval_ids")
    safe_consumed = frozenset(consumed) if isinstance(
        consumed, (set, frozenset)) else frozenset()
    if not isinstance(signed, SignedApproval) \
            or not isinstance(signed.record, ApprovalRecord) \
            or type(signed.signature) is not bytes:
        return ApprovalDecision(ApprovalVerdict.REJECTED,
                                ApprovalRejectReason.MALFORMED, safe_consumed)
    try:
        expected = hmac.new(_check_key(key),
                            canonical_approval_bytes(signed.record),
                            hashlib.sha256).digest()
    except (ValueError, OverflowError, AttributeError):
        return ApprovalDecision(ApprovalVerdict.REJECTED,
                                ApprovalRejectReason.MALFORMED, safe_consumed,
                                scope=signed.record.scope,
                                approval_id=signed.record.approval_id)
    if not hmac.compare_digest(expected, signed.signature):
        return ApprovalDecision(ApprovalVerdict.REJECTED,
                                ApprovalRejectReason.MALFORMED, safe_consumed,
                                scope=signed.record.scope,
                                plan_fingerprint=signed.record.plan_fingerprint,
                                approval_id=signed.record.approval_id)
    return verify_approval_consumption(signed.record, **consumption_kwargs)
