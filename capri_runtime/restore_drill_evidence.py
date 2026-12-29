"""Restore-drill evidence freshness verifier (#246).

Pure, fail-closed check that a restore-drill report is recent, successful,
non-production evidence bound to the exact checkpoint the caller expects.
Verdict ``DRILL_EVIDENCE_FRESH`` means only that; it never authorizes a
restore. Actual restore remains a host/operator decision (phase-5 wiring,
cadence, dispatch, and restore configuration stay gated).

No clock/env/file/network/random access, stdlib only, no input mutation,
malformed input returns REJECTED instead of raising. Stateless: the same
fresh evidence verifies repeatedly inside its window; consumption and
persistence are host obligations, as is max-age policy (required argument,
no default baked in).
"""
from __future__ import annotations

import hmac
import re
from dataclasses import dataclass
from enum import Enum

from .checkpoint_restore_drill import RestoreDrillReport

_DIGEST_RE = re.compile(r"[0-9a-f]{64}")


class DrillEvidenceVerdict(Enum):
    DRILL_EVIDENCE_FRESH = "drill_evidence_fresh"
    REJECTED = "rejected"


class DrillEvidenceRejectReason(Enum):
    FRESH = "fresh"
    INVALID_NOW = "invalid_now"
    INVALID_MAX_AGE = "invalid_max_age"
    INVALID_EXPECTED_BINDING = "invalid_expected_binding"
    MALFORMED_REPORT = "malformed_report"
    PRODUCTION_RESTORE_NOT_FALSE = "production_restore_not_false"
    DRILL_NOT_SUCCESSFUL = "drill_not_successful"
    INCOMPLETE_PAIR = "incomplete_pair"
    INCOMPLETE_ANCHOR = "incomplete_anchor"
    DIGEST_MISMATCH = "digest_mismatch"
    SCOPE_MISMATCH = "scope_mismatch"
    GENERATION_MISMATCH = "generation_mismatch"
    FUTURE_DATED = "future_dated"
    STALE = "stale"


@dataclass(frozen=True)
class DrillEvidenceDecision:
    verdict: DrillEvidenceVerdict
    reason: DrillEvidenceRejectReason
    # Additive binding (host-gate composition): populated from the verified
    # report; empty/zero when the report itself was malformed.
    scope_id: str = ""
    generation: int = 0
    checkpoint_sha256: str = ""


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_digest(value: object) -> bool:
    return type(value) is str and _DIGEST_RE.fullmatch(value) is not None


def verify_drill_evidence(
    report: object,
    *,
    now: object,
    max_age_seconds: object,
    expected_scope_id: object,
    expected_generation: object,
    expected_checkpoint_sha256: object,
) -> DrillEvidenceDecision:
    """Verify drill evidence freshness/binding; never restore-authorizing."""
    def reject(reason: DrillEvidenceRejectReason) -> DrillEvidenceDecision:
        scope_id = report.scope_id if isinstance(report, RestoreDrillReport) \
            and type(report.scope_id) is str and report.scope_id else ""
        generation = report.generation \
            if isinstance(report, RestoreDrillReport) \
            and _is_int(report.generation) and report.generation >= 1 else 0
        digest = report.checkpoint_sha256 \
            if isinstance(report, RestoreDrillReport) \
            and _is_digest(report.checkpoint_sha256) else ""
        return DrillEvidenceDecision(
            DrillEvidenceVerdict.REJECTED, reason,
            scope_id=scope_id, generation=generation,
            checkpoint_sha256=digest)

    R = DrillEvidenceRejectReason
    if not _is_int(now) or now < 0:
        return reject(R.INVALID_NOW)
    if not _is_int(max_age_seconds) or max_age_seconds <= 0:
        return reject(R.INVALID_MAX_AGE)
    if (
        type(expected_scope_id) is not str or not expected_scope_id
        or not _is_int(expected_generation) or expected_generation < 1
        or not _is_digest(expected_checkpoint_sha256)
    ):
        return reject(R.INVALID_EXPECTED_BINDING)
    if not isinstance(report, RestoreDrillReport):
        return reject(R.MALFORMED_REPORT)
    if (
        type(report.accepted) is not bool
        or type(report.classification) is not str
        or type(report.errors) is not tuple
        or not all(type(e) is str for e in report.errors)
        or not _is_int(report.registry_unanchored)
        or not _is_int(report.lifecycle_unanchored)
        or report.registry_unanchored < 0
        or report.lifecycle_unanchored < 0
        or (report.completed_at is not None
            and (not _is_int(report.completed_at) or report.completed_at < 0))
        or (report.checkpoint_issued_at is not None
            and (not _is_int(report.checkpoint_issued_at)
                 or report.checkpoint_issued_at < 0))
    ):
        return reject(R.MALFORMED_REPORT)
    # Load-bearing: identity, not equality. True/0/None/"false" all reject.
    if report.production_restore is not False:
        return reject(R.PRODUCTION_RESTORE_NOT_FALSE)
    if report.accepted is not True or report.classification not in (
        "exact", "ahead",
    ) or report.errors:
        return reject(R.DRILL_NOT_SUCCESSFUL)
    if not _is_digest(report.registry_head_sha256) or not _is_digest(
        report.lifecycle_head_sha256
    ):
        return reject(R.INCOMPLETE_PAIR)
    if not _is_digest(report.checkpoint_sha256):
        return reject(R.INCOMPLETE_ANCHOR)
    if report.completed_at is None or report.checkpoint_issued_at is None:
        return reject(R.MALFORMED_REPORT)
    if report.completed_at < report.checkpoint_issued_at:
        return reject(R.MALFORMED_REPORT)
    if not hmac.compare_digest(
        report.checkpoint_sha256, expected_checkpoint_sha256
    ):
        return reject(R.DIGEST_MISMATCH)
    if type(report.scope_id) is not str or not hmac.compare_digest(
        report.scope_id, expected_scope_id
    ):
        return reject(R.SCOPE_MISMATCH)
    if not _is_int(report.generation) or report.generation != (
        expected_generation
    ):
        return reject(R.GENERATION_MISMATCH)
    if report.completed_at > now:
        return reject(R.FUTURE_DATED)
    if now - report.completed_at >= max_age_seconds:
        return reject(R.STALE)
    return DrillEvidenceDecision(
        DrillEvidenceVerdict.DRILL_EVIDENCE_FRESH, R.FRESH,
        scope_id=report.scope_id, generation=report.generation,
        checkpoint_sha256=report.checkpoint_sha256)
