"""Pure restore-pair validator for composite checkpoints (#246).

Implements the backup/restore rules in
docs/HOST_GATE_WIRING.md as a deterministic,
side-effect-free check: given the two restored stores' captured metadata
and the externally latest composite checkpoint, decide whether the pair is
one consistent fenced snapshot that may be trusted.

Fail-closed throughout: a missing store, mismatched capture identity, an
unfenced capture, pending-operation markers, database-ID or schema
mismatch, a backup behind its checkpoint anchor (stale/rollback), or an
unverifiable anchored prefix all reject. The caller must have verified the
checkpoint signature/freshness first (``verify_latest_checkpoint``); this
validator refuses to run on an unverified checkpoint rather than implying
authenticity it cannot establish. It never lowers the external generation
and never nominates a checkpoint from the databases themselves.
"""
from __future__ import annotations

from dataclasses import dataclass

from capri_runtime.audit_checkpoints import CompositeCheckpoint, StreamPosition


@dataclass(frozen=True)
class RestoreCandidate:
    """Captured metadata for one restored store."""

    position: StreamPosition
    capture_id: str
    fenced: bool
    head_at_anchor: str | None = None
    pending_operation_markers: tuple[str, ...] = ()


@dataclass(frozen=True)
class RestorePairResult:
    accepted: bool
    classification: str  # exact | ahead | rejected
    errors: tuple[str, ...]
    registry_unanchored: int = 0
    lifecycle_unanchored: int = 0


def _check_stream(label: str, candidate: RestoreCandidate,
                  anchor: StreamPosition, errors: list[str]) -> int:
    pos = candidate.position
    if pos.database_id != anchor.database_id:
        errors.append(f"{label}: database_id does not match checkpoint "
                      "(clone/re-enrolment required, never silent adoption)")
    if pos.schema_version != anchor.schema_version:
        errors.append(f"{label}: schema_version does not match checkpoint")
    if pos.sequence < anchor.sequence:
        errors.append(f"{label}: backup sequence {pos.sequence} is behind "
                      f"checkpoint anchor {anchor.sequence} (stale/rollback)")
        return 0
    if pos.sequence == anchor.sequence:
        if pos.head_sha256 != anchor.head_sha256:
            errors.append(f"{label}: head at checkpoint sequence differs")
        return 0
    # Ahead of the anchor: the anchored prefix must be provably intact.
    if candidate.head_at_anchor is None:
        errors.append(f"{label}: head_at_anchor unavailable; anchored prefix "
                      "of the unanchored tail cannot be verified")
    elif candidate.head_at_anchor != anchor.head_sha256:
        errors.append(f"{label}: head at checkpoint anchor differs "
                      "(anchored prefix tampered or mixed pair)")
    return pos.sequence - anchor.sequence


def validate_restore_pair(
    *,
    registry: RestoreCandidate | None,
    lifecycle: RestoreCandidate | None,
    checkpoint: CompositeCheckpoint,
    checkpoint_verified: bool,
) -> RestorePairResult:
    """Validate a restored registry+lifecycle pair against the checkpoint.

    Pure: reads only the supplied metadata, mutates nothing. Any error
    rejects the whole pair; there is no partial acceptance.
    """
    errors: list[str] = []
    if not checkpoint_verified:
        errors.append("checkpoint signature/freshness not verified by caller; "
                      "restore authenticity cannot be claimed")
    if not isinstance(checkpoint, CompositeCheckpoint):
        return RestorePairResult(False, "rejected",
                                 ("checkpoint must be a CompositeCheckpoint",))
    if registry is None or lifecycle is None:
        missing = [name for name, c in (("registry", registry), ("lifecycle", lifecycle))
                   if c is None]
        errors.append(f"missing restored store(s): {', '.join(missing)}")
        return RestorePairResult(False, "rejected", tuple(errors))
    for label, candidate in (("registry", registry), ("lifecycle", lifecycle)):
        if not isinstance(candidate, RestoreCandidate) or not isinstance(
                candidate.position, StreamPosition):
            errors.append(f"{label}: candidate must carry a StreamPosition")
            continue
        if type(candidate.capture_id) is not str or not candidate.capture_id:
            errors.append(f"{label}: capture_id missing")
        if candidate.fenced is not True:
            errors.append(f"{label}: capture was not taken under the exclusive host fence")
        if candidate.pending_operation_markers:
            errors.append(f"{label}: pending operation markers present: "
                          f"{sorted(candidate.pending_operation_markers)}")
    if errors:
        return RestorePairResult(False, "rejected", tuple(errors))
    if registry.capture_id != lifecycle.capture_id:
        errors.append("capture_id mismatch: mixed-time pair, not one fenced snapshot")
    if registry.position.database_id == lifecycle.position.database_id:
        errors.append("registry and lifecycle database_id are identical; "
                      "the pair is not two distinct stores")
    registry_unanchored = _check_stream("registry", registry, checkpoint.registry, errors)
    lifecycle_unanchored = _check_stream("lifecycle", lifecycle, checkpoint.lifecycle, errors)
    if errors:
        return RestorePairResult(False, "rejected", tuple(errors))
    classification = "exact" if registry_unanchored == lifecycle_unanchored == 0 else "ahead"
    return RestorePairResult(True, classification, (),
                             registry_unanchored, lifecycle_unanchored)
