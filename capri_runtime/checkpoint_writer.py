"""Checkpoint writer coordinator (Nexus phase 4, issue #246).

Host-composed generation-fenced append over the phase 2-3 contracts in
``audit_checkpoints``: cadence policy, idempotent timeout recovery, bounded
compare-and-swap retry, and explicit checkpoint health state, following the
sequence in ``docs/HOST_GATE_WIRING.md``.

Trust boundaries (unchanged): the host supplies the signer, verifier,
externally administered store, fencing lease, stream-position readers, and
pending-marker check. This module provisions no keys, opens no sockets,
reads no environment, and starts no scheduler thread: the host decides when
to call :meth:`CheckpointWriter.write_once` (cadence values are host policy,
there is no universal interval). ``InMemoryCheckpointStore`` remains a
process-local reference store, never an independent trust root.

Failure semantics fail closed:
- pending lifecycle markers, fencing-epoch regression, database-identity
  change, sequence rollback, or an unverifiable latest checkpoint block
  publication; nothing is appended;
- a compare-and-swap conflict discards the candidate, reloads the latest
  checkpoint, re-captures both positions under the fence, and retries a
  bounded number of times; a newer checkpoint is never overwritten;
- an ambiguous append failure (timeout/crash window) is reconciled by
  reading the store: if the intended generation landed, the write is
  reported ``recovered`` without appending another generation; otherwise
  health becomes ``reconciliation_required`` and the error propagates.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

from .audit_checkpoints import (
    CHECKPOINT_FORMAT_VERSION,
    CheckpointConflictError,
    CheckpointError,
    CompositeCheckpoint,
    LocalChainState,
    StoredCheckpoint,
    StreamPosition,
    previous_checkpoint_digest,
    sign_checkpoint,
    verify_checkpoint_history,
    verify_composite_checkpoint,
)


class CheckpointWriterError(CheckpointError):
    """Writer configuration, fencing, cadence, or reconciliation failure."""


@dataclass(frozen=True)
class CheckpointWriteResult:
    status: str  # written|recovered|skipped_no_advance|skipped_cadence|in_progress
    generation: int | None
    stored: StoredCheckpoint | None
    unanchored_registry: int
    unanchored_lifecycle: int


@dataclass(frozen=True)
class CheckpointHealth:
    status: str  # never_written|healthy|blocked|reconciliation_required
    last_generation: int | None
    last_written_at: int | None
    unanchored_registry: int | None
    unanchored_lifecycle: int | None
    last_error: str | None


def _require_non_negative_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or value != value or value in (float("inf"), float("-inf")) \
            or value < 0:
        raise CheckpointWriterError(f"{label} must be a finite number >= 0")
    return float(value)


class CheckpointWriter:
    """One host-fenced writer for one checkpoint scope. Not a scheduler."""

    def __init__(self, *, store, signer, verifier, scope_id,
                 registry_position: Callable[[], StreamPosition],
                 lifecycle_position: Callable[[], StreamPosition],
                 registry_anchor_head: Callable[[int], str | None] | None = None,
                 lifecycle_anchor_head: Callable[[int], str | None] | None = None,
                 fencing_epoch,
                 fence: Callable,
                 pending_markers: Callable[[], int] | None = None,
                 clock: Callable[[], float] = time.time,
                 min_interval_seconds: float = 0.0,
                 min_sequence_advance: int = 1,
                 max_cas_retries: int = 1):
        for label, obj, methods in (
                ("store", store, ("read_latest", "read_checkpoint",
                                  "append_if_generation")),
                ("signer", signer, ("sign",)),
                ("verifier", verifier, ("verify",))):
            if any(not callable(getattr(obj, m, None)) for m in methods):
                raise CheckpointWriterError(f"{label} does not implement its contract")
        if signer.algorithm != verifier.algorithm:
            raise CheckpointWriterError("signer/verifier algorithm mismatch")
        if not isinstance(scope_id, str) or not scope_id:
            raise CheckpointWriterError("scope_id is required")
        for label, fn in (("registry_position", registry_position),
                          ("lifecycle_position", lifecycle_position),
                          ("fence", fence), ("clock", clock)):
            if not callable(fn):
                raise CheckpointWriterError(f"{label} must be callable")
        for label, fn in (("registry_anchor_head", registry_anchor_head),
                          ("lifecycle_anchor_head", lifecycle_anchor_head)):
            if fn is not None and not callable(fn):
                raise CheckpointWriterError(f"{label} must be callable")
        if pending_markers is not None and not callable(pending_markers):
            raise CheckpointWriterError("pending_markers must be callable")
        if not callable(fencing_epoch):
            self._check_epoch(fencing_epoch)
        self._min_interval = _require_non_negative_number(
            min_interval_seconds, "min_interval_seconds")
        if isinstance(min_sequence_advance, bool) \
                or not isinstance(min_sequence_advance, int) \
                or min_sequence_advance < 1:
            raise CheckpointWriterError("min_sequence_advance must be an int >= 1")
        if isinstance(max_cas_retries, bool) \
                or not isinstance(max_cas_retries, int) \
                or not 0 <= max_cas_retries <= 3:
            raise CheckpointWriterError("max_cas_retries must be an int in [0, 3]")
        self._store = store
        self._signer = signer
        self._verifier = verifier
        self._scope = scope_id
        self._registry_position = registry_position
        self._lifecycle_position = lifecycle_position
        self._registry_anchor_head = registry_anchor_head
        self._lifecycle_anchor_head = lifecycle_anchor_head
        self._fencing_epoch = fencing_epoch
        self._fence = fence
        self._pending_markers = pending_markers
        self._clock = clock
        self._min_advance = min_sequence_advance
        self._max_retries = max_cas_retries
        self._lock = threading.Lock()
        self._health = CheckpointHealth("never_written", None, None,
                                        None, None, None)

    @staticmethod
    def _check_epoch(epoch):
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise CheckpointWriterError(
                "fencing_epoch must be an int >= 0 (host lease epoch)")
        return epoch

    def _epoch(self):
        epoch = self._fencing_epoch() if callable(self._fencing_epoch) \
            else self._fencing_epoch
        return self._check_epoch(epoch)

    def health(self) -> CheckpointHealth:
        return self._health

    def _set_health(self, status, stored, unanchored, error=None):
        self._health = CheckpointHealth(
            status=status,
            last_generation=stored.generation if stored else
            self._health.last_generation,
            last_written_at=stored.append_timestamp if stored else
            self._health.last_written_at,
            unanchored_registry=unanchored[0] if unanchored else None,
            unanchored_lifecycle=unanchored[1] if unanchored else None,
            last_error=error)

    def _capture(self):
        registry = self._registry_position()
        lifecycle = self._lifecycle_position()
        if not isinstance(registry, StreamPosition) \
                or not isinstance(lifecycle, StreamPosition):
            raise CheckpointWriterError(
                "position readers must return StreamPosition values")
        return registry, lifecycle

    def _verify_latest(self, latest):
        """Full history + signature verification before extending it."""
        history = []
        for generation in range(1, latest.generation + 1):
            stored = self._store.read_checkpoint(self._scope, generation)
            if stored is None:
                raise CheckpointWriterError(
                    "external checkpoint history has a generation gap")
            history.append(stored)
        if history[-1].signed.checkpoint != latest.signed.checkpoint:
            raise CheckpointWriterError(
                "external latest checkpoint is inconsistent with its history")
        verify_checkpoint_history(history, verifier=self._verifier,
                                  expected_scope=self._scope)

    @staticmethod
    def _check_against_latest(latest, registry, lifecycle, epoch):
        """Identity/rollback/fencing binding; returns unanchored tails."""
        if latest is None:
            return registry.sequence, lifecycle.sequence
        checkpoint = latest.signed.checkpoint
        if epoch < latest.fencing_epoch:
            raise CheckpointWriterError(
                "fencing epoch regressed below the latest checkpoint")
        unanchored = []
        for label, position, anchored in (
                ("registry", registry, checkpoint.registry),
                ("lifecycle", lifecycle, checkpoint.lifecycle)):
            if position.database_id != anchored.database_id \
                    or position.schema_version != anchored.schema_version:
                raise CheckpointWriterError(
                    f"{label} database identity changed; re-enrolment "
                    "requires a new checkpoint scope")
            if position.sequence < anchored.sequence:
                raise CheckpointWriterError(
                    f"{label} chain is rolled back behind the checkpoint")
            if position.sequence == anchored.sequence \
                    and position.head_sha256 != anchored.head_sha256:
                raise CheckpointWriterError(
                    f"{label} head at the checkpoint anchor differs")
            unanchored.append(position.sequence - anchored.sequence)
        return tuple(unanchored)

    def _verify_latest_against_local(self, latest, registry, lifecycle):
        """F1: verify prior anchor against advanced local chains.

        Anchor-aware readers supply the stored head at the latest
        checkpoint's anchor sequence. Missing reader/head or a divergent
        prefix fails closed before any successor is signed. Runs on every
        loop iteration, so a CAS reload re-verifies the new latest too.
        """
        if latest is None:
            return
        checkpoint = latest.signed.checkpoint
        states = {}
        for label, position, anchored, reader in (
                ("registry", registry, checkpoint.registry,
                 self._registry_anchor_head),
                ("lifecycle", lifecycle, checkpoint.lifecycle,
                 self._lifecycle_anchor_head)):
            head_at_anchor = None
            if position.sequence > anchored.sequence:
                if reader is None:
                    raise CheckpointWriterError(
                        f"{label} anchor-head reader is required to extend "
                        "an advanced chain; refusing unverified prefix")
                head_at_anchor = reader(anchored.sequence)
                if head_at_anchor is None:
                    raise CheckpointWriterError(
                        f"{label} head at the checkpoint anchor is "
                        "unavailable; refusing unverified prefix")
            states[label] = LocalChainState(
                position.schema_version, position.sequence,
                position.head_sha256, head_at_anchor=head_at_anchor)
        verify_composite_checkpoint(
            latest.signed, verifier=self._verifier,
            expected_scope=self._scope,
            registry=states["registry"], lifecycle=states["lifecycle"])

    def _landed(self, intended, registry, lifecycle):
        """Reconcile an ambiguous append by reading the external store."""
        latest = self._store.read_latest(self._scope)
        if latest is not None \
                and latest.signed.checkpoint == intended:
            return latest
        return None

    def write_once(self, *, force: bool = False) -> CheckpointWriteResult:
        """Attempt one fenced checkpoint publication (see module docstring).

        ``force`` bypasses cadence (interval/advance) but never the fence,
        pending-marker, identity, rollback, fencing, or verification gates,
        and never burns a generation when neither stream advanced.
        """
        if not self._lock.acquire(blocking=False):
            return CheckpointWriteResult("in_progress", None, None, 0, 0)
        try:
            with self._fence():
                return self._write_fenced(force=force)
        except CheckpointError as exc:
            if self._health.status != "reconciliation_required":
                self._set_health("blocked", None,
                                 (self._health.unanchored_registry or 0,
                                  self._health.unanchored_lifecycle or 0)
                                 if self._health.unanchored_registry
                                 is not None else None,
                                 error=type(exc).__name__)
            raise
        finally:
            self._lock.release()

    def _write_fenced(self, *, force):
        if self._pending_markers is not None:
            pending = self._pending_markers()
            if isinstance(pending, bool) or not isinstance(pending, int) \
                    or pending < 0:
                raise CheckpointWriterError(
                    "pending_markers must return an int >= 0")
            if pending:
                raise CheckpointWriterError(
                    "pending lifecycle-operation markers block publication")
        epoch = self._epoch()
        now = _require_non_negative_number(self._clock(), "clock")
        retries = 0
        while True:
            latest = self._store.read_latest(self._scope)
            if latest is not None:
                self._verify_latest(latest)
            registry, lifecycle = self._capture()
            unanchored = self._check_against_latest(
                latest, registry, lifecycle, epoch)
            self._verify_latest_against_local(latest, registry, lifecycle)
            if latest is not None and unanchored == (0, 0):
                self._set_health("healthy", latest, unanchored)
                return CheckpointWriteResult(
                    "skipped_no_advance", latest.generation, latest, 0, 0)
            if latest is not None and not force:
                advance = unanchored[0] + unanchored[1]
                elapsed = now - latest.append_timestamp
                if advance < self._min_advance \
                        or elapsed < self._min_interval:
                    self._set_health("healthy", latest, unanchored)
                    return CheckpointWriteResult(
                        "skipped_cadence", latest.generation, latest,
                        unanchored[0], unanchored[1])
            envelope = CompositeCheckpoint(
                format_version=CHECKPOINT_FORMAT_VERSION,
                scope_id=self._scope,
                generation=1 if latest is None else latest.generation + 1,
                previous_checkpoint_sha256=None if latest is None
                else previous_checkpoint_digest(latest),
                registry=registry,
                lifecycle=lifecycle,
                supervisor_fencing_epoch=epoch,
                key_id=self._signer.key_id,
                algorithm=self._signer.algorithm,
                issued_at=int(now))
            signed = sign_checkpoint(self._signer, envelope)
            expected = 0 if latest is None else latest.generation
            try:
                stored = self._store.append_if_generation(
                    self._scope, expected, epoch, signed)
            except CheckpointConflictError:
                landed = self._landed(envelope, registry, lifecycle)
                if landed is not None:
                    return self._finish("recovered", landed)
                if retries >= self._max_retries:
                    raise
                retries += 1
                continue  # discard candidate; reload + re-capture under fence
            except Exception as exc:
                landed = None
                try:
                    landed = self._landed(envelope, registry, lifecycle)
                except Exception:
                    landed = None
                if landed is not None:
                    return self._finish("recovered", landed)
                self._set_health("reconciliation_required", latest,
                                 unanchored, error=type(exc).__name__)
                raise CheckpointWriterError(
                    "checkpoint append outcome is ambiguous and the "
                    "intended generation did not land; reconcile before "
                    "retrying") from exc
            return self._finish("written", stored,
                                registry=registry, lifecycle=lifecycle)

    def _finish(self, status, stored, registry=None, lifecycle=None):
        """Read back and verify the external checkpoint before success."""
        readback = self._store.read_latest(self._scope)
        if readback is None \
                or readback.signed.checkpoint != stored.signed.checkpoint \
                or readback.generation != stored.generation:
            self._set_health("reconciliation_required", stored, (0, 0),
                             error="readback_mismatch")
            raise CheckpointWriterError(
                "external checkpoint readback does not match the append")
        checkpoint = stored.signed.checkpoint
        registry = registry or checkpoint.registry
        lifecycle = lifecycle or checkpoint.lifecycle
        verify_composite_checkpoint(
            stored.signed, verifier=self._verifier,
            expected_scope=self._scope,
            registry=LocalChainState(registry.schema_version,
                                     registry.sequence,
                                     registry.head_sha256),
            lifecycle=LocalChainState(lifecycle.schema_version,
                                      lifecycle.sequence,
                                      lifecycle.head_sha256),
            expected_fencing_epoch=checkpoint.supervisor_fencing_epoch)
        self._set_health("healthy", stored, (0, 0))
        return CheckpointWriteResult(status, stored.generation, stored, 0, 0)
