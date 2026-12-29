"""Durable host-local checkpoint store (#246).

A file-backed implementation of the checkpoint-store contract so a manual
checkpoint survives the process that wrote it and a later restore drill can
verify the same history. One JSON file per scope inside a private (0700)
directory; rows are append-only by generation compare-and-swap under an
exclusive file lock, written atomically (temp file + fsync + rename +
directory fsync) with 0600 permissions.

Trust boundary, stated plainly: this is host-local durability, not an
independently administered store. A writer who can rewrite the directory
can rewrite history; signature verification and the digest export to a
second location (D2) are what make tampering detectable. Corrupt,
symlinked, world-readable, gapped, or duplicate-generation state fails
closed -- it is never repaired, truncated, or guessed at.
"""
from __future__ import annotations

import base64
import binascii
import fcntl
import hashlib
import json
import os
import re
import time
from pathlib import Path

from .audit_checkpoints import (
    CheckpointConflictError,
    CheckpointEnvelopeError,
    CompositeCheckpoint,
    SignedCheckpoint,
    StoredCheckpoint,
    previous_checkpoint_digest,
)

_SCOPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_ROW_KEYS = frozenset({
    "checkpoint", "signature_b64", "scope_id", "generation",
    "fencing_epoch", "append_timestamp",
})
_MAX_FILE_BYTES = 16 * 1024 * 1024


class FileCheckpointStore:
    """Append-only JSON checkpoint history, one private file per scope."""

    def __init__(self, directory, *, clock=None) -> None:
        self._dir = Path(directory)
        self._clock = clock if callable(clock) else time.time
        if self._dir.is_symlink():
            raise CheckpointEnvelopeError("checkpoint directory is a symlink")
        self._dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not self._dir.is_dir():
            raise CheckpointEnvelopeError("checkpoint directory is not a directory")
        if os.stat(self._dir).st_mode & 0o077:
            raise CheckpointEnvelopeError(
                "checkpoint directory must be private (0700)")

    # -- paths ---------------------------------------------------------
    def _path(self, scope_id: str) -> Path:
        if type(scope_id) is not str or not _SCOPE_RE.fullmatch(scope_id):
            raise CheckpointEnvelopeError("scope_id is invalid")
        name = hashlib.sha256(scope_id.encode()).hexdigest() + ".json"
        return self._dir / name

    # -- (de)serialization ---------------------------------------------
    @staticmethod
    def _row(stored: StoredCheckpoint) -> dict:
        return {
            "checkpoint": stored.signed.checkpoint.to_dict(),
            "signature_b64": base64.b64encode(
                stored.signed.signature).decode("ascii"),
            "scope_id": stored.scope_id,
            "generation": stored.generation,
            "fencing_epoch": stored.fencing_epoch,
            "append_timestamp": stored.append_timestamp,
        }

    @staticmethod
    def _stored(row: object, scope_id: str) -> StoredCheckpoint:
        if type(row) is not dict or set(row) != _ROW_KEYS:
            raise CheckpointEnvelopeError("checkpoint row is malformed")
        if row["scope_id"] != scope_id:
            raise CheckpointEnvelopeError("checkpoint row scope mismatch")
        try:
            signature = base64.b64decode(
                row["signature_b64"], validate=True)
        except (binascii.Error, TypeError, ValueError) as exc:
            raise CheckpointEnvelopeError(
                "checkpoint signature is not valid base64") from exc
        signed = SignedCheckpoint(
            CompositeCheckpoint.from_dict(row["checkpoint"]), signature)
        return StoredCheckpoint(
            signed=signed, scope_id=row["scope_id"],
            generation=row["generation"],
            fencing_epoch=row["fencing_epoch"],
            append_timestamp=row["append_timestamp"])

    def _read_all(self, scope_id: str) -> list[StoredCheckpoint]:
        path = self._path(scope_id)
        if path.is_symlink():
            raise CheckpointEnvelopeError("checkpoint file is a symlink")
        if not path.exists():
            return []
        if os.stat(path).st_mode & 0o077:
            raise CheckpointEnvelopeError(
                "checkpoint file must be private (0600)")
        raw = path.read_bytes()
        if len(raw) > _MAX_FILE_BYTES:
            raise CheckpointEnvelopeError("checkpoint file is oversize")
        try:
            payload = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise CheckpointEnvelopeError(
                "checkpoint file is corrupt") from exc
        if type(payload) is not list:
            raise CheckpointEnvelopeError("checkpoint file is corrupt")
        rows = [self._stored(row, scope_id) for row in payload]
        generations = [row.generation for row in rows]
        if generations != list(range(1, len(rows) + 1)):
            raise CheckpointEnvelopeError(
                "checkpoint history has a gap or duplicate generation")
        return rows

    def _write_all(self, scope_id: str,
                   rows: list[StoredCheckpoint]) -> None:
        path = self._path(scope_id)
        data = json.dumps([self._row(r) for r in rows],
                          sort_keys=True).encode()
        tmp = path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.fchmod(fd, 0o600)
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
        dir_fd = os.open(self._dir, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

    # -- store contract --------------------------------------------------
    def read_latest(self, scope_id: str) -> StoredCheckpoint | None:
        rows = self._read_all(scope_id)
        return rows[-1] if rows else None

    def read_checkpoint(self, scope_id: str,
                        generation: int) -> StoredCheckpoint | None:
        if type(generation) is not int or generation < 1:
            raise CheckpointEnvelopeError("generation is invalid")
        rows = self._read_all(scope_id)
        return rows[generation - 1] if generation <= len(rows) else None

    def append_if_generation(
        self, scope_id: str, expected_generation: int,
        expected_fencing_epoch: int, signed: SignedCheckpoint,
    ) -> StoredCheckpoint:
        if not isinstance(signed, SignedCheckpoint):
            raise CheckpointEnvelopeError("signed must be a SignedCheckpoint")
        checkpoint = signed.checkpoint
        if checkpoint.scope_id != scope_id:
            raise CheckpointEnvelopeError(
                "envelope scope does not match the store scope")
        if checkpoint.generation != expected_generation + 1:
            raise CheckpointConflictError(
                "envelope generation is not the next expected generation")
        if checkpoint.supervisor_fencing_epoch != expected_fencing_epoch:
            raise CheckpointConflictError(
                "envelope fencing epoch does not match the append request")
        lock_path = self._dir / ".lock"
        lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            rows = self._read_all(scope_id)
            current = rows[-1].generation if rows else 0
            if current != expected_generation:
                raise CheckpointConflictError(
                    "checkpoint generation compare-and-swap failed")
            if rows:
                previous = rows[-1]
                if checkpoint.supervisor_fencing_epoch < \
                        previous.fencing_epoch:
                    raise CheckpointConflictError(
                        "fencing epoch is older than the latest checkpoint")
                if checkpoint.previous_checkpoint_sha256 != \
                        previous_checkpoint_digest(previous):
                    raise CheckpointConflictError(
                        "previous-checkpoint digest does not match the store")
            elif checkpoint.previous_checkpoint_sha256 is not None:
                raise CheckpointConflictError(
                    "genesis checkpoint must not link a predecessor")
            stored = StoredCheckpoint(
                signed=signed, scope_id=scope_id,
                generation=checkpoint.generation,
                fencing_epoch=checkpoint.supervisor_fencing_epoch,
                append_timestamp=int(self._clock()))
            self._write_all(scope_id, rows + [stored])
            return stored
        finally:
            os.close(lock_fd)
