"""Recommended host decisions D1-D4 wired fail-closed (#19 + #246).

D1 manual/on-demand checkpoint only, single writer under a host lease.
D2 HMAC key supplied by the host (explicit env-var name or injected
mapping); checkpoints export digest-only to a second location.
D3 read-only memory sync first; writes stay approval-gated elsewhere.
D4 outcome-only recording lives in ``recording_host --outcome-only``.

Nothing here schedules, backgrounds, or authorizes: a manual call with a
``HOST_GATE_READY`` decision is the only path to ``write_once``, and the
gate decision itself still never authorizes a write or restore.
"""
from __future__ import annotations

import fcntl
import os
import re
import threading
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Mapping

from .audit_checkpoints import (
    HmacCheckpointSigner,
    HmacCheckpointVerifier,
    previous_checkpoint_digest,
)
from .checkpoint_host_policy import CheckpointHostPolicy
from .checkpoint_writer import CheckpointWriterError
from .host_gate import HostGateDecision, HostGateVerdict

_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,127}$")


class HostGateWiringError(CheckpointWriterError):
    """Manual host wiring refused; nothing was written."""


@dataclass(frozen=True)
class ManualCheckpointResult:
    status: str
    generation: int | None
    digest_export: dict | None
    export_status: str  # exported|not_configured|no_stored_checkpoint|failed


def hmac_pair_from_env(env_var: str, key_id: str, *,
                       environ: Mapping[str, str] | None = None):
    """Build signer+verifier from one explicitly named host env var.

    The name is host-chosen (never a default), the value is never logged
    or returned, and short/missing keys fail closed.
    """
    if type(env_var) is not str or not _ENV_NAME_RE.match(env_var):
        raise HostGateWiringError("env var name must be explicit UPPER_SNAKE")
    source = os.environ if environ is None else environ
    value = source.get(env_var)
    if type(value) is not str or len(value.encode("utf-8")) < 32:
        raise HostGateWiringError(
            f"{env_var} must hold an HMAC key of at least 32 bytes")
    key = value.encode("utf-8")
    return HmacCheckpointSigner(key, key_id), HmacCheckpointVerifier(key, key_id)


def digest_export_payload(stored) -> dict:
    """Digest-only second-location export; never key or signature."""
    checkpoint = stored.signed.checkpoint
    return {
        "scope_id": stored.scope_id,
        "generation": stored.generation,
        "checkpoint_sha256": previous_checkpoint_digest(stored),
        "key_id": checkpoint.key_id,
        "algorithm": checkpoint.algorithm,
        "issued_at": checkpoint.issued_at,
    }


class FileLease:
    """Exclusive POSIX file lease, reentrant for the holding thread.

    The manual host lease and the writer fence are nested by design; if
    both flock the same path through separate descriptors they deadlock
    (observed in the first real drill, 2026-12-20). Use one FileLease
    instance -- or two instances on the same path in the same thread --
    for both roles: nested entry by the holder is counted, other
    threads/processes still block on flock.
    """

    _registry: dict = {}
    _registry_lock = threading.Lock()

    def __init__(self, path) -> None:
        self._path = Path(path)
        if self._path.is_symlink():
            raise HostGateWiringError("lease path is a symlink")
        self._key = None

    def __enter__(self):
        key = (str(self._path.resolve()), threading.get_ident())
        with FileLease._registry_lock:
            entry = FileLease._registry.get(key)
            if entry is not None:
                entry[1] += 1
                self._key = key
                return self
        fd = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except BaseException:
            os.close(fd)
            raise
        with FileLease._registry_lock:
            FileLease._registry[key] = [fd, 1]
        self._key = key
        return self

    def __exit__(self, *exc):
        with FileLease._registry_lock:
            entry = FileLease._registry.get(self._key)
            if entry is None:
                return False
            entry[1] -= 1
            if entry[1] > 0:
                return False
            del FileLease._registry[self._key]
            fd = entry[0]
        os.close(fd)  # closing releases the flock
        return False


class ManualCheckpointHost:
    """D1+D2: one manual, gated, lease-held checkpoint write."""

    def __init__(self, policy: CheckpointHostPolicy, *, lease, expected_scope_id: str,
                 digest_export: Callable[[dict], None] | None = None):
        if not isinstance(policy, CheckpointHostPolicy) \
                or policy.mode != "checkpointed":
            raise HostGateWiringError(
                "manual checkpoint host requires checkpointed policy")
        if not (hasattr(lease, "__enter__") and hasattr(lease, "__exit__")):
            raise HostGateWiringError("lease must be a context manager")
        if digest_export is not None and not callable(digest_export):
            raise HostGateWiringError("digest_export must be callable")
        if type(expected_scope_id) is not str or not expected_scope_id:
            raise HostGateWiringError("expected_scope_id is required")
        self._expected_scope_id = expected_scope_id
        self._policy = policy
        self._lease = lease
        self._digest_export = digest_export

    def write_once(self, gate: HostGateDecision) -> ManualCheckpointResult:
        if not isinstance(gate, HostGateDecision) \
                or gate.verdict is not HostGateVerdict.HOST_GATE_READY:
            raise HostGateWiringError(
                "checkpoint write requires HOST_GATE_READY; nothing written")
        if gate.drill_scope_id != self._expected_scope_id:
            raise HostGateWiringError(
                "gate scope does not match host scope; nothing written")
        with self._lease:
            result = self._policy.write_once()
            stored = result.stored
            if stored is None:
                return ManualCheckpointResult(
                    result.status, result.generation, None,
                    "no_stored_checkpoint")
            if gate.drill_scope_id and stored.scope_id != gate.drill_scope_id:
                raise HostGateWiringError(
                    "stored checkpoint scope does not match gate scope")
            payload = digest_export_payload(stored)
            if self._digest_export is None:
                return ManualCheckpointResult(
                    result.status, result.generation, payload,
                    "not_configured")
            try:
                self._digest_export(dict(payload))
            except Exception:
                # Checkpoint landed; export failure is reported, never
                # disguised as success or rolled back silently.
                return ManualCheckpointResult(
                    result.status, result.generation, payload, "failed")
            return ManualCheckpointResult(
                result.status, result.generation, payload, "exported")


class ReadOnlyMemorySync:
    """D3: read-only sync surface; every write path refuses."""

    _READS = ("get", "search", "search_active", "domain_events",
              "export_json")
    _WRITES = ("create", "correct", "reconcile_correction", "archive",
               "delete", "expire")

    def __init__(self, adapter):
        for name in self._READS:
            if not callable(getattr(adapter, name, None)):
                raise HostGateWiringError(f"adapter lacks read method {name}")
        self._adapter = adapter

    def __getattr__(self, name):
        if name in ReadOnlyMemorySync._WRITES:
            def refuse(*args, **kwargs):
                raise PermissionError(
                    "read-only sync: writes require approval-gated path")
            return refuse
        if name in ReadOnlyMemorySync._READS:
            return getattr(self._adapter, name)
        raise AttributeError(name)
