"""Bounded background-sync engine for local directory replication (#19).

Port of the operated sandbox engine (2026-12-20, 5 cycles: sync, noop,
incremental, conflict held, tombstone held). Invariants:

- Single-writer lease (flock, non-blocking): a concurrent cycle is
  skipped, never raced.
- Content-addressed: sha256 per file; unchanged files are noop, so
  cycles are idempotent.
- Three-way: the append-only journal records the last-synced hash. If
  the target diverged from the journal and the source changed, the file
  is conflict-held and never overwritten.
- Atomic writes (tmp + fsync + rename); journal is append-only JSONL.
- No network, no environment-selected backend, no deletion propagation
  (target-only files are tombstone-held, never removed).
- Nothing here schedules itself: a host/scheduler invokes ``cycle()``;
  this module never authorizes overwriting a divergent target.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path


class BackgroundSyncError(RuntimeError):
    """Sync refused; nothing was written."""


@dataclass(frozen=True)
class SyncCycleResult:
    cycle: int
    skipped_lease_held: bool = False
    synced: tuple[str, ...] = ()
    noop: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    tombstones_held: tuple[str, ...] = ()


@dataclass
class BackgroundSync:
    """One bounded sync engine over explicit source/target directories."""

    source: Path
    target: Path
    journal: Path
    lease: Path
    _cycle: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.source = Path(self.source)
        self.target = Path(self.target)
        self.journal = Path(self.journal)
        self.lease = Path(self.lease)
        if self.source.resolve() == self.target.resolve():
            raise BackgroundSyncError("source and target must differ")

    @staticmethod
    def _hash(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _last_synced(self) -> dict[str, str | None]:
        state: dict[str, str | None] = {}
        if self.journal.exists():
            for line in self.journal.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                entry = json.loads(line)
                if entry.get("op") in ("sync", "noop", "conflict-held"):
                    state[entry["file"]] = entry.get(
                        "synced_hash", state.get(entry["file"])
                    )
        return state

    def _log(self, entry: dict) -> None:
        with self.journal.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def cycle(self) -> SyncCycleResult:
        """Run one bounded cycle; skip if another writer holds the lease."""
        if not self.source.is_dir():
            raise BackgroundSyncError(f"source is not a directory: {self.source}")
        self.target.mkdir(parents=True, exist_ok=True)
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        self.lease.parent.mkdir(parents=True, exist_ok=True)
        self._cycle += 1
        number = self._cycle
        lease_handle = self.lease.open("w")
        try:
            try:
                fcntl.flock(lease_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return SyncCycleResult(cycle=number, skipped_lease_held=True)
            last = self._last_synced()
            synced: list[str] = []
            noop: list[str] = []
            conflicts: list[str] = []
            tombstones: list[str] = []
            for path in sorted(self.source.iterdir()):
                if not path.is_file() or path.is_symlink():
                    continue
                source_hash = self._hash(path)
                target_path = self.target / path.name
                target_hash = (
                    self._hash(target_path) if target_path.exists() else None
                )
                if target_hash == source_hash:
                    noop.append(path.name)
                    self._log(
                        {
                            "cycle": number,
                            "op": "noop",
                            "file": path.name,
                            "synced_hash": source_hash,
                        }
                    )
                    continue
                if target_hash is not None and last.get(path.name) not in (
                    None,
                    target_hash,
                ):
                    conflicts.append(path.name)
                    self._log(
                        {
                            "cycle": number,
                            "op": "conflict-held",
                            "file": path.name,
                            "synced_hash": last.get(path.name),
                            "source_hash": source_hash,
                            "target_hash": target_hash,
                        }
                    )
                    continue
                tmp = self.target / (path.name + ".tmp")
                tmp.write_bytes(path.read_bytes())
                with tmp.open("rb") as handle:
                    os.fsync(handle.fileno())
                tmp.rename(target_path)
                synced.append(path.name)
                self._log(
                    {
                        "cycle": number,
                        "op": "sync",
                        "file": path.name,
                        "synced_hash": source_hash,
                    }
                )
            for target_path in sorted(self.target.iterdir()):
                if (
                    target_path.is_file()
                    and not (self.source / target_path.name).exists()
                    and not target_path.name.endswith(".tmp")
                ):
                    tombstones.append(target_path.name)
                    self._log(
                        {
                            "cycle": number,
                            "op": "tombstone-held",
                            "file": target_path.name,
                        }
                    )
            return SyncCycleResult(
                cycle=number,
                synced=tuple(synced),
                noop=tuple(noop),
                conflicts=tuple(conflicts),
                tombstones_held=tuple(tombstones),
            )
        finally:
            try:
                fcntl.flock(lease_handle, fcntl.LOCK_UN)
            finally:
                lease_handle.close()
