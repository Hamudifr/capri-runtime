"""Log integrity & tamper-evident audit trails (S113): hash-chained
logs, Merkle-tree audit, retention, and replay detection.

A dependency-free reference model of the log-integrity layer,
encoded as tested primitives (stdlib only) so it can be trained
against offline.

Covers:
- Log entries: timestamped, sequenced log records
- Hash chains: each entry's hash includes the previous entry's hash
- Tamper detection: detecting modified, deleted, or inserted entries
- Merkle trees: aggregate root for batch verification
- Retention: retention policies and pruning
- Replay detection: detecting replayed entries (duplicate sequence
  or timestamp)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

__all__ = [
    "LogIntegrityError",
    "LogEntry",
    "HashChainLog",
    "ChainVerdict",
    "verify_chain",
    "MerkleNode",
    "MerkleTree",
    "MerkleVerdict",
    "RetentionPolicy",
    "LogStore",
    "ReplayVerdict",
    "detect_replay",
]


class LogIntegrityError(Exception):
    """Raised on invalid log-integrity inputs."""


def _hash(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


@dataclass
class LogEntry:
    """A single log entry."""

    sequence: int
    timestamp: float
    content: str
    entry_hash: str = ""

    def compute_hash(self, previous_hash: str = "") -> str:
        return _hash(str(self.sequence), str(self.timestamp),
                     self.content, previous_hash)

    def finalize(self, previous_hash: str = "") -> "LogEntry":
        self.entry_hash = self.compute_hash(previous_hash)
        return self


@dataclass
class HashChainLog:
    """An append-only hash-chained log."""

    entries: list[LogEntry] = field(default_factory=list)
    _last_hash: str = field(default="", init=False, repr=False)

    def append(self, timestamp: float, content: str) -> LogEntry:
        """Append an entry, chained to the previous one."""
        entry = LogEntry(len(self.entries) + 1, timestamp, content)
        entry.finalize(self._last_hash)
        self.entries.append(entry)
        self._last_hash = entry.entry_hash
        return entry

    @property
    def head_hash(self) -> str:
        return self._last_hash


@dataclass
class ChainVerdict:
    """Result of chain verification."""

    intact: bool
    break_at: int = 0      # sequence of first broken entry (0 = intact)


def verify_chain(log: HashChainLog) -> ChainVerdict:
    """Verify the hash chain of a log."""
    previous = ""
    for index, entry in enumerate(log.entries, start=1):
        if entry.entry_hash != entry.compute_hash(previous):
            return ChainVerdict(False, entry.sequence)
        previous = entry.entry_hash
    return ChainVerdict(True)


@dataclass
class MerkleNode:
    """A Merkle-tree node."""

    value: str
    left: "MerkleNode | None" = None
    right: "MerkleNode | None" = None


class MerkleTree:
    """A Merkle tree over log entry hashes."""

    def __init__(self, hashes: list[str]) -> None:
        if not hashes:
            raise LogIntegrityError("merkle tree needs at least one hash")
        leaves = [MerkleNode(h) for h in hashes]
        level = leaves
        while len(level) > 1:
            next_level: list[MerkleNode] = []
            for i in range(0, len(level), 2):
                if i + 1 < len(level):
                    node = MerkleNode(
                        _hash(level[i].value, level[i + 1].value),
                        level[i], level[i + 1])
                else:
                    node = MerkleNode(
                        _hash(level[i].value, level[i].value),
                        level[i], level[i])
                next_level.append(node)
            level = next_level
        self.root = level[0]
        self.leaf_count = len(hashes)

    @property
    def root_hash(self) -> str:
        return self.root.value


@dataclass
class MerkleVerdict:
    """Result of Merkle verification."""

    verified: bool
    reason: str


def verify_merkle(tree_root: str, hashes: list[str]) -> MerkleVerdict:
    """Verify that a set of hashes matches a Merkle root."""
    try:
        tree = MerkleTree(hashes)
    except LogIntegrityError as exc:
        return MerkleVerdict(False, str(exc))
    if tree.root_hash == tree_root:
        return MerkleVerdict(True, "root-matches")
    return MerkleVerdict(False, "root-mismatch")


@dataclass
class RetentionPolicy:
    """A log-retention policy."""

    name: str
    retain_days: int
    now: float = 0.0

    def expired(self, timestamp: float) -> bool:
        return (self.now - timestamp) > self.retain_days * 86400.0


@dataclass
class LogStore:
    """A log store with retention pruning."""

    entries: list[LogEntry] = field(default_factory=list)

    def add(self, entry: LogEntry) -> None:
        self.entries.append(entry)

    def prune(self, policy: RetentionPolicy) -> int:
        """Prune expired entries; returns the count removed."""
        kept = [e for e in self.entries if not policy.expired(e.timestamp)]
        removed = len(self.entries) - len(kept)
        self.entries = kept
        return removed


@dataclass
class ReplayVerdict:
    """Result of replay detection."""

    replay: bool
    reason: str


def detect_replay(entries: list[LogEntry]) -> ReplayVerdict:
    """Detect replayed entries: duplicate sequences or duplicate
    (sequence, hash) pairs."""
    seen_sequences: set[int] = set()
    seen_hashes: set[str] = set()
    for entry in entries:
        if entry.sequence in seen_sequences:
            return ReplayVerdict(True, f"duplicate-sequence:{entry.sequence}")
        if entry.entry_hash in seen_hashes:
            return ReplayVerdict(True, f"duplicate-hash:{entry.entry_hash[:8]}")
        seen_sequences.add(entry.sequence)
        seen_hashes.add(entry.entry_hash)
    return ReplayVerdict(False, "no-replay")
