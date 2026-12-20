"""Read-only memory replication planner (#19).

Classifies what *would* need to move between two memory providers without
moving anything: no writes, no network, no background sync. This is the
decision surface for the open #19 replication question — a host can inspect
a deterministic plan (copies, tombstones, conflicts) before anyone builds
or enables an actual replication protocol.

Fail-closed rules mirror docs/RUNTIME.md:
equal-timestamp disagreement, divergent successors, duplicate IDs inside
one provider, and malformed records are conflicts, never silent choices.
Newest-wins is planned only when timestamps differ strictly.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass

_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_STATUSES = {"active", "archived", "deleted"}
_MAX_RECORDS = 100_000


@dataclass(frozen=True)
class ReplicationRecord:
    """One provider's view of a memory record (metadata only, no payload)."""

    record_id: str
    updated_at: int
    payload_sha256: str
    status: str = "active"
    supersedes_id: str | None = None


@dataclass(frozen=True)
class ReplicationAction:
    record_id: str
    kind: str  # copy_to_target | copy_to_source | tombstone_to_target |
    #            tombstone_to_source | in_sync | conflict
    reason: str


@dataclass(frozen=True)
class ReplicationPlan:
    actions: tuple[ReplicationAction, ...]

    @property
    def conflicts(self) -> tuple[ReplicationAction, ...]:
        return tuple(a for a in self.actions if a.kind == "conflict")

    @property
    def executable(self) -> bool:
        """A plan with any conflict must not be executed as-is."""
        return not self.conflicts

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for action in self.actions:
            out[action.kind] = out.get(action.kind, 0) + 1
        return dict(sorted(out.items()))


def _index(records, label: str, problems: dict[str, str]) -> dict[str, ReplicationRecord]:
    if len(records) > _MAX_RECORDS:
        raise ValueError(f"{label} exceeds {_MAX_RECORDS} records")
    indexed: dict[str, ReplicationRecord] = {}
    for record in records:
        if not isinstance(record, ReplicationRecord):
            raise TypeError(f"{label} entries must be ReplicationRecord values")
        rid = record.record_id
        if type(rid) is not str or not rid or len(rid) > 256:
            problems.setdefault(str(rid), f"{label}: invalid record_id")
            continue
        if rid in indexed:
            problems[rid] = f"{label}: duplicate record_id"
            continue
        if type(record.updated_at) is not int or record.updated_at < 0:
            problems[rid] = f"{label}: invalid updated_at"
            continue
        if type(record.payload_sha256) is not str or not _DIGEST_RE.fullmatch(record.payload_sha256):
            problems[rid] = f"{label}: payload_sha256 must be lowercase SHA-256 hex"
            continue
        if record.status not in _STATUSES:
            problems[rid] = f"{label}: unknown status {record.status!r}"
            continue
        indexed[rid] = record
    # Divergent successors: two active records superseding the same
    # predecessor inside one provider is a conflict, never a choice.
    successors: dict[str, list[str]] = {}
    for record in indexed.values():
        if record.supersedes_id and record.status == "active":
            successors.setdefault(record.supersedes_id, []).append(record.record_id)
    for predecessor, children in successors.items():
        if len(children) > 1:
            for child in children:
                problems[child] = f"{label}: divergent successors of {predecessor}"
    # Supersession cycles (including self-supersession) have no head and
    # must surface as conflicts, never be planned by timestamp.
    predecessor_of = {
        record.record_id: record.supersedes_id
        for record in indexed.values()
        if record.supersedes_id and record.status == "active"
    }
    for start in predecessor_of:
        seen: set[str] = set()
        node: str | None = start
        while node is not None and node in predecessor_of:
            if node in seen:
                problems.setdefault(
                    node, f"{label}: supersession cycle involving {node}")
                break
            seen.add(node)
            node = predecessor_of[node]
    return indexed


def plan_replication(source, target) -> ReplicationPlan:
    """Classify source/target record metadata into a deterministic plan.

    Pure and read-only. Identical records are ``in_sync``; a strictly newer
    revision plans a copy (or tombstone for ``deleted``) toward the older
    side; a record present on one side only plans a copy/tombstone toward
    the other; equal timestamps with different payload/status, malformed
    records, duplicates, and divergent successors are ``conflict``.
    """
    problems: dict[str, str] = {}
    src = _index(tuple(source), "source", problems)
    tgt = _index(tuple(target), "target", problems)
    actions: list[ReplicationAction] = []
    for rid in sorted(set(src) | set(tgt) | set(problems)):
        if rid in problems:
            actions.append(ReplicationAction(rid, "conflict", problems[rid]))
            continue
        s, t = src.get(rid), tgt.get(rid)
        if s is not None and t is not None:
            if (s.updated_at, s.payload_sha256, s.status) == (t.updated_at, t.payload_sha256, t.status):
                actions.append(ReplicationAction(rid, "in_sync", "identical revision on both providers"))
            elif s.updated_at == t.updated_at:
                actions.append(ReplicationAction(
                    rid, "conflict",
                    "equal updated_at with different payload/status; refusing to choose"))
            elif s.updated_at > t.updated_at:
                kind = "tombstone_to_target" if s.status == "deleted" else "copy_to_target"
                actions.append(ReplicationAction(rid, kind, "source revision is strictly newer"))
            else:
                kind = "tombstone_to_source" if t.status == "deleted" else "copy_to_source"
                actions.append(ReplicationAction(rid, kind, "target revision is strictly newer"))
        elif s is not None:
            kind = "tombstone_to_target" if s.status == "deleted" else "copy_to_target"
            actions.append(ReplicationAction(rid, kind, "present only on source"))
        else:
            assert t is not None
            kind = "tombstone_to_source" if t.status == "deleted" else "copy_to_source"
            actions.append(ReplicationAction(rid, kind, "present only on target"))
    return ReplicationPlan(actions=tuple(actions))


_PLAN_DOMAIN = "capri:memory-replication-plan:v1\0"


def plan_fingerprint(plan: ReplicationPlan) -> str:
    """Canonical SHA-256 fingerprint of a plan, for host approval binding.

    A host approves an exact plan by its fingerprint before any future
    replication executor may run it: if either provider changes after
    approval, re-planning yields a different fingerprint and the old
    approval no longer matches. Domain-separated canonical JSON over the
    sorted actions; deterministic for the same plan regardless of the
    input record order that produced it.
    """
    if not isinstance(plan, ReplicationPlan):
        raise TypeError("plan must be a ReplicationPlan")
    payload = {
        "actions": [
            {"record_id": a.record_id, "kind": a.kind, "reason": a.reason}
            for a in sorted(plan.actions,
                            key=lambda a: (a.record_id, a.kind, a.reason))
        ],
        "executable": plan.executable,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False)
    return hashlib.sha256(
        (_PLAN_DOMAIN + canonical).encode("utf-8")).hexdigest()


def verify_plan_approval(plan: ReplicationPlan, fingerprint: object) -> bool:
    """Fail-closed approval check: exact fingerprint, conflict-free plan.

    A plan with conflicts is never approvable, even with a matching
    fingerprint; a malformed or mismatched fingerprint never approves.
    This authorizes nothing by itself -- it is the binding a host checks
    before a separately approved executor acts.
    """
    if not isinstance(plan, ReplicationPlan) or not plan.executable:
        return False
    if type(fingerprint) is not str or not _DIGEST_RE.fullmatch(fingerprint):
        return False
    return hmac.compare_digest(plan_fingerprint(plan), fingerprint)
