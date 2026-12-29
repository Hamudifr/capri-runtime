"""Replication plan simulator / convergence proof (#19).

Pure in-memory application of an approved plan to record-metadata sets:
no payloads, no I/O, no network, no executor. This is the safety case a
future replication executor needs -- an approved, conflict-free plan,
applied to the model, converges: re-planning afterwards yields all
``in_sync``, and applying the converged plan again is a no-op.

Fail-closed: conflicted plans and fingerprint mismatches are refused
(``verify_plan_approval``); inputs are never mutated.
"""
from __future__ import annotations

from dataclasses import dataclass

from .memory_replication_plan import (
    ReplicationPlan, ReplicationRecord, plan_replication,
    verify_plan_approval,
)


class ReplicationSimulationError(ValueError):
    """Plan refused: conflicted, unapproved, or inconsistent with inputs."""


@dataclass(frozen=True)
class SimulationResult:
    source: tuple[ReplicationRecord, ...]
    target: tuple[ReplicationRecord, ...]
    applied: int
    converged: bool
    replan_counts: dict


def _index(records, label):
    indexed = {}
    for record in records:
        if not isinstance(record, ReplicationRecord):
            raise ReplicationSimulationError(
                f"{label} entries must be ReplicationRecord values")
        if record.record_id in indexed:
            raise ReplicationSimulationError(
                f"{label}: duplicate record_id {record.record_id!r}")
        indexed[record.record_id] = record
    return indexed


def apply_plan_to_model(source, target, plan: ReplicationPlan,
                        *, approved_fingerprint: str) -> SimulationResult:
    """Apply an approved plan to in-memory metadata; prove convergence."""
    if not isinstance(plan, ReplicationPlan):
        raise ReplicationSimulationError("plan must be a ReplicationPlan")
    if plan.conflicts:
        raise ReplicationSimulationError(
            "conflicted plan must not be simulated as executable")
    if not verify_plan_approval(plan, approved_fingerprint):
        raise ReplicationSimulationError(
            "plan fingerprint does not match host approval")
    src = _index(tuple(source), "source")
    tgt = _index(tuple(target), "target")
    # The plan must be the plan for these inputs, not just any approved
    # plan: re-planning must reproduce it exactly.
    if plan_replication(tuple(src.values()), tuple(tgt.values())) != plan:
        raise ReplicationSimulationError(
            "plan does not match current source/target state; re-plan")
    applied = 0
    for action in plan.actions:
        if action.kind == "in_sync":
            continue
        applied += 1
        if action.kind in ("copy_to_target", "tombstone_to_target"):
            tgt[action.record_id] = src[action.record_id]
        elif action.kind in ("copy_to_source", "tombstone_to_source"):
            src[action.record_id] = tgt[action.record_id]
        else:  # pragma: no cover - planner emits only known kinds
            raise ReplicationSimulationError(
                f"unknown action kind {action.kind!r}")
    new_source = tuple(src[k] for k in sorted(src))
    new_target = tuple(tgt[k] for k in sorted(tgt))
    replan = plan_replication(new_source, new_target)
    converged = all(a.kind == "in_sync" for a in replan.actions)
    return SimulationResult(
        source=new_source, target=new_target, applied=applied,
        converged=converged, replan_counts=replan.counts())
