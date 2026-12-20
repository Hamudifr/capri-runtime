"""Read-only dry-run replication report (#19). No writes/network/secrets."""
from __future__ import annotations
import json
from .memory_replication_plan import plan_replication, plan_fingerprint
from .memory_replication_snapshot import snapshot_rows, SnapshotError
def replication_report(source_json: str, target_json: str) -> dict:
    try: src=json.loads(source_json); tgt=json.loads(target_json)
    except Exception as exc: raise SnapshotError(f"invalid export JSON: {exc}") from None
    plan=plan_replication(snapshot_rows(src),snapshot_rows(tgt))
    return {"counts":plan.counts(),"executable":plan.executable,"plan_fingerprint":plan_fingerprint(plan),
            "actions":[{"record_id":a.record_id,"kind":a.kind,"reason":a.reason} for a in plan.actions]}
