"""Provider -> replication planner snapshot adapter (#19). Read-only.

updated_at is microsecond epoch (pre-fix second-epoch fingerprints are
not comparable). Digest excludes created_at/status/updated_at by design.
Malformed exports fail closed with row/field named.
"""
from __future__ import annotations
import hashlib, json
from datetime import datetime
from .memory_replication_plan import ReplicationRecord, plan_replication
_PAYLOAD=("title","content","record_type","scope","sensitivity","source","confidence","retention","tags","expires_at","supersedes_id")
_MAX_ROWS=100_000
class SnapshotError(ValueError): pass
def _epoch(value,row):
    try: dt=datetime.fromisoformat(str(value).replace("Z","+00:00"))
    except Exception: raise SnapshotError(f"row {row}: invalid updated_at") from None
    if dt.tzinfo is None: raise SnapshotError(f"row {row}: naive updated_at rejected")
    return int(dt.timestamp()*1_000_000)
def snapshot_rows(rows):
    if not isinstance(rows,list): raise SnapshotError("export must be a JSON list")
    if len(rows)>_MAX_ROWS: raise SnapshotError(f"export exceeds {_MAX_ROWS} rows")
    out=[]
    for i,r in enumerate(rows):
        if not isinstance(r,dict): raise SnapshotError(f"row {i}: must be an object")
        for f in ("memory_id","updated_at"):
            if f not in r: raise SnapshotError(f"row {i}: missing {f}")
        if not isinstance(r["memory_id"],str) or not r["memory_id"]:
            raise SnapshotError(f"row {i}: invalid memory_id")
        payload={k:r.get(k) for k in _PAYLOAD}
        digest=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
        out.append(ReplicationRecord(record_id=r["memory_id"],updated_at=_epoch(r["updated_at"],i),payload_sha256=digest,status=r.get("status","active"),supersedes_id=r.get("supersedes_id")))
    return tuple(out)
def snapshot_provider(provider):
    try: rows=json.loads(provider.export_json())
    except Exception as exc: raise SnapshotError(f"export_json invalid: {exc}") from None
    return snapshot_rows(rows)
def plan_provider_replication(source,target):
    return plan_replication(snapshot_provider(source),snapshot_provider(target))
