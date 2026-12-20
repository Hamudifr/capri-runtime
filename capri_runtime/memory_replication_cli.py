"""Read-only dry-run replication CLI (#19).

Reads two provider export JSON files (lists of memory rows, the
``export_json`` shape), prints the deterministic replication plan as JSON,
and optionally verifies it against a host-approved
``--expected-fingerprint``. It never writes: no files created or modified,
no network, no background sync, no replication executor. Approval here
authorizes nothing by itself -- it is the binding a host checks before a
separately approved executor may act.

Exit codes: 0 = executable plan (and fingerprint matches, if given);
2 = plan has conflicts / not executable; 3 = expected-fingerprint
mismatch or malformed; 1 = input error (unreadable/malformed export).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .memory_replication_plan import (
    plan_fingerprint,
    plan_replication,
    verify_plan_approval,
)
from .memory_replication_snapshot import SnapshotError, snapshot_rows

_MAX_EXPORT_BYTES = 64 * 1024 * 1024


def _load_export(path: str, label: str):
    raw = Path(path).read_bytes()
    if len(raw) > _MAX_EXPORT_BYTES:
        raise SnapshotError(f"{label} export exceeds {_MAX_EXPORT_BYTES} bytes")
    try:
        rows = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise SnapshotError(f"{label}: invalid export JSON: {exc}") from None
    return snapshot_rows(rows)


def dry_run_report(source_path: str, target_path: str,
                   expected_fingerprint: Optional[str] = None) -> tuple[dict, int]:
    """Build the dry-run report and its exit code. Pure read-only."""
    plan = plan_replication(
        _load_export(source_path, "source"),
        _load_export(target_path, "target"),
    )
    fingerprint = plan_fingerprint(plan)
    report = {
        "dry_run": True,
        "counts": plan.counts(),
        "executable": plan.executable,
        "plan_fingerprint": fingerprint,
        "actions": [
            {"record_id": a.record_id, "kind": a.kind, "reason": a.reason}
            for a in plan.actions
        ],
    }
    if expected_fingerprint is not None:
        approved = verify_plan_approval(plan, expected_fingerprint)
        report["expected_fingerprint"] = expected_fingerprint
        report["approved"] = approved
        if not plan.executable:
            return report, 2
        return report, 0 if approved else 3
    return report, 0 if plan.executable else 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="memory_replication_cli",
        description="Read-only #19 replication dry-run: print the plan for "
                    "two provider export JSON files; writes nothing.")
    parser.add_argument("--source", required=True,
                        help="source provider export JSON path (read-only)")
    parser.add_argument("--target", required=True,
                        help="target provider export JSON path (read-only)")
    parser.add_argument("--expected-fingerprint", default=None,
                        help="host-approved plan fingerprint to verify "
                             "against (fail-closed; mismatch exits 3)")
    args = parser.parse_args(argv)
    try:
        report, code = dry_run_report(
            args.source, args.target, args.expected_fingerprint)
    except (SnapshotError, OSError) as exc:
        print(json.dumps({"dry_run": True, "error": str(exc)}),
              file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
