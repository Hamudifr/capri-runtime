"""Provider-usage importer: provider export rows -> actual token usage.

Contract (from PROVIDER-USAGE.md 2026-12-20):
- Input JSONL or CSV rows: task_id, agent_id, provider, model,
  input_tokens, output_tokens, cache_read, cache_write, reasoning,
  timestamp, event_id (provider event id, required for dedupe).
- Reject estimates as actuals: any row flagged estimated/estimate, or with
  source != "provider" when source present, fails the whole import.
- Fail closed: malformed, unattributed (missing task/agent/provider/model/
  event_id/timestamp), negative/non-integer tokens, unknown fields.
- Dedupe by (task_id, provider, event_id): identical duplicate is dropped
  and counted; conflicting duplicate fails closed.
- tokens_per_verified_success computed ONLY when every outcome task has
  actual usage; otherwise None. Never backfill/invent.
Pure stdlib, no network, no env, no file writes.
"""
from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass

REQUIRED = ("task_id", "agent_id", "provider", "model", "event_id",
            "input_tokens", "output_tokens", "timestamp")
TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_read",
                "cache_write", "reasoning")
OPTIONAL = ("cache_read", "cache_write", "reasoning", "source", "estimated")
ALLOWED = set(REQUIRED) | set(OPTIONAL)


class UsageImportError(ValueError):
    pass


@dataclass(frozen=True)
class UsageRecord:
    task_id: str
    agent_id: str
    provider: str
    model: str
    event_id: str
    input_tokens: int
    output_tokens: int
    cache_read: int
    cache_write: int
    reasoning: int
    timestamp: str

    @property
    def total_tokens(self) -> int:
        # cache/reasoning are subsets reported separately by providers;
        # total = input + output only, to avoid double counting.
        return self.input_tokens + self.output_tokens


def _fail(msg: str) -> None:
    raise UsageImportError(msg)


def _token(value, field: str, row: int) -> int:
    if isinstance(value, bool):
        _fail(f"row {row}: {field} must be int")
    if isinstance(value, str):
        if not value.strip().isdigit():
            _fail(f"row {row}: {field} must be non-negative int")
        value = int(value)
    if not isinstance(value, int) or value < 0:
        _fail(f"row {row}: {field} must be non-negative int")
    return value


def _validate(raw, row: int) -> UsageRecord:
    if not isinstance(raw, dict):
        _fail(f"row {row}: not an object")
    unknown = set(raw) - ALLOWED
    if unknown:
        _fail(f"row {row}: unknown fields {sorted(unknown)}")
    if raw.get("estimated") in (True, "true", "True", 1):
        _fail(f"row {row}: estimated usage rejected as actual")
    if "source" in raw and raw["source"] != "provider":
        _fail(f"row {row}: source must be 'provider', got {raw['source']!r}")
    for field in REQUIRED:
        v = raw.get(field)
        if v is None or (isinstance(v, str) and not v.strip()):
            _fail(f"row {row}: missing/unattributed {field}")
    for field in ("task_id", "agent_id", "provider", "model", "event_id", "timestamp"):
        if not isinstance(raw[field], str):
            _fail(f"row {row}: {field} must be string")
    return UsageRecord(
        task_id=raw["task_id"], agent_id=raw["agent_id"],
        provider=raw["provider"], model=raw["model"],
        event_id=raw["event_id"], timestamp=raw["timestamp"],
        **{f: _token(raw.get(f, 0), f, row) for f in TOKEN_FIELDS},
    )


def parse_jsonl(text: str) -> list[UsageRecord]:
    records = []
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as e:
            _fail(f"row {i}: invalid JSON: {e.msg}")
        records.append(_validate(raw, i))
    return _dedupe(records)


def parse_csv(text: str) -> list[UsageRecord]:
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        _fail("csv: missing header")
    return _dedupe([_validate(dict(r), i) for i, r in enumerate(reader, 2)])


def _dedupe(records: list[UsageRecord]) -> list[UsageRecord]:
    seen: dict[tuple, UsageRecord] = {}
    out = []
    for r in records:
        key = (r.task_id, r.provider, r.event_id)
        if key in seen:
            if seen[key] != r:
                _fail(f"conflicting duplicate event {key}")
            continue
        seen[key] = r
        out.append(r)
    return out


def summarize(records: list[UsageRecord], outcomes: dict) -> dict:
    """outcomes: {task_id: {"success": bool, ...}} (eval-recording format)."""
    if not outcomes:
        return {"tasks": 0, "verified_successes": 0,
                "tokens_per_verified_success": None,
                "reason": "no outcomes"}
    by_task: dict[str, int] = {}
    for r in records:
        by_task[r.task_id] = by_task.get(r.task_id, 0) + r.total_tokens
    missing = [t for t in outcomes if t not in by_task]
    successes = sum(1 for o in outcomes.values() if o.get("success") is True)
    if missing:
        return {"tasks": len(outcomes), "verified_successes": successes,
                "tokens_per_verified_success": None,
                "reason": f"missing actual usage for {sorted(missing)}"}
    if successes == 0:
        return {"tasks": len(outcomes), "verified_successes": 0,
                "tokens_per_verified_success": None,
                "reason": "no verified successes"}
    # Failure-inclusive: tokens of ALL attempts / verified successes.
    total = sum(by_task[t] for t in outcomes)
    return {"tasks": len(outcomes), "verified_successes": successes,
            "total_tokens_all_attempts": total,
            "tokens_per_verified_success": total / successes,
            "reason": "all attempts have provider actuals"}
