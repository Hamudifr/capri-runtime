"""Adapter: provider usage journal -> eval harness TaskRecords.

The real journal is ``SQLiteProviderUsageJournal``
(``capri_runtime/provider_usage_store.py``): append-only
``provider_usage_events`` rows with actual provider tokens and optional
host-bound ``agent_id``/``task_id`` attribution. It deliberately records
no task outcome and no task type, so those must be supplied by the host
as an outcomes mapping. Tasks without a supplied outcome are counted as
unresolved and excluded from success denominators -- never assigned an
invented success state, type, or token actual.

Malformed rows fail closed: counted by category, never silently dropped
into totals and never repaired into fake actuals. Unattributed rows
(missing agent/task) are counted separately.

Stdlib-only, read-only database access.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional
from urllib.parse import quote

from .eval_harness import TaskRecord

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_COLUMNS = {
    "input_tokens", "output_tokens", "total_tokens",
    "provider_latency_ms", "event_sha256", "agent_id", "task_id",
}


class EvalJournalError(Exception):
    """The usage journal could not be safely read."""


@dataclass(frozen=True)
class JournalLoadResult:
    records: tuple[TaskRecord, ...] = ()
    events_read: int = 0
    malformed_events: int = 0
    unattributed_events: int = 0
    unresolved_tasks: int = 0
    outcome_only_unattributed: int = 0
    # Reconciliation legibility: outcomes with no provider usage at all
    # (tokens stay None, never invented) and task_ids claimed by more
    # than one agent, where an outcome without agent_id cannot be
    # attributed without guessing.
    outcomes_without_usage: int = 0
    task_id_collisions: int = 0
    malformed_reasons: Mapping[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "events_read": self.events_read,
            "records": len(self.records),
            "malformed_events": self.malformed_events,
            "unattributed_events": self.unattributed_events,
            "unresolved_tasks": self.unresolved_tasks,
            "outcome_only_unattributed": self.outcome_only_unattributed,
            "outcomes_without_usage": self.outcomes_without_usage,
            "task_id_collisions": self.task_id_collisions,
            "malformed_reasons": dict(sorted(self.malformed_reasons.items())),
        }


def load_outcomes_json(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load host-supplied outcomes: {task_id: {success, task_type, ...}}."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvalJournalError(f"outcomes file unreadable: {exc}") from None
    if not isinstance(data, dict):
        raise EvalJournalError("outcomes must be a JSON object keyed by task_id")
    outcomes: dict[str, dict[str, Any]] = {}
    for task_id, outcome in data.items():
        if not isinstance(task_id, str) or not task_id:
            raise EvalJournalError("outcome task_id must be a non-empty string")
        if not isinstance(outcome, dict):
            raise EvalJournalError(f"outcome for {task_id!r} must be an object")
        outcomes[task_id] = outcome
    return outcomes


def _valid_outcome(outcome: Mapping[str, Any]) -> Optional[tuple[bool, str, Optional[int], Optional[str], Optional[str]]]:
    success = outcome.get("success")
    task_type = outcome.get("task_type")
    estimated = outcome.get("tokens_estimated")
    if not isinstance(success, bool):
        return None
    if not isinstance(task_type, str) or not task_type:
        return None
    if estimated is not None and (
        not isinstance(estimated, int) or isinstance(estimated, bool)
        or estimated < 0
    ):
        return None
    case_id = outcome.get("case_id")
    if case_id is not None and (not isinstance(case_id, str) or not case_id):
        return None
    agent_id = outcome.get("agent_id")
    if agent_id is not None and (not isinstance(agent_id, str) or not agent_id):
        return None
    return success, task_type, estimated, case_id, agent_id


def load_provider_usage_journal(
    db_path: str | Path,
    outcomes: Mapping[str, Mapping[str, Any]],
    *,
    default_agent_id: Optional[str] = None,
) -> JournalLoadResult:
    """Read journal events read-only and adapt resolved tasks.

    Actual tokens are the sum of provider-reported ``total_tokens`` per
    (agent_id, task_id). Duration is summed provider latency, or ``None``
    when any event lacks latency. Estimated tokens come only from the
    host-supplied outcome; absent stays unavailable.
    """
    path = Path(db_path)
    if not path.is_file():
        raise EvalJournalError(f"journal database not found: {path}")
    uri = f"file:{quote(str(path.resolve()))}?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as exc:
        raise EvalJournalError(f"journal database unreadable: {exc}") from None
    try:
        columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(provider_usage_events)"
            )
        }
        if not columns:
            raise EvalJournalError("provider_usage_events table missing")
        missing = _REQUIRED_COLUMNS - columns
        if missing:
            raise EvalJournalError(
                f"provider_usage_events missing columns: {sorted(missing)}"
            )
        # Cache detail is optional: older journals may lack the columns,
        # in which case cache stays None (unavailable, never invented).
        has_cache = {"cached_input_tokens", "cache_write_tokens"} <= columns
        cache_cols = (
            "cached_input_tokens, cache_write_tokens," if has_cache
            else "NULL, NULL,"
        )
        rows = connection.execute(
            "SELECT input_tokens, output_tokens, total_tokens,"
            f" {cache_cols}"
            " provider_latency_ms, event_sha256, agent_id, task_id"
            " FROM provider_usage_events ORDER BY rowid"
        ).fetchall()
    except sqlite3.Error as exc:
        raise EvalJournalError(f"journal read failed: {exc}") from None
    finally:
        connection.close()

    reasons: dict[str, int] = {}
    unattributed = 0
    groups: dict[tuple[str, str], dict[str, Any]] = {}

    def malformed(reason: str) -> None:
        reasons[reason] = reasons.get(reason, 0) + 1

    for (input_t, output_t, total_t, cached_t, write_t,
         latency, sha, agent_id, task_id) in rows:
        if not (isinstance(agent_id, str) and agent_id) or not (
            isinstance(task_id, str) and task_id
        ):
            unattributed += 1
            continue
        ints = (input_t, output_t, total_t)
        if any(
            not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in ints
        ):
            malformed("invalid_token_counts")
            continue
        if total_t != input_t + output_t:
            malformed("total_mismatch")
            continue
        if (cached_t is None) != (write_t is None) or (
            cached_t is not None
            and (not isinstance(cached_t, int) or isinstance(cached_t, bool)
                 or not isinstance(write_t, int) or isinstance(write_t, bool)
                 or cached_t < 0 or write_t < 0
                 or cached_t + write_t > input_t)
        ):
            malformed("invalid_cache_counts")
            continue
        if latency is not None and (
            not isinstance(latency, int) or isinstance(latency, bool)
            or latency < 0
        ):
            malformed("invalid_latency")
            continue
        group = groups.setdefault(
            (agent_id, task_id),
            {"tokens": 0, "latency_ms": 0, "latency_missing": False,
             "cached": 0, "cache_write": 0, "cache_missing": False,
             "evidence": []},
        )
        group["tokens"] += total_t
        if cached_t is None:
            group["cache_missing"] = True
        else:
            group["cached"] += cached_t
            group["cache_write"] += write_t
        if latency is None:
            group["latency_missing"] = True
        else:
            group["latency_ms"] += latency
        if isinstance(sha, str) and _SHA256_RE.match(sha):
            group["evidence"].append(sha)

    records: list[TaskRecord] = []
    unresolved = 0
    agents_by_task: dict[str, set[str]] = {}
    for agent_id, task_id in groups:
        agents_by_task.setdefault(task_id, set()).add(agent_id)
    colliding_tasks = {t for t, agents in agents_by_task.items()
                       if len(agents) > 1}
    task_id_collisions = 0
    for (agent_id, task_id), group in sorted(groups.items()):
        outcome = outcomes.get(task_id)
        parsed = _valid_outcome(outcome) if outcome is not None else None
        if parsed is None:
            unresolved += 1
            if outcome is not None:
                malformed("invalid_outcome")
            continue
        success, task_type, estimated, case_id, outcome_agent = parsed
        if task_id in colliding_tasks and outcome_agent is None:
            # Two agents share this task_id and the outcome names neither:
            # attributing it to both (or either) would invent evidence.
            unresolved += 1
            task_id_collisions += 1
            malformed("task_id_collision")
            continue
        if outcome_agent is not None and outcome_agent != agent_id:
            if task_id in colliding_tasks:
                unresolved += 1  # outcome belongs to the other agent
                continue
            raise EvalJournalError("outcome agent_id does not match usage agent_id")
        records.append(
            TaskRecord(
                agent_id=agent_id,
                task_id=task_id,
                task_type=task_type,
                success=success,
                duration_seconds=(
                    None if group["latency_missing"]
                    else group["latency_ms"] / 1000.0
                ),
                tokens_estimated=estimated,
                tokens_actual=group["tokens"],
                cached_input_tokens=(
                    None if group["cache_missing"] else group["cached"]
                ),
                cache_write_tokens=(
                    None if group["cache_missing"] else group["cache_write"]
                ),
                evidence=tuple(group["evidence"]),
                case_id=case_id,
            )
        )

    seen_tasks = {task_id for _, task_id in groups}
    outcome_only_unattributed = 0
    outcomes_without_usage = 0
    for task_id in sorted(outcomes):
        if task_id in seen_tasks:
            continue
        parsed = _valid_outcome(outcomes[task_id])
        if parsed is None:
            malformed("invalid_outcome")
            continue
        success, task_type, estimated, case_id, outcome_agent = parsed
        agent_id = outcome_agent or default_agent_id
        if outcome_agent and default_agent_id and outcome_agent != default_agent_id:
            raise EvalJournalError("outcome agent_id does not match host agent_id")
        if not agent_id:
            outcome_only_unattributed += 1
            outcomes_without_usage += 1
            continue
        outcomes_without_usage += 1
        records.append(TaskRecord(agent_id=agent_id, task_id=task_id, task_type=task_type, success=success, duration_seconds=None, tokens_estimated=estimated, tokens_actual=None, evidence=(), case_id=case_id))
    records.sort(key=lambda r: (r.agent_id, r.task_id))
    return JournalLoadResult(
        records=tuple(records),
        events_read=len(rows),
        malformed_events=sum(reasons.values()),
        unattributed_events=unattributed,
        unresolved_tasks=unresolved,
        outcome_only_unattributed=outcome_only_unattributed,
        outcomes_without_usage=outcomes_without_usage,
        task_id_collisions=task_id_collisions,
        malformed_reasons=reasons,
    )
