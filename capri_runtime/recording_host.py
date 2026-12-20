"""Local recording host CLI: explicit opt-in eval journal composition.

Nothing records by default and nothing reads the environment. A host
operator explicitly passes a journal database, an outcomes file, and an
agent identity on every invocation:

    python -m capri_runtime.recording_host --db capri.db \
        --outcomes outcomes.json --agent capri-muse \
        record-task --task-id t1 --task-type merge --success \
        --provider openai --model m --response-id r1 \
        --input-tokens 100 --output-tokens 50

    python -m capri_runtime.recording_host --db capri.db \
        --outcomes outcomes.json --agent capri-muse summary

Actual tokens come only from provider-reported usage the operator
supplies; absent usage stays unavailable (None), never invented.
Stdlib-only, no network.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .eval_harness import reliability, summarize_tasks
from .eval_journal import load_outcomes_json, load_provider_usage_journal
from .eval_recording import EvalRecorder
from .orchestration import ProviderUsage
from .provider_usage_store import SQLiteProviderUsageJournal
from .tasks import SQLiteTaskStore


def _recorder(db: str, outcomes: str, agent: str) -> EvalRecorder:
    store = SQLiteTaskStore(db)
    journal = SQLiteProviderUsageJournal(store)
    return EvalRecorder(journal, outcomes, agent_id=agent)


def _record_task(args: argparse.Namespace) -> int:
    recorder = _recorder(args.db, args.outcomes, args.agent)
    usage = None
    if getattr(args, "outcome_only", False) and any(
            v is not None for v in (args.response_id, args.provider,
                                    args.model, args.input_tokens,
                                    args.output_tokens, args.latency_ms,
                                    args.tokens_estimated)):
        raise ValueError(
            "--outcome-only refuses usage/estimate args; tokens stay null")
    if args.response_id is not None:
        if args.provider is None or args.model is None:
            raise ValueError("--provider and --model required with --response-id")
        if args.input_tokens is None or args.output_tokens is None:
            raise ValueError(
                "--input-tokens and --output-tokens required with --response-id"
            )
        usage = ProviderUsage(
            provider=args.provider,
            model=args.model,
            response_id=args.response_id,
            input_tokens=args.input_tokens,
            output_tokens=args.output_tokens,
            total_tokens=args.input_tokens + args.output_tokens,
            provider_latency_ms=args.latency_ms,
        )
    try:
        with recorder.task(
            args.task_id, args.task_type, tokens_estimated=args.tokens_estimated,
            case_id=args.case_id
        ):
            if usage is not None:
                recorder.usage_observer(args.session, args.principal, usage)
            if not args.success:
                raise RuntimeError("task recorded as failed by operator")
    except RuntimeError:
        if args.success:
            raise
    print(json.dumps({"recorded": args.task_id, "success": args.success,
                      "outcome_only": bool(getattr(args, "outcome_only", False)),
                      "tokens": None if getattr(args, "outcome_only", False)
                      else "provider_reported_or_unavailable"}))
    return 0


def _summary(args: argparse.Namespace) -> int:
    outcomes = (
        load_outcomes_json(args.outcomes) if Path(args.outcomes).is_file() else {}
    )
    _recorder(args.db, args.outcomes, args.agent)
    result = load_provider_usage_journal(args.db, outcomes, default_agent_id=args.agent)
    records = result.records
    events = result.events_read
    unresolved = result.unresolved_tasks
    print(
        json.dumps(
            {
                "events_read": events,
                "unresolved_tasks": unresolved,
                "outcome_only_unattributed": result.outcome_only_unattributed,
                "summary": summarize_tasks(records),
                "reliability": reliability(records),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="recording_host",
        description="Local opt-in eval recording host (no env, no network)",
    )
    parser.add_argument("--db", required=True, help="journal SQLite database path")
    parser.add_argument("--outcomes", required=True, help="outcomes JSON path")
    parser.add_argument("--agent", required=True, help="recording agent identity")
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record-task", help="record one task outcome (+usage)")
    rec.add_argument("--task-id", required=True)
    rec.add_argument("--task-type", required=True)
    rec.add_argument("--success", action=argparse.BooleanOptionalAction, default=True)
    rec.add_argument("--tokens-estimated", type=int, default=None)
    rec.add_argument("--case-id", default=None, help="repeated-trial case for pass^k")
    rec.add_argument("--outcome-only", action="store_true",
                     help="D4: record outcome only; tokens stay null")
    rec.add_argument("--session", default="local")
    rec.add_argument("--principal", default="operator")
    rec.add_argument("--provider", default=None)
    rec.add_argument("--model", default=None)
    rec.add_argument("--response-id", default=None)
    rec.add_argument("--input-tokens", type=int, default=None)
    rec.add_argument("--output-tokens", type=int, default=None)
    rec.add_argument("--latency-ms", type=int, default=None)
    rec.set_defaults(func=_record_task)

    summ = sub.add_parser("summary", help="summarize recorded journal + outcomes")
    summ.set_defaults(func=_summary)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:  # fail closed with a plain message, no traceback
        print(f"recording_host: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
