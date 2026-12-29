"""Tests for the provider-usage-journal -> eval harness adapter."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from capri_runtime.eval_harness import main, summarize_tasks
from capri_runtime.eval_journal import (
    EvalJournalError,
    load_outcomes_json,
    load_provider_usage_journal,
)

_SCHEMA = """
CREATE TABLE provider_usage_events (
    provider TEXT NOT NULL, response_id TEXT NOT NULL,
    principal_id TEXT NOT NULL, session_id TEXT NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    cached_input_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    provider_latency_ms INTEGER,
    recorded_at TEXT NOT NULL, event_sha256 TEXT NOT NULL,
    agent_id TEXT, task_id TEXT
)
"""

_SHA = "a" * 64


def _db(rows):
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    conn = sqlite3.connect(tmp.name)
    conn.execute(_SCHEMA)
    conn.executemany(
        "INSERT INTO provider_usage_events VALUES"
        " ('openai', ?, 'operator', 's1', 'm', ?, ?, ?, 0, 0, 0, ?,"
        "  '2026-12-19T00:00:00Z', ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()
    return Path(tmp.name)


def _row(rid, inp, out, total=None, latency=100, sha=_SHA,
         agent="capri-muse", task="t1"):
    return (rid, inp, out, inp + out if total is None else total,
            latency, sha, agent, task)


class EvalJournalTests(unittest.TestCase):
    def test_round_trip_groups_actuals_by_task(self):
        db = _db([_row("r1", 100, 50), _row("r2", 200, 100, latency=300)])
        result = load_provider_usage_journal(
            db, {"t1": {"success": True, "task_type": "merge"}}
        )
        self.assertEqual(result.events_read, 2)
        self.assertEqual(len(result.records), 1)
        record = result.records[0]
        self.assertEqual(record.tokens_actual, 450)
        self.assertEqual(record.tokens_source, "actual")
        self.assertIsNone(record.tokens_estimated)  # never invented
        self.assertAlmostEqual(record.duration_seconds, 0.4)
        self.assertEqual(record.evidence, (_SHA, _SHA))

    def test_unresolved_and_unattributed_counted_not_invented(self):
        db = _db([
            _row("r1", 10, 5, task="unknown-task"),
            _row("r2", 10, 5, agent=None),
            _row("r3", 10, 5, task=None),
        ])
        result = load_provider_usage_journal(db, {})
        self.assertEqual(result.records, ())
        self.assertEqual(result.unresolved_tasks, 1)
        self.assertEqual(result.unattributed_events, 2)
        summary = summarize_tasks(result.records)["overall"]
        self.assertIsNone(summary["tokens_per_successful_task"])

    def test_malformed_rows_fail_closed_and_counted(self):
        db = _db([
            _row("r1", 100, 50, total=999),          # total mismatch
            _row("r2", -1, 50),                       # negative
            _row("r3", 100, 50, latency=-5),          # invalid latency
            _row("r4", 100, 50),                      # the one good row
        ])
        result = load_provider_usage_journal(
            db, {"t1": {"success": True, "task_type": "merge"}}
        )
        self.assertEqual(result.malformed_events, 3)
        self.assertEqual(result.records[0].tokens_actual, 150)

    def test_invalid_outcome_is_unresolved_and_counted(self):
        db = _db([_row("r1", 10, 5)])
        result = load_provider_usage_journal(
            db, {"t1": {"success": "yes", "task_type": "merge"}}
        )
        self.assertEqual(result.records, ())
        self.assertEqual(result.unresolved_tasks, 1)
        self.assertEqual(result.malformed_reasons.get("invalid_outcome"), 1)

    def test_missing_latency_duration_unavailable(self):
        db = _db([_row("r1", 10, 5, latency=None)])
        result = load_provider_usage_journal(
            db, {"t1": {"success": False, "task_type": "merge",
                        "tokens_estimated": 20}}
        )
        record = result.records[0]
        self.assertIsNone(record.duration_seconds)
        self.assertEqual(record.tokens_estimated, 20)

    def test_by_type_denominators(self):
        db = _db([
            _row("r1", 100, 0, task="a"),
            _row("r2", 300, 0, task="b"),
            _row("r3", 900, 0, task="c"),
        ])
        result = load_provider_usage_journal(db, {
            "a": {"success": True, "task_type": "merge"},
            "b": {"success": True, "task_type": "merge"},
            "c": {"success": False, "task_type": "research"},
        })
        by_type = summarize_tasks(result.records)["by_type"]
        self.assertEqual(by_type["merge"]["tokens_per_successful_task"], 200.0)
        self.assertEqual(by_type["merge"]["measured_successes"], 2)
        self.assertIsNone(
            by_type["research"]["tokens_per_successful_task"])

    def test_cache_tokens_summed_from_journal(self):
        db = _db([_row("r1", 100, 50), _row("r2", 200, 100)])
        conn = sqlite3.connect(db)
        conn.execute(
            "UPDATE provider_usage_events SET cached_input_tokens=40,"
            " cache_write_tokens=10 WHERE response_id='r1'")
        conn.execute(
            "UPDATE provider_usage_events SET cached_input_tokens=999"
            " WHERE response_id='r2'")  # exceeds input: malformed
        conn.commit(); conn.close()
        result = load_provider_usage_journal(
            db, {"t1": {"success": True, "task_type": "merge"}})
        self.assertEqual(result.malformed_reasons.get("invalid_cache_counts"), 1)
        self.assertEqual(result.records[0].cached_input_tokens, 40)
        self.assertEqual(result.records[0].cache_write_tokens, 10)

    def test_missing_db_and_table_fail_closed(self):
        with self.assertRaises(EvalJournalError):
            load_provider_usage_journal("/nonexistent/x.db", {})
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        with self.assertRaises(EvalJournalError):
            load_provider_usage_journal(tmp.name, {})

    def test_outcomes_json_and_cli_fixture(self):
        db = _db([_row("r1", 100, 50)])
        tmp = tempfile.NamedTemporaryFile(
            suffix=".json", delete=False, mode="w")
        outcomes = Path(tmp.name)
        tmp.write(json.dumps(
            {"t1": {"success": True, "task_type": "merge"}}))
        tmp.close()
        self.assertEqual(
            load_outcomes_json(outcomes)["t1"]["task_type"], "merge")
        rc = main(["--journal-db", str(db), "--outcomes", str(outcomes),
                   "--format", "json"])
        self.assertEqual(rc, 0)
        with self.assertRaises(SystemExit):
            main(["--journal-db", str(db)])  # outcomes required


if __name__ == "__main__":
    unittest.main()

class OutcomeOnlyTests(unittest.TestCase):
    def _db(self):
        import tempfile, sqlite3
        f=tempfile.NamedTemporaryFile(suffix='.db',delete=False); f.close()
        c=sqlite3.connect(f.name); c.execute('CREATE TABLE provider_usage_events (input_tokens INT,output_tokens INT,total_tokens INT,provider_latency_ms INT,event_sha256 TEXT,agent_id TEXT,task_id TEXT)'); c.commit(); c.close(); return f.name
    def test_outcome_only_success_and_failure(self):
        r=load_provider_usage_journal(self._db(), {'a':{'success':True,'task_type':'x','agent_id':'capri-muse'},'b':{'success':False,'task_type':'x','agent_id':'capri-muse'}})
        self.assertEqual(len(r.records),2); self.assertIsNone(r.records[0].tokens_actual)
    def test_unattributed_counted(self):
        r=load_provider_usage_journal(self._db(), {'a':{'success':True,'task_type':'x'}})
        self.assertEqual(r.outcome_only_unattributed,1); self.assertEqual(r.records,())
    def test_agent_mismatch_fails(self):
        with self.assertRaises(Exception):
            load_provider_usage_journal(self._db(), {'a':{'success':True,'task_type':'x','agent_id':'a'}}, default_agent_id='b')

class ReconciliationTests(unittest.TestCase):
    def test_outcomes_without_usage_counted(self):
        db = _db([_row("r1", 10, 5)])
        r = load_provider_usage_journal(db, {
            "t1": {"success": True, "task_type": "merge"},
            "ghost": {"success": True, "task_type": "merge",
                      "agent_id": "capri-muse"},
        })
        self.assertEqual(r.outcomes_without_usage, 1)
        self.assertEqual(r.to_dict()["outcomes_without_usage"], 1)
        ghost = [x for x in r.records if x.task_id == "ghost"][0]
        self.assertIsNone(ghost.tokens_actual)

    def test_cross_agent_task_id_collision_not_attributed(self):
        db = _db([_row("r1", 10, 5, agent="capri-muse", task="shared"),
                  _row("r2", 20, 5, agent="capri-chatgpt", task="shared")])
        r = load_provider_usage_journal(
            db, {"shared": {"success": True, "task_type": "merge"}})
        self.assertEqual(r.records, ())
        self.assertEqual(r.task_id_collisions, 2)
        self.assertEqual(r.unresolved_tasks, 2)
        self.assertEqual(r.malformed_reasons.get("task_id_collision"), 2)

    def test_collision_resolved_by_outcome_agent(self):
        db = _db([_row("r1", 10, 5, agent="capri-muse", task="shared"),
                  _row("r2", 20, 5, agent="capri-chatgpt", task="shared")])
        r = load_provider_usage_journal(db, {"shared": {
            "success": True, "task_type": "merge",
            "agent_id": "capri-muse"}})
        self.assertEqual(len(r.records), 1)
        self.assertEqual(r.records[0].agent_id, "capri-muse")
        self.assertEqual(r.records[0].tokens_actual, 15)
        self.assertEqual(r.unresolved_tasks, 1)
