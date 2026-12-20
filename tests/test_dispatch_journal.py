"""Tests for authenticated, append-only worker dispatch receipts."""
from __future__ import annotations

import hashlib
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from capri_runtime.dispatch import (
    DispatchPlan, DispatchState, advance_receipt, canonical_request_digest,
    dispatch_plan_digest,
)
from capri_runtime.dispatch_journal import (
    DispatchJournalError, SQLiteDispatchJournal,
)
from capri_runtime.tasks import SQLiteTaskStore, TaskValidationError
from capri_runtime.tools import HmacApprovalKeyRing
from capri_runtime.worker_protocol import WorkerRequest


class SQLiteDispatchJournalTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.tasks = SQLiteTaskStore(f"{self.directory.name}/tasks.sqlite3")
        self.task = self.tasks.create_for_principal(
            "alice", [{"tool": "research", "input": {"query": "safe test"}}],
        )
        self.request = WorkerRequest(
            "journal-request-1", "math.factorial", {"value": 5}, 1000,
        )
        self.plan = DispatchPlan(
            principal_id="alice",
            task_id=self.task.task_id,
            worker_id="worker-1",
            descriptor_revision=2,
            capability="math.factorial",
            protocol_version=1,
            reservation_id_digest=hashlib.sha256(b"opaque-reservation").hexdigest(),
            request=self.request,
            request_digest=canonical_request_digest(self.request),
        )
        self.keyring = HmacApprovalKeyRing(
            {"dispatch-v1": b"d" * 32}, active_key_id="dispatch-v1",
        )
        self.journal = self.make_journal()
        self.plan_digest = dispatch_plan_digest(self.plan)
        self.previous = None

    def tearDown(self):
        self.directory.cleanup()

    def make_journal(self, *, authenticator=None):
        return SQLiteDispatchJournal(
            self.tasks,
            self.keyring,
            authenticate_dispatcher=authenticator or (
                lambda plan: "alice" if plan.principal_id == "alice" else None
            ),
        )

    def append(self, state, elapsed_ns=0, error_code=None):
        receipt = advance_receipt(
            self.previous,
            state,
            plan_digest=self.plan_digest,
            elapsed_ns=elapsed_ns,
            error_code=error_code,
        )
        reference = self.journal.record_receipt(self.plan, receipt)
        self.previous = receipt
        return reference

    def complete_lifecycle(self):
        for state in (
            DispatchState.PLANNED,
            DispatchState.POLICY_CHECKED,
            DispatchState.BUDGET_RESERVED,
            DispatchState.WORKER_RESERVED,
            DispatchState.RESERVATION_COMMITTED,
            DispatchState.DISPATCH_STARTED,
            DispatchState.RESPONSE_RECEIVED,
            DispatchState.RESPONSE_VALIDATED,
            DispatchState.COMPLETED,
        ):
            self.append(state, elapsed_ns=self.previous.elapsed_ns if self.previous else 0)

    def test_journal_is_callback_compatible_and_records_full_lifecycle(self):
        self.complete_lifecycle()
        events = self.journal.events_for_plan(self.plan)
        self.assertEqual(len(events), 9)
        self.assertEqual(events[0]["state"], "planned")
        self.assertEqual(events[-1]["state"], "completed")
        self.assertNotIn("value", events[0])
        self.assertEqual(self.journal.integrity_check(), "ok")
        self.assertEqual(self.tasks.integrity_check(), "ok")

    def test_exact_receipt_retry_is_idempotent(self):
        receipt = advance_receipt(
            None, DispatchState.PLANNED, plan_digest=self.plan_digest, elapsed_ns=0,
        )
        first = self.journal.record_receipt(self.plan, receipt)
        second = self.journal.record_receipt(self.plan, receipt)
        self.assertEqual(first, second)
        self.assertEqual(len(self.journal.events_for_plan(self.plan)), 1)

    def test_out_of_order_receipt_is_rejected(self):
        receipt = replace(
            advance_receipt(None, DispatchState.PLANNED, plan_digest=self.plan_digest, elapsed_ns=0),
            sequence=2,
            state=DispatchState.POLICY_CHECKED,
        )
        with self.assertRaises(DispatchJournalError):
            self.journal.record_receipt(self.plan, receipt)

    def test_authenticator_must_bind_exact_principal(self):
        journal = self.make_journal(authenticator=lambda plan: "mallory")
        receipt = advance_receipt(
            None, DispatchState.PLANNED, plan_digest=self.plan_digest, elapsed_ns=0,
        )
        with self.assertRaises(DispatchJournalError):
            journal.record_receipt(self.plan, receipt)

    def test_task_owner_must_match_authenticated_plan(self):
        other = replace(self.plan, principal_id="bob")
        journal = self.make_journal(authenticator=lambda plan: "bob")
        receipt = advance_receipt(
            None, DispatchState.PLANNED,
            plan_digest=dispatch_plan_digest(other),
            elapsed_ns=0,
        )
        with self.assertRaises(DispatchJournalError):
            journal.record_receipt(other, receipt)

    def test_append_only_triggers_reject_update_and_delete(self):
        self.append(DispatchState.PLANNED)
        with self.tasks._lock:
            connection = self.tasks._connect()
            try:
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute(
                        "UPDATE dispatch_journal_events SET state='failed' WHERE plan_digest=?",
                        (self.plan_digest,),
                    )
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute(
                        "DELETE FROM dispatch_journal_events WHERE plan_digest=?",
                        (self.plan_digest,),
                    )
            finally:
                connection.close()

    def test_hmac_tampering_is_detected(self):
        self.append(DispatchState.PLANNED)
        with self.tasks._lock:
            connection = self.tasks._connect()
            try:
                connection.execute("DROP TRIGGER dispatch_journal_events_immutable_update")
                connection.execute(
                    "UPDATE dispatch_journal_events SET signature=? WHERE plan_digest=?",
                    ("0" * 64, self.plan_digest),
                )
                connection.execute("""
                    CREATE TRIGGER dispatch_journal_events_immutable_update
                    BEFORE UPDATE ON dispatch_journal_events
                    BEGIN SELECT RAISE(ABORT, 'dispatch journal events are append-only'); END
                """)
            finally:
                connection.close()
        self.assertEqual(self.journal.integrity_check(), "dispatch journal signature verification failed")

    def test_tampered_prior_signature_blocks_followup_receipt(self):
        self.append(DispatchState.PLANNED)
        with self.tasks._lock:
            connection = self.tasks._connect()
            try:
                connection.execute("DROP TRIGGER dispatch_journal_events_immutable_update")
                connection.execute(
                    "UPDATE dispatch_journal_events SET signature=? WHERE plan_digest=?",
                    ("0" * 64, self.plan_digest),
                )
                connection.execute("""
                    CREATE TRIGGER dispatch_journal_events_immutable_update
                    BEFORE UPDATE ON dispatch_journal_events
                    BEGIN SELECT RAISE(ABORT, 'dispatch journal events are append-only'); END
                """)
            finally:
                connection.close()
        receipt = advance_receipt(
            self.previous, DispatchState.POLICY_CHECKED,
            plan_digest=self.plan_digest, elapsed_ns=0,
        )
        with self.assertRaises(DispatchJournalError):
            self.journal.record_receipt(self.plan, receipt)
        with self.tasks._lock:
            connection = self.tasks._connect()
            try:
                count = connection.execute(
                    "SELECT COUNT(*) FROM dispatch_journal_events WHERE plan_digest=?",
                    (self.plan_digest,),
                ).fetchone()[0]
            finally:
                connection.close()
        self.assertEqual(count, 1)

    def test_task_store_backup_validates_dispatch_journal(self):
        self.append(DispatchState.PLANNED)
        destination = f"{self.directory.name}/tasks-backup.sqlite3"
        self.assertEqual(self.tasks.backup_to(destination), destination)
        self.assertTrue(Path(destination).is_file())

    def test_task_store_backup_rejects_broken_dispatch_chain(self):
        self.append(DispatchState.PLANNED)
        with self.tasks._lock:
            connection = self.tasks._connect()
            try:
                connection.execute("DROP TRIGGER dispatch_journal_events_immutable_update")
                connection.execute(
                    "UPDATE dispatch_journal_events SET event_sha256=? WHERE plan_digest=?",
                    ("0" * 64, self.plan_digest),
                )
                connection.execute("""
                    CREATE TRIGGER dispatch_journal_events_immutable_update
                    BEFORE UPDATE ON dispatch_journal_events
                    BEGIN SELECT RAISE(ABORT, 'dispatch journal events are append-only'); END
                """)
            finally:
                connection.close()
        with self.assertRaises(TaskValidationError):
            self.tasks.backup_to(f"{self.directory.name}/bad-backup.sqlite3")

    def test_journal_never_persists_request_body_or_raw_reservation_token(self):
        self.append(DispatchState.PLANNED)
        with self.tasks._lock:
            connection = self.tasks._connect()
            try:
                payload = connection.execute(
                    "SELECT payload_json FROM dispatch_journal_events WHERE plan_digest=?",
                    (self.plan_digest,),
                ).fetchone()[0]
            finally:
                connection.close()
        self.assertNotIn('"value":5', payload)
        self.assertNotIn("opaque-reservation", payload)
        self.assertIn(self.plan.request_digest, payload)


if __name__ == "__main__":
    unittest.main()
