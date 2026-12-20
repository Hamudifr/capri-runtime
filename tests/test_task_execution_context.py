"""Tests for trusted principal task execution contexts."""
from __future__ import annotations

import tempfile
import unittest

from capri_runtime.tasks import (
    SQLiteTaskStore, TaskEngine, TaskExecutionContext, TaskValidationError,
    TaskWorker,
)


class TaskExecutionContextTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.store = SQLiteTaskStore(f"{self.directory.name}/tasks.sqlite3")
        self.task = self.store.create_for_principal(
            "alice", [{"tool": "context.inspect", "input": {"value": 7}}],
        )

    def tearDown(self):
        self.directory.cleanup()

    def test_context_handler_receives_principal_owned_claim_snapshot(self):
        observed = {}

        def handler(input_value, context):
            observed["input"] = input_value
            observed["context"] = context
            context.claim.input["value"] = 999
            return {"task_id": context.claim.task_id, "input": input_value}

        engine = TaskEngine(
            self.store, {}, "executor-1",
            principal_context_handlers={"context.inspect": handler},
        )
        result = engine.run_once()
        self.assertEqual(result.state, "succeeded")
        context = observed["context"]
        self.assertIs(type(context), TaskExecutionContext)
        self.assertEqual(context.claim.task_id, self.task.task_id)
        self.assertEqual(context.claim.principal_id, "alice")
        self.assertEqual(context.claim.tool, "context.inspect")
        self.assertEqual(context.claim.input, {"value": 999})
        self.assertEqual(observed["input"], {"value": 7})
        self.assertEqual(result.result[-1]["input"], {"value": 7})

    def test_context_handlers_are_claimable_by_task_worker(self):
        seen = []

        def handler(input_value, context):
            seen.append(context.claim.task_id)
            return {"ok": True}

        engine = TaskEngine(
            self.store, {}, "executor-1",
            principal_context_handlers={"context.inspect": handler},
        )
        result = TaskWorker(engine, poll_interval_seconds=0.05).run_once()
        self.assertEqual(result.state, "succeeded")
        self.assertEqual(seen, [self.task.task_id])

    def test_context_and_principal_handler_names_must_be_disjoint(self):
        with self.assertRaises(TaskValidationError):
            TaskEngine(
                self.store,
                {},
                "executor-1",
                principal_handlers={"context.inspect": lambda data, key, principal: data},
                principal_context_handlers={"context.inspect": lambda data, context: data},
            )

    def test_context_handler_exception_requires_reconciliation(self):
        def handler(input_value, context):
            raise RuntimeError("side effect may have started")

        engine = TaskEngine(
            self.store, {}, "executor-1",
            principal_context_handlers={"context.inspect": handler},
        )
        result = engine.run_once()
        self.assertEqual(result.state, "reconciliation_required")
        self.assertEqual(result.error_code, "handler_outcome_uncertain")

    def test_context_is_not_constructible_from_unowned_claim(self):
        from capri_runtime.tasks import TaskClaim
        claim = TaskClaim(
            "task-1", "executor-1", 0, 1, "key-1",
            "context.inspect", {"value": 7}, "2026-12-14T00:00:00+00:00", None,
        )
        with self.assertRaises(TaskValidationError):
            TaskExecutionContext(claim)


if __name__ == "__main__":
    unittest.main()
