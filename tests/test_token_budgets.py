import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from capri_runtime import (
    BudgetExceededError,
    BudgetPolicy,
    BudgetValidationError,
    ProviderUsage,
    SQLiteBudgetStore,
    SQLiteProviderUsageJournal,
    SQLiteTaskStore,
)
from capri_runtime.token_estimate import (
    TokenEstimateError,
    estimate_messages_tokens,
    estimate_text_tokens,
)

NOW = datetime(2026, 12, 18, 21, 0, tzinfo=timezone.utc)


class TokenBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        os.chmod(self.temp.name, 0o700)
        self.store = SQLiteBudgetStore(str(Path(self.temp.name) / "budgets.sqlite3"))

    def tearDown(self):
        self.temp.cleanup()

    def test_token_dimensions_enforced_when_set(self):
        self.store.set_policy_for_principal(
            "operator", BudgetPolicy(max_input_tokens=100, max_total_tokens=150), now=NOW,
        )
        self.store.reserve_for_principal(
            "operator", {"input_tokens": 60, "total_tokens": 90}, now=NOW,
        )
        with self.assertRaises(BudgetExceededError):
            self.store.reserve_for_principal("operator", {"input_tokens": 41}, now=NOW)
        usage = self.store.usage_for_principal("operator", now=NOW)
        self.assertEqual(usage.used["input_tokens"], 60)
        self.assertEqual(usage.used["output_tokens"], 0)

    def test_token_dimensions_unbounded_by_default(self):
        self.store.reserve_for_principal("operator", {"total_tokens": 10_000_000}, now=NOW)
        usage = self.store.usage_for_principal("operator", now=NOW)
        self.assertEqual(usage.used["total_tokens"], 10_000_000)

    def test_invalid_token_policy_rejected(self):
        with self.assertRaises(BudgetValidationError):
            BudgetPolicy(max_input_tokens=0)
        with self.assertRaises(BudgetValidationError):
            BudgetPolicy(max_total_tokens=True)

    def test_legacy_policy_json_still_loads(self):
        legacy = (
            '{"window_seconds":86400,"max_provider_calls":40,'
            '"max_provider_input_bytes":2097152,"max_tool_calls":80,'
            '"max_task_steps":100,"max_task_input_bytes":2097152}'
        )
        policy = SQLiteBudgetStore._policy_from_json(legacy)
        self.assertIsNone(policy.max_input_tokens)


class TokenAttributionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.task_store = SQLiteTaskStore(str(Path(self.temp.name) / "tasks.sqlite3"))
        self.journal = SQLiteProviderUsageJournal(
            self.task_store, clock=lambda: NOW,
        )
        self.usage = ProviderUsage(
            provider="openai", model="gpt-6-astra", response_id="resp_tok_1",
            input_tokens=120, output_tokens=30, total_tokens=150,
            cached_input_tokens=20, cache_write_tokens=10, reasoning_tokens=12,
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_agent_task_attribution_and_summaries(self):
        self.journal.record_usage(
            "session-1", "operator", self.usage,
            agent_id="capri-muse", task_id="blockers",
        )
        records = self.journal.usage_for_session("operator", "session-1")
        self.assertEqual(records[0].agent_id, "capri-muse")
        self.assertEqual(records[0].task_id, "blockers")
        self.assertEqual(
            self.journal.summary_for_agent("operator", "capri-muse")[0].total_tokens, 150,
        )
        self.assertEqual(
            self.journal.summary_for_task("operator", "blockers")[0].requests, 1,
        )
        self.assertEqual(self.journal.summary_for_agent("operator", "other"), ())

    def test_legacy_row_without_attribution_still_valid(self):
        self.journal.record_usage("session-1", "operator", self.usage)
        records = self.journal.usage_for_session("operator", "session-1")
        self.assertIsNone(records[0].agent_id)
        # Reopen: migration + schema validation must accept existing rows.
        reopened = SQLiteProviderUsageJournal(self.task_store, clock=lambda: NOW)
        self.assertEqual(len(reopened.usage_for_session("operator", "session-1")), 1)


class TokenEstimateTests(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(estimate_text_tokens(""), 0)
        self.assertEqual(estimate_text_tokens("abcd"), 1)
        self.assertEqual(estimate_text_tokens("abcde"), 2)
        self.assertEqual(
            estimate_messages_tokens([{"content": "abcd"}, {"content": "abcd"}]), 10,
        )
        with self.assertRaises(TokenEstimateError):
            estimate_text_tokens(123)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
