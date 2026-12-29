"""Host composition tests: recorder -> journal + outcomes -> eval records."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from capri_runtime.eval_journal import load_outcomes_json, load_provider_usage_journal
from capri_runtime.eval_recording import EvalRecorder, EvalRecordingError
from capri_runtime.orchestration import ProviderUsage
from capri_runtime.provider_usage_store import SQLiteProviderUsageJournal
from capri_runtime.tasks import SQLiteTaskStore


def _usage(rid="r1", inp=100, out=50, latency=120):
    return ProviderUsage(
        provider="openai", model="m", response_id=rid,
        input_tokens=inp, output_tokens=out, total_tokens=inp + out,
        provider_latency_ms=latency,
    )


class EvalRecordingTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        os.chmod(root, 0o700)
        self.db_path = root / "capri.db"
        self.outcomes_path = root / "outcomes.json"
        store = SQLiteTaskStore(str(self.db_path))
        self.journal = SQLiteProviderUsageJournal(store)
        self.recorder = EvalRecorder(
            self.journal, self.outcomes_path, agent_id="capri-muse"
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_real_run_records_actuals_and_outcome(self):
        with self.recorder.task("t1", "merge", tokens_estimated=200):
            self.recorder.usage_observer("s1", "operator", _usage())
            self.recorder.usage_observer(
                "s1", "operator", _usage("r2", 200, 100, latency=300)
            )
        outcomes = load_outcomes_json(self.outcomes_path)
        result = load_provider_usage_journal(self.db_path, outcomes)
        self.assertEqual(result.events_read, 2)
        self.assertEqual(result.unresolved_tasks, 0)
        record = result.records[0]
        self.assertEqual(record.agent_id, "capri-muse")
        self.assertEqual(record.task_type, "merge")
        self.assertTrue(record.success)
        self.assertEqual(record.tokens_actual, 450)
        self.assertEqual(record.tokens_estimated, 200)
        self.assertAlmostEqual(record.duration_seconds, 0.42)

    def test_failure_records_unsuccessful_outcome(self):
        with self.assertRaises(RuntimeError):
            with self.recorder.task("t-fail", "merge"):
                self.recorder.usage_observer("s1", "operator", _usage())
                raise RuntimeError("boom")
        outcomes = load_outcomes_json(self.outcomes_path)
        self.assertFalse(outcomes["t-fail"]["success"])
        self.assertNotIn("tokens_estimated", outcomes["t-fail"])

    def test_usage_outside_task_fails_closed(self):
        with self.assertRaises(EvalRecordingError):
            self.recorder.usage_observer("s1", "operator", _usage())

    def test_duplicate_outcome_refused(self):
        self.recorder.record_outcome("t1", "merge", success=True)
        with self.assertRaises(EvalRecordingError):
            self.recorder.record_outcome("t1", "merge", success=False)
        outcomes = load_outcomes_json(self.outcomes_path)
        self.assertTrue(outcomes["t1"]["success"])  # history intact

    def test_nested_task_refused(self):
        with self.recorder.task("outer", "merge"):
            with self.assertRaises(EvalRecordingError):
                with self.recorder.task("inner", "merge"):
                    pass

    def test_invalid_configuration_refused(self):
        with self.assertRaises(EvalRecordingError):
            EvalRecorder(object(), self.outcomes_path, agent_id="capri-muse")
        with self.assertRaises(EvalRecordingError):
            EvalRecorder(self.journal, self.outcomes_path, agent_id="")
        with self.assertRaises(EvalRecordingError):
            EvalRecorder(
                self.journal,
                Path(self._tmp.name) / "missing" / "outcomes.json",
                agent_id="capri-muse",
            )
        with self.assertRaises(EvalRecordingError):
            self.recorder.record_outcome(
                "t2", "merge", success=True, tokens_estimated=-1
            )


if __name__ == "__main__":
    unittest.main()
