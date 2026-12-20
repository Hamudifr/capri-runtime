"""Recording host CLI: explicit opt-in, honest tokens, pass^k grouping."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from capri_runtime.recording_host import main


class RecordingHostTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        os.chmod(root, 0o700)
        self.base = [
            "--db", str(root / "capri.db"),
            "--outcomes", str(root / "outcomes.json"),
            "--agent", "capri-muse",
        ]

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(self.base + argv)
        return code, out.getvalue(), err.getvalue()

    def test_record_and_summary_actual_tokens(self):
        code, _, _ = self._run([
            "record-task", "--task-id", "t1", "--task-type", "merge",
            "--case-id", "case-a", "--provider", "openai", "--model", "m",
            "--response-id", "r1", "--input-tokens", "100",
            "--output-tokens", "50", "--latency-ms", "120",
        ])
        self.assertEqual(code, 0)
        code, out, _ = self._run(["summary"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["events_read"], 1)
        overall = data["summary"]["overall"]
        self.assertEqual(overall["tokens_per_successful_task"], 150)
        self.assertEqual(overall["tokens_sources"]["actual"], 1)

    def test_no_usage_tokens_unavailable_never_invented(self):
        # Outcome without provider usage: journal has no event, so the
        # task is unresolved and tokens stay unavailable, not estimated.
        code, _, _ = self._run([
            "record-task", "--task-id", "t1", "--task-type", "merge",
        ])
        self.assertEqual(code, 0)
        code, out, _ = self._run(["summary"])
        data = json.loads(out)
        self.assertEqual(data["events_read"], 0)
        self.assertIsNone(
            data["summary"]["overall"]["tokens_per_successful_task"]
        )

    def test_failure_and_duplicate_fail_closed(self):
        code, _, _ = self._run([
            "record-task", "--task-id", "t1", "--task-type", "merge",
            "--no-success", "--provider", "openai", "--model", "m",
            "--response-id", "r1", "--input-tokens", "10",
            "--output-tokens", "5",
        ])
        self.assertEqual(code, 0)
        code, out, _ = self._run(["summary"])
        self.assertEqual(json.loads(out)["summary"]["overall"]["failures"], 1)
        code, _, err = self._run([
            "record-task", "--task-id", "t1", "--task-type", "merge",
        ])
        self.assertEqual(code, 2)
        self.assertIn("already recorded", err)

    def test_partial_usage_args_refused(self):
        code, _, err = self._run([
            "record-task", "--task-id", "t1", "--task-type", "merge",
            "--response-id", "r1",
        ])
        self.assertEqual(code, 2)
        self.assertIn("required", err)

    def test_pass_pow_k_grouping_by_case(self):
        for i in range(3):
            code, _, _ = self._run([
                "record-task", "--task-id", f"t{i}", "--task-type", "merge",
                "--case-id", "case-a", "--provider", "openai", "--model", "m",
                "--response-id", f"r{i}", "--input-tokens", "10",
                "--output-tokens", "5",
            ])
            self.assertEqual(code, 0)
        code, out, _ = self._run(["summary"])
        rel = json.loads(out)["reliability"]
        self.assertEqual(rel["cases"], 1)
        self.assertEqual(rel["pass_pow_k"]["3"]["value"], 1.0)


if __name__ == "__main__":
    unittest.main()
