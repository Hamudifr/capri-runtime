"""Read-only dry-run CLI tests (#19): no writes, fingerprint binding."""
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from capri_runtime.memory_replication_cli import dry_run_report, main


def row(mid, updated, content="x", **kw):
    return {"memory_id": mid, "updated_at": updated, "title": mid,
            "content": content, **kw}


class TestReplicationCli(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.src = self.root / "source.json"
        self.tgt = self.root / "target.json"

    def write(self, path, rows):
        path.write_text(json.dumps(rows), encoding="utf-8")

    def snapshot_tree(self):
        return {str(p.relative_to(self.root)):
                hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(self.root.rglob("*")) if p.is_file()}

    def run_cli(self, *extra):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(["--source", str(self.src),
                         "--target", str(self.tgt), *extra])
        return code, out.getvalue(), err.getvalue()

    def test_executable_plan_exit_0_and_read_only(self):
        self.write(self.src, [row("a", "2026-12-19T10:00:00+00:00"),
                              row("b", "2026-12-19T11:00:00+00:00")])
        self.write(self.tgt, [row("a", "2026-12-19T10:00:00+00:00")])
        before = self.snapshot_tree()
        code, out, _ = self.run_cli()
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertTrue(report["dry_run"])
        self.assertTrue(report["executable"])
        self.assertEqual(report["counts"],
                         {"copy_to_target": 1, "in_sync": 1})
        self.assertRegex(report["plan_fingerprint"], r"^[0-9a-f]{64}$")
        self.assertEqual(self.snapshot_tree(), before)  # nothing written

    def test_expected_fingerprint_match_and_mismatch(self):
        self.write(self.src, [row("a", "2026-12-19T10:00:00+00:00")])
        self.write(self.tgt, [])
        report, code = dry_run_report(str(self.src), str(self.tgt))
        self.assertEqual(code, 0)
        fp = report["plan_fingerprint"]
        code, out, _ = self.run_cli("--expected-fingerprint", fp)
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["approved"])
        code, out, _ = self.run_cli("--expected-fingerprint", "0" * 64)
        self.assertEqual(code, 3)
        self.assertFalse(json.loads(out)["approved"])
        code, out, _ = self.run_cli("--expected-fingerprint", "not-a-digest")
        self.assertEqual(code, 3)
        self.assertFalse(json.loads(out)["approved"])

    def test_conflict_plan_exit_2_never_approved(self):
        # Equal timestamps, different payload: conflict, never a choice.
        self.write(self.src, [row("a", "2026-12-19T10:00:00+00:00", "one")])
        self.write(self.tgt, [row("a", "2026-12-19T10:00:00+00:00", "two")])
        report, code = dry_run_report(str(self.src), str(self.tgt))
        self.assertEqual(code, 2)
        self.assertFalse(report["executable"])
        # Even the exact fingerprint cannot approve a conflicted plan.
        code, out, _ = self.run_cli(
            "--expected-fingerprint", report["plan_fingerprint"])
        self.assertEqual(code, 2)
        self.assertFalse(json.loads(out)["approved"])

    def test_input_errors_exit_1_and_write_nothing(self):
        self.write(self.src, [row("a", "2026-12-19T10:00:00")])  # naive ts
        self.write(self.tgt, [])
        before = self.snapshot_tree()
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("error", json.loads(err))
        self.src.write_text("{not json", encoding="utf-8")
        code, _, _ = self.run_cli()
        self.assertEqual(code, 1)
        code, _, _ = self.run_cli()  # still read-only after errors
        self.assertEqual(
            {k: v for k, v in self.snapshot_tree().items()
             if k == "target.json"},
            {k: v for k, v in before.items() if k == "target.json"})


if __name__ == "__main__":
    unittest.main()
