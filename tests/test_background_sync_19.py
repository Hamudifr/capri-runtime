import fcntl
import tempfile
import unittest
from pathlib import Path

from capri_runtime.background_sync import BackgroundSync, BackgroundSyncError


class BackgroundSyncTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.src, self.dst = root / "source", root / "target"
        self.src.mkdir()
        self.engine = BackgroundSync(
            source=self.src,
            target=self.dst,
            journal=root / "journal.jsonl",
            lease=root / "lease.lock",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_sync_then_noop_idempotent(self):
        (self.src / "a.json").write_text('{"v":1}')
        first = self.engine.cycle()
        self.assertEqual(first.synced, ("a.json",))
        self.assertEqual((self.dst / "a.json").read_text(), '{"v":1}')
        second = self.engine.cycle()
        self.assertEqual(second.synced, ())
        self.assertEqual(second.noop, ("a.json",))

    def test_incremental_update_syncs(self):
        (self.src / "a.json").write_text("one")
        self.engine.cycle()
        (self.src / "a.json").write_text("two")
        result = self.engine.cycle()
        self.assertEqual(result.synced, ("a.json",))
        self.assertEqual((self.dst / "a.json").read_text(), "two")

    def test_divergent_target_conflict_held_never_overwritten(self):
        (self.src / "a.json").write_text("one")
        self.engine.cycle()
        (self.dst / "a.json").write_text("target-edit")
        (self.src / "a.json").write_text("two")
        result = self.engine.cycle()
        self.assertEqual(result.conflicts, ("a.json",))
        self.assertEqual((self.dst / "a.json").read_text(), "target-edit")

    def test_tombstone_held_never_deleted(self):
        (self.src / "a.json").write_text("one")
        self.engine.cycle()
        (self.dst / "orphan.json").write_text("keep")
        result = self.engine.cycle()
        self.assertEqual(result.tombstones_held, ("orphan.json",))
        self.assertTrue((self.dst / "orphan.json").exists())

    def test_lease_held_skips_cycle(self):
        (self.src / "a.json").write_text("one")
        self.engine.lease.parent.mkdir(parents=True, exist_ok=True)
        handle = self.engine.lease.open("w")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = self.engine.cycle()
            self.assertTrue(result.skipped_lease_held)
            self.assertFalse((self.dst / "a.json").exists())
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()

    def test_same_source_target_refused(self):
        with self.assertRaises(BackgroundSyncError):
            BackgroundSync(
                source=self.src,
                target=self.src,
                journal=Path(self.tmp.name) / "j.jsonl",
                lease=Path(self.tmp.name) / "l.lock",
            )


if __name__ == "__main__":
    unittest.main()
