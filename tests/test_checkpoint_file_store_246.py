"""Durable file checkpoint store tests (#246): writer -> disk -> drill."""
import contextlib
import json
import os
import stat
import tempfile
import unittest
import uuid
from pathlib import Path

from capri_runtime.audit_checkpoints import (
    CheckpointConflictError, CheckpointEnvelopeError,
    HmacCheckpointSigner, HmacCheckpointVerifier, StreamPosition,
)
from capri_runtime.checkpoint_file_store import FileCheckpointStore
from capri_runtime.checkpoint_restore_drill import (
    capture_restore_candidate, run_restore_drill,
)
from capri_runtime.checkpoint_writer import CheckpointWriter

SCOPE = "capri-host-v1"
KEY = b"0123456789abcdef0123456789abcdef"
REG = str(uuid.UUID("11111111-2222-4333-8444-555555555555"))
LIFE = str(uuid.UUID("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"))
NOW = 1_700_000_000.0


def pos(db, seq, head):
    return StreamPosition(db, 1, seq, head * 64)


class FileStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "checkpoints"
        self.registry = pos(REG, 3, "a")
        self.lifecycle = pos(LIFE, 5, "b")

    def tearDown(self):
        self.tmp.cleanup()

    def writer(self, store):
        @contextlib.contextmanager
        def fence():
            yield

        return CheckpointWriter(
            store=store, signer=HmacCheckpointSigner(KEY, "key-1"),
            verifier=HmacCheckpointVerifier(KEY, "key-1"), scope_id=SCOPE,
            registry_position=lambda: self.registry,
            lifecycle_position=lambda: self.lifecycle,
            registry_anchor_head=lambda s: "a" * 64,
            lifecycle_anchor_head=lambda s: "b" * 64,
            fencing_epoch=1, fence=fence, clock=lambda: NOW)

    def test_survives_new_instance_and_drill_accepts(self):
        store = FileCheckpointStore(self.dir, clock=lambda: NOW)
        self.assertEqual(self.writer(store).write_once().status, "written")
        reopened = FileCheckpointStore(self.dir, clock=lambda: NOW)
        latest = reopened.read_latest(SCOPE)
        self.assertEqual(latest.generation, 1)
        report = run_restore_drill(
            store=reopened,
            verifier=HmacCheckpointVerifier(KEY, "key-1"), scope_id=SCOPE,
            registry=capture_restore_candidate(
                self.registry, capture_id="c1", fenced=True),
            lifecycle=capture_restore_candidate(
                self.lifecycle, capture_id="c1", fenced=True),
            completed_at=int(NOW))
        self.assertTrue(report.accepted, report.errors)
        self.assertEqual(report.classification, "exact")

    def test_second_generation_links_and_cas_rejects_replay(self):
        store = FileCheckpointStore(self.dir, clock=lambda: NOW)
        writer = self.writer(store)
        self.assertEqual(writer.write_once().status, "written")
        self.registry = pos(REG, 4, "c")
        self.assertEqual(writer.write_once().status, "written")
        self.assertEqual(store.read_latest(SCOPE).generation, 2)
        signed = store.read_checkpoint(SCOPE, 2).signed
        with self.assertRaises(CheckpointConflictError):
            store.append_if_generation(SCOPE, 1, 1, signed)

    def test_private_permissions_enforced(self):
        store = FileCheckpointStore(self.dir, clock=lambda: NOW)
        self.writer(store).write_once()
        self.assertEqual(stat.S_IMODE(os.stat(self.dir).st_mode), 0o700)
        files = [p for p in self.dir.iterdir() if p.suffix == ".json"]
        self.assertEqual(len(files), 1)
        self.assertEqual(stat.S_IMODE(os.stat(files[0]).st_mode), 0o600)
        os.chmod(files[0], 0o644)
        with self.assertRaises(CheckpointEnvelopeError):
            store.read_latest(SCOPE)

    def test_corrupt_and_gapped_history_fail_closed(self):
        store = FileCheckpointStore(self.dir, clock=lambda: NOW)
        self.writer(store).write_once()
        path = next(p for p in self.dir.iterdir() if p.suffix == ".json")
        path.write_text("not json")
        with self.assertRaises(CheckpointEnvelopeError):
            store.read_latest(SCOPE)
        rows = []
        path.write_text(json.dumps(rows + [{"bogus": 1}]))
        with self.assertRaises(CheckpointEnvelopeError):
            store.read_latest(SCOPE)

    def test_tampered_envelope_fails_drill_verification(self):
        store = FileCheckpointStore(self.dir, clock=lambda: NOW)
        self.writer(store).write_once()
        path = next(p for p in self.dir.iterdir() if p.suffix == ".json")
        rows = json.loads(path.read_text())
        rows[0]["checkpoint"]["registry_sequence"] = 99
        path.write_text(json.dumps(rows))
        report = run_restore_drill(
            store=store, verifier=HmacCheckpointVerifier(KEY, "key-1"),
            scope_id=SCOPE,
            registry=capture_restore_candidate(
                self.registry, capture_id="c1", fenced=True),
            lifecycle=capture_restore_candidate(
                self.lifecycle, capture_id="c1", fenced=True))
        self.assertFalse(report.accepted)


if __name__ == "__main__":
    unittest.main()
