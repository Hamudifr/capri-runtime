"""Restore-drill harness tests (#246): writer -> store -> drill end to end."""
import contextlib
import unittest
import uuid

from capri_runtime.audit_checkpoints import (
    HmacCheckpointSigner, HmacCheckpointVerifier, InMemoryCheckpointStore,
    StreamPosition,
)
from capri_runtime.checkpoint_restore_drill import (
    capture_restore_candidate, run_restore_drill,
)
from capri_runtime.checkpoint_writer import CheckpointWriter

SCOPE = "nexus-worker-lifecycle-v1"
KEY = b"0123456789abcdef0123456789abcdef"
REG = str(uuid.UUID("11111111-2222-4333-8444-555555555555"))
LIFE = str(uuid.UUID("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"))
NOW = 1_700_000_000.0


def pos(db, seq, head, schema=1):
    return StreamPosition(db, schema, seq, head * 64)


class DrillTests(unittest.TestCase):
    def setUp(self):
        self.store = InMemoryCheckpointStore(clock=lambda: NOW)
        self.verifier = HmacCheckpointVerifier(KEY, "key-1")
        self.registry = pos(REG, 3, "a", schema=2)
        self.lifecycle = pos(LIFE, 5, "b")
        self.reg_heads = {3: "a" * 64, 4: "c" * 64}
        self.life_heads = {5: "b" * 64, 6: "e" * 64}

        @contextlib.contextmanager
        def fence():
            yield

        writer = CheckpointWriter(
            store=self.store,
            signer=HmacCheckpointSigner(KEY, "key-1"),
            verifier=self.verifier, scope_id=SCOPE,
            registry_position=lambda: self.registry,
            lifecycle_position=lambda: self.lifecycle,
            registry_anchor_head=lambda s: self.reg_heads.get(s),
            lifecycle_anchor_head=lambda s: self.life_heads.get(s),
            fencing_epoch=1, fence=fence, clock=lambda: NOW)
        self.assertEqual(writer.write_once().status, "written")

    def drill(self, registry=None, lifecycle=None):
        return run_restore_drill(
            store=self.store, verifier=self.verifier, scope_id=SCOPE,
            registry=registry, lifecycle=lifecycle)

    def cand(self, position, capture="cap-1", fenced=True, anchor=None,
             reader=None, pending=()):
        return capture_restore_candidate(
            position, capture_id=capture, fenced=fenced,
            anchor_sequence=anchor, anchor_head=reader,
            pending_operation_markers=pending)

    def test_exact_pair_accepted_not_production(self):
        report = self.drill(self.cand(self.registry),
                            self.cand(self.lifecycle))
        self.assertTrue(report.accepted)
        self.assertEqual(report.classification, "exact")
        self.assertEqual(report.generation, 1)
        self.assertFalse(report.production_restore)
        self.assertFalse(report.to_dict()["production_restore"])

    def test_ahead_pair_accepted_with_unanchored_counts(self):
        report = self.drill(
            self.cand(pos(REG, 4, "c", schema=2), anchor=3,
                      reader=lambda s: self.reg_heads.get(s)),
            self.cand(pos(LIFE, 6, "e"), anchor=5,
                      reader=lambda s: self.life_heads.get(s)))
        self.assertTrue(report.accepted)
        self.assertEqual(report.classification, "ahead")
        self.assertEqual((report.registry_unanchored,
                          report.lifecycle_unanchored), (1, 1))

    def test_mixed_capture_stale_tampered_pending_rejected(self):
        exact_r, exact_l = self.cand(self.registry), self.cand(self.lifecycle)
        cases = [
            (self.cand(self.registry, capture="other"), exact_l),
            (self.cand(pos(REG, 2, "a", schema=2)), exact_l),  # stale
            (self.cand(pos(REG, 4, "c", schema=2), anchor=3,
                       reader=lambda s: "f" * 64), exact_l),  # tampered prefix
            (self.cand(self.registry, pending=("op-1",)), exact_l),
            (self.cand(self.registry, fenced=False), exact_l),
            (None, exact_l),
        ]
        for registry, lifecycle in cases:
            report = self.drill(registry, lifecycle)
            self.assertFalse(report.accepted, report)
            self.assertEqual(report.classification, "rejected")
            self.assertTrue(report.errors)

    def test_ahead_without_anchor_reader_rejected(self):
        report = self.drill(
            self.cand(pos(REG, 4, "c", schema=2), anchor=3),
            self.cand(self.lifecycle))
        self.assertFalse(report.accepted)
        self.assertIn("head_at_anchor", " ".join(report.errors))

    def test_wrong_verifier_and_empty_store_rejected(self):
        report = run_restore_drill(
            store=self.store,
            verifier=HmacCheckpointVerifier(b"x" * 32, "key-1"),
            scope_id=SCOPE, registry=self.cand(self.registry),
            lifecycle=self.cand(self.lifecycle))
        self.assertFalse(report.accepted)
        empty = run_restore_drill(
            store=InMemoryCheckpointStore(clock=lambda: NOW),
            verifier=self.verifier, scope_id=SCOPE,
            registry=self.cand(self.registry),
            lifecycle=self.cand(self.lifecycle))
        self.assertFalse(empty.accepted)
        self.assertIsNone(empty.generation)


if __name__ == "__main__":
    unittest.main()
